#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <string.h>

// Wi-Fi credentials and the host PC's address live in secrets.h, which is
// git-ignored. Copy secrets.h.example to secrets.h and fill in your values.
#include "secrets.h"

// ================================================================
// CONFIGURATION
// ================================================================

const uint16_t UDP_PORT = 4210;

// Port on the host PC that receives button presses from the car.
const int PYTHON_PC_PORT = 4211;

const unsigned long FAILSAFE_MS = 400;
const unsigned long WIFI_CHECK_INTERVAL = 5000;
const unsigned long STEERING_HOLD_MS = 110;
const unsigned long PIVOT_PULSE_ON_MS = 40;
const unsigned long PIVOT_PULSE_PERIOD_MS = 130;
const unsigned long PIVOT_COMMAND_TIMEOUT_MS = 120;
const unsigned long SEARCH_PULSE_ON_MS = 55;
const unsigned long SEARCH_PULSE_PERIOD_MS = 220;
const unsigned long SEARCH_COMMAND_TIMEOUT_MS = 300;
const unsigned long FORWARD_ENTRY_RAMP_MS = 280;

WiFiUDP udp;
unsigned long lastPacketMillis = 0;
unsigned long lastWifiCheck = 0;
bool udpListening = false;

bool pivotPulseMode = false;
bool searchPivotMode = false;
int pivotLeftPwm = 0;
int pivotRightPwm = 0;
unsigned long pivotCycleStartMillis = 0;

bool steeringHoldActive = false;
int straightHoldPwm = 0;
unsigned long lastSteeringPacketMillis = 0;
bool forwardEntryRampActive = false;
unsigned long forwardEntryRampStartMillis = 0;

// Motor pins
constexpr uint8_t L_ENA = 33;
constexpr uint8_t L_IN1 = 25;
constexpr uint8_t L_IN2 = 26;
constexpr uint8_t L_IN3 = 27;
constexpr uint8_t L_IN4 = 14;
constexpr uint8_t L_ENB = 32;

constexpr uint8_t R_ENA = 22;
constexpr uint8_t R_IN1 = 23;
constexpr uint8_t R_IN2 = 21;
constexpr uint8_t R_IN3 = 19;
constexpr uint8_t R_IN4 = 18;
constexpr uint8_t R_ENB = 5;

// Mode Button & LEDs
constexpr uint8_t BUTTON_PIN = 12;
constexpr uint8_t LED_RED_UGV = 14;
constexpr uint8_t LED_BLUE_FOLLOW = 27;
bool lastButtonState = HIGH;
unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 50;

constexpr uint32_t PWM_FREQ = 1000;
constexpr uint8_t PWM_RES = 8;

constexpr int FRAME_CENTER_X = 240;
constexpr int CENTER_DEADBAND = 22;
constexpr int MAX_STEERING_CORRECTION = 90;
constexpr int MOTOR_DEADBAND = 8;
constexpr int MIN_RUNNING_PWM = 135;
constexpr int MIN_PIVOT_PWM = 145;
constexpr int MAX_PIVOT_PWM = 160;
constexpr int MIN_SEARCH_PIVOT_PWM = 170;
constexpr int MAX_SEARCH_PIVOT_PWM = 190;
constexpr float MAX_CORRECTION_STEP = 10.0f;

constexpr bool INVERT_DRIVE_DIRECTION = false;
constexpr bool INVERT_STEERING = true;

// ================================================================
// REACTIVE OBSTACLE RANGING (2026-10-16)
// ================================================================
// HC-SR04 sonar on free pins. The host scales forward drive with this
// telemetry, but the firmware ALSO stops on its own: a safety layer that
// depends on the host being alive is not a safety layer. Firmware stop is
// strictly more conservative than the host guard -- the host scales
// forward motion only and never blocks an in-place pivot, while the local
// stop kills all motion at FIRMWARE_STOP_CM because at that distance the
// chassis is effectively touching the obstacle.
constexpr uint8_t RANGE_TRIG_PIN = 4;
constexpr uint8_t RANGE_ECHO_PIN = 34;        // input-only GPIO
constexpr unsigned long RANGE_POLL_MS = 60;   // ~16 Hz
constexpr float RANGE_CM_PER_US = 0.0343f;    // speed of sound, round trip /2
constexpr unsigned long RANGE_ECHO_TIMEOUT_US = 25000UL;  // ~4.3 m
constexpr float FIRMWARE_STOP_CM = 25.0f;
constexpr float FIRMWARE_CLEAR_CM = 40.0f;    // hysteresis release point
constexpr uint8_t FIRMWARE_STOP_CONFIRM = 2;
constexpr uint8_t FIRMWARE_CLEAR_CONFIRM = 3;
constexpr float RANGE_INVALID_CM = -1.0f;     // no echo: unknown, not clear

unsigned long rangePollStartedAt = 0;
bool rangeWaitingEcho = false;
float rangeLastCm = RANGE_INVALID_CM;
uint8_t rangeStopStreak = 0;
uint8_t rangeClearStreak = 0;
bool rangeStopActive = false;
unsigned long rangeTelemetryAt = 0;

char udpBuffer[32];

// ================================================================
// FILTERED PID CONTROLLER
// ================================================================

class SteeringPID {
  private:
    float kp;
    float ki;
    float kd;
    float integral;
    float previousError;
    float filteredDerivative;
    float previousOutput;
    unsigned long lastTime;

  public:
    SteeringPID(float p, float i, float d)
      : kp(p), ki(i), kd(d), integral(0.0f),
        previousError(0.0f), filteredDerivative(0.0f),
        previousOutput(0.0f),
        lastTime(0) {}

    float compute(float target, float current) {
      unsigned long now = millis();
      float error = target - current;

      if (abs(error) <= CENTER_DEADBAND) {
        error = 0.0f;
        integral = 0.0f;
        previousError = 0.0f;
        filteredDerivative = 0.0f;
        previousOutput = 0.0f;
        lastTime = now;
        return 0.0f;
      }

      if (lastTime == 0) {
        lastTime = now;
        previousError = error;
        return 0.0f;
      }

      float dt = (now - lastTime) / 1000.0f;
      dt = constrain(dt, 0.02f, 0.25f);

      integral += error * dt;
      integral = constrain(integral, -60.0f, 60.0f);

      float rawDerivative = (error - previousError) / dt;
      rawDerivative = constrain(rawDerivative, -400.0f, 400.0f);

      filteredDerivative = (0.20f * rawDerivative + 0.80f * filteredDerivative);

      float output = (kp * error + ki * integral + kd * filteredDerivative);
      output = constrain(output, -MAX_STEERING_CORRECTION, MAX_STEERING_CORRECTION);

      float outputChange = output - previousOutput;
      outputChange = constrain(outputChange, -MAX_CORRECTION_STEP, MAX_CORRECTION_STEP);
      output = previousOutput + outputChange;
      previousOutput = output;

      previousError = error;
      lastTime = now;

      return output;
    }

    void reset() {
      integral = 0.0f;
      previousError = 0.0f;
      filteredDerivative = 0.0f;
      previousOutput = 0.0f;
      lastTime = 0;
    }
};

SteeringPID steeringPID(0.35f, 0.0f, 0.020f);

// ================================================================
// MOTOR CONTROL
// ================================================================

void attachPwmPin(uint8_t pin) {
  pinMode(pin, OUTPUT);
  ledcAttach(pin, PWM_FREQ, PWM_RES);
}

void setMotorDirection(uint8_t in1, uint8_t in2, bool forward) {
  digitalWrite(in1, forward ? HIGH : LOW);
  digitalWrite(in2, forward ? LOW : HIGH);
}

void brakeSide(uint8_t in1, uint8_t in2, uint8_t in3, uint8_t in4, uint8_t ena, uint8_t enb) {
  digitalWrite(in1, LOW);
  digitalWrite(in2, LOW);
  digitalWrite(in3, LOW);
  digitalWrite(in4, LOW);
  ledcWrite(ena, 255);
  ledcWrite(enb, 255);
}

void setSideMotor(int pwm, uint8_t in1, uint8_t in2, uint8_t in3, uint8_t in4, uint8_t ena, uint8_t enb) {
  pwm = constrain(pwm, -255, 255);

  if (abs(pwm) < MOTOR_DEADBAND) {
    brakeSide(in1, in2, in3, in4, ena, enb);
    return;
  }

  bool forward = pwm > 0;
  if (INVERT_DRIVE_DIRECTION) {
    forward = !forward;
  }

  uint8_t speed = abs(pwm);
  setMotorDirection(in1, in2, forward);
  setMotorDirection(in3, in4, forward);
  ledcWrite(ena, speed);
  ledcWrite(enb, speed);
}

void setLeftMotor(int pwm) {
  setSideMotor(pwm, L_IN1, L_IN2, L_IN3, L_IN4, L_ENA, L_ENB);
}

void setRightMotor(int pwm) {
  setSideMotor(pwm, R_IN1, R_IN2, R_IN3, R_IN4, R_ENA, R_ENB);
}

void stopAll() {
  brakeSide(L_IN1, L_IN2, L_IN3, L_IN4, L_ENA, L_ENB);
  brakeSide(R_IN1, R_IN2, R_IN3, R_IN4, R_ENA, R_ENB);
}

void serviceMotionTimeouts() {
  unsigned long now = millis();

  if (pivotPulseMode) {
    unsigned long commandTimeout = searchPivotMode ? SEARCH_COMMAND_TIMEOUT_MS : PIVOT_COMMAND_TIMEOUT_MS;
    if (now - lastPacketMillis > commandTimeout) {
      pivotPulseMode = false;
      searchPivotMode = false;
      stopAll();
      return;
    }

    unsigned long pulsePeriod = searchPivotMode ? SEARCH_PULSE_PERIOD_MS : PIVOT_PULSE_PERIOD_MS;
    unsigned long pulseOn = searchPivotMode ? SEARCH_PULSE_ON_MS : PIVOT_PULSE_ON_MS;
    unsigned long phase = (now - pivotCycleStartMillis) % pulsePeriod;

    if (phase < pulseOn) {
      setLeftMotor(pivotLeftPwm);
      setRightMotor(pivotRightPwm);
    } else {
      stopAll();
    }
    return;
  }

  if (steeringHoldActive && now - lastSteeringPacketMillis > STEERING_HOLD_MS) {
    setLeftMotor(straightHoldPwm);
    setRightMotor(straightHoldPwm);
    steeringHoldActive = false;
  }
}

// ================================================================
// NETWORK AND COMMAND PROCESSING
// ================================================================

void beginRangeMeasurement() {
  digitalWrite(RANGE_TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(RANGE_TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(RANGE_TRIG_PIN, LOW);
  rangeWaitingEcho = true;
}

// Bounded pulseIn() (25 ms worst case) rather than a hand-rolled echo
// timer: the steering hold is 110 ms and the pulse periods are 130-220 ms,
// so a bounded read never disturbs them, and the worst case only occurs
// when there is no echo at all.
void serviceRangeSensor() {
  unsigned long nowMs = millis();

  if (!rangeWaitingEcho) {
    if (nowMs - rangePollStartedAt < RANGE_POLL_MS) return;
    rangePollStartedAt = nowMs;
    beginRangeMeasurement();
  }

  unsigned long width = pulseIn(RANGE_ECHO_PIN, HIGH, RANGE_ECHO_TIMEOUT_US);
  rangeWaitingEcho = false;
  if (width == 0) {
    rangeLastCm = RANGE_INVALID_CM;
  } else {
    rangeLastCm = (float)width * RANGE_CM_PER_US * 0.5f;
  }

  if (rangeLastCm > 0.0f && rangeLastCm <= FIRMWARE_STOP_CM) {
    if (rangeStopStreak < 255) rangeStopStreak++;
    rangeClearStreak = 0;
  } else if (rangeLastCm > FIRMWARE_CLEAR_CM) {
    if (rangeClearStreak < 255) rangeClearStreak++;
    rangeStopStreak = 0;
  }

  if (rangeStopStreak >= FIRMWARE_STOP_CONFIRM) rangeStopActive = true;
  if (rangeStopActive && rangeClearStreak >= FIRMWARE_CLEAR_CONFIRM) {
    rangeStopActive = false;
  }

  if (rangeLastCm > 0.0f && WiFi.status() == WL_CONNECTED &&
      nowMs - rangeTelemetryAt >= RANGE_POLL_MS) {
    rangeTelemetryAt = nowMs;
    char payload[16];
    snprintf(payload, sizeof(payload), "R:%.0f", rangeLastCm);
    udp.beginPacket(PYTHON_PC_IP, PYTHON_PC_PORT);
    udp.print(payload);
    udp.endPacket();
  }
}

void connectWiFiIfNeeded() {
  if (WiFi.status() == WL_CONNECTED) {
    if (!udpListening) {
      udp.begin(UDP_PORT);
      udpListening = true;
      Serial.print("[WiFi] Connected. IP: ");
      Serial.println(WiFi.localIP());
      lastPacketMillis = millis();
    }
    return;
  }

  udpListening = false;

  if (millis() - lastWifiCheck >= WIFI_CHECK_INTERVAL) {
    lastWifiCheck = millis();
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    stopAll();
    steeringPID.reset();
  }
}

void processCommand(const char* command) {
  if (strcmp(command, "STOP") == 0) {
    pivotPulseMode = false;
    searchPivotMode = false;
    steeringHoldActive = false;
    forwardEntryRampActive = false;
    stopAll();
    steeringPID.reset();
    return;
  }

  int baseSpeed = 0;
  int turnLimit = MAX_STEERING_CORRECTION;
  int targetX = FRAME_CENTER_X;
  int searchMode = 0;
  bool isSearchCommand = false;
  int parsed = 0;

  if (strncmp(command, "SEARCH:", 7) == 0) {
    char direction = command[7];
    if (direction != 'L' && direction != 'R') return;

    int directionPixels = direction == 'L' ? -180 : 180;
    targetX = constrain(FRAME_CENTER_X + directionPixels, 0, 480);
    baseSpeed = 0;
    turnLimit = MAX_SEARCH_PIVOT_PWM;
    isSearchCommand = true;
    parsed = 3;
  } else {
    parsed = sscanf(command, "%d:%d:%d:%d", &baseSpeed, &turnLimit, &targetX, &searchMode);
    isSearchCommand = parsed == 4 && searchMode != 0;
    if (parsed != 4) parsed = sscanf(command, "%d:%d:%d", &baseSpeed, &turnLimit, &targetX);
  }

  if (parsed == 2) {
    int oldTargetX = turnLimit;
    targetX = oldTargetX;
    turnLimit = MAX_STEERING_CORRECTION;
  } else if (parsed != 3) {
    return;
  }

  baseSpeed = constrain(baseSpeed, 0, 255);
  int maximumTurn = isSearchCommand ? MAX_SEARCH_PIVOT_PWM : MAX_PIVOT_PWM;
  turnLimit = constrain(turnLimit, 0, maximumTurn);
  targetX = constrain(targetX, 0, 480);

  float correction = steeringPID.compute(FRAME_CENTER_X, targetX);
  int imageError = FRAME_CENTER_X - targetX;
  
  if (INVERT_STEERING) {
    correction = -correction;
    imageError = -imageError;
  }

  correction = constrain(correction, -turnLimit, turnLimit);

  int leftPwm;
  int rightPwm;

  bool requestPivot = (baseSpeed == 0 && turnLimit >= (isSearchCommand ? MIN_SEARCH_PIVOT_PWM : MIN_PIVOT_PWM) && abs(imageError) > CENTER_DEADBAND);
  bool wasPivotPulseMode = pivotPulseMode;

  if (requestPivot) {
    forwardEntryRampActive = false;
    int turnPwm = map(constrain(abs(imageError), CENTER_DEADBAND + 1, FRAME_CENTER_X), CENTER_DEADBAND + 1, FRAME_CENTER_X, max(isSearchCommand ? MIN_SEARCH_PIVOT_PWM : MIN_PIVOT_PWM, turnLimit), isSearchCommand ? MAX_SEARCH_PIVOT_PWM : MAX_PIVOT_PWM);
    int turn = imageError > 0 ? turnPwm : -turnPwm;
    leftPwm = -turn;
    rightPwm = turn;

    bool directionChanged = (!pivotPulseMode || searchPivotMode != isSearchCommand || ((leftPwm > 0) != (pivotLeftPwm > 0)));

    pivotLeftPwm = leftPwm;
    pivotRightPwm = rightPwm;
    searchPivotMode = isSearchCommand;
    steeringHoldActive = false;

    if (directionChanged) pivotCycleStartMillis = millis();

    pivotPulseMode = true;
    return;
  } else {
    if (wasPivotPulseMode) {
      forwardEntryRampActive = true;
      forwardEntryRampStartMillis = millis();
    }

    int commandedBaseSpeed = baseSpeed;
    if (forwardEntryRampActive) {
      unsigned long rampElapsed = (millis() - forwardEntryRampStartMillis);
      if (rampElapsed >= FORWARD_ENTRY_RAMP_MS) {
        forwardEntryRampActive = false;
      } else {
        commandedBaseSpeed = (baseSpeed * (int)rampElapsed) / (int)FORWARD_ENTRY_RAMP_MS;
      }
    }

    leftPwm = commandedBaseSpeed - (int)correction;
    rightPwm = commandedBaseSpeed + (int)correction;
    straightHoldPwm = commandedBaseSpeed;
  }

  pivotPulseMode = false;
  searchPivotMode = false;
  lastSteeringPacketMillis = millis();
  steeringHoldActive = (baseSpeed > 0 && abs((int)correction) >= MOTOR_DEADBAND);

  leftPwm = constrain(leftPwm, -255, 255);
  rightPwm = constrain(rightPwm, -255, 255);

  setLeftMotor(leftPwm);
  setRightMotor(rightPwm);
}

void processLatestUdpCommand() {
  int packetSize = udp.parsePacket();

  if (packetSize <= 0) {
    return;
  }

  char latestCommand[32] = {0};

  while (packetSize > 0) {
    int length = udp.read(udpBuffer, sizeof(udpBuffer) - 1);

    if (length > 0) {
      udpBuffer[length] = '\0';
      strncpy(latestCommand, udpBuffer, sizeof(latestCommand) - 1);
      latestCommand[sizeof(latestCommand) - 1] = '\0';
    }
    packetSize = udp.parsePacket();
  }

  if (latestCommand[0] == '\0') {
    return;
  }

  // --- LED & Mode Processing ---
  String cmdStr = String(latestCommand);
  if (cmdStr.endsWith("|U")) {
    digitalWrite(LED_RED_UGV, HIGH);
    digitalWrite(LED_BLUE_FOLLOW, LOW);
    cmdStr.remove(cmdStr.length() - 2); 
  } else if (cmdStr.endsWith("|F")) {
    digitalWrite(LED_RED_UGV, LOW);
    digitalWrite(LED_BLUE_FOLLOW, HIGH);
    cmdStr.remove(cmdStr.length() - 2); 
  }
  strcpy(latestCommand, cmdStr.c_str());
  // -----------------------------

  processCommand(latestCommand);
  lastPacketMillis = millis();
}

// ================================================================
// SETUP AND LOOP
// ================================================================

void setup() {
  Serial.begin(115200);

  // Initialize LEDs and Button
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_RED_UGV, OUTPUT);
  pinMode(LED_BLUE_FOLLOW, OUTPUT);
  digitalWrite(LED_RED_UGV, LOW);
  digitalWrite(LED_BLUE_FOLLOW, HIGH); // Default to Follow Mode Blue

  pinMode(RANGE_TRIG_PIN, OUTPUT);
  pinMode(RANGE_ECHO_PIN, INPUT);
  digitalWrite(RANGE_TRIG_PIN, LOW);

  pinMode(L_IN1, OUTPUT);
  pinMode(L_IN2, OUTPUT);
  pinMode(L_IN3, OUTPUT);
  pinMode(L_IN4, OUTPUT);
  pinMode(R_IN1, OUTPUT);
  pinMode(R_IN2, OUTPUT);
  pinMode(R_IN3, OUTPUT);
  pinMode(R_IN4, OUTPUT);

  attachPwmPin(L_ENA);
  attachPwmPin(L_ENB);
  attachPwmPin(R_ENA);
  attachPwmPin(R_ENB);

  stopAll();

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.println("[WiFi] Connecting in background...");
}

void loop() {
  connectWiFiIfNeeded();

  // Handle hardware mode button presses
  bool reading = digitalRead(BUTTON_PIN);
  if (reading != lastButtonState) {
    lastDebounceTime = millis();
  }
  if ((millis() - lastDebounceTime) > debounceDelay) {
    if (reading == LOW && lastButtonState == HIGH) {
      Serial.println("Button pressed. Sending mode toggle request...");
      udp.beginPacket(PYTHON_PC_IP, PYTHON_PC_PORT);
      udp.print("BTN_PRESS");
      udp.endPacket();
    }
  }
  lastButtonState = reading;

  if (WiFi.status() == WL_CONNECTED) {
    processLatestUdpCommand();
    serviceMotionTimeouts();
  }

  serviceRangeSensor();

  // Local obstacle stop: independent of the host, of the WiFi link and of
  // any command in flight. Clears itself with hysteresis once the path is
  // clear again.
  if (rangeStopActive) {
    pivotPulseMode = false;
    searchPivotMode = false;
    steeringHoldActive = false;
    forwardEntryRampActive = false;
    stopAll();
  }

  if (millis() - lastPacketMillis > FAILSAFE_MS) {
    pivotPulseMode = false;
    searchPivotMode = false;
    steeringHoldActive = false;
    forwardEntryRampActive = false;
    stopAll();
    steeringPID.reset();
  }
}
