# BlazePose-Based Human-Follower Robot

**ULTRON** is an edge-AI unmanned ground vehicle (UGV) that follows a person
using monocular BlazePose pose estimation (MediaPipe Pose Landmarker, run on
OpenVINO IR) on CPU-only hardware. A laptop does the perception and control,
an Android phone provides the video stream and IMU telemetry, and an ESP32 drives
four DC motors over UDP. No cloud service, no GPS, no depth sensor.

## Quick start

```bash
git clone https://github.com/faysal-x/blazepose-based-human-follower-robot.git
cd blazepose-based-human-follower-robot

python3 -m venv menv
source menv/bin/activate
pip install -r requirements.txt
```

Then download the pose models (see [Model files](#model-files-not-included-in-this-repository)),
copy `secrets.h.example` to `secrets.h` for the ESP32 build, set the camera and
ESP32 addresses at the top of `human_tracker.py`, and run `python human_tracker.py`.
Running the tracker needs the phone stream and the ESP32 on the same network; the
unit tests below run without hardware.

## Architecture

```
Android phone  ──MJPEG 480x360──►  Laptop (Python)  ──UDP :4210──►  ESP32  ──►  2x L298N  ──►  4 motors
 (camera + IMU)                    OpenVINO / MediaPipe          steering PID     differential
                                   Kalman + PID control          failsafe 400 ms
                    ◄──UDP :4211 (BTN_PRESS)──
```

| Node | Role |
| --- | --- |
| Phone | MJPEG stream on `/video`, gyro + magnetometer on `/sensors.json` at 25 Hz |
| Laptop | Pose inference, target gating, Kalman filtering, PID trajectory generation, online auto-tuning |
| ESP32 | UDP command receiver, steering PID, pulsed pivots, WiFi reconnect, 400 ms failsafe |

## Repository layout

| File | Purpose |
| --- | --- |
| `human_tracker.py` | Main decision engine: acquisition gating, Kalman tracking, cascaded PID, 360° search FSM, HUD |
| `openvino_pose_engine.py` | OpenVINO BlazePose runtime (detector + lite/full landmark) |
| `convert_openvino_int8.py` | NNCF post-training INT8 quantization of the pose models |
| `auto_tuner.py` | Coordinate-descent hill climbing over 19 parameters, performance scoring |
| `learners.py` | Environment profiles, motor response model, appearance memory, search policy |
| `imu.py` | Phone IMU reader with gyro/magnetometer complementary filtering |
| `obstacle_guard.py` | Ultrasonic / vision proximity guard that scales forward PWM |
| `esp32_ugv_firmware.ino` | ESP32 firmware (requires `secrets.h`, see below) |
| `bench_pose_latency.py` | TFLite vs OpenVINO FP32 vs INT8 latency benchmark |
| `capture_hud_states.py` | Renders the locked / coasting / search HUD states to PNG |
| `acquire_lock_diagnostics.py` | Acquisition-gate diagnostics harness |
| `render_mermaid_diagrams.py` | Renders the FSM and sequence diagrams |
| `test_*.py` | Self-contained assertion harnesses (acquisition, lighting, search, parity, obstacle guard) |
| `scripts/` | Builders for the written report (`UGV_Report_Revised.md`) |
| `UGV_Report_Revised.md` | Technical report source (15k words, IEEE style) |
| `Project_Report.pdf`, `UGV_Presentation.pdf` | Exported report and slide deck |

## Figures

![Board wiring diagram](fig_wiring.png)

![Pose node graph](fig_nodes.png)

![Dual-model acquisition hand-off FSM](mermaid_fsm_handoff.png)

![End-to-end control cycle](mermaid_control_cycle.png)

HUD renders: `hud_locked.png`, `hud_coasting.png`, `hud_search.png` (regenerate with
`python capture_hud_states.py`). Circuit render: `circuit_print.png`.

## Requirements

Python 3.10+ (developed on 3.14) with the versions pinned in
`requirements.txt`:

```bash
python3 -m venv menv
source menv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` covers the runtime (numpy, OpenCV, MediaPipe, OpenVINO,
NNCF) plus `matplotlib`, `Pillow`, `python-docx` and `python-pptx`, which the
report and slide builders in `scripts/` need.

### Model files (not included in this repository)

The MediaPipe task bundles and the OpenVINO IR models are large binaries and are
git-ignored. Place these in the project root before running:

| File | Source |
| --- | --- |
| `pose_landmarker.task` | MediaPipe pose landmarker (lite) task bundle |
| `pose_landmarker_full.task` | MediaPipe pose landmarker (full) task bundle |
| `hand_landmarker.task` | MediaPipe hand landmarker task bundle |

The MediaPipe bundles come from the official MediaPipe model downloads. The
OpenVINO IR trees (`ov_models/`, `ov_models_int8/`) are produced locally:

```bash
python convert_openvino_int8.py
```

## Configuration

Edit the constants at the top of `human_tracker.py`:

```python
CAMERA_URL = "http://<phone-ip>:8080/video"
ESP32_IP   = "<esp32-ip>"
ESP32_PORT = 4210
```

### Firmware credentials

`esp32_ugv_firmware.ino` includes a `secrets.h` header that is **not committed**:

```bash
cp secrets.h.example secrets.h
$EDITOR secrets.h   # WIFI_SSID, WIFI_PASSWORD, PYTHON_PC_IP
```

Then flash the sketch to the ESP32 with the Arduino IDE or `arduino-cli`.

## Running

```bash
source menv/bin/activate
python human_tracker.py
```

Press `q` in the video window to quit. If the target is lost for 2 s the vehicle
pivots through a 360° IMU-measured search sweep before giving up.

## Tests

Each harness runs on its own and exits non-zero on failure:

```bash
python test_acquire_gates.py
python test_camera_filters.py
python test_full_model_acquire.py
python test_openvino_parity.py
python test_search360.py
python test_obstacle_guard.py
```

## Hardware

- ESP32 dev board, 2× L298N H-bridge drivers, 4× geared DC motors (differential drive)
- HC-SR04 ultrasonic rangefinder (optional, for the proximity guard)
- Android phone running an MJPEG camera + sensor app
- Laptop on the same Wi-Fi network as the phone and the ESP32
