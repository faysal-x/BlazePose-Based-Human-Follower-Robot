import json
import threading
import time
import urllib.request
import urllib.error
import collections
import math
import numpy as np


class PhoneImuReader:
    """
    Polls IP Webcam's /sensors.json endpoint for phone IMU data.
    Fuses Gyroscope and Magnetometer data using a Complementary Filter
    to provide drift-free, absolute yaw (heading).
    """

    def __init__(self, phone_url, poll_hz=25, timeout_seconds=1.5):
        base = phone_url.rstrip("/")
        if base.endswith("/video"):
            base = base[:-6]
        self.sensors_url = base + "/sensors.json"

        self.period = 1.0 / max(1, poll_hz)
        self.timeout = float(timeout_seconds)
        self.lock = threading.Lock()

        self.latest = None
        self.latest_time = 0.0
        
        # Sensor Fusion State
        self.yaw_deg = 0.0
        self.yaw_rate_hist = collections.deque(maxlen=10)
        self._last_gyro_ts_ms = 0.0
        
        # Filter tuning: 98% trust in Gyro (fast, clean), 2% trust in Mag (absolute, noisy)
        self.filter_alpha = 0.02 
        
        # Hard-iron calibration offsets (must be tuned per vehicle to subtract DC motor magnetic fields)
        self.mag_offset_x = 0.0
        self.mag_offset_y = 0.0

        self.running = True
        self.available = True
        self._last_error = None
        self._error_count = 0

        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def _fetch_once(self):
        req = urllib.request.Request(
            self.sensors_url,
            headers={"User-Agent": "human-tracker-imu/1.1"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8", errors="ignore"))

    @staticmethod
    def _extract_xyz(sensor_block):
        if not sensor_block:
            return None

        if isinstance(sensor_block, dict):
            data = sensor_block.get("data")
            if isinstance(data, list) and data:
                for entry in reversed(data):
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        inner = entry[1]
                        if isinstance(inner, (list, tuple)) and len(inner) >= 3:
                            return float(inner[0]), float(inner[1]), float(inner[2])

            val = sensor_block.get("value")
            if isinstance(val, list):
                if len(val) == 3:
                    return float(val[0]), float(val[1]), float(val[2])
                if len(val) >= 4:
                    return float(val[1]), float(val[2]), float(val[3])

        if isinstance(sensor_block, list) and len(sensor_block) >= 3:
            return float(sensor_block[0]), float(sensor_block[1]), float(sensor_block[2])

        return None

    @staticmethod
    def _extract_xyz_series(sensor_block):
        out = []
        if not isinstance(sensor_block, dict):
            return out
        data = sensor_block.get("data")
        if not isinstance(data, list):
            return out
        for entry in data:
            if (isinstance(entry, (list, tuple)) and len(entry) >= 2 and
                    isinstance(entry[1], (list, tuple)) and len(entry[1]) >= 3):
                try:
                    ts = float(entry[0])
                    x = float(entry[1][0])
                    y = float(entry[1][1])
                    z = float(entry[1][2])
                    out.append((ts, x, y, z))
                except (ValueError, TypeError):
                    continue
        return out

    def _poll(self):
        while self.running:
            t0 = time.monotonic()
            try:
                obj = self._fetch_once()
                self._error_count = 0
                self._last_error = None
            except (urllib.error.URLError, OSError,
                    json.JSONDecodeError, ValueError) as err:
                self._error_count += 1
                self._last_error = str(err)
                if self._error_count == 5:
                    print(f"[IMU] Sensor endpoint unavailable: {err}")
                time.sleep(0.5)
                continue

            accel_series = self._extract_xyz_series(obj.get("accel"))
            gyro_series = self._extract_xyz_series(obj.get("gyro"))
            mag_xyz = self._extract_xyz(obj.get("mag"))

            if not accel_series or not gyro_series:
                time.sleep(self.period)
                continue

            with self.lock:
                for ts_ms, gx, gy, gz in gyro_series:
                    if ts_ms <= self._last_gyro_ts_ms:
                        continue
                    
                    if self._last_gyro_ts_ms > 0.0:
                        dt = (ts_ms - self._last_gyro_ts_ms) / 1000.0
                        if 0.0 < dt < 0.5:
                            gz_dps = math.degrees(gz)
                            # 1. Integrate Gyroscope (High frequency, but drifts)
                            self.yaw_deg += gz_dps * dt
                            self.yaw_rate_hist.append(gz_dps)
                    self._last_gyro_ts_ms = ts_ms

                # 2. Magnetometer Correction (Absolute reference, but noisy)
                if mag_xyz:
                    mx_raw, my_raw, mz_raw = mag_xyz
                    
                    # Apply hard-iron calibration
                    mx_cal = mx_raw - self.mag_offset_x
                    my_cal = my_raw - self.mag_offset_y
                    
                    # Compute absolute magnetic heading (assuming phone is flat on the chassis)
                    mag_heading = math.degrees(math.atan2(my_cal, mx_cal))
                    
                    # Shortest path angle difference (handles 360 -> 0 wrap-around)
                    angle_diff = (mag_heading - self.yaw_deg + 180) % 360 - 180
                    
                    # Apply Complementary Filter
                    self.yaw_deg += self.filter_alpha * angle_diff
                    
                    # Normalize yaw to stay within -180 to 180
                    self.yaw_deg = (self.yaw_deg + 180) % 360 - 180

                # Latest raw sample from each series for general telemetry
                _, ax, ay, az = accel_series[-1]
                _, gx_r, gy_r, gz_r = gyro_series[-1]

                gx_dps = math.degrees(gx_r)
                gy_dps = math.degrees(gy_r)
                gz_dps = math.degrees(gz_r)

                ax_g = ax / 9.80665
                ay_g = ay / 9.80665
                az_g = az / 9.80665

                self.latest = (gx_dps, gy_dps, gz_dps,
                               ax_g, ay_g, az_g,
                               mag_xyz, None)
                self.latest_time = time.monotonic()

            elapsed = time.monotonic() - t0
            time.sleep(max(0.001, self.period - elapsed))

    def get(self):
        if not self.available:
            return None
        with self.lock:
            if self.latest is None:
                return None
            age = time.monotonic() - self.latest_time
            if age > self.timeout:
                return None
            (gx_dps, gy_dps, gz_dps,
             ax_g, ay_g, az_g, mag, rot) = self.latest
            hist = list(self.yaw_rate_hist)
            return {
                "yaw_rate": gz_dps,
                "yaw": self.yaw_deg,
                "yaw_rate_std": float(np.std(hist)) if len(hist) > 1 else 0.0,
                "accel_x": ax_g,
                "accel_y": ay_g,
                "accel_z": az_g,
                "mag": mag,
                "rot": rot,
                "age": age,
            }

    def set_mag_calibration(self, offset_x, offset_y):
        """Inject hard-iron offsets calculated from a calibration spin."""
        with self.lock:
            self.mag_offset_x = float(offset_x)
            self.mag_offset_y = float(offset_y)

    def reset_yaw(self):
        with self.lock:
            self.yaw_deg = 0.0

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=0.8)
