# AI-BASED HUMAN-FOLLOWING CAR

**Design, Quantized Pose Inference, IMU-Aided 360° Recovery and Cross-Domain Operation of a Monocular CPU-Only Follow-Me Car**

---

## Title Page

> *[University logo placeholder]*
>
> **[University Name]**
> **[Department Name]**
>
> **AI-BASED HUMAN-FOLLOWING CAR**
>
> Design, Quantized Pose Inference, IMU-Aided 360° Recovery and Cross-Domain Operation of a Monocular CPU-Only Follow-Me Car
>
> A project report submitted in partial fulfilment of the requirements for the degree of
> **B.Sc. in [Engineering Discipline]**
>
> **Submitted by:** Faysal M., Roll No. [Roll], Session [Session]
> **Supervised by:** [Supervisor Name], [Designation]
>
> Department of [Department Name]
> [University Name]
> October 2026

*Institutional details are placeholders, because the source report does not state them. Only the author name is taken from the source.¹*

---

## Candidate's Declaration

I declare that this report is my own work, carried out in the Department of [Department Name], [University Name], under the supervision of [Supervisor Name]. Every constant, latency and test outcome was read from the project source files or test runs at the time of writing. Where a measurement could not be reproduced, the report states this and quotes the stored result as historical. No part of this work has been submitted elsewhere for another degree.

Signature: ................................      Date: ................................

Faysal M., Roll No. [Roll]

---

## Certificate

This is to certify that the project report entitled **"AI-Based Human-Following Car"**, submitted by **Faysal M.**, Roll No. [Roll], Session [Session], has been accepted as satisfactory for the partial fulfilment of the requirements for the degree of B.Sc. in [Engineering Discipline]. The work was carried out under my supervision, and the report has been examined and found acceptable.

Signature: ................................      Date: ................................

**[Supervisor Name]**
[Designation], Department of [Department Name], [University Name]

---

## Acknowledgement

I thank my supervisor, [Supervisor Name], for guidance throughout this project. I thank the faculty and staff of the Department of [Department Name] for laboratory access and computing facilities. I am grateful to the developers of MediaPipe, OpenVINO, NNCF and OpenCV, whose public tools made a CPU-only implementation possible. Finally, I thank my family and classmates for their patience during the field trials.

---

## Abstract

This report presents a small four-wheeled car that follows one chosen person at a fixed standoff. It needs no GPS, no cloud service and no dedicated radio link. Perception and control run on one ordinary laptop processor. A phone supplies 480×360 video plus gyro, accelerometer and magnetometer readings at 25 Hz. The laptop estimates body pose with BlazePose models compiled from the public MediaPipe graphs to OpenVINO INT8. An ESP32 drives a differential chassis with its own steering loop, pulsed turns in place and a 400 ms network failsafe.

Steering and distance are held by PID loops. A target locks only after two consistent frames and is kept while confidence stays above a lower threshold: 0.52 to lock, 0.38 to keep. One bad frame therefore cannot capture the vehicle. A shirt-colour memory and an IMU-measured 360° search recover the person after they leave the frame, with a timer fallback when no IMU is available. The firmware stops the car if the host goes quiet. A tuner adjusts 18 saved parameters against a six-part score.

On the target i3-1005G1 laptop, pose inference took 13.5 ms median with n = 40, and full-model acquisition took 13.1 ms with n = 25. The documented INT8 conversion roughly halves both figures. Five behaviour suites pass. One parity suite is blocked by a missing test image and is reported as blocked, not passed. The report also discloses a start-method defect that ran two control authorities over one vehicle, together with its fixed guard, and states the limits plainly: no depth sensor, no obstacle sensing and no multi-person association.

**Keywords:** human-following robot; edge AI; GPS-denied navigation; INT8 quantization; OpenVINO; BlazePose; Kalman filter; complementary filter; PID control; auto-tuning.

¹ *Decision forced: the source names no university, department, roll number, session or supervisor. The abstract merges the original five paragraphs into one, as required, without dropping a measured value.*

---

## Table of Contents

Generated in Word from the Heading 1 and Heading 2 styles (see the setup checklist at the end of this document).

Abstract · List of Figures · List of Tables · List of Abbreviations · 1 Introduction · 2 Literature Review and Related Work · 3 System Architecture and Hardware · 4 Vision and Quantized Inference · 5 Gating and State Estimation · 6 Control and Actuation · 7 IMU and 360° Search · 8 Self-Tuning · 9 Results and Discussion · 10 Conclusion and Future Work · References · Appendices A–H

## List of Figures

| Figure | Caption | Page |
|---|---|---|
| 3.1 | System nodes and links: phone as sensor, laptop as compute, ESP32 and drivers as actuation | auto |
| 3.2 | Power and signal wiring map | auto |
| 3.3 | Physical wiring layout of the built vehicle | auto |
| 8.1 | HUD state: locked | auto |
| 8.2 | HUD state: coasting | auto |
| 8.3 | HUD state: search | auto |

## List of Tables

| Table | Caption | Page |
|---|---|---|
| 3.1 | Nodes of the distributed system and their links | auto |
| 3.2 | Summary of the ESP32-to-driver wiring | auto |
| 4.1 | BlazePose graph constants reproduced from the MediaPipe graphs | auto |
| 5.1 | Fused-confidence decision rules | auto |
| 5.2 | Kalman filter parameters | auto |
| 6.1 | Control constants in the body of the report | auto |
| 8.1 | Persisted learned-state stores | auto |
| 9.1 | Capability fit | auto |
| 9.2 | Pose latency and throughput | auto |
| 9.3 | Ablation of feature flags | auto |
| 9.4 | Failure analysis and residual risk | auto |
| A.1 | Complete GPIO pinout | auto |
| B.1 | UDP command formats | auto |
| C.1 | Tuner-registered parameters | auto |

## List of Abbreviations

| Abbreviation | Meaning |
|---|---|
| CLAHE | Contrast-Limited Adaptive Histogram Equalization |
| FSM | Finite State Machine |
| GPIO | General-Purpose Input/Output |
| GPS | Global Positioning System |
| HSV | Hue, Saturation, Value |
| HUD | Head-Up Display |
| IMU | Inertial Measurement Unit |
| INT8 | 8-bit integer quantization |
| LAN | Local Area Network |
| LUT | Look-Up Table |
| MJPEG | Motion JPEG |
| NMS | Non-Maximum Suppression |
| NNCF | Neural Network Compression Framework |
| PID | Proportional–Integral–Derivative |
| PWM | Pulse-Width Modulation |
| ROI | Region of Interest |
| UDP | User Datagram Protocol |

---

# 1 INTRODUCTION

## 1.1 Problem Statement

The task was to build a ground robot that follows one chosen walking person at a fixed distance. It runs on a CPU-only laptop and takes video from one WiFi camera. It turns on the spot to find the person after losing them, and stops when a hand is raised. It must work without a graphics processor, a depth sensor, GPS, cloud services or a dedicated radio.

Four limits shaped the design.

1. **No GPU or NPU.** The target is an i3-1005G1 with two cores and four threads, which must still meet every requirement in Section 3.2.
2. **No depth sensor.** Distance comes from the width of the person's box against a calibrated stop width, an approximation examined in Section 9.13.
3. **A lossy link.** The video hop can freeze, so a 2.0 s identical-frame stall guard and a 30-read reconnect protect the loop.
4. **A weak drive train.** Two L298N bridges have a large dead band and need learned, clamped compensation.

## 1.2 Objectives

1. Estimate one person's pose on a CPU fast enough for closed-loop following.
2. Reduce the model to INT8 without losing landmark fidelity at the tracker's own gates.
3. Gate confidence so a single frame cannot capture the vehicle.
4. Hold a fixed standoff without a depth sensor.
5. Recover the person after loss by rotating in place, with measured angles.
6. Divide authority between host and firmware so neither damps the other.
7. Adapt lighting and motor constants online, with saved state and bounded drift.

## 1.3 Scope

The system follows one target at a time. It takes the best weighted-NMS box and leaves multi-person handling to the acquisition rules and hue memory, not to data association. It uses one camera and derives distance from box width, with no LiDAR, time-of-flight or stereo. It has no obstacle sensing: the car follows the path the person walks and cannot brake for an obstruction, map the room or re-route. The network values are compiled into the firmware and disclosed in Appendix A, not defended.

## 1.4 Contributions

1. A BlazePose image-mode pipeline that follows MediaPipe exactly: per-frame detector, four-keypoint SSD decode, weighted NMS and a 1.25× square ROI crop.
2. A swappable engine interface, so the backend changes without touching downstream code.
3. An NNCF INT8 path calibrated on real detector-produced ROI crops.
4. A five-mode optical pipeline with three-frame hysteresis, mode-conditioned CLAHE, cached gamma tables and a blur guard.
5. Fused anatomical gating with a maintain path that survives occluded legs.
6. Four acquisition rules that stop poster and second-person false locks.
7. A fixed authority split: the host computes targets and the ESP32 owns the loop.
8. A wrap-safe, IMU-measured 360° search with hard-iron offsets and a timer fallback.
9. A conservative tuner over 18 parameters, with freeze rules and JSON persistence.
10. A cross-domain reading of the platform in value terms, with limits stated plainly.

## 1.5 Report Organisation

Chapter 2 reviews the technologies used. Chapter 3 covers the architecture and hardware. Chapter 4 covers pose inference and INT8 conversion. Chapter 5 covers gating and state estimation. Chapter 6 covers control and firmware. Chapter 7 covers yaw estimation and search. Chapter 8 covers online tuning. Chapter 9 merges evaluation with use-case analysis. Chapter 10 concludes. Appendices A–H hold the pinout, protocol, parameters, HUD states, manual, diagram sources, software inventory and reproduction notes.

---

# 2 LITERATURE REVIEW AND RELATED WORK

## 2.1 Pose Estimation on Commodity Hardware

BlazePose is a two-stage estimator built for on-device inference [1]. A detector locates a person and emits four keypoints, from which a region of interest is built. A landmark model then regresses 33 keypoints from that crop. MediaPipe publishes this graph [2], and its constants are the reference for any faithful reimplementation: a 224×224 letterboxed input, 2254 anchors over five layers, a 12-coordinate box decode and a 256×256 rotated landmark crop.

This project reproduces those constants rather than approximating them, as Table 4.1 shows. The reason is practical. A pipeline that drifts from the reference silently changes what every gate threshold means, and the thresholds are what stop the vehicle locking onto the wrong object.

An alternative family updates landmarks only when confidence drops. That is cheaper per frame, but this design needs a per-frame decision, because the vehicle turns on the difference between consecutive frames.

## 2.2 Inference Runtimes and Quantization

OpenVINO executes the converted graph on x86 processors [3]. NNCF provides post-training quantization to INT8 with a calibration set [4]. The quantization literature agrees on one point: accuracy after conversion depends on the calibration distribution, not on the number of images alone.

That finding drove a specific choice. The detector is calibrated on real person frames at three scales, flipped and unflipped, plus synthetic backgrounds. The landmark models are calibrated on crops produced by the engine's own detector chain. The result passes the parity gates the deployment uses, rather than a shuffled validation set.

OpenCV supplies capture, resize, colour conversion, CLAHE and the Kalman filter [5]. The capture path is not incidental. A single-frame buffer and a freshness signature are what make a phone MJPEG stream usable as a control input, because a buffered decoder delivers frames that are already stale.

## 2.3 Person Following with PID Control

Vision-based following on a differential chassis is usually solved with a cascade: one loop for distance and one for heading, both driven by the target box. Reported failures cluster into two types. The first is oscillation, when both loops act on the same error. The second is stiction, where a small demand never moves the wheels.

Both appear in this project and both are documented as dated field trials in Section 9.7. Distance acts on the gap between the calibrated stop width and the measured width. Heading acts on horizontal centre error. They are decoupled by giving heading authority over forward speed at large error, and by freezing the heading integrator inside a 22 px dead band. Stiction is handled by a start kick, an inflated dead band and a learned feed-forward term, which matches the published remedy: never ask a geared motor for a demand below its breakaway threshold, and measure that threshold per chassis.

## 2.4 GPS-Denied and Infrastructure-Free Navigation

GPS-denied operation is normally solved with lidar or stereo mapping, ultra-wideband anchors, or visual-inertial odometry. All three add cost, infrastructure or computation that these constraints exclude.

This design takes a fourth route, which the literature treats as narrow but legitimate: relative following. The vehicle never knows where it is. It knows where the person is, in image coordinates, and holds a standoff in box-width units. Recovery is rotational rather than metric: a measured 360° sweep, repeated at most twice, with direction seeded by a learned policy. The phone IMU supplies yaw through a complementary filter, and a timer covers the case with no IMU.

This bounds the claim. The system is GPS-free and infrastructure-free by construction, and it degrades to a safe stop rather than to a wrong estimate. It is not a localisation system, and Section 9.5 states the consequence: no routing, no mapping and no obstacle awareness.

## 2.5 Gap Addressed by This Work

Three gaps connect this work. Published follow-me systems rarely report what happens when the link, the light or the payload changes mid-run; this report reports exactly those events, with dates. INT8 pose models are usually validated on landmark error alone, whereas this work validates at the interface, including presence and visibility. And authority between host and microcontroller is seldom specified; here it is fixed by convention and asserted by tests, after a documented failure in which both ends damped the same error.

---

# 3 SYSTEM ARCHITECTURE AND HARDWARE

## 3.1 Three Nodes and Their Links

The system has three nodes on one local WiFi segment, with no cloud dependency.

![Figure 3.1](fig_nodes.png)

**Figure 3.1:** System nodes and links: phone as sensor, laptop as compute, ESP32 and drivers as actuation.

**Table 3.1:** Nodes of the distributed system and their links.

| Node | Hardware | Responsibility | Data |
|---|---|---|---|
| Host | i3-1005G1; Python, OpenCV, MediaPipe/OpenVINO | preprocessing, lite and full inference, gesture, fusion, Kalman filter, PID, tuning, dispatch | three-field UDP to port 4210 |
| Sensor | Android phone running IP Webcam [6] | 480×360 MJPEG at 30 FPS; gyro, magnetometer and accelerometer at 25 Hz | continuous |
| Actuation | ESP32, two L298N drivers, four geared motors, 12 V pack, LM2596 converter | steering PID, pivots, ramp, failsafe, power distribution | wheel PWM |

## 3.2 Requirements

1. **Pose latency** at or below 50 ms (NFR-1), met by INT8 BlazePose with ROI cropping.
2. **Throughput** of at least 20 FPS, with acquisition time-boxed to 1.0 s (NFR-2), met by the dual-model window of Section 5.8.
3. **Link tolerance:** reconnect after a 2.0 s stall or 30 failed reads, with a 50 ms keep-alive, a 400 ms failsafe and an IMU dropout hold with a 6.0 s fallback (NFR-3).
4. **Safe stop** within 400 ms of losing the stream (NFR-4), met by `FAILSAFE_MS = 400` and `stopAll()`.
5. **Following:** hold one person at a calibrated 1.0 m standoff (`STOP_DISTANCE_METERS = 1.0`), halt on an open palm within one hand slot, and search 360° after a 2.0 s or three-frame loss.

## 3.3 Chassis, Drivers and Power

Two L298N boards drive the chassis. Each serves one side, so the four geared motors run as two parallel pairs. A 12 V pack of four 3.7 V cells feeds both boards directly. The same pack feeds an LM2596 module, rated 3 A at 150 kHz, trimmed to 5 V for the ESP32, well inside its 500 mA peak draw. Ground is common to pack, drivers, converter and board.

Braking is active. Driving both channels low with enables held high short-circuits a side, which is what `brakeSide` does below `MOTOR_DEADBAND = 8`.

**Table 3.2:** Summary of the ESP32-to-driver wiring.

| Function | Left board | Right board |
|---|---|---|
| PWM enable, channels A and B | GPIO 33 and 32 | GPIO 22 and 5 |
| Direction, channel A | GPIO 25, 26 | GPIO 23, 21 |
| Direction, channel B | GPIO 27, 14 | GPIO 19, 18 |

![Figure 3.2](fig_wiring.png)

**Figure 3.2:** Power and signal wiring map: 12 V pack to both drivers, 12 V through the LM2596 to 5 V for the ESP32, and six GPIO lines per side.

![Figure 3.3](circuit_print.png)

**Figure 3.3:** Physical wiring layout: 12 V pack, LM2596 converter, ESP32 and two L298N boards driving four geared motors.

## 3.4 Software Structure

The runtime is one Python package and one sketch, totalling 5,318 lines. `human_tracker.py` holds 3,065 lines: main loop, frame reader, lighting, Kalman tracker, both PIDs, motor controller, confidence functions, leg validator, gesture counter, HUD and dispatch. `openvino_pose_engine.py` holds 516 lines and reproduces the MediaPipe arithmetic. `auto_tuner.py` (412) holds the parameter store, the monitor and three tuners. `learners.py` (386) holds the profile manager, motor model, person memory and search policy. `imu.py` (221) reads the phone sensors. `convert_openvino_int8.py` (114) performs the NNCF conversion. The firmware adds 603 lines.

Five suites test this code over 1,527 lines. The tracker has no `__main__` guard, so importing it starts the camera loop; the suites therefore parse real functions, classes and constants from the source and execute them. The production code is what is tested.

## 3.5 Operating States

Four states cover the behaviour. FOLLOW runs the full pipeline with PID tracking, a 60 px pivot fallback, a corner pivot and a stop-distance pivot. SEARCH360 sweeps twice at `SEARCH_ROTATION_SPEED = 150` with a 1.0 s pause, resetting on reacquisition. Two fruitless sweeps lead to IDLE. PALM-BRAKE raises `STOP` on three or more extended fingers and clears the counters.

## 3.6 Design Goals and Trade-offs

Four goals shape the architecture. The cascade must fit a 50 ms budget with skipping disabled, and the 0.22 s lookahead assumes a 30 FPS loop. No motion may occur without a command, enforced by the palm stop, the 400 ms failsafe, `stopAll()` on WiFi loss and a stop-on-disconnect. The system must absorb changing light, rooms and chassis wear. And every behaviour sits behind a `USE_*` flag, so a dated decision reverts byte for byte, which the suites assert.

Two trade-offs went against the obvious option. Host damping is disabled, because on 2026-10-05 the host's soft-landing scalers cut the PWM the firmware's pulsed pivot needed, so the firmware profile is now authoritative. Learned constants are bounded by hard clamps, because a learned dead band of 83 to 94 inflated creep and overshot the stop; `DEADBAND_PWM_MAX = 56` now bounds the learner.

---

# 4 VISION AND QUANTIZED INFERENCE

## 4.1 Camera Acquisition

A background thread owns the OpenCV capture, and the main loop reads only the latest frame. `CAP_PROP_BUFFERSIZE = 1` and `CAP_PROP_FPS = 30` are set at every open. A signature built from the shape and a subsampled blue-channel sum detects the freeze where `read()` keeps succeeding on a static image; an identical signature for over 2.0 s forces a reconnect. Thirty consecutive failed reads also reconnect, and a failed open is retried every 0.25 s. Frames are resized to 480×360 with `INTER_AREA`, flipped, and copied to a display buffer the control path never touches.

## 4.2 Adaptive Optical Preprocessing

`enhance_for_detection` classifies the scene on an eighth-scale grey image. BACKLIT applies if σ_L > 55.0, BRIGHT if μ_L > 175.0 and σ_L < 35.0, DIM if μ_L < 90.0 and σ_L < 40.0, NORMAL over 90.0 ≤ μ_L ≤ 175.0, and GAMMA-ONLY otherwise. A three-frame hysteresis (`FILTER_MODE_HYSTERESIS_FRAMES = 3`) requires three consecutive wins, or a patrol under flickering lamps would oscillate the chain and destabilise every threshold downstream.

Each mode sets its own bilateral filter position, gamma policy and CLAHE clip with tile count. CLAHE runs on the L channel of LAB, so colour is untouched. Gamma is clamped to [0.60, 1.60] and scaled by the learned `LIGHTING_GAMMA_STRENGTH` (band [0.50, 1.50], shipped 1.00, final clamp [0.55, 1.70]). The 256-entry table is cached and rebuilt only when cold or every `LIGHTING_REFRESH_INTERVAL = 4` frames.

A Laplacian variance at 160×120 against `FILTER_BLUR_LAPLACIAN_MIN = 30.0` sets the blurred flag. While unlocked and below 60.0 mean luminance, the frame is downscaled to 320×240, since fewer pixels beat amplified noise.

## 4.3 Dual-Stage Inference

BlazePose image mode is not tracking mode. The detector runs every frame, produces a box from four keypoints, and the landmark model infers 33 keypoints from a rotated 256×256 crop. Every constant comes from the public MediaPipe graphs.

**Table 4.1:** BlazePose graph constants reproduced from the MediaPipe graphs.

| Constant | Value | Implementation |
|---|---|---|
| Detector input | 224×224 letterbox, float [−1, 1] | `_letterbox224` |
| Anchors | 2254; scales 0.1484375 to 0.75 over five layers; strides 8, 16, 32, 32, 32 | `generate_pose_anchors`, asserts (2254, 4) |
| Decode | 12 coordinates per box, four keypoints, reversed order, linear size, xy-scale 224.0 | `decode_detections` |
| Score | sigmoid, clipped at 100, threshold 0.5 | `_stable_sigmoid` |
| NMS | IoU 0.3, weighted greedy; group box is the score-weighted mean | `weighted_nms` |
| ROI | centre at keypoint 0; size twice the 1-to-0 keypoint distance; rotation from π/2 − atan2(−(y₁−y₀), x₁−x₀); enlarged 1.25× | `detection_to_roi` |
| Landmark input | 256×256 rotated affine crop, float [0, 1] | `roi_to_tensor_matrix` |
| Outputs | [1,195] = 39 × (x, y, z, visibility, presence); [1,117] metric | `_decode_landmarks` |

The tensor-to-image affine is inverted explicitly, with z un-scaled by 1/s. The engine is built from the INT8 directory if enabled and present, otherwise the FP32 directory, otherwise the MediaPipe landmarker. The three tiers need no downstream change, because `bind()` returns a detect handle and the result object mimics the MediaPipe attributes.

## 4.4 INT8 Quantization

Conversion is one-off post-training quantization with NNCF. The detector sees 32 calibration tensors: a real person frame at scales 0.5, 0.75 and 1.0, flipped and unflipped, padded to frame geometry, plus synthetic backgrounds at (18, 34, 52) BGR. Each tensor passes through `_letterbox224` exactly as the engine does. The landmark models see 32 tensors from 256×256 crops produced by the engine's own detector chain, so calibration matches runtime.

## 4.5 Measured Latency

Two series exist and are reported with provenance, because they come from different sessions and are not averaged.

A fresh run on a synthetic 480×360 stream with five warm-up frames gave a lite median of 13.5 ms over n = 40 (12.4 to 20.7 ms) and a full median of 13.1 ms over n = 25 (12.5 to 14.9 ms). Colour conversion costs about 0.0 ms and the pose-only ceiling is about 74 FPS.

The documented run of 2026-10-04 recorded 25.4 ms tracking and 30.5 ms acquisition before conversion, about 13 ms and 15 ms after, with landmark parity of about 2.6 px and 2.5 px. The detector stage here, over n = 30, took 9.96 to 12.36 ms in FP32 and 7.79 to 10.32 ms in INT8, a 15 to 20 % gain.

## 4.6 Reference Regression: the Presence Attribute

The first OpenVINO build omitted the presence attribute. Every gate read it with a default of 0.0, so a missing value zeroed confidence on every frame. The symptom was precise: the system detected the person perfectly and never followed.

The fix decodes the presence logit from column 4 of the [1,195] tensor through the same stable sigmoid used for visibility. The parity suite now asserts minimum presence above 0.5 and a mean absolute difference below 0.25. The episode is the argument for parity tests at the interface, not on pixels alone.

## 4.7 Region of Interest, Skipping and Diagnostics

With ROI enabled, inference runs on a square crop centred on the Kalman state once locked and not in early loss. The side is the largest of width × (1 + 2 × margin), twice the width and 160 px, clamped to 480 px and the frame bounds. The adaptive variant maps stability to a margin between 0.35 and 0.15, slew-limited at 0.05 per frame.

Frame skipping, off by default, reuses cached landmarks every third frame after five non-coasting locked frames and runs the filter predict-only, since a stale measurement would collapse covariance. Caching is suppressed during acquisition, and cached landmarks still pass the maintain gate.

The acquisition diagnostic pushes one frame through three runtimes and the real gate arithmetic, printing every gate score with a lock or blocked verdict at 0.52. It is the tool that localised the presence regression.

---

# 5 GATING AND STATE ESTIMATION

## 5.1 Upper-Body Confidence

The score uses five anchors: nose, shoulders and hips. Both knees act as a mild modulator. Every anchor must clear a visibility floor of 0.55 and a presence floor of 0.50; if any fails, the score is a hard zero rather than a reduced value.

Otherwise the score is the mean of the minimum of visibility and presence across the anchors, multiplied by two factors. A torso factor is 1.0 inside the aspect range [0.35, 2.50] and 0.35 outside it. A knee factor is 0.85 + 0.15 × mean knee confidence. `POSE_BAD_GEOMETRY_DAMPING = 0.35` collapses the score when the anchor quadrilateral is implausibly elongated or inverted, which rejects a skewed poster, a torso-only crop and a lying person.

## 5.2 Leg Validation

`validate` runs every third frame and decays in between (`LEG_VALIDATE_DECAY = 0.985`). Leg landmarks must clear visibility 0.62 and presence 0.55, or the score is zero. Five metrics map to [0, 1] by linear falloff:

1. **Knee straightness:** 1 − |180° − mean knee angle| / 55.0.
2. **Bilateral symmetry:** 1 − |left − right| / mean leg / 0.30.
3. **Torso-to-leg proportion:** full credit inside [0.40, 0.95].
4. **Knee-midpoint position:** 1 − (left + right offset) / 0.30.
5. **Foot-size ratio:** full credit inside [0.06, 0.28].

A temporal knee-deviation term and an optional leg-length term inside [0.55, 1.25] m contribute 7 % and 5 %. A hard reject runs first: any critical metric below `LEG_HARD_REJECT_FLOOR = 0.18` returns zero. Otherwise the score is 0.22 knee + 0.14 symmetry + 0.22 torso + 0.12 position + 0.18 foot + 0.07 temporal + 0.05 world.

## 5.3 Stability

A 12-sample window over shoulder width and centre-x gives a stability score, the mean of 1 − coefficient of variation / 0.55 and 1 − centre deviation / 55 px. `MIN_SAMPLES = 5` applies.

Below `POSE_STABILITY_SCORE_FLOOR = 0.35` (band [0.20, 0.60]) the upper score is multiplied by 0.4 on the locked path. That penalty dates from 2026-09-28. The 2026-10-03 fix skips it before a lock, where it was starving fresh locks.

## 5.4 Fused Confidence and the State Machine

Leg weight scales with target size: clipped between 0 and 1 over 35 to 80 px, so legs carry no weight below 35 px and full weight at 80 px. The maintain path is leg-free and uses the upper-body score alone.

That came from the field. A 0.65 occlusion penalty once caused false unlocks, because 0.55 × 0.65 = 0.358 fell below 0.38, after which the leg blend blocked re-lock. Trusting a strong upper body keeps following stable past occluded legs.

Fresh locks are leg-blended with a floor: the larger of the blended value and 0.85 × upper-body. Both paths then pass smoothing, where the smoothed score is 0.65 × upper + 0.35 × previous.

**Table 5.1:** Fused-confidence decision rules.

| Condition | Outcome |
|---|---|
| Fused ≥ 0.52 (`POSE_CONFIDENCE_THRESHOLD`) | accepted, hardened, locked |
| Locked and fused ≥ 0.38 (`POSE_MAINTAIN_THRESHOLD`) | measurement accepted after the memory check |
| Locked, below maintain, grace under 10 frames | coasting |
| Otherwise | unlock and full target reset |
| No landmarks | confidence × 0.85 per frame; coast on grace, else unlock |

## 5.5 Acquisition Hardening

Hardening runs only while unlocked, under its flag, in four rules.

1. **Appearance gate.** With a descriptor held and failures under four, the candidate must match at 0.72; a mismatch increments the counter and rejects the frame.
2. **Confirm streak.** The same position and size must hold for two frames within 0.4 s. A stale candidate, a jump, or a size change of 0.5× or 2.0× resets the streak.
3. **Time-scaled jump limit.** The larger of 120 px and 450 px/s × Δt. A 130 px move over 0.35 s passes against 157 px; the same move over 0.05 s fails.
4. **Upper-body floor.** The score is the larger of the blended value and 0.85 × upper-body.

The pre-lock stability penalty is also skipped, which fixed the case an operator described as "skeleton drawn, car never moved". A rejected candidate never overwrites hue memory and never opens the full-model window, which breaks the poster loop.

## 5.6 Person Memory

Person memory is a 48-dimensional descriptor: an 8 × 4 × 4 hue-saturation-value histogram over the torso band, L1-normalised, taken from half a box width either side of centre and from half the height above centre to one tenth below. The band tolerates head-down and leg-out crops. Similarity is a dot product against 0.72, and the descriptor attenuates at α = 0.10 while locked.

An escape hatch stops a bad first lock rejecting every human for ever: the gate opens after four consecutive rejections, and the next accepted candidate re-locks. The suite proves four rejections blocked, the fifth permitted, acceptance resetting the counter, and a count of three still refusing.

## 5.7 Kalman Filter and Aim

The filter has six states: centre x, centre y, width and their velocities. Process covariance is 0.08 times the identity, measurement covariance 18.0 px², and initial covariance 500. The time step is clamped to between 0.005 s and 0.20 s, so an inference hiccup cannot inject a jump.

Coasting advances covariance when no measurement is accepted, and commands run on the prediction inside the grace window. The aim lookahead is 0.22 s. While detected, aim is the measured value blended with the prediction by the smoothed confidence, clipped between 0.5 and 0.9.

**Table 5.2:** Kalman filter parameters.

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| States | 6: centre x, centre y, width, three velocities | Δt clamp | 5 to 200 ms |
| Process / measurement / initial | 0.08 / 18.0 px² / 500 | Lookahead | 0.22 s |
| Aim blend | clip(confidence, 0.5, 0.9) | Smoothing | 0.65 |

## 5.8 Full-Model Acquisition Window

After every fresh lock the full model runs for `FULL_MODEL_ACQUIRE_SECONDS = 1.0` s, and the HUD switches from L to F. Full-model quality matters most in that first second, when memory, streak and stop-box calibration initialise.

An optional stability-exit mode ends the window at stability 0.60 or above, capped at 5.0 s. The suites assert that the deadline persists, the cap holds, a high pre-existing stability permits a one-frame exit, and later stability drops never reopen the window.

---

# 6 CONTROL AND ACTUATION

## 6.1 The Control Problem

Each cycle converts image evidence into two differential PWM commands. The plant is skid-steer. Range is box width held in the filter state, and heading is centre error, measured as aim minus the 240 px frame centre. Lateral and width velocities come from the filter, which separates a person walking away from filter noise.

## 6.2 Distance Control

Distance is controlled in pixel bands of box width. The stop band is 90 px by default, overwritten by calibration for any value at or above `MIN_STOP_BOX_WIDTH = 40` and recalibrated with the M key; it corresponds to `STOP_DISTANCE_METERS = 1.0`. The slow band is 65 px and the far band 30 px.

Feed-forward is piecewise linear across 30, 65, 82 and 90 px, mapping to 170, 135, 82 and 82 PWM. The distance PID with gains 2.6, 0.35 and 0.55 acts on the gap between stop and measured width, output limited to 170, integral limit 120, derivative filter 0.60. Demand is the larger of the PID output and 57.4, capped at feed-forward, and lifted to 135 when error exceeds 25 px and the PID has sagged below `MIN_FORWARD_SPEED = 135`. At zero error it creeps at 82 if width velocity is below −20 px/s, otherwise it resets and commands zero.

## 6.3 Heading Control

Inside a 22 px dead band the aim snaps to centre and the angle PID resets. Outside it, four paths exist.

**Driven steering** is the default: the angle PID with gains 1.70, 0.08 and 0.35, output ±185, integral limit 200, derivative filter 0.55. Below 44 px a floor of the smaller of 95 and 0.95 × error applies. Beyond `HARD_TURN_ERROR_PX = 110` demand is boosted 1.25×, and forward authority scales as the larger of 0.32 and 1 − 0.55 × min(1, |error| / 70).

**Stop-distance pivot** applies at the stop width when the person is not walking away: full-sign pivot, zero straight, PID reset, turn 145. Sending 145 rather than 185 is deliberate, because the firmware clamps 185 to 160 and floors its map, which would collapse the 23-to-240 map into a constant.

**Corner hard-pivot**, 60 px since 2026-10-05b, is armed by a two-frame confirm, released at 0.7 × the threshold (42 px) and preceded by braking frames, because the firmware pivots only at zero base speed.

**Host damping** is disabled: soft-landing and soft-engage both let creep overcome yaw. Both are off, with the revert path preserved in the suite.

## 6.4 Motor Controller

Five stages shape the command.

1. **Torque boost.** Demand is the larger of width velocity / 180 and error / 55, both clipped at 1. Torque is 1 + 0.42 × demand, bounded by `TORQUE_BOOST_MAX = 1.42` (band [1.00, 1.60]), on straight motion only, clamped ±255.
2. **Slew limit.** 1400 per second times Δt.
3. **Start kick.** From rest to half the dead band or more, the output jumps to the larger of 0.7 × target and 70, an anti-stiction impulse.
4. **Dead-band inflation.** Below the dead band, nominal 52 and learned 83 to 94 before clamping to 56, magnitude is raised by a quarter of the shortfall.
5. **Turn clamp.** ±185.

A feed-forward assist at weight 0.35 probes the motor model at 0, 10 and 20 PWM and blends 0.65 × demand with 0.35 × the learned value.

## 6.5 Command Smoothing

The 2026-10-07 note called this the "two brains" problem. The firmware already steps ±10 per packet, so jitter entered through the command streams, not the gains. Two one-way filters clean the streams, and no tuned constant is touched; the suite asserts this.

Aim passes untouched while tracking, slews at 10 px per packet while coasting and 20 px inside the dead band. Rising edges into tracking snap both smoothers to rest. Straight PWM passes a one-pole low-pass with τ = 0.12 s, softening the inflator's 55-to-92 step edges while onset stays under 200 ms. Zero crossings snap, so stop, brake and pivot timing remain bit-identical.

## 6.6 Firmware

The firmware owns the loop. Its constants are in Table 6.1 and its vocabulary in Appendix B.

**Table 6.1:** Control constants in the body of the report.

| Constant | Value |
|---|---|
| Command port | UDP 4210, 4211 reserved for telemetry |
| Failsafe timeout | 400 ms |
| Steering hold | 110 ms |
| Pivot pulse | 40 ms drive, 130 ms brake, 120 ms timeout |
| Search pulse | 55 ms drive, 220 ms brake, 300 ms timeout |
| Forward-entry ramp | 280 ms |
| Centre dead band | 22 px |
| Steering correction limit | 90 |
| Motor dead band | 8 PWM |
| Running, pivot, maximum pivot PWM | 135, 145, 160 |
| PWM carrier | 1 kHz, 8-bit |
| WiFi check interval | 5000 ms |

The steering PID is 0.35, 0.0 and 0.020, with zero output and a reset inside the dead band. The pivot service drives one wheel forward and one back, mapping error from 23 to 240 onto the range from the larger of minimum pivot and turn limit up to 160. Braking between pulses is what makes a short pulse effective against a heavy chassis. Only the latest packet executes, and `loop()` stops the motors after 400 ms without one; on WiFi loss the motors stop, the PID resets and reconnection retries every 5 s.

## 6.7 Safety Layers

1. **Palm gesture.** Three or more extended fingers, tested tip against proximal joint over five landmarks, raise `STOP`, reset state and clear counters. The check runs every third frame, so a false trigger costs one reset.
2. **UDP failsafe.** The firmware stops after 400 ms without a packet. A 50 ms cadence gives over seven times margin.
3. **Stop on disconnect.** The `finally` block sends `STOP`, saves state and closes the socket, so an interrupt stops the car.
4. **Firmware watchdogs.** Timeouts of 120 ms for pivots and 300 ms for search, with `stopAll()` on link loss.
5. **Network egress, corrected 2026-10-17.** An earlier project claim that no telemetry left the local network was false and is retracted. OpenVINO's optional telemetry client posts to a Google Analytics endpoint from a child process; offline, the request times out into a caught exception, so the egress path exists as shipped. One consequence is safety-related: starting that helper re-executed the unguarded main script into a second instance commanding the same ESP32, so the guard of Section 9.8 is load-bearing for control. What survives is narrower: this project's own code carries only local UDP and existence-checked model downloads, and no vehicle state, frame or operator data leaves it. Two remedies exist and neither was applied: run the runtime's telemetry opt-out, or uninstall the telemetry package, which cannot regress because the tracker binds only the pose engine.

---

# 7 IMU AND 360° SEARCH

## 7.1 Loss Detection and the Search Machine

The machine separates coasting from loss. Coasting covers sub-second dropouts and runs predict-only. Loss needs three consecutive non-tracking frames and 2.0 s since the loss, during which the HUD shows a hold countdown. A legacy edge-and-cross sweep stays wired for the case where full search is disabled.

A full search sweeps 360.0° up to twice, at rotation speed 150 PWM, with search pulses at 170 to 190 PWM. Between sweeps the chassis reverses and pauses 1.0 s, then the sequence ends in idle with `STOP` and low power until a key resumes.

Direction is seeded by the learned policy, then by lateral velocity above 5 px/s, then by the side last seen. Reacquisition clears all six sweep variables: anchor yaw, last yaw, accumulator, sweep counter, pause deadline and idle flag. A mid-rotation exit is therefore exact.

## 7.2 Yaw Estimation

The phone is polled at 25 Hz with a 1.5 s timeout, and older data triggers a dropout hold. The gyro series is integrated per sample with timestamp de-duplication.

A magnetometer vector is corrected with hard-iron offsets, which must be tuned per vehicle to subtract the DC motor fields, and converted to heading with the arctangent of the corrected components while the phone lies flat. The wrap-safe difference between magnetic and gyro heading is fused at α = 0.02 and re-normalised to (−180°, 180°]. The 98 to 2 weighting is the classic complementary posture: the gyro carries fast dynamics and relaxes slowly toward an absolute reference the motors contaminate.

The search never compares absolute yaw to a fixed anchor, because that collapses at the wrap. Each frame contributes a wrapped delta, and the sweep accumulates deltas. Dropout frames contribute zero, which is why a sweep still reads 90.0° across a dropout.

## 7.3 Fallback, Reacquisition and Policy

With no usable IMU, whether from an import failure, a stale endpoint or an empty reading at segment start, progress falls back to a 6.0 s timer per sweep. That timer approximates a 360° pivot at 150 PWM, with identical reversal and idle logic.

The search policy is a 5 × 5 table over offset and velocity buckets, returning left or right. Offset buckets are below −60, −60 to −20, ±20, 20 to 60 and above 60 px; velocity buckets are at −30, −5, +5 and +30 px/s. A suggestion needs three votes, and ties abstain. The persisted table holds 16 contexts and 151 votes, the strongest showing 41 left against 18 right, a 69 % prior for the commonest loss geometry.

## 7.4 Equations and Test Coverage

The yaw estimate is the gyro angle plus α times the wrapped magnetic correction. The sweep is the running sum of wrapped yaw deltas, stopping at 360°, incrementing the counter, flipping direction, pausing 1.0 s and terminating in idle at the second sweep.

The suite checks an exact 360° across the wrap, where 179° to −179° counts as +10°; two sweeps then a terminal stop; dropout hold with no phantom rotation; the 6.0 s fallback; reacquisition clearing all six slots; and the absence of any IMU path when the flag is off, verified by source audit and syntax-tree parse. All pass.

---

# 8 SELF-TUNING

## 8.1 Profile Manager

Startup spends 3 s probing the room for mean grey level, mean absolute frame difference and Canny edge fraction. The resulting vector is compared with every stored profile.

A match below `MATCH_THRESHOLD = 0.30` reuses that file, blended at α = 0.15 so profiles drift slowly; otherwise a new profile is created. Readiness needs 60 samples, and a cold start falls back to defaults. The shipped stores show two rooms separated by luminance and texture: [0.369, 0.0, 0.104] mid-lit with clutter, and [0.049, 0.0, 0.0] near-dark.

## 8.2 Motor Response Model

An 8 × 4 × 4 grid over PWM, turn and width-velocity bins holds a moving average of width acceleration per cell, with α = 0.15 and counts capped at 10 000. It is fed from the main loop using the previous cycle's commands against the new filter velocity, giving one-cycle-delayed identification with no instrumentation.

Prediction returns a mean and a count, abstaining below three counts. Anomaly is the smaller of 1 and the absolute error divided by the larger of prediction magnitude and 20, shown in the HUD and fed to the stall metric, so a spike flags gear slip, friction change or payload shift. The grid persists and drives the feed-forward assist of Section 6.4.

## 8.3 Auto-Tuner

The monitor aggregates a 12 s window into six weighted terms: detection 0.35, centring 0.25, stop accuracy 0.15, braking 0.10, stall 0.08 and reacquisition 0.07. Centring is 1 − mean error / 120; stop accuracy 1 − mean width error / 40; braking 1 − events / 3; stall 1 − events / 10; reacquisition 1 − mean time / 5000 ms, each clipped at zero. A stall counts when a target is detected, straight PWM exceeds 15, width velocity is under 6 px/s and straight demand exceeds 15.

The tuner steps one parameter at a time: 12 s baseline, then 12 s trial. A gain above ε = 0.006 keeps the change and multiplies the step by 1.15 up to three times its initial value. A gain at or below ε reverts, halves the step and flips direction. Below a quarter of the initial step, or with bounds exhausted, the parameter freezes with counters recorded. The first trial starts after 25 s and each phase needs 96 samples. Tuning runs only while locked, not coasting, with fewer than three fingers.

18 parameters are registered, covering thresholds, floors, PID terms, the dead band, torque boost, start kick, turn floors and limits, pivot speed, hard-turn error, search seconds and gamma strength. A handover note says nineteen; the code registers 18 entries and 18 queue items, and the discrepancy is documented rather than hidden. The table is in Appendix C.

## 8.4 Narrow Tuners

The light tuner takes 300 samples over 8 s and buckets detection rate by brightness: below 100, 100 to 180 and above 180. A dark bucket below 0.4 while mid-scene is at least 0.55 raises gamma strength 1.04×, capped at 1.5; a failing bright bucket lowers it 0.96×, floored at 0.5.

The dead-band tuner takes 400 samples over 6 s, selects the smallest PWM bucket with at least four samples and at least 50 % of statements showing motion, and relaxes the store to 0.85 × current + 0.15 × estimate.

## 8.5 Persistence

**Table 8.1:** Persisted learned-state stores.

| Store | Format | Writer | Shipped content |
|---|---|---|---|
| `learned_parameters_envNN.json` | value, best, score, step, bounds, frozen, counters | parameter store, every 300 frames | gamma 1.4634 against a best of 1.3759 at 0.4231, five updates and 23 reverts; dead band best 94.67 clamped to 56 |
| `motor_model.npz` | mean and count grids | at exit | not populated in the shipped copy |
| `search_policy.json` | context table | running | 16 contexts, 151 votes |
| `learned_parameters_profiles.json` | signatures, active identifier | profile manager | two environments |

A second environment independently learned a dead band of 83.05 and gamma 1.05 in the near-dark room. Different rooms learning different constants is the rationale for profiles, not a defect.

## 8.6 Risks

Three risks are accepted and bounded. Score overfitting is possible, because the score rewards only what it observes, so a nudge improving stop error may trade away unobserved agility; revert-and-halve plus freezing bounds the damage. Oscillation is bounded by the same mechanism, and 23 reverts against five updates is well-behaved churn. Unsafe drift was observed once, when a learned dead band of 83 to 94 inflated creep and overshot the stop; the clamp at 56 removes the overshoot while keeping the learning band intact.

---

# 9 RESULTS AND DISCUSSION

## 9.1 Position of the Platform

The platform is a low-cost edge-AI ground node: commodity laptop, phone as sensor head, ESP32 as actuator and hobby chassis, with no GPU, cloud, GPS or dedicated radio. Its single autonomous behaviour is to follow one walking person at a calibrated standoff, recover when lost and stop on a silent gesture. Nothing in Chapters 4 to 8 refers to a mission, so the autonomy is domain-neutral. What distinguishes it is not what it follows but where it works: indoors, underground, in urban canyons and under jamming.

Honest framing comes first. In the real world this vehicle has no established use case. It was built to learn, and to demonstrate the chain from hardware to artificial intelligence, from computer vision to machine learning, and back to motor voltage. The analysis below reads capabilities against sectors; it does not claim a product.

**Table 9.1:** Capability fit. No fit is claimed where a capability is absent.

| Capability | Status | Consequence |
|---|---|---|
| Follow one person at standoff | present | a follower, not a navigator |
| GPS-free, no cloud | present | indoors, underground, denied sites |
| All-illumination lock | present | night patrol, shift continuity |
| Autonomous recovery | present | enables unattended follow tasks |
| Obstacle avoidance | absent | attended operation; the operator clears the path |
| Depth or ranging | absent | standoff from box width only; no docking |
| Multi-person handling | partial | blocks crowds; crossings remain a risk |
| Payload, duty, ingress, manipulation | limited or absent | blocks hauling and touch inspection |

## 9.2 Sector Reading

Placement is this report's judgement; exemplars come from public reporting.

| Sector | Fit |
|---|---|
| Public safety | Strong. A person leads, 360° recovery covers the corner and five-mode lighting carries a night shift. Attended only; unattended route patrol is out of scope and reporting obligations apply. |
| EOD, hazmat, fireground | Not a fit. Needs manipulation, ruggedised mobility, hardened links and true ranging. The transferable part is holding a lock while pivoting in confined space. |
| Search and rescue | Partial. A follower can trail a worker carrying a sensor, but it brakes only and cannot manipulate. Responders need live teleoperation. |
| Industrial and mining | Development vehicle. GPS-free operation, all-illumination perception and low cost transfer; ruggedisation, payload and routing do not. |
| Warehouse and logistics | Not direct. Fleet platforms are pre-mapped navigators; this carries no map. The lesson is that value comes from local navigation and bounded tasks. |
| Agriculture | Narrow row only. Field autonomy is GPS-first elsewhere, and this brakes only. The realistic role is a worker-led row. |
| Load carriage and consumer following | Strongest fit, the follow-one-person row of Table 9.1. No GPS and no cloud means it works indoors where commercial carts cannot. Shared liabilities: no stairs, box-width ranging, no re-route. |
| Hospital delivery | Corridor variant. Established platforms run mapped routes; the transferable idea is a carrier trailing a nurse where GPS is useless. |
| Defence and security | One domain among many, not the reason for the design. Load carriage, a scout with a silent palm halt, perimeter work and plain-UDP teaming map onto existing mechanisms. |

## 9.3 Ethics, Privacy, Law and Safety

A human stays in the loop by construction: the vehicle follows and never decides to apply effect. No weapon subsystem exists, and the command path is plain text.

Privacy is the binding civilian constraint. Continuous video requires a published data policy stating what is recorded, who may view it and how long it is kept, with the applicable impact assessment. LAN-only operation is a starting point, not a policy.

Perception is not authority. A publicly reported patrol robot was treated as an emergency tool while its call button was disconnected, which is the failure this design avoids by keeping a person in the loop and the stop local. Accountability is designed in: every dispatch is reviewable, the tuner counters make drift auditable, and the failsafe, palm brake, disconnect stop and idle park are conservative by construction.

## 9.4 Deployment Limitations

1. No depth sensing, so standoff comes only from shoulder-span width and a squatting person shortens apparent width.
2. No obstacle handling, which is the largest gap to every system cited here.
3. Crossings remain a documented wrong-lock risk, since multi-person handling is appearance gating only.
4. Hobby drivetrain and consumer WiFi bound the achievable performance.
5. One campaign, one operator and no external evaluation. Follow-me is the whole behaviour.

## 9.5 Pose Latency and Throughput

**Table 9.2:** Pose latency and throughput. The two series come from different sessions and are not averaged.

| Series | Lite median | Full median | INT8 speed-up | Source |
|---|---|---|---|---|
| This workspace | 13.5 ms (n = 40) | 13.1 ms (n = 25) | not applicable | fresh run |
| Documented 2026-10-04 | 25.4 ms | 30.5 ms | not applicable | code comment |
| OpenVINO INT8, 2026-10-04 | about 13 ms | about 15 ms | about 2× | code comment |
| Detector stage | not applicable | 9.96 to 12.36 ms FP32, 7.79 to 10.32 ms INT8 | 15 to 20 % | fresh run |

With enhancement, gating, filtering, control and dispatch added, at least 20 FPS still holds on either engine, and the pose-only ceiling is about 74 FPS. Both series meet the 50 ms requirement.

## 9.6 Test Status

Five behaviour suites pass: acquisition gating, camera filters, full-model acquisition, the 360° search and the lighting chain.

The parity suite did not run. It needs a test image, `pose.jpg`, which is absent here, and it exits with a skip code rather than a pass. Its thresholds are therefore documented, not re-verified: lite landmark median at or below 4.0 px with a maximum of 12.0 px at 480×360, world median at or below 0.15 m, visibility mean difference below 0.25, presence minimum above 0.5 with a mean difference below 0.25, and a blank frame on which both runtimes agree no person is present. INT8 limits are looser: median at or below 7.0 px and maximum at or below 20.0 px.

The historical results of 2026-10-04, about 2.6 px lite and 2.5 px full, with the presence regression fixed the next day, are repository claims carried in comments. They are quoted as historical and are not re-established here.

## 9.7 Field-Trial History

Six dated events drove six design changes.

1. **2026-09-28, occluded-leg false unlocks.** A 0.55 × 0.65 = 0.358 product fell below 0.38, and the maintain path was made leg-free.
2. **2026-10-02, poster and second-person locks.** Appearance gating, the confirm streak and the corner pivot at 100 px followed.
3. **2026-10-03, "detected but didn't follow".** The stability relax, upper-body floor and time-scaled jump limit followed.
4. **2026-10-05, dead-band overshoot.** A learned band of 83 to 94 overshot the stop, and the clamp to 56 was introduced.
5. **2026-10-05b, "will not turn".** The engage threshold moved to 60 px, and the firmware profile became authoritative.
6. **2026-10-07, "two brains".** Stream smoothing was added, with the tuned gains left untouched.

## 9.8 Single-Instance Defect and Fix

On Python 3.14 the tracker ran twice. That release made forkserver the default start method on Linux, and a forkserver child re-executes an unguarded main script, so any library starting a process re-ran the pipeline.

One did. OpenVINO's telemetry client posts from a child process started on a thread-pool worker, and the helper inherited the module body: a second camera thread, a second window and a second UDP command source aimed at the same ESP32. That gave two control authorities over one vehicle and a concurrent writer to the learned-parameter files.

One display call in the module and in all eight sibling copies ruled out duplicate display. The defect was reproduced with a synthetic MJPEG source, with each window resolved to its process identifier and the start method instrumented to print its caller stack, which named the telemetry backend.

| | Windows | Owner of second window | Helper processes | Warnings |
|---|---|---|---|---|
| Before fix | 2 | forkserver process | present | none |
| After fix | 1 | tracker process | none | none |

The fix is one line at the top of the tracker, before any library import: force the classic fork method, so helpers inherit state. Cost is nil, with no new work in the frame path and all five suites green.

Two limitations remain. Window count and process tree were measured off-hardware, and on-robot behaviour was not re-measured because the phone and ESP32 were unreachable. The fix removes the duplicate instance, not the egress path of Section 6.7. A `__main__` guard is the cleaner remedy and is listed as future work, because it re-indents about 2,800 lines whose harness keys on layout.

## 9.9 Behaviour Results

**Acquisition.** One high-confidence frame does not lock; the second stable frame does. A 500 px teleport in 0.05 s, staleness beyond 0.4 s and a doubling in size reset the streak. A walking person at low frame rate keeps it, because 130 px over 0.35 s passes against 157 px while the same move at high frame rate fails the 120 px floor. The leg-floor rescue turned an invisible-leg case from 0.00 into 0.68 at upper 0.80, and a walking near person from 0.30 into 0.64; a weak upper body at 0.45 with a ceiling of 0.3825 is still rejected. Four mismatches reject, the next window opens, and three keeps it shut.

**Geometry and smoothing.** A 150 px error at a 55 px box ends in a pure pivot with zero base and turn magnitude at least 145 after braking frames, while 60 px keeps forward steering and 70 px now pivots. The firmware map from 23 to 240 onto 145 to 160 is gentle at the edge and strictly increasing.

**Lighting.** Bright scenes moved from 199.5 to 171.4 (deviation 2.6 to 4.8), normal from 129.5 to 128.3 (7.7 to 21.6), dim from 59.5 to 109.6 (5.1 to 11.7) and backlit from 152.1 to 160.1 (63.9 to 59.1). Every mode was classified correctly and every output landed in the 100 to 180 band. One outlier dim frame does not flip the mode and three do; the cached table is reused between stable frames.

**Window and search.** A 0.9 s evaluation is still full and later is lite; stability 0.90 does not exit early in fixed mode. Rotation starts left at yaw zero, continues through 179°, and an exactly 360.0° sweep triggers completion, reversal and a 1.0 s pause. The second sweep ends in idle with `STOP`. A dropout holds yaw and resumes at 90.0°. The 6.0 s fallback completes without an IMU, and reacquisition clears all six slots. Deltas are unit-proven: 175° to −175° reads +10° and a full turn is exact to 1e-9.

**Tuner.** The first profile settled at gamma 1.4634 against a best of 1.3759 at 0.4231, with five updates and 23 reverts, and a dead band clamped to 56.0 against a best of 94.67. The second profile learned a dead band of 83.05 and gamma 1.05 in the near-dark room, which is the expected outcome and the reason profiles exist.

## 9.10 Ablation

**Table 9.3:** Ablation of feature flags. M means measured here; D means documented but not re-measured.

| Flag, default | Effect when off | Evidence |
|---|---|---|
| OpenVINO engine, on | TFLite fallback | D: about 2×; M: 15 to 20 % at the detector |
| Acquisition hardening, on | instant lock on one frame at 0.52 | M |
| Stability relax, leg floor, jump speed, on | restores false negatives, 0.30 against 0.64 | M |
| Corner pivot, on | steering collapse between 60 and 100 px | M |
| Firmware pivot map, on | 185 clamps to 160, profile goes flat | M |
| Dead-band clamp, on | creep inflates toward 94 PWM | D |
| Command and straight-PWM smoothing, on | jittery streams | M |
| Full 360° search, on | legacy edge-and-cross sweep | M |
| Full model on acquire, on | no heavier model at acquisition | M |
| Temporal boost, off | no 1.15 and 0.85 re-weighting | kept for revert |
| Adaptive ROI, off | floor of twice the box width | documented |
| Frame skipping, off | no one-in-N saving | fixtures pass |
| Host soft landing and soft engage, off | double-damps the firmware | D |
| Motor feed-forward, on | no learned assistance | not ablated |

## 9.11 Failure Analysis

**Table 9.4:** Failure analysis and residual risk.

| Failure | Cause | Mitigation | Residual risk |
|---|---|---|---|
| False positive lock | static high-contrast object | memory, streak, jump limit, floor | shirt-coloured poster |
| Wrong-person lock | best-score box switches | streak and hue gate, hatch after four | simultaneous silhouette swap |
| False negative | leg starvation, pre-lock penalty | 0.85 floor, stability relax, time-scaled limit | dark scene plus distance |
| Overshoot past stop | dead band of 83 to 94 inflated creep | clamp 56, creep capped at 82 | payload shifts the dead band |
| "Will not turn" | host double-damping | firmware profile, flags off | loose terrain needs retuning |
| Command jitter | noisy streams into the PID | smoothing with zero snap | coasting granularity of one packet |
| WiFi loss | consumer link | 400 ms failsafe, reconnect, IMU hold | parks blind but safe |
| IMU drift | gyro and motor fields | α = 0.02 pull, hard-iron offsets | uncalibrated offsets |
| L298N dead band | hobby bridge | kick at 70, learned band, boost to 1.42× | thermal foldback |

## 9.12 Threats to Validity

Five threats bound these results. The lighting thresholds (deviations of 55 and 35, means of 175 and 90, band edge 40 and a 90 to 175 envelope) were tuned on this project's scenes. A 13.5 ms result against 25.4 ms across sessions shows why a latency floor must be quoted with machine state, so claims are scoped to the i3-1005G1 class. Consumer yaw converges to magnetic heading, and steel degrades it. There is one campaign, one operator and no external evaluation. And the parity suite could not execute, so landmark error remains a documented value.

## 9.13 Discussion

Four conclusions follow. CPU-only pose estimation is fast enough for closed-loop following once quantised, with a measured margin of roughly four times the 50 ms budget. Gating, not model accuracy, is what stops single-frame false locks, and the field history shows gates tuned by observed failures rather than intuition. Deterministic recovery is achievable without localisation, provided the sweep accumulates wrapped deltas rather than comparing absolute headings. Authority must be assigned once, because the 2026-10-05 and 2026-10-07 events are both what happens when two loops damp the same error.

The honest half is what remains missing. Without depth or range sensing the vehicle cannot know what lies between it and the person, and without data association it cannot resolve a crossing. Those two gaps, not the inference stack, separate this platform from a deployable follower.

---

# 10 CONCLUSION AND FUTURE WORK

## 10.1 Conclusion

The measured results hold. CPU-only pose estimation sustains at least 20 FPS at 480×360 on the target laptop, at 13.5 ms median lite latency over 40 samples and 13.1 ms full-model latency over 25 samples. INT8 conversion roughly halves both, while documented parity stays within 7.0 px. The gates remove single-frame false locks. Learners adapt per environment and the tuner rejects its own bad nudges. Search is deterministic across the wrap and under dropout, and firmware-owned damping is a test-asserted invariant. All ten contributions of Section 1.4 stand, with the parity suite reported as blocked rather than passed.

A capable autonomous follower can therefore be built entirely from local compute, at a latency and reliability that are measured rather than asserted. Its autonomy survives link loss and GPS denial by construction, and it recovers deterministically.

## 10.2 Future Work

1. **Thermal fusion.** A long-wave infrared feed would extend effectiveness to full darkness.
2. **Monocular depth.** A MiDaS-class depth model would replace box-width ranging, the largest stated weakness, and add the first obstacle awareness.
3. **Appearance embeddings.** A re-identification descriptor would replace the 48-dimensional hue histogram behind the same escape hatch.
4. **ROS 2 and Nav2.** A navigation stack would supply costmap planning and re-routing.
5. **Multi-person layer.** Multiple pose slots with explicit association would address crossings.
6. **Fleet telemetry.** The flat UDP vocabulary could extend to a mesh.
7. **Ruggedisation.** Ingress-rated enclosures, industrial controllers, shock mounting, encrypted link.
8. **Hardening.** A wired host-to-ESP32 bridge would remove the last internal radio dependency, and encoder yaw would remove the magnetometer from recovery.
9. **`__main__` guard.** Forcing fork is sufficient but indirect; wrapping the module body would stop any start method re-executing the pipeline, but it re-indents about 2,800 lines whose harnesses key on layout.

---

# REFERENCES

[1] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang and M. Grundmann, "BlazePose: On-device real-time body pose tracking," arXiv:2006.10204, 2020.

[2] Google AI, "MediaPipe Pose Landmarker: model card and calculator graphs," MediaPipe documentation, including `pose_detection_cpu.pbtxt`, `pose_detection_to_roi.pbtxt` and `pose_landmark_by_roi_cpu.pbtxt`.

[3] Intel, "OpenVINO Toolkit: inference engine and intermediate representation," Intel documentation.

[4] Intel, "Neural Network Compression Framework: post-training quantization," Intel documentation.

[5] OpenCV, "OpenCV reference documentation: VideoCapture, CLAHE and KalmanFilter classes."

[6] IP Webcam, Android application for MJPEG video and sensor streaming over a local network.

*Only sources named in the original report are listed; no citation was added for material it did not name.²*

² *Decision forced: the original carried no reference list, so this list is built from the technologies it names.*

---

# APPENDIX A: HARDWARE PINOUT, WIRING AND NETWORK VALUES

**Table A.1:** Complete GPIO pinout.

| Signal | GPIO | Role |
|---|---|---|
| L_ENA / L_ENB | 33 / 32 | left H-bridge PWM enables |
| L_IN1 to L_IN4 | 25, 26, 27, 14 | left direction inputs |
| R_ENA / R_ENB | 22 / 5 | right H-bridge PWM enables |
| R_IN1 to R_IN4 | 23, 21, 19, 18 | right direction inputs |

**Power.** One 12 V pack feeds both drivers. An LM2596 module supplies regulated 5 V to the ESP32 from the same pack, set by its trimmer and verified before connection. Nothing else is shared, because the phone and laptop run on their own batteries.

**Wiring.** Two L298N boards. Per side, front and rear motors are parallel on one channel: IN1 and IN2 with ENA on channel A, IN3 and IN4 with ENB on channel B. `setSideMotor` writes both channels symmetrically, and a magnitude below `MOTOR_DEADBAND = 8` triggers `brakeSide`, which drives the inputs low and the enables to 255 for active short braking. Conventions are `INVERT_DRIVE_DIRECTION = false` and `INVERT_STEERING = true`.

**Network values, disclosed not defended.** The shipped build compiles in a fixed SSID, a host address of 10.224.121.158, a camera endpoint at 10.101.67.160 port 8080 and an ESP32 address of 10.101.67.23. These are laboratory values, not a deployment configuration.

# APPENDIX B: UDP PROTOCOL

**Table B.1:** UDP command formats, downlink on port 4210.

| Format | Fields | Parsing |
|---|---|---|
| `S:T:X` | base PWM 0 to 255; turn limit 0 to 160, 190 in search; aim 0 to 480 | three integers |
| `S:T:X:M` | legacy four-field form; a non-zero fourth field raises the ceiling | four integers |
| `STOP` | not applicable | brake, reset PID and motion state |
| `SEARCH:L` or `SEARCH:R` | direction | base speed zero, virtual aim 240 ∓ 180, ceiling 190 |
| `T:X` | legacy two-field form | target inferred, limit re-constrained |

Correction comes from the steering PID against a 240 px centre, clamped to ±90 and then to the turn limit, slew-limited to ±10 per packet. Left is base minus correction, right is base plus correction. The pivot predicate needs zero base speed, a turn limit of at least 145, or 170 in search, and an absolute error above 22 px; it maps error from 23 to 240 onto the range from the larger of minimum pivot and turn limit up to 160, pulsed 40 ms on and 130 ms off, or 55 and 220 in search. The last command holds for 110 ms, pivot timeouts are 120 ms, search timeouts 300 ms and the failsafe 400 ms. Port 4211 is reserved for uplink telemetry; no frame is defined in the shipped build, so the host ignores it.

# APPENDIX C: PARAMETER TABLES AND LEARNED VALUES

**Table C.1:** Tuner-registered parameters.

| Name | Default | Band | Step |
|---|---|---|---|
| confidence.acquire_threshold | 0.52 | 0.40 to 0.75 | 0.02 |
| confidence.maintain_threshold | 0.38 | 0.28 to 0.55 | 0.02 |
| leg.hard_reject_floor | 0.18 | 0.08 to 0.35 | 0.02 |
| pose.stability_floor | 0.35 | 0.20 to 0.60 | 0.03 |
| pid.angle kp, ki, kd | 1.70, 0.08, 0.35 | 0.80 to 3.00, 0.00 to 0.25, 0.10 to 0.80 | 0.10, 0.02, 0.05 |
| pid.distance kp, ki, kd | 2.6, 0.35, 0.55 | 1.00 to 5.00, 0.00 to 0.80, 0.10 to 1.20 | 0.15, 0.05, 0.05 |
| motor.deadband_pwm | 52.0 | 20.0 to 100.0 | 4.0 |
| motor.torque_boost_max | 1.42 | 1.00 to 1.60 | 0.03 |
| motor.start_kick_pwm | 70.0 | 30.0 to 110.0 | 5.0 |
| steer.forward_turn_floor | 0.32 | 0.20 to 0.60 | 0.03 |
| steer.max_forward_turn_limit | 95 | 60 to 140 | 5.0 |
| steer.pivot_turn_speed | 185 | 130 to 220 | 5.0 |
| steer.hard_turn_error_px | 110 | 70 to 160 | 6.0 |
| search seconds (edge, cross) | 2.5, 5.0 | 1.5 to 4.0, 3.0 to 8.0 | 0.20, 0.30 |
| lighting.gamma_strength | 1.00 | 0.50 to 1.50 | 0.05 |

Twenty store entries exist: 18 tunables plus metadata. Fixed constants appear in Chapter 6 and Appendix A; learned state appears in Sections 8.5 and 9.9.

# APPENDIX D: HUD STATES

![Figure 8.1](hud_locked.png) ![Figure 8.2](hud_coasting.png) ![Figure 8.3](hud_search.png)

**Figure 8.1 to 8.3:** Captured HUD states: locked, with skeleton, bounds box and area readout; coasting, with the last accepted skeleton and grace counter; search, with crosshairs, direction and sweep fraction.

**Locked.** Green skeleton with red joint dots, magenta bounds box and area readout, green control box at aim and Kalman width, yellow centre line, guide bands at ±35 % and ±20 %.

**Coasting.** The last accepted skeleton persists without a fresh box, and a grace counter appears in the command line.

**Search.** No landmarks and no guide bands; magenta crosshairs are the sole centre reference.

# APPENDIX E: USER MANUAL AND CALIBRATION

**Startup.** Set the phone to IP Webcam at 480×360 with a URL matching the configured camera endpoint. Flash the firmware and power the chassis. Start the tracker; the console prints the resolved profile and parameter file, and the HUD opens with inference time, frame rate and lock flag.

**Stop-distance calibration.** Stand at 1.0 m facing the camera while locked and press M. The stop box width snaps to the current width, persists to the calibration file with a floor of `MIN_STOP_BOX_WIDTH = 40`, and a stop is sent.

**Keys and gestures.** Q quits cleanly, sending `STOP` and saving learners. An open palm with three or more extended fingers stops the vehicle and resets target state.

**Loss behaviour.** Search begins 2.0 s and three frames after loss, with up to two sweeps and a 1.0 s reverse pause. With no person the vehicle parks in low-power idle and any key re-arms search. Killing the tracker sends `STOP` through the `finally` block.

# APPENDIX F: DIAGRAM SOURCES

Two diagrams are repository artifacts rather than embedded figures, because neither is legible at A4 width.

1. **`mermaid_control_cycle.png`.** The end-to-end command sequence of Appendix B, with its three dispatch branches, the failsafe stop and the range-telemetry return leg.
2. **`mermaid_fsm_handoff.png`.** The acquisition and search state chart, whose logic is given in full by Section 7.1.

Both are regenerated by the repository's diagram script. Figures 3.1 to 3.3 are drawn from the same constants, so diagrams and tables cannot drift apart.

# APPENDIX G: SOFTWARE INVENTORY AND TEST SUITES

**Runtime modules.** `human_tracker.py` 3,065 lines; `esp32_ugv_firmware.ino` 603; `openvino_pose_engine.py` 516; `auto_tuner.py` 412; `learners.py` 386; `imu.py` 221; `convert_openvino_int8.py` 114. Total 5,318 lines.

**Test suites.** `test_acquire_gates.py` 548; `test_search360.py` 384; `test_full_model_acquire.py` 238; `test_openvino_parity.py` 204, blocked by the missing `pose.jpg`; `test_camera_filters.py` 153. Total 1,527 lines across five suites, which re-execute the production functions rather than copies.

**Tools.** The latency bench measures Section 9.5; the acquisition diagnostic reports each gate score for one frame; the HUD capture produces Figures 8.1 to 8.3; the diagram script regenerates the mermaid artifacts.

# APPENDIX H: REPRODUCTION NOTES

**Latency.** Run the bench on a synthetic 480×360 stream with five warm-up frames, and report median, sample count and range together, because a floor quoted without machine state is not comparable across sessions.

**Parity.** The suite needs `pose.jpg` beside it. Without it the suite exits with a skip code and must be reported as blocked, not passed. Where the image exists, the thresholds of Section 9.6 apply.

**Single instance.** Count display windows and resolve each to its process identifier while a synthetic MJPEG source feeds the tracker. Confirm one window owned by the tracker process, no helper processes and the start method reported as fork.

**Firmware.** With the host silent, confirm the motors stop within 400 ms, the steering state resets, and reconnection is attempted every 5 s.
