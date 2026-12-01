# Autonomous UAV Edge Navigation and Tracking

An air-gapped decision support system designed for autonomous UAV navigation and target tracking in GPS-denied environments. This repository integrates real-time object detection and tracking, kinematic adaptive visual SLAM, and cross-modal patch-similarity target locking running offline on localized edge nodes, with optional Azure IoT Hub telemetry streaming.

---

## System Architecture and Multi-Task Pipeline

The platform runs a synchronized three-task inference pipeline on edge hardware, automatically binding camera intrinsic calibration matrices based on incoming stream resolution (Thermal 640x512, RGB 720p/1080p, and RGB 4K UHD).

### Task 1: Object Detection, Tracking, and Kinematics (YOLOv8 + ByteTrack)
*   **Multi-Object Tracking:** Uses a custom-trained YOLOv8 model (`weights/best.pt`) paired with ByteTrack (`bytetrack.yaml`) to maintain persistent track IDs across frames rather than relying on frame-to-frame proximity heuristics.
*   **Camera Shake Compensation:** Masks detected objects from the background and estimates inter-frame camera motion with Lucas-Kanade optical flow and RANSAC partial affine transforms (`estimateAffinePartial2D`) so airframe vibrations are separated from actual target movement.
*   **Status Indicators:** Outputs class predictions along with operational flags:
    *   `landing_status`: Evaluates landing zone safety (`-1`: Not a landing zone, `0`: Unlandable, `1`: Landable) using frame-border margin checks and bounding-box overlap checks against vehicles and pedestrians.
    *   `moving_status`: Classifies target kinematics (`0`: Stationary, `1`: Moving) based on vibration-compensated net pixel displacement and minimum track age thresholds.

### Task 2: GPS-Denied State Estimation (Hybrid Visual SLAM)
The original monolithic optical-flow routine accumulated severe rotational and lateral drift during sustained GPS outages and banked turns. Task 2 has been refactored into a modular `HybridVisualSLAM` engine (Model 11) in `src/object_detection_model.py` with the following upgrades:

*   **Forward-Backward Optical Flow and RANSAC Filtering:** Tracks Shi-Tomasi corners with bidirectional Lucas-Kanade optical flow (`diff < 0.9 px` consistency check) and RANSAC affine partial estimation to reject dynamic traffic, sea-wave noise, and thermal artifacts (with CLAHE preprocessing enabled automatically for thermal feeds).
*   **Online GPS-Active Calibration:** While GPS health is active, the engine continuously samples ground-truth displacement against optical pixel motion to estimate the metric scale via a rolling median (`scale_samples[-40:]`) and tracks heading using a circular mean over the recent yaw history.
*   **Maneuver-Adaptive Yaw Integration:** Monitors cumulative yaw over a rolling frame window (`maneuver_thresh = 0.148`). During steady flight it applies conservative damping (`yaw_gain_base = 0.715`), and ramps up toward `yaw_gain_boost = 0.86` during sustained turns to prevent heading lag.
*   **Aerodynamic Coordinated Banking Compensation:** On 720p/1080p fixed-wing flights, computes instantaneous centripetal acceleration and bank angle (`tan(phi) = V * omega / g`) to compensate lateral optical flow distortion caused by aircraft roll during banked turns.
*   **Optical Altitude and Scale Coupling:** Estimates relative altitude change (`Z`) directly from the affine scale factor (`scale_frame`) and couples altitude delta back into the horizontal metric scale (`alt_scale_coupling = -0.0035`) to reduce drift during climbs and descents.
*   **4K Resolution-Adaptive Lateral Kinematics:** Corrects the lateral axis sign and gain (`rg_4k = 0.55`) on 4K UHD streams, eliminating the large mirror-drift error observed in earlier iterations on high-resolution wide-area flights.

### Task 3: Cross-Modal and Cross-Perspective Zero-Shot Target Locking (DINOv2)
*   **Zero-Shot Re-Identification:** Locks onto arbitrary, untrained reference patches precomputed into RAM using Meta DINOv2 (`facebook/dinov2-base`) patch-level cosine similarity over a 32x32 grid.
*   **Cross-Modal and Cross-Perspective Matching:** Matches targets across sensor modalities (such as thermal IR references against RGB aerial streams) and viewpoint shifts (ground-level references to nadir aerial views).
*   **Temporal Smoothing and NMS:** Filters candidate patches by peak similarity, spatial density, and aspect constraints, then applies `AeroThermalTracker` exponential smoothing and IoU-based non-maximum suppression (`IoU > 0.35`).

---

## Visual Odometry Evaluation and Benchmarks

To validate the Task 2 upgrades, `HybridVisualSLAM` (Model 11) was evaluated across primary long-duration flights, cross-resolution validation runs, and head-to-head comparisons against the previous coordinated bank-angle iteration (Model 10), the original optical-flow baseline, and classical epipolar/PnP SLAM implementations.

### 1. Primary Flight and Cross-Resolution Validation Results

All values below report 2D horizontal drift error in meters during GPS-denied operation:

| Evaluation Suite & Resolution | Flight / Sensor Profile | GPS-Denied Scope | Model 11 Mean 2D | Model 10 Mean 2D | Speed (FPS) | Improvement |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Dataset 1 (720p, 1280x720) | Fixed-wing, stadium & urban turns | 7,422 frames (9,022 total) | **38.69 m** | 57.64 m | 16.8 | 32.9% less drift |
| Dataset 2 (4K, 3840x2160) | Fixed-wing, wide rural & urban | 8,124 frames (10,416 total) | **18.83 m** (8.40 m finish) | 133.53 m | 12.4 | 85.9% less drift |
| Session 1 Validation (1080p) | Fixed-wing, short-window outage | Validation segment | **17.94 m** (19.73 m max) | 19.05 m | 18.2 | 5.8% less drift |
| Session 2 Validation (4K) | Multirotor, short-window outage | Validation segment | **7.90 m** (15.62 m max) | 33.56 m | 12.4 | 76.5% less drift |
| **Session 1 + 2 Combined** | **Cross-resolution validation** | **Combined average** | **12.92 m** | **26.31 m** | **12–18** | **50.9% less drift** |

*   **4K Lateral Calibration Impact:** On Dataset 2 (8,124 continuous GPS-denied frames), correcting the 4K lateral kinematics reduced mean drift from 133.53 m to **18.83 m**, finishing with an endpoint error of **8.40 m** (58.35 m peak).
*   **Improvement vs. Legacy Baseline:** On the 9,022-frame Dataset 1 flight, the original optical-flow implementation drifted to **199.16 m** mean error due to uncompensated bank angle during turns. Model 11 reduced this to **38.69 m** while keeping 100% detection parity on Task 1 (502/502 identical objects in 40-frame 4K regression checks).
*   **Extended Stress-Test Note:** When extended to full-length stress sequences including low-texture over-water coastal flight and 360-degree steep-climb pirouettes (26,188 total frames / 20,796 GPS-denied frames across 5 flights), weighted mean 2D drift remains **51.87 m** compared to **104.38 m** for Model 10 (50.3% reduction), running at **12–18 FPS** (< 80 ms per frame, within a 250 ms real-time edge budget).

### 2D SLAM Trajectory Maps

**1. 4K UHD Wide-Area Flight (10,416 Frames)**
Full trajectory comparison showing Ground Truth versus `HybridVisualSLAM` (Model 11) through the GPS cutout handoff at frame 2,292 and over 8,100+ continuous GPS-denied frames, finishing with a 7.93 m endpoint error (stride-6 evaluation):

![2D Visual SLAM Trajectory - 4K UHD Flight](docs/assets/slam_trajectory_4k.png)

**2. Banked-Turn Urban Flight (720p, 9,022 Frames)**
Long-duration curved flight with sweeping turns and return loops across >600 m of range (7,015 continuous GPS-denied frames, stride-5 evaluation), demonstrating coordinated banking compensation compared against the legacy optical-flow baseline (199.16 m mean drift):

![2D Visual SLAM Trajectory - Banked-Turn Urban Flight](docs/assets/slam_trajectory_curved.png)

### 2. Comparison Against Classical Epipolar and PnP SLAM Baselines

We also implemented and tested two classical geometric baselines on the same 4K flight data (300-frame live GPS-denied segment) to evaluate whether full 3D pose recovery would outperform the affine kinematic model in this nadir aerial setting:

| Method | Mean 2D Error | Max Error | Finish Error | Speed (FPS) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Hybrid Visual SLAM (Model 11)** | **10.12 m** | **22.05 m** | **22.05 m** | **12.4** | Adaptive yaw, banking, and 4K lateral kinematics |
| Coordinated Bank-Angle (Model 10) | 39.32 m | 64.15 m | 61.22 m | 12.3 | Uncorrected 4K lateral axis drift |
| 3D-2D PnP SLAM (Triangulation + `solvePnP`) | 54.08 m | 80.93 m | 80.93 m | 3.0 | Map drift and triangulation instability under narrow forward baseline; ~330 ms/frame |
| Epipolar Essential Matrix (`findEssentialMat` + `recoverPose`) | 56.48 m | 86.03 m | 86.03 m | 3.2 | Clean rotation separation, but high unit-vector translation noise on narrow-baseline forward flight |

### 3. Unified Three-Task End-to-End Run

In a combined 1,805-frame (stride-5) end-to-end execution of Dataset 1 with all three tasks active simultaneously (YOLOv8 + ByteTrack, Hybrid Visual SLAM, and DINOv2):
*   **Task 1:** 2,737 total detections (689 moving vehicles, 1,725 stationary vehicles, 44 pedestrians, 279 landing zones).
*   **Task 2:** 38.69 m mean drift, 79.83 m finish drift, 141.60 m max drift.
*   **Task 3:** 1,030 reference target locks.

---

## Live Telemetry Data Structure

During runtime execution, the system aggregates object detections, odometry state estimates, and reference target matches into structured JSON payloads:

```json
{
  "frame_000272.jpg": {
    "frame": "http://uav-evaluation-server.local/media/test_video/frame_000272.jpg",
    "detected_objects": [
      {
        "cls": "http://uav-evaluation-server.local/classes/1/",
        "landing_status": "-1",
        "moving_status": "1",
        "top_left_x": "926.81",
        "top_left_y": "641.09",
        "bottom_right_x": "1052.24",
        "bottom_right_y": "773.00"
      },
      {
        "cls": "http://uav-evaluation-server.local/classes/2/",
        "landing_status": "-1",
        "moving_status": "1",
        "top_left_x": "996.18",
        "top_left_y": "660.18",
        "bottom_right_x": "1013.90",
        "bottom_right_y": "680.67"
      }
    ],
    "detected_translations": [
      {
        "translation_x": -25.641985107686786,
        "translation_y": 78.81668618848228,
        "translation_z": 0.4252734114385854
      }
    ],
    "reference_predictions": [
      {
        "reference": "http://uav-evaluation-server.local/media/reference/reference3.JPG",
        "frame": "http://uav-evaluation-server.local/media/test_video/frame_000272.jpg",
        "top_left_x": "1235.0",
        "top_left_y": "230.0",
        "bottom_right_x": "1440.0",
        "bottom_right_y": "360.0"
      }
    ]
  }
}
```

---

## Inference and Verification Visuals

Below are execution captures and telemetry logs collected from flight evaluations:

### 1. Unified Multi-Task Aerial Inference
Real-time edge deployment demonstrating simultaneous YOLOv8 kinematics localization, DINOv2 target locking (`[Target Locked : reference_1]`), and visual odometry tracking (VO X, VO Y, VO Z) at an evaluation altitude of ~12.64 meters.

![Aerial Inference](docs/assets/aerial_inference_4.png)

---

### 2. Multi-Task Pipeline and Terminal Log Verification
Terminal execution log verifying synchronized deployment of all three tasks under low-altitude constraints (Z ~ 10.89 m), including active YOLOv8 detections, DINOv2 locking states (`Reference Target : LOCKED`), and localized coordinate transforms cross-checked against evaluation server logs.

![Multi-Task Pipeline Terminal Log](docs/assets/task2_telemetry_log.png)

---

### 3. Multi-Spectral Thermal Inference
Edge deployment verifying YOLOv8 detection on raw infrared (IR) streams with standardized English class mapping (`Vehicle`).

![Thermal Inference Tracking](docs/assets/thermal_detection.png)

---

## Installation and Setup

### Prerequisites
*   Python 3.10+
*   Anaconda / Miniconda
*   NVIDIA GPU + CUDA Toolkit (Recommended for Edge Hardware Acceleration)

### 1. Clone the Repository
```bash
git clone https://github.com/emrealtindag/autonomous-uav-edge-navigation-tracking.git
cd autonomous-uav-edge-navigation-tracking
```

### 2. Environment Configuration
Create an isolated virtual environment and install dependencies:
```bash
conda create -n uav-edge python=3.10 -y
conda activate uav-edge
pip install -r requirements.txt
```

### 3. Deploy Model Weights
The pipeline requires localized pre-trained weights to maintain its air-gapped configuration:
1.  Create a `weights` directory in the project root folder.
2.  Place your trained YOLOv8 model file (`best.pt`) directly into the `weights/` directory.

> **Note on DINOv2 Deployment:** On first execution, if local DINOv2 base weights are missing from `weights/dinov2-base/`, the pipeline automatically downloads and caches them locally for offline use on subsequent runs.

### 4. Camera Calibration Parameters
Before running the pipeline, verify that the camera intrinsic matrices match your sensor hardware or simulator stream. Both Task 2 pixel-to-meter scaling and Task 1 vibration compensation rely on these values.

Open `src/object_detection_model.py` and adjust the following matrices in `ObjectDetectionModel.__init__` and `HybridVisualSLAM.set_camera_intrinsics`:
*   `self.K_rgb_4k`: Intrinsic matrix for high-resolution 4K RGB streams.
*   `self.K_rgb_1080p`: Intrinsic matrix for standard 720p/1080p RGB input.
*   `self.K_termal`: Intrinsic matrix for thermal infrared inputs (512x640).

### 5. Configure Environment Variables
Create a `.env` file in the root directory and populate your local credentials. Do not commit this file to the public repository.
```env
AZURE_IOT_CONNECTION_STRING="HostName=<your_hub_name>.azure-devices.net;DeviceId=<your_device_id>;SharedAccessKey=<your_key>"
```

### 6. Execution Pipeline
Ensure your local environment is active before starting the tracking loop:
```bash
python main.py
```
