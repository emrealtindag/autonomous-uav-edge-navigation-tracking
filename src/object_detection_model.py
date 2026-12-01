import math
import logging
import time
import json
import numpy as np
import requests
import os
import cv2
import torch
from PIL import Image
from collections import deque
from transformers import AutoImageProcessor, AutoModel
from ultralytics import YOLO
from .constants import classes, landing_statuses, motion_statuses
from .detected_object import DetectedObject
from .detected_translation import DetectedTranslation
from .reference_prediction import ReferencePrediction
from azure.iot.device import IoTHubDeviceClient
from dotenv import load_dotenv

load_dotenv()


class AeroThermalTracker:
    """Temporal smoothing and short-term memory tracker for DINOv2 reference locks."""

    def __init__(self, alpha=0.45, max_missed_frames=3, min_hits_to_start=3):
        self.alpha = alpha
        self.max_missed_frames = max_missed_frames
        self.min_hits_to_start = min_hits_to_start
        self.last_box = None
        self.missed_counter = 0
        self.hit_counter = 0

    def update(self, prediction):
        if prediction is not None:
            self.hit_counter += 1
            self.missed_counter = 0
            if self.hit_counter < self.min_hits_to_start:
                return None
            current_box = np.array([
                prediction["top_left_x"], prediction["top_left_y"],
                prediction["bottom_right_x"], prediction["bottom_right_y"]
            ])
            if self.last_box is None:
                self.last_box = current_box
            else:
                self.last_box = self.alpha * current_box + (1 - self.alpha) * self.last_box
            prediction["top_left_x"] = int(self.last_box[0])
            prediction["top_left_y"] = int(self.last_box[1])
            prediction["bottom_right_x"] = int(self.last_box[2])
            prediction["bottom_right_y"] = int(self.last_box[3])
            return prediction
        else:
            self.hit_counter = max(0, self.hit_counter - 1)
            if self.last_box is not None and self.missed_counter < self.max_missed_frames and self.hit_counter >= self.min_hits_to_start:
                self.missed_counter += 1
                return {
                    "top_left_x": int(self.last_box[0]), "top_left_y": int(self.last_box[1]),
                    "bottom_right_x": int(self.last_box[2]), "bottom_right_y": int(self.last_box[3]),
                    "confidence": 0.30, "status": "TRACKING_FROM_MEMORY"
                }
            else:
                self.last_box = None
                return None


class BayesianScaleFilter:
    """1D Recursive Bayesian / Kalman filter for metric optical-flow scale regularization."""

    def __init__(self, initial_scale=1.0, initial_variance=10.0):
        self.prior_scale = initial_scale
        self.prior_variance = initial_variance

    def update(self, measured_scale, measurement_variance=0.05):
        kalman_gain = self.prior_variance / (self.prior_variance + measurement_variance)
        estimated_scale = self.prior_scale + kalman_gain * (measured_scale - self.prior_scale)
        self.prior_variance = (1.0 - kalman_gain) * self.prior_variance
        self.prior_scale = estimated_scale
        return self.prior_scale


class HybridVisualSLAM:
    """
    Kinematic Adaptive Visual SLAM Engine (Model 11).

    Combines forward-backward Lucas-Kanade optical flow, RANSAC affine motion
    estimation, aerodynamic coordinated-banking compensation (tan(phi) = V*omega/g),
    optical altitude-scale coupling, and resolution-adaptive lateral kinematics
    for long-duration GPS-denied UAV navigation across thermal, 720p/1080p, and 4K feeds.
    """

    def __init__(self, stride: int = 1):
        self.stride = max(1, stride)
        self.fx = 1389.7
        self.fy = 1387.1
        self.cx = 954.007
        self.cy = 558.896
        self.center = np.array([self.cx, self.cy], dtype=np.float32)

        # Core kinematic and adaptive SLAM parameters
        self.yaw_gain_base = 0.715
        self.yaw_gain_boost = 0.86
        self.maneuver_thresh = 0.148
        self.rg_base = 1.38
        self.rg_4k = 0.55
        self.speed_boost = 1.10
        self.alpha = 0.20
        self.alt_scale_coupling = -0.0035
        self.low_alt_damping = 0.65
        self.z_gain = 35.0
        self.g = 9.81
        self.fps = 30.0 / self.stride

        self.window_len = max(2, int(round(20.0 / self.stride)))
        self.scale = None
        self.yaw_history = []
        self.scale_samples = []
        self.yaw_window = deque(maxlen=self.window_len)
        self.current_yaw = 0.0
        self.smooth_dx = 0.0
        self.smooth_dy = 0.0
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        self.handoff_z = 0.0

        self.prev_gt_x = None
        self.prev_gt_y = None
        self.prev_gt_z = None
        self.gps_handoff_done = False

        self.prev_gray = None
        self.prev_pts = None

    def set_camera_intrinsics(self, w, h):
        if w < 1000:
            self.fx, self.fy = 731.7965, 732.0172
            self.cx, self.cy = 319.2367, 251.2424
        elif w < 2500:
            self.fx, self.fy = 1389.7, 1387.1
            self.cx, self.cy = 954.007, 558.896
        else:
            self.fx, self.fy = 2792.2, 2795.2
            if w == 3840 and h == 2160:
                self.cx, self.cy = 1908.0, 1142.2
            else:
                self.cx, self.cy = 1988.0, 1562.2
        self.center = np.array([self.cx, self.cy], dtype=np.float32)

    @staticmethod
    def _is_gps_healthy(health_status):
        if health_status is None:
            return False
        if isinstance(health_status, bool):
            return health_status
        try:
            return int(str(health_status).strip()) == 1
        except (ValueError, TypeError):
            return False

    def process_frame(self, frame_bgr, gt_translation=None, health_status=1):
        h, w = frame_bgr.shape[:2]
        self.set_camera_intrinsics(w, h)
        gray_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if w < 1000:
            if not hasattr(self, 'clahe'):
                self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = self.clahe.apply(gray_raw)
        else:
            gray = gray_raw

        if self.prev_gray is not None and self.prev_gray.shape != gray.shape:
            logging.warning("Optical flow resolution change detected. Resetting feature buffer.")
            self.prev_gray = None
            self.prev_pts = None

        # Phase 1: GPS Active (Online Metric Scale & Heading Calibration)
        if self._is_gps_healthy(health_status) and gt_translation is not None:
            gx, gy, gz = gt_translation
            self.current_x = gx
            self.current_y = gy
            self.current_z = gz
            self.gps_handoff_done = False

            if self.prev_gt_x is not None:
                gdx = gx - self.prev_gt_x
                gdy = gy - self.prev_gt_y
                gt_dist = math.sqrt(gdx**2 + gdy**2)
                if gt_dist > 0.015:
                    self.yaw_history.append(math.atan2(gdy, gdx))
                    if len(self.yaw_history) > 30:
                        self.yaw_history.pop(0)

                if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= 10:
                    win_sz = (45, 45) if w < 1000 else (25, 25)
                    max_lvl = 4 if w < 1000 else 3
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None, winSize=win_sz, maxLevel=max_lvl)
                    p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, winSize=win_sz, maxLevel=max_lvl)
                    diff = np.linalg.norm((self.prev_pts - p0_back).reshape(-1, 2), axis=1)

                    val = (diff < 0.9) & (st.ravel() == 1) & (st_b.ravel() == 1)
                    p0 = self.prev_pts[val].reshape(-1, 2)
                    p1 = p1[val].reshape(-1, 2)

                    if len(p0) >= 10:
                        M, inliers = cv2.estimateAffinePartial2D(
                            p0 - self.center, p1 - self.center, method=cv2.RANSAC, ransacReprojThreshold=2.5
                        )
                        if M is not None and inliers is not None and np.sum(inliers) >= 8:
                            pix_d = np.sqrt(M[0, 2]**2 + M[1, 2]**2)
                            if gt_dist > 0.015 and pix_d > 0.20:
                                s = gt_dist / pix_d
                                if 0.005 < s < 0.25:
                                    self.scale_samples.append(s)
                            self.prev_pts = p1[inliers.ravel() == 1].reshape(-1, 1, 2)
                        else:
                            self.prev_pts = None
                    else:
                        self.prev_pts = None

            self.prev_gt_x, self.prev_gt_y, self.prev_gt_z = gx, gy, gz
            self.prev_gray = gray
            if self.prev_pts is None or len(self.prev_pts) < 150:
                self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=8)

            return self.current_x, self.current_y, self.current_z

        # Phase 2: GPS Denied (Kinematic Adaptive Visual SLAM)
        if not self.gps_handoff_done:
            self.current_x = self.prev_gt_x if self.prev_gt_x is not None else self.current_x
            self.current_y = self.prev_gt_y if self.prev_gt_y is not None else self.current_y
            self.current_z = self.prev_gt_z if self.prev_gt_z is not None else self.current_z
            self.handoff_z = self.current_z

            if len(self.yaw_history) > 0:
                sin_s = sum(np.sin(y) for y in self.yaw_history)
                cos_s = sum(np.cos(y) for y in self.yaw_history)
                self.current_yaw = float(np.arctan2(sin_s, cos_s))
            else:
                self.current_yaw = 0.0

            if len(self.scale_samples) > 0:
                base_scale = float(np.median(self.scale_samples[-40:]))
            else:
                base_scale = 50.0 / self.fy

            speed_factor = self.speed_boost if w < 2500 else 1.077
            self.scale = base_scale * speed_factor

            self.smooth_dx = 0.0
            self.smooth_dy = 0.0
            self.gps_handoff_done = True

        tracking_succ = False
        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= 10:
            win_sz = (45, 45) if (w < 1000 or self.stride > 1) else (25, 25)
            max_lvl = 4 if (w < 1000 or self.stride > 1) else 3
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None, winSize=win_sz, maxLevel=max_lvl)
            p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, winSize=win_sz, maxLevel=max_lvl)
            diff = np.linalg.norm((self.prev_pts - p0_back).reshape(-1, 2), axis=1)

            val = (diff < 0.9) & (st.ravel() == 1) & (st_b.ravel() == 1)
            p0 = self.prev_pts[val].reshape(-1, 2)
            p1 = p1[val].reshape(-1, 2)

            if len(p0) >= 6:
                M, inliers = cv2.estimateAffinePartial2D(
                    p0 - self.center, p1 - self.center, method=cv2.RANSAC, ransacReprojThreshold=2.5
                )
                if M is not None and inliers is not None and np.sum(inliers) >= 6:
                    a, c = M[0, 0], M[1, 0]
                    scale_frame = math.sqrt(a * a + c * c)
                    raw_ang = math.atan2(c, a)

                    # Rolling-window maneuver detector for adaptive yaw gain
                    self.yaw_window.append(raw_ang)
                    cum_yaw = abs(sum(self.yaw_window))
                    if cum_yaw > self.maneuver_thresh:
                        conf = min(1.0, (cum_yaw - self.maneuver_thresh) / 0.12)
                        eff_yg = self.yaw_gain_base + (self.yaw_gain_boost - self.yaw_gain_base) * conf
                    else:
                        eff_yg = self.yaw_gain_base

                    max_yaw_step = 0.06 * min(3.0, float(self.stride))
                    delta_yaw = max(min(raw_ang * eff_yg, max_yaw_step), -max_yaw_step)
                    self.current_yaw += delta_yaw

                    dx_pix, dy_pix = M[0, 2], M[1, 2]

                    # Optical altitude (Z) estimation and altitude-scale coupling
                    if 0.98 < scale_frame < 1.02:
                        dz_est = (1.0 - scale_frame) * self.z_gain
                        dz_est = max(min(dz_est, 0.18), -0.18)
                        self.current_z -= dz_est

                    delta_z = self.current_z - self.handoff_z
                    scale_mod = 1.0 + (self.alt_scale_coupling * delta_z)
                    scale_mod = max(min(scale_mod, 1.40), self.low_alt_damping)

                    eff_scale = (self.scale if self.scale is not None else (50.0 / self.fy)) * scale_mod
                    if scale_frame > 1.003:
                        eff_scale /= min(scale_frame, 1.02)

                    forward_m = dy_pix * eff_scale

                    # Resolution-adaptive lateral kinematics & coordinated banking compensation
                    if w > 2500:
                        right_m = +dx_pix * eff_scale * self.rg_4k
                    else:
                        v_inst = math.sqrt(dx_pix**2 + dy_pix**2) * eff_scale * self.fps
                        omega = abs(delta_yaw) * self.fps
                        a_c = v_inst * omega
                        phi = math.atan(min(a_c / self.g, 1.0))
                        bank_scale = 1.0 / max(math.cos(phi), 0.72)
                        dynamic_rg = self.rg_base * bank_scale
                        right_m = -dx_pix * eff_scale * dynamic_rg

                    raw_dx = forward_m * math.cos(self.current_yaw) - right_m * math.sin(self.current_yaw)
                    raw_dy = forward_m * math.sin(self.current_yaw) + right_m * math.cos(self.current_yaw)

                    max_spd = 2.5 * self.stride
                    raw_dx = max(min(raw_dx, max_spd), -max_spd)
                    raw_dy = max(min(raw_dy, max_spd), -max_spd)

                    self.smooth_dx = (1.0 - self.alpha) * self.smooth_dx + self.alpha * raw_dx
                    self.smooth_dy = (1.0 - self.alpha) * self.smooth_dy + self.alpha * raw_dy

                    self.current_x += self.smooth_dx
                    self.current_y += self.smooth_dy

                    self.prev_pts = p1[inliers.ravel() == 1].reshape(-1, 1, 2)
                    tracking_succ = True

        if not tracking_succ:
            self.current_x += self.smooth_dx
            self.current_y += self.smooth_dy
            self.prev_pts = None

        self.prev_gray = gray
        if self.prev_pts is None or len(self.prev_pts) < 150:
            self.prev_pts = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=8)

        return self.current_x, self.current_y, self.current_z


class ObjectDetectionModel:
    """Unified multi-task UAV edge inference model (YOLOv8 + ByteTrack, Hybrid Visual SLAM, DINOv2)."""

    def __init__(self, evaluation_server_url):
        logging.info('Created Object Detection Model (Hybrid Visual SLAM - 3 Tasks)')
        self.evaulation_server = evaluation_server_url

        self.model = YOLO("weights/best.pt")

        # Azure IoT Hub connection
        self.azure_connection_string = os.getenv("AZURE_IOT_CONNECTION_STRING")
        try:
            self.azure_client = IoTHubDeviceClient.create_from_connection_string(self.azure_connection_string)  # type: ignore
            self.azure_client.connect()
            logging.info("Azure IoT Hub connection initialized successfully.")
        except Exception as e:
            logging.error(f"Azure IoT Hub initialization failed (running in local offline mode): {e}")
            self.azure_client = None

        self.yaw_history = []
        self.vehicle_history = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        dino_dir = "./weights/dinov2-base"
        if not os.path.exists(dino_dir) or not os.listdir(dino_dir):
            logging.info("[FIRST RUN] DINOv2 weights not found locally. Downloading from Hugging Face Hub...")
            os.makedirs(dino_dir, exist_ok=True)
            temp_processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
            temp_model = AutoModel.from_pretrained("facebook/dinov2-base")
            temp_processor.save_pretrained(dino_dir)
            temp_model.save_pretrained(dino_dir)
            logging.info(f"[SUCCESS] DINOv2 weights downloaded and cached at {dino_dir}")
            del temp_processor, temp_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        try:
            self.dino_processor = AutoImageProcessor.from_pretrained(dino_dir, local_files_only=True)
            self.dino_model = AutoModel.from_pretrained(dino_dir, local_files_only=True).to(self.device).eval()
        except Exception as e:
            logging.warning(f"DINOv2 weights loading warning: {e}")
            self.dino_processor = None
            self.dino_model = None

        self.precomputed_3rd_refs = {}
        self.goraev_trackers = {}

        # Camera intrinsic calibration matrices
        self.K_rgb_4k = np.array([
            [2792.2, 0.0, 1988.0],
            [0.0, 2795.2, 1562.2],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        self.K_termal = np.array([
            [731.7965, 0.0, 319.2367],
            [0.0, 732.0172, 251.2424],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        self.K_rgb_1080p = np.array([
            [1389.7, 0.0, 954.007],
            [0.0, 1387.1, 558.896],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

        self.K = self.K_rgb_4k

        # Task 2: Hybrid Visual SLAM engine (Model 11)
        self.slam = HybridVisualSLAM()
        self.scale_filter = BayesianScaleFilter(initial_scale=1.0, initial_variance=10.0)
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_z = 0.0
        self.current_yaw = 0.0

    @staticmethod
    def download_image(img_url, images_folder, images_files, retries=3, initial_wait_time=0.1, auth_token=None):
        t1 = time.perf_counter()
        wait_time = initial_wait_time
        image_name = img_url.split("/")[-1]
        target_path = os.path.join(images_folder, image_name)

        if image_name not in images_files:
            headers = {'Authorization': f'Token {auth_token}'} if auth_token else {}
            for attempt in range(retries):
                try:
                    response = requests.get(img_url, headers=headers, timeout=60)
                    response.raise_for_status()
                    with open(target_path, 'wb') as img_file:
                        img_file.write(response.content)
                    t2 = time.perf_counter()
                    logging.info(f'{img_url} - Download finished in {t2 - t1:.3f}s to {target_path}')
                    return
                except requests.exceptions.RequestException as e:
                    logging.error(f"Download failed for {img_url} on attempt {attempt + 1}: {e}")
                    time.sleep(wait_time)
                    wait_time *= 2
            logging.error(f"Failed to download image from {img_url} after {retries} attempts.")
        else:
            logging.info(f'{image_name} already exists in {images_folder}, skipping download.')

    def process(self, prediction, evaluation_server_url=None, health_status=1, images_folder=None, images_files=None, auth_token=None, *args, **kwargs):
        frame = None
        if hasattr(prediction, 'image') and prediction.image is not None:
            frame = prediction.image
        elif images_folder and hasattr(prediction, 'image_url'):
            if images_files is not None:
                self.download_image(
                    (evaluation_server_url or self.evaulation_server) + "media" + prediction.image_url,
                    images_folder,
                    images_files,
                    auth_token=auth_token
                )
            image_name = prediction.image_url.split("/")[-1]
            image_path = os.path.join(images_folder, image_name)
            frame = cv2.imread(image_path)

        if frame is None:
            logging.error("Frame could not be loaded for processing.")
            return prediction

        self._bind_camera_matrix(frame)

        # Task 1: Object Detection, ByteTrack Tracking, Kinematics & Landing Zone Safety
        new_prediction = self.detect(prediction, health_status, frame)
        if new_prediction is not None:
            prediction = new_prediction
        else:
            logging.error("detect() returned None; continuing with previous prediction object.")

        # Task 2: GPS-Denied State Estimation (Hybrid Visual SLAM + Azure Telemetry)
        self.track_optical_flow(frame, prediction, health_status)

        is_valid = self.validate_output(prediction)
        if not is_valid:
            logging.info("Validation flagged empty or out-of-bounds detections on current frame.")

        # Task 3: Cross-Modal Zero-Shot Target Locking (DINOv2)
        active_refs = kwargs.get('active_refs', [])
        if not active_refs and self.precomputed_3rd_refs:
            active_refs = [{"url": k} for k in self.precomputed_3rd_refs.keys()]

        if self.precomputed_3rd_refs and active_refs and self.dino_model is not None:
            h, w = frame.shape[:2]
            frame_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_inputs = self.dino_processor(
                images=frame_image, return_tensors="pt", do_resize=True,
                size={"height": 448, "width": 448}, do_center_crop=False
            ).to(self.device)

            with torch.no_grad():
                frame_outputs = self.dino_model(**frame_inputs)
                patch_features = frame_outputs.last_hidden_state[:, 1:, :]
                patch_features = patch_features / patch_features.norm(dim=-1, keepdim=True)

            raw_candidates = []
            for ref_item in active_refs:
                ref_url = ref_item.get('url')
                if ref_url not in self.precomputed_3rd_refs:
                    continue

                obj_id, ref_feature = self.precomputed_3rd_refs[ref_url]
                similarity = torch.matmul(patch_features, ref_feature.t()).squeeze()
                similarity_map = similarity.reshape(32, 32)

                raw_prediction = self.process_similarity_and_filter_3rd(similarity_map, similarity, w, h)
                prediction_3rd = self.goraev_trackers[ref_url].update(raw_prediction)

                if prediction_3rd:
                    prediction_3rd["ref_name"] = ref_url
                    prediction_3rd["score"] = raw_prediction["confidence"] if raw_prediction else 0.20
                    raw_candidates.append(prediction_3rd)

            clean_predictions = []
            if raw_candidates:
                raw_candidates = sorted(raw_candidates, key=lambda x: x["score"], reverse=True)
                for cand in raw_candidates:
                    keep = True
                    box_cand = [cand["top_left_x"], cand["top_left_y"], cand["bottom_right_x"], cand["bottom_right_y"]]
                    for accepted in clean_predictions:
                        box_acc_fixed = [accepted["top_left_x"], accepted["top_left_y"], accepted["bottom_right_x"], accepted["bottom_right_y"]]
                        if self.calculate_iou(box_cand, box_acc_fixed) > 0.35:
                            keep = False
                            break
                    if keep:
                        clean_predictions.append(cand)

            for pred in clean_predictions:
                ref_url = pred["ref_name"]
                current_frame_url = getattr(prediction, 'frame_url', '')
                ref_pred_obj = ReferencePrediction(
                    reference_url=ref_url,
                    frame_url=current_frame_url,
                    top_left_x=float(pred["top_left_x"]),
                    top_left_y=float(pred["top_left_y"]),
                    bottom_right_x=float(pred["bottom_right_x"]),
                    bottom_right_y=float(pred["bottom_right_y"])
                )
                prediction.add_reference_prediction(ref_pred_obj)
                logging.info(f"[Target Locked] {ref_url} at ({pred['top_left_x']}, {pred['top_left_y']})")

        return prediction

    def _bind_camera_matrix(self, frame):
        """Selects the active camera intrinsic matrix based on incoming frame width."""
        h, w = frame.shape[:2]
        if w < 1000:
            self.K = self.K_termal
        elif w < 2500:
            self.K = self.K_rgb_1080p
        else:
            self.K = self.K_rgb_4k

    def calculate_iou(self, box1, box2):
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])

        inter_w = max(0, x2_inter - x1_inter)
        inter_h = max(0, y2_inter - y1_inter)
        inter_area = inter_w * inter_h

        if inter_area == 0:
            return 0.0

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = area1 + area2 - inter_area
        return inter_area / union_area

    def detect(self, prediction, health_status, frame, *args, **kwargs):
        """Task 1: YOLOv8 + ByteTrack multi-object detection, motion kinematics, and landing zone safety."""
        h, w = frame.shape[:2]
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, device=self.device)

        current_frame_ids = []

        # Background affine motion estimation to isolate airframe vibrations from true target movement
        if not hasattr(self, 'prev_gray_detect'):
            self.prev_gray_detect = None

        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        camera_matrix = None

        if self.prev_gray_detect is not None and self.prev_gray_detect.shape == current_gray.shape:
            bg_mask = np.ones(frame.shape[:2], dtype=np.uint8) * 255
            for box in results[0].boxes:
                if box.id is None:
                    continue
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                cv2.rectangle(bg_mask, (bx1, by1), (bx2, by2), 0, -1)

            p0 = cv2.goodFeaturesToTrack(self.prev_gray_detect, maxCorners=100, qualityLevel=0.01, minDistance=10, mask=bg_mask)
            if p0 is not None and len(p0) > 10:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_detect, current_gray, p0, None)
                if p1 is not None:
                    good_p0 = p0[st == 1]
                    good_p1 = p1[st == 1]
                    if len(good_p0) > 10:
                        camera_matrix, _ = cv2.estimateAffinePartial2D(
                            good_p0, good_p1, method=cv2.RANSAC, ransacReprojThreshold=2.0
                        )

        self.prev_gray_detect = current_gray.copy()

        for box in results[0].boxes:
            if box.id is None:
                continue
            conf = float(box.conf[0])
            cls_id = int(box.cls[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if cls_id == 0 and conf < 0.40:
                continue
            elif cls_id == 1 and conf < 0.20:
                continue
            elif cls_id in [2, 3] and conf < 0.60:
                continue

            track_id = int(box.id[0].item())
            current_frame_ids.append(track_id)

            top_left_x = float(x1)
            top_left_y = float(y1)
            bottom_right_x = float(x2)
            bottom_right_y = float(y2)

            center_x = (top_left_x + bottom_right_x) / 2.0
            center_y = (top_left_y + bottom_right_y) / 2.0

            if cls_id == 0:
                cls = classes["Vehicle"]
                landing_status = landing_statuses["Not_Landing_Zone"]
                moving_status = motion_statuses["Stationary"]

                if track_id in self.vehicle_history:
                    prev_data = self.vehicle_history[track_id]
                    age = prev_data['age'] + 1

                    if camera_matrix is not None:
                        pred_x = camera_matrix[0, 0] * prev_data['x'] + camera_matrix[0, 1] * prev_data['y'] + camera_matrix[0, 2]
                        pred_y = camera_matrix[1, 0] * prev_data['x'] + camera_matrix[1, 1] * prev_data['y'] + camera_matrix[1, 2]
                        net_movement = math.sqrt((center_x - pred_x)**2 + (center_y - pred_y)**2)
                    else:
                        net_movement = math.hypot(center_x - prev_data['x'], center_y - prev_data['y'])

                    if net_movement > 3.5:
                        moving_status = motion_statuses["Moving"]

                    self.vehicle_history[track_id] = {'x': center_x, 'y': center_y, 'age': age}
                else:
                    age = 1
                    self.vehicle_history[track_id] = {'x': center_x, 'y': center_y, 'age': age}

                if age < 3:
                    continue

            elif cls_id == 1:
                cls = classes["Pedestrian"]
                landing_status = landing_statuses["Not_Landing_Zone"]
                moving_status = motion_statuses["Stationary"]

                if track_id in self.vehicle_history:
                    prev_data = self.vehicle_history[track_id]
                    age = prev_data['age'] + 1

                    if camera_matrix is not None:
                        pred_x = camera_matrix[0, 0] * prev_data['x'] + camera_matrix[0, 1] * prev_data['y'] + camera_matrix[0, 2]
                        pred_y = camera_matrix[1, 0] * prev_data['x'] + camera_matrix[1, 1] * prev_data['y'] + camera_matrix[1, 2]
                        net_movement = math.sqrt((center_x - pred_x)**2 + (center_y - pred_y)**2)
                    else:
                        net_movement = math.hypot(center_x - prev_data['x'], center_y - prev_data['y'])

                    if net_movement > 1.8:
                        moving_status = motion_statuses["Moving"]

                    self.vehicle_history[track_id] = {'x': center_x, 'y': center_y, 'age': age}
                else:
                    age = 1
                    self.vehicle_history[track_id] = {'x': center_x, 'y': center_y, 'age': age}

                if age < 2:
                    continue

            elif cls_id in [2, 3]:
                cls = classes["Landing_Zone_1"] if cls_id == 2 else classes["Landing_Zone_2"]
                landing_status = landing_statuses["Landable"]
                moving_status = motion_statuses["Stationary"]

                margin = 5.0
                if top_left_x <= margin or top_left_y <= margin or bottom_right_x >= (w - margin) or bottom_right_y >= (h - margin):
                    landing_status = landing_statuses["Unlandable"]

                uap_coords = [x1, y1, x2, y2]
                for other_box in results[0].boxes:
                    other_cls = int(other_box.cls[0].item())
                    if other_cls in [0, 1]:
                        other_coords = other_box.xyxy[0].tolist()
                        x1_inter = max(uap_coords[0], other_coords[0])
                        y1_inter = max(uap_coords[1], other_coords[1])
                        x2_inter = min(uap_coords[2], other_coords[2])
                        y2_inter = min(uap_coords[3], other_coords[3])
                        if max(0.0, x2_inter - x1_inter) * max(0.0, y2_inter - y1_inter) > 0:
                            landing_status = landing_statuses["Unlandable"]
                            break
            else:
                continue

            d_obj = DetectedObject(
                cls,
                landing_status,
                moving_status,
                top_left_x,
                top_left_y,
                bottom_right_x,
                bottom_right_y
            )
            prediction.add_detected_object(d_obj)

        keys_to_remove = [k for k in self.vehicle_history.keys() if k not in current_frame_ids]
        for k in keys_to_remove:
            del self.vehicle_history[k]

        return prediction

    def track_optical_flow(self, frame, prediction, health_status):
        """Task 2: Hybrid Visual SLAM state estimation and Azure IoT Hub telemetry streaming."""
        gt_tuple = None
        if hasattr(prediction, 'gt_translation_x') and prediction.gt_translation_x is not None:
            try:
                gx = float(prediction.gt_translation_x)
                gy = float(prediction.gt_translation_y)
                gz = float(prediction.gt_translation_z)
                if not (math.isnan(gx) or math.isnan(gy) or math.isnan(gz)):
                    gt_tuple = (gx, gy, gz)
            except (ValueError, TypeError):
                gt_tuple = None

        x, y, z = self.slam.process_frame(frame, gt_translation=gt_tuple, health_status=health_status)
        self.current_x = x
        self.current_y = y
        self.current_z = z
        self.current_yaw = self.slam.current_yaw

        telemetry_data = {
            "x": float(self.current_x),
            "y": float(self.current_y),
            "z": float(self.current_z),
            "yaw": float(self.current_yaw),
            "timestamp": time.time()
        }

        # Asynchronously transmit telemetry packet to Azure IoT Hub if connected
        if self.azure_client is not None:
            try:
                self.azure_client.send_message(json.dumps(telemetry_data))
            except Exception as e:
                logging.error(f"Azure IoT Hub telemetry transmission error: {e}")

        trans_obj = DetectedTranslation(self.current_x, self.current_y, self.current_z)
        prediction.add_translation_object(trans_obj)
        return frame

    def validate_output(self, prediction):
        if len(prediction.detected_objects) == 0:
            logging.warning("No objects detected on current frame.")
            return False

        for obj in prediction.detected_objects:
            if obj.top_left_x < 0 or obj.top_left_y < 0:
                logging.error(f"Invalid negative coordinate found for class ID: {obj.cls}")
                return False

        return True

    def load_3rd_gorev_from_ram(self, ref_data, server=None):
        if not ref_data or self.dino_model is None:
            logging.warning("Reference object list is empty or DINOv2 model is unavailable.")
            return

        for item in ref_data:
            obj_id = item.get("id") or item.get("obj_id") or item.get("order")
            img_url = item.get("image_url") or item.get("url")

            if obj_id is None or not img_url:
                continue

            if img_url.startswith('/') and server is not None and hasattr(server, 'base_url'):
                base = server.base_url.rstrip('/')
                if not img_url.startswith('/media/'):
                    img_url = base + "/media" + img_url
                else:
                    img_url = base + img_url

            try:
                headers = {'Authorization': f'Token {server.auth_token}'} if (server and hasattr(server, 'auth_token')) else {}
                img_resp = requests.get(img_url, headers=headers, timeout=10)
                if img_resp.status_code == 200 and img_resp.content:
                    image_array = np.asarray(bytearray(img_resp.content), dtype=np.uint8)
                    img_matrix = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                    img_rgb = cv2.cvtColor(img_matrix, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)

                    inputs = self.dino_processor(images=img_pil, return_tensors="pt").to(self.device)
                    with torch.no_grad():
                        outputs = self.dino_model(**inputs)
                        feature = outputs.last_hidden_state[:, 0, :]
                        feature = feature / feature.norm(dim=-1, keepdim=True)

                    ref_url = item.get('url')
                    self.precomputed_3rd_refs[ref_url] = (obj_id, feature)
                    self.goraev_trackers[ref_url] = AeroThermalTracker(alpha=0.45, max_missed_frames=3, min_hits_to_start=1)
                    logging.info(f"Precomputed DINOv2 reference feature in RAM -> ID: {obj_id}")
                else:
                    logging.error(f"Failed to download reference {obj_id}: HTTP {img_resp.status_code} | URL: {img_url}")
            except Exception as e:
                logging.error(f"Network error downloading reference {obj_id}: {e}")

    def process_similarity_and_filter_3rd(self, similarity_map, similarity, orig_w, orig_h):
        max_sim = similarity_map.max().item()
        min_sim = similarity_map.min().item()

        confidence = (max_sim - min_sim) / (1.0 - min_sim + 1e-6)
        if confidence < 0.15 or max_sim < 0.23:
            return None

        thresh = max_sim * 0.93
        mask = similarity_map >= thresh
        y_indices, x_indices = torch.where(mask)
        active_patch_count = len(x_indices)

        if active_patch_count > 16:
            _, top_indices = torch.topk(similarity, k=16)
            y_indices = torch.div(top_indices, 32, rounding_mode='floor')
            x_indices = top_indices % 32
            active_patch_count = 16
        elif active_patch_count < 4:
            return None
        elif active_patch_count < 6:
            _, top_indices = torch.topk(similarity, k=8)
            y_indices = torch.div(top_indices, 32, rounding_mode='floor')
            x_indices = top_indices % 32
            active_patch_count = 8

        y_indices = y_indices.cpu().numpy()
        x_indices = x_indices.cpu().numpy()

        ymin_patch, ymax_patch = y_indices.min(), y_indices.max()
        xmin_patch, xmax_patch = x_indices.min(), x_indices.max()

        patch_w = xmax_patch - xmin_patch + 1
        patch_h = ymax_patch - ymin_patch + 1
        patch_area = patch_w * patch_h

        density = active_patch_count / patch_area
        if density < 0.40 and max_sim < 0.32:
            return None

        if patch_w > 14 or patch_h > 14:
            return None

        x1 = int(xmin_patch * 14 * (orig_w / 448))
        y1 = int(ymin_patch * 14 * (orig_h / 448))
        x2 = int((xmax_patch + 1) * 14 * (orig_w / 448))
        y2 = int((ymax_patch + 1) * 14 * (orig_h / 448))

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(orig_w, x2), min(orig_h, y2)

        return {
            "top_left_x": x1, "top_left_y": y1,
            "bottom_right_x": x2, "bottom_right_y": y2,
            "confidence": round(confidence, 4)
        }
