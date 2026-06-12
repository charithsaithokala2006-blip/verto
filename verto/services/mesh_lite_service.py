import os
import time
import logging
import re
import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp

from services.silhouette_service import SilhouetteService
from services.smplx_builder import build_smplx_mesh
from utils.keypoint_utils import filter_low_confidence_keypoints, impute_missing_keypoints, scale_keypoints
from utils.image_utils import decode_base64_image

logger = logging.getLogger(__name__)

# Constants
ONNX_MODEL_NAME = "mobilenetv3_small_keypoints.onnx"
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, ONNX_MODEL_NAME)

# In-memory cache
avatar_cache = {}

def clip_value(val: float, low: float, high: float) -> float:
    return float(min(max(val, low), high))

class MeshLiteService:
    def __init__(self):
        self.session = None
        self.use_onnx = False
        self.silhouette_service = SilhouetteService()
        
        # Explicitly disable CUDA usage for zero GPU usage
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        
        # Attempt to load the ONNX model if present
        if os.path.exists(ONNX_MODEL_PATH):
            try:
                self.session = ort.InferenceSession(
                    ONNX_MODEL_PATH, 
                    providers=['CPUExecutionProvider']
                )
                self.use_onnx = True
                logger.info(f"Loaded MobileNetV3-Small keypoints ONNX model from {ONNX_MODEL_PATH}")
            except Exception as e:
                logger.warning(f"Failed to load ONNX model, falling back to MediaPipe: {str(e)}")
        else:
            logger.info(f"ONNX model not found at {ONNX_MODEL_PATH}. Using MediaPipe Pose fallback.")
            
        # Initialize MediaPipe Pose
        try:
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=True, 
                model_complexity=1, 
                min_detection_confidence=0.5
            )
            logger.info("Initialized MediaPipe Pose fallback.")
        except Exception as e:
            logger.error(f"Failed to initialize MediaPipe Pose: {str(e)}")
            self.pose = None

        # Hardcoded 10x5 A_beta linear regression matrix mapping limb ratios to 10-dimensional SMPL-X beta
        # Features: [shoulder_width/hip_width, inseam/total_height, torso_height/total_height, shoulder_width/total_height, hip_width/total_height]
        self.A_beta = np.array([
            [ 1.85, -2.10,  0.45,  3.20, -1.15], 
            [-0.40,  2.85, -1.35, -2.10,  3.90], 
            [ 0.95,  0.40, -1.85,  1.40, -1.35], 
            [-0.15, -0.75,  1.10,  0.35,  0.55], 
            [ 0.45,  0.45, -0.40, -0.40,  0.75], 
            [-0.25,  0.08,  0.35,  0.18, -0.18], 
            [ 0.08, -0.18,  0.08,  0.45, -0.28], 
            [-0.08,  0.28, -0.18, -0.08,  0.18], 
            [ 0.00,  0.08,  0.08, -0.18,  0.08], 
            [ 0.18, -0.08,  0.00,  0.08, -0.08]  
        ], dtype=np.float32)

    def _sanitize_user_id(self, user_id: str) -> str:
        """Sanitizes user_id to prevent path traversal vulnerability."""
        sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '', user_id)
        if not sanitized:
            raise ValueError("Invalid user_id")
        return sanitized[:64]

    def _onnx_extract_keypoints(self, image: np.ndarray) -> np.ndarray:
        if self.session is None:
            raise ValueError("ONNX session not initialized.")
            
        input_meta = self.session.get_inputs()[0]
        input_name = input_meta.name
        input_shape = input_meta.shape
        
        # Standard input shapes: BCHW or BHWC
        batch, channels, height, width = 1, 3, 256, 256
        channels_first = True
        if len(input_shape) == 4:
            if input_shape[1] in [1, 3]:
                channels = input_shape[1]
                height = input_shape[2]
                width = input_shape[3]
            else:
                height = input_shape[1]
                width = input_shape[2]
                channels = input_shape[3]
                channels_first = False
                
        # Preprocess image
        img_resized = cv2.resize(image, (width, height))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_data = img_rgb.astype(np.float32) / 255.0
        
        if channels_first:
            img_data = np.transpose(img_data, (2, 0, 1))
        img_data = np.expand_dims(img_data, axis=0)
        
        # Run model
        outputs = self.session.run(None, {input_name: img_data})
        output_data = outputs[0][0] # Remove batch dimension
        
        h_orig, w_orig, _ = image.shape
        kp = np.zeros((17, 3), dtype=np.float32)  # X, Y, confidence
        
        # Parse output shape
        if len(output_data.shape) == 3 and output_data.shape[0] == 17:
            num_kps, out_h, out_w = output_data.shape
            for i in range(17):
                heatmap = output_data[i]
                _, max_val, _, max_loc = cv2.minMaxLoc(heatmap)
                kp[i] = [(max_loc[0] / out_w) * w_orig, (max_loc[1] / out_h) * h_orig, float(max_val)]
        elif len(output_data.shape) == 1 or (len(output_data.shape) == 2 and output_data.shape[0] == 1):
            flat_out = output_data.flatten()
            if len(flat_out) >= 34:
                for i in range(17):
                    kp[i] = [flat_out[i * 2] * w_orig, flat_out[i * 2 + 1] * h_orig, 1.0]
            else:
                raise ValueError(f"ONNX output shape is flat but has length {len(flat_out)}")
        else:
            raise ValueError(f"Unsupported ONNX output format with shape {output_data.shape}")
            
        return kp

    def _mediapipe_extract_keypoints(self, image: np.ndarray) -> np.ndarray:
        if self.pose is None:
            raise ValueError("MediaPipe Pose estimator is not initialized.")
            
        h, w, _ = image.shape
        rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_img)
        
        if not results.pose_landmarks:
            raise ValueError("No person/pose detected in the image.")
            
        landmarks = results.pose_landmarks.landmark
        kp = np.zeros((17, 3), dtype=np.float32)  # X, Y, confidence
        
        # Map MediaPipe landmarks to COCO 17 keypoint indices
        mapping = {
            0: 0,   # nose
            2: 1,   # left eye
            5: 2,   # right eye
            7: 3,   # left ear
            8: 4,   # right ear
            11: 5,  # left shoulder
            12: 6,  # right shoulder
            13: 7,  # left elbow
            14: 8,  # right elbow
            15: 9,  # left wrist
            16: 10, # right wrist
            23: 11, # left hip
            24: 12, # right hip
            25: 13, # left knee
            26: 14, # right knee
            27: 15, # left ankle
            28: 16  # right ankle
        }
        
        for mp_idx, coco_idx in mapping.items():
            landmark = landmarks[mp_idx]
            kp[coco_idx] = [landmark.x * w, landmark.y * h, landmark.visibility]
            
        return kp

    def _compute_body_ratios(self, keypoints, img_h, img_w):
        kp = keypoints

        def y(idx): return kp[idx][1] / img_h  # normalized 0-1
        def x(idx): return kp[idx][0] / img_w  # normalized 0-1
        def c(idx): return kp[idx][2] if len(kp[idx]) > 2 else 1.0
        def dist(a, b):
            return ((x(a)-x(b))**2 + (y(a)-y(b))**2) ** 0.5

        MIN_CONF = 0.35

        # Person height: nose(0) to ankle midpoint(15,16)
        if c(0) > MIN_CONF and c(15) > MIN_CONF and c(16) > MIN_CONF:
            top_y    = y(0)
            ankle_y  = (y(15) + y(16)) / 2
            person_h = abs(ankle_y - top_y)  # fraction of image height
        else:
            person_h = 0.72  # fallback

        # Calibration: person filling 72% of frame ≈ 175cm
        estimated_height_cm = (person_h / 0.72) * 175.0
        estimated_height_cm = max(150.0, min(200.0, estimated_height_cm))
        self._estimated_height_cm = estimated_height_cm

        # Shoulder width
        sw = dist(5, 6) if c(5) > MIN_CONF and c(6) > MIN_CONF else 0.18
        # Hip width
        hw = dist(11, 12) if c(11) > MIN_CONF and c(12) > MIN_CONF else 0.16
        # Torso height (shoulder mid to hip mid)
        if c(5)>MIN_CONF and c(6)>MIN_CONF and c(11)>MIN_CONF and c(12)>MIN_CONF:
            th = abs((y(5)+y(6))/2 - (y(11)+y(12))/2)
        else:
            th = 0.20
        # Inseam: hip mid to ankle mid (NOT knee to hip)
        if c(11)>MIN_CONF and c(12)>MIN_CONF and c(15)>MIN_CONF and c(16)>MIN_CONF:
            ins = abs((y(11)+y(12))/2 - (y(15)+y(16))/2)
        else:
            ins = 0.35

        h = person_h if person_h > 0.1 else 0.72

        return [sw/max(hw,0.01), ins/h, th/h, sw/h, hw/h]

    def _ratios_to_measurements(self, beta, height_cm):
        h = height_cm
        return {
            'stature_height_cm':  round(h, 1),
            'shoulder_width_cm':  round(h * 0.259 + beta[1]*0.5, 1),
            'torso_height_cm':    round(h * 0.298 + beta[2]*0.5, 1),
            'leg_inseam_cm':      round(h * 0.470 + beta[0]*0.5, 1),
        }

    def _fit_shape(self, kp: np.ndarray, img_h: int, img_w: int) -> tuple:
        """Fits a 10-dimensional beta body shape vector using keypoint limb ratios."""
        ratios = self._compute_body_ratios(kp, img_h, img_w)
        ratios_np = np.array(ratios, dtype=np.float32)
        beta = self.A_beta @ ratios_np
        
        # Calculate pixel dimensions for silhouette refinement
        def dist_pixels(p1, p2):
            return np.linalg.norm(p1[:2] - p2[:2])
            
        def avg_y_pixels(p1, p2):
            return (p1[1] + p2[1]) / 2.0
            
        shoulder_width = dist_pixels(kp[5], kp[6])
        total_height = avg_y_pixels(kp[15], kp[16]) - avg_y_pixels(kp[5], kp[6])
        
        return beta, ratios_np, total_height, shoulder_width

    def reconstruct_avatar(self, image: str | np.ndarray, user_id: str, static_dir: str) -> dict:
        start_time = time.time()
        
        # 1. Sanitize user_id
        sanitized_user_id = self._sanitize_user_id(user_id)
        
        # Return cached result if user exists
        if sanitized_user_id in avatar_cache:
            cached_data = avatar_cache[sanitized_user_id].copy()
            cached_data["cached"] = True
            return cached_data
            
        # 2. Decode image if it's base64 string
        if isinstance(image, str):
            image_bgr = decode_base64_image(image)
        else:
            image_bgr = image
            
        # 3. Downscale for processing (max 512px on longest side)
        img_small, scale = self.silhouette_service._downscale_for_processing(image_bgr, 512)
        
        # Stage 1: Keypoint extraction (on downscaled image)
        if self.use_onnx:
            try:
                kp_small = self._onnx_extract_keypoints(img_small)
            except Exception as e:
                logger.warning(f"ONNX extraction failed: {str(e)}. Falling back to MediaPipe.")
                kp_small = self._mediapipe_extract_keypoints(img_small)
        else:
            kp_small = self._mediapipe_extract_keypoints(img_small)
            
        # 4. Confidence filtering on keypoints
        kp_small_list = kp_small.tolist() if hasattr(kp_small, "tolist") else kp_small
        kp_filtered_small = filter_low_confidence_keypoints(kp_small_list, 0.3)
        
        # 5. Impute missing keypoints
        kp_imputed_small = impute_missing_keypoints(kp_filtered_small)
        
        # 6. Scale keypoints back to original coordinate system for _fit_shape
        kp_orig = scale_keypoints(kp_imputed_small, 1.0 / scale)
        
        # Stage 2: Shape fitting (in original coordinates)
        img_h, img_w = image_bgr.shape[:2]
        beta, ratios, total_height_orig, shoulder_width_orig = self._fit_shape(kp_orig, img_h, img_w)
        
        measurements = self._ratios_to_measurements(beta, self._estimated_height_cm)
        
        # Calculate downscaled dimensions for silhouette refinement
        total_height_small = total_height_orig * scale
        shoulder_width_small = shoulder_width_orig * scale
        
        # Stage 3: Silhouette refinement (on downscaled image)
        iou_score, best_params_small = self.silhouette_service.refine_silhouette(
            img_small, kp_imputed_small, total_height_small, shoulder_width_small
        )
        
        # Scale best_params back to original coordinates
        cx_small, cy_small, rx_small, ry_small, theta = best_params_small
        best_params_orig = (cx_small / scale, cy_small / scale, rx_small / scale, ry_small / scale, theta)
        
        # Save SMPL-X or Fallback GLB
        avatar_glb_url = build_smplx_mesh(beta, sanitized_user_id, static_dir)
        
        processing_time_ms = int((time.time() - start_time) * 1000)
        
        result = {
            "user_id": sanitized_user_id,
            "beta": [float(b) for b in beta],
            "avatar_glb_url": avatar_glb_url,
            "iou_score": float(iou_score),
            "processing_time_ms": processing_time_ms,
            "cached": False,
            "measurements": measurements
        }
        
        # Save to cache
        avatar_cache[sanitized_user_id] = result
        
        return result

    def get_cached_avatar(self, user_id: str) -> dict | None:
        sanitized_user_id = self._sanitize_user_id(user_id)
        if sanitized_user_id in avatar_cache:
            res = avatar_cache[sanitized_user_id].copy()
            res["cached"] = True
            return res
        return None

    def delete_cached_avatar(self, user_id: str, static_dir: str) -> bool:
        sanitized_user_id = self._sanitize_user_id(user_id)
        existed = sanitized_user_id in avatar_cache
        if existed:
            del avatar_cache[sanitized_user_id]
        
        glb_path = os.path.join(static_dir, "meshes", f"{sanitized_user_id}.glb")
        if os.path.exists(glb_path):
            try:
                os.remove(glb_path)
            except Exception as e:
                logger.error(f"Failed to delete GLB file at {glb_path}: {str(e)}")
                
        return existed
