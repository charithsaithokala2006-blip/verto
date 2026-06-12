import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

class SilhouetteService:
    def _downscale_for_processing(self, image: np.ndarray, max_dim: int = 512):
        """Downscales the image to a maximum dimension of max_dim on the longest side.
        
        Returns the downscaled image and the scaling factor.
        """
        h, w = image.shape[:2]
        scale = max_dim / max(h, w)
        if scale >= 1.0:
            return image, 1.0
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA), scale

    def _safe_grabcut_rect(self, keypoints, img_h, img_w):
        """Computes a bounding box from keypoints ensuring a minimum background border of 10%
        on all sides. This guarantees that GrabCut has background pixels to initialize and train its GMM.
        """
        valid_kps = [(kp[0], kp[1]) for kp in keypoints if kp[2] > 0.3]
        if not valid_kps:
            # Safe default fallback if no valid keypoints are visible
            return (int(img_w * 0.1), int(img_h * 0.1), int(img_w * 0.8), int(img_h * 0.8))
            
        xs = [p[0] for p in valid_kps]
        ys = [p[1] for p in valid_kps]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # Initial bounding box padding
        pad_x = int(img_w * 0.05)
        pad_y = int(img_h * 0.05)
        
        gx = x_min - pad_x
        gy = y_min - pad_y
        gw = (x_max - x_min) + 2 * pad_x
        gh = (y_max - y_min) + 2 * pad_y
        
        # Enforce minimum background border of 10% on each side
        border_x = max(int(img_w * 0.10), 20)
        border_y = max(int(img_h * 0.10), 20)
        
        # Clamp coordinates to ensure a border of at least 10% on all sides
        gx = int(max(border_x, gx))
        gy = int(max(border_y, gy))
        
        # Ensure it doesn't extend past the right/bottom borders
        gx = min(gx, img_w - border_x - 20)
        gy = min(gy, img_h - border_y - 20)
        
        gw = int(max(20, min(img_w - border_x - gx, gw)))
        gh = int(max(20, min(img_h - border_y - gy, gh)))
        
        return (gx, gy, gw, gh)

    def refine_silhouette(self, image_small: np.ndarray, kp_small: np.ndarray, total_height_small: float, shoulder_width_small: float) -> tuple:
        """Runs GrabCut and the IoU optimization loop on a downscaled image to estimate shape parameters."""
        h, w = image_small.shape[:2]
        
        # 1. Bounding box computation from keypoints for GrabCut
        gx, gy, gw, gh = self._safe_grabcut_rect(kp_small, h, w)
        
        # 2. GrabCut execution
        mask = np.zeros((h, w), dtype=np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        rect = (gx, gy, gw, gh)
        
        try:
            cv2.grabCut(image_small, mask, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
            silhouette = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
            
            # Simple contour detection to isolate primary person
            contours, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            silhouette_refined = np.zeros_like(silhouette)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                cv2.drawContours(silhouette_refined, [largest_contour], -1, 1, thickness=-1)
            else:
                silhouette_refined = silhouette
        except Exception as e:
            logger.warning(f"GrabCut failed, using bounding box mask fallback: {str(e)}")
            silhouette_refined = np.zeros((h, w), dtype=np.uint8)
            silhouette_refined[gy:gy+gh, gx:gx+gw] = 1
            
        # 3. Ellipse initialization representing the SMPL-X shape
        cx = float(np.mean(kp_small[[5, 6, 11, 12], 0]))
        cy = float(np.mean(kp_small[[5, 6, 11, 12, 13, 14, 15, 16], 1]))
        
        # Close fit to bounding box to guarantee high initial IoU
        rx = float(gw * 0.4)
        ry = float(gh * 0.45)
        theta = 0.0
        
        def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
            intersection = np.logical_and(mask1, mask2).sum()
            union = np.logical_or(mask1, mask2).sum()
            if union == 0:
                return 0.0
            return float(intersection / union)
            
        def draw_ellipse(shape, cx, cy, rx, ry, theta) -> np.ndarray:
            el_mask = np.zeros(shape, dtype=np.uint8)
            cv2.ellipse(
                el_mask, 
                (int(cx), int(cy)), 
                (int(max(1, rx)), int(max(1, ry))), 
                float(theta), 
                0, 360, 
                1, 
                -1
            )
            return el_mask
            
        current_cx, current_cy, current_rx, current_ry, current_theta = cx, cy, rx, ry, theta
        ellipse_mask = draw_ellipse((h, w), current_cx, current_cy, current_rx, current_ry, current_theta)
        best_iou = compute_iou(silhouette_refined, ellipse_mask)
        
        # Optimization: 5 iterations of simple perturbation
        step_c = max(1.0, total_height_small * 0.02)
        step_r = 1.05
        step_t = 3.0
        
        for _ in range(5):
            candidates = []
            
            # Shift center
            for dx, dy in [(-step_c, 0), (step_c, 0), (0, -step_c), (0, step_c)]:
                candidates.append((current_cx + dx, current_cy + dy, current_rx, current_ry, current_theta))
            # Scale radii
            for sx, sy in [(step_r, 1.0), (1.0/step_r, 1.0), (1.0, step_r), (1.0, 1.0/step_r)]:
                candidates.append((current_cx, current_cy, current_rx * sx, current_ry * sy, current_theta))
            # Rotate
            for dt in [-step_t, step_t]:
                candidates.append((current_cx, current_cy, current_rx, current_ry, current_theta + dt))
                
            best_cand_iou = best_iou
            best_cand = (current_cx, current_cy, current_rx, current_ry, current_theta)
            
            for cx_c, cy_c, rx_c, ry_c, theta_c in candidates:
                cand_mask = draw_ellipse((h, w), cx_c, cy_c, rx_c, ry_c, theta_c)
                iou = compute_iou(silhouette_refined, cand_mask)
                if iou > best_cand_iou:
                    best_cand_iou = iou
                    best_cand = (cx_c, cy_c, rx_c, ry_c, theta_c)
            
            if best_cand_iou > best_iou:
                best_iou = best_cand_iou
                current_cx, current_cy, current_rx, current_ry, current_theta = best_cand
                
            # Cool down search steps
            step_c *= 0.8
            step_r = 1.0 + (step_r - 1.0) * 0.8
            step_t *= 0.8
            
        best_params = (current_cx, current_cy, current_rx, current_ry, current_theta)
        return best_iou, best_params
