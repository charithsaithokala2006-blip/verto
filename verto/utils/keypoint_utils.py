import numpy as np

def filter_low_confidence_keypoints(keypoints, min_confidence=0.3):
    """Filters keypoints, zeroing out any with confidence below the threshold.
    
    Checks that minimum required joints (shoulders + hips) are visible.
    """
    filtered = []
    for kp in keypoints:
        # Expected kp format: [x, y, confidence] or just [x, y] (defaults confidence to 1.0)
        if len(kp) >= 3:
            conf = kp[2]
        else:
            conf = 1.0
            
        if conf >= min_confidence:
            # Keep original or default confidence to conf
            x = kp[0]
            y = kp[1]
            filtered.append([x, y, conf])
        else:
            filtered.append([0.0, 0.0, 0.0])  # zero out, flag as missing
            
    # Check minimum required keypoints are visible: shoulders (5, 6) + hips (11, 12)
    required = [5, 6, 11, 12]
    visible = [i for i in required if filtered[i][2] > min_confidence]
    if len(visible) < 3:
        raise ValueError("Not enough body landmarks visible. Please use a full-body photo.")
        
    return np.array(filtered, dtype=np.float32)

def impute_missing_keypoints(keypoints):
    """Imputes missing (zeroed out) keypoints using mirror symmetry and standard body ratios.
    
    Expects keypoints of shape (17, 3).
    """
    imputed = keypoints.copy()
    
    # Calculate body center X line based on visible shoulders and hips
    xs = []
    for idx in [5, 6, 11, 12]:
        if imputed[idx][2] > 0.0:
            xs.append(imputed[idx][0])
    center_x = np.mean(xs) if xs else 0.0
    
    # Fix shoulders (5: left shoulder, 6: right shoulder)
    if imputed[5][2] == 0.0 and imputed[6][2] > 0.0:
        imputed[5] = [center_x + (center_x - imputed[6][0]), imputed[6][1], 0.5]
    elif imputed[6][2] == 0.0 and imputed[5][2] > 0.0:
        imputed[6] = [center_x - (imputed[5][0] - center_x), imputed[5][1], 0.5]
        
    # Fix hips (11: left hip, 12: right hip)
    if imputed[11][2] == 0.0 and imputed[12][2] > 0.0:
        imputed[11] = [center_x + (center_x - imputed[12][0]), imputed[12][1], 0.5]
    elif imputed[12][2] == 0.0 and imputed[11][2] > 0.0:
        imputed[12] = [center_x - (imputed[11][0] - center_x), imputed[11][1], 0.5]
        
    # Standard torso height
    avg_shoulder_y = (imputed[5][1] + imputed[6][1]) / 2.0
    avg_hip_y = (imputed[11][1] + imputed[12][1]) / 2.0
    torso_h = max(20.0, avg_hip_y - avg_shoulder_y)
    
    # Knees (13: left knee, 14: right knee)
    # If missing, impute under the corresponding hip
    if imputed[13][2] == 0.0:
        imputed[13] = [imputed[11][0], avg_hip_y + torso_h, 0.5]
    if imputed[14][2] == 0.0:
        imputed[14] = [imputed[12][0], avg_hip_y + torso_h, 0.5]
        
    # Ankles (15: left ankle, 16: right ankle)
    # If missing, impute under the corresponding knee
    avg_knee_y = (imputed[13][1] + imputed[14][1]) / 2.0
    if imputed[15][2] == 0.0:
        imputed[15] = [imputed[13][0], avg_knee_y + 1.2 * torso_h, 0.5]
    if imputed[16][2] == 0.0:
        imputed[16] = [imputed[14][0], avg_knee_y + 1.2 * torso_h, 0.5]
        
    return imputed

def scale_keypoints(keypoints, scale_factor):
    """Scales x and y coordinates of keypoints by scale_factor, keeping confidence unchanged."""
    scaled = keypoints.copy()
    scaled[:, 0] *= scale_factor
    scaled[:, 1] *= scale_factor
    return scaled
