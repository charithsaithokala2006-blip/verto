import base64
import cv2
import numpy as np

def decode_base64_image(base64_str: str) -> np.ndarray:
    """Decodes a base64 encoded JPG/PNG image into an OpenCV BGR image.
    
    Supports both raw base64 and data URLs (e.g. "data:image/jpeg;base64,...").
    """
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    
    try:
        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Decoded image is empty or invalid format.")
        return img
    except Exception as e:
        raise ValueError(f"Failed to decode base64 image: {str(e)}")
