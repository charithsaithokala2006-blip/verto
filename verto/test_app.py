import os
import sys
import unittest
import base64
import numpy as np
import cv2
import trimesh
from unittest.mock import MagicMock, patch

# Ensure the parent directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Mock mediapipe before importing app components
mock_mp = MagicMock()
sys.modules['mediapipe'] = mock_mp

# Mock ONNX runtime to avoid dependency issues if it's not fully loaded in the testing environment
mock_ort = MagicMock()
sys.modules['onnxruntime'] = mock_ort

# Set environment variables for testing
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from fastapi.testclient import TestClient
from main import app
from services.mesh_lite_service import avatar_cache

class TestVertoApp(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        # Clear the cache before each test
        avatar_cache.clear()
        
        # Create a dummy image
        self.dummy_img = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.rectangle(self.dummy_img, (100, 100), (300, 350), (255, 255, 255), -1) # dummy white box torso
        _, buffer = cv2.imencode('.jpg', self.dummy_img)
        self.base64_image = base64.b64encode(buffer).decode('utf-8')
        self.user_id = "test_user_123"

    def test_health_endpoint(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["version"], "1.0.0")

    @patch('services.mesh_lite_service.MeshLiteService._mediapipe_extract_keypoints')
    def test_mesh_lite_reconstruction_and_caching(self, mock_extract):
        # Mock 17 keypoints matching a normal human stand (x, y coordinates)
        # Coordinates (width=400, height=400)
        mock_kps = np.zeros((17, 2), dtype=np.float32)
        # Shoulders (index 5, 6)
        mock_kps[5] = [150.0, 100.0]
        mock_kps[6] = [250.0, 100.0]
        # Hips (index 11, 12)
        mock_kps[11] = [160.0, 220.0]
        mock_kps[12] = [240.0, 220.0]
        # Knees (index 13, 14)
        mock_kps[13] = [160.0, 300.0]
        mock_kps[14] = [240.0, 300.0]
        # Ankles (index 15, 16)
        mock_kps[15] = [160.0, 380.0]
        mock_kps[16] = [240.0, 380.0]
        
        mock_extract.return_value = mock_kps
        
        payload = {
            "image": self.base64_image,
            "user_id": self.user_id
        }
        
        # 1. First request - processes from scratch
        response = self.client.post("/api/mesh-lite", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        
        self.assertEqual(data["user_id"], self.user_id)
        self.assertEqual(len(data["beta"]), 10)
        self.assertEqual(data["cached"], False)
        self.assertGreater(data["iou_score"], 0.5)
        self.assertIn("/static/meshes/", data["avatar_glb_url"])
        
        # Verify GLB file was actually created and is valid
        glb_filename = f"{self.user_id}.glb"
        glb_path = os.path.join(app.state.static_dir, "meshes", glb_filename)
        self.assertTrue(os.path.exists(glb_path))
        
        # Try loading with trimesh to make sure it's a valid GLB
        scene = trimesh.load(glb_path)
        self.assertIsNotNone(scene)
        
        # 2. Second request - must return cached
        response2 = self.client.post("/api/mesh-lite", json=payload)
        self.assertEqual(response2.status_code, 200)
        data2 = response2.json()
        self.assertEqual(data2["cached"], True)
        self.assertEqual(data2["beta"], data["beta"])
        
        # 3. GET cached avatar info
        response_get = self.client.get(f"/api/avatar/{self.user_id}")
        self.assertEqual(response_get.status_code, 200)
        self.assertEqual(response_get.json()["user_id"], self.user_id)
        
        # 4. DELETE cache
        response_del = self.client.delete(f"/api/avatar/{self.user_id}")
        self.assertEqual(response_del.status_code, 200)
        self.assertFalse(os.path.exists(glb_path)) # GLB file should be cleaned up
        
        # 5. GET after delete - should return 404
        response_get_deleted = self.client.get(f"/api/avatar/{self.user_id}")
        self.assertEqual(response_get_deleted.status_code, 404)

    def test_invalid_base64_image(self):
        payload = {
            "image": "not-base64-string!!!",
            "user_id": self.user_id
        }
        response = self.client.post("/api/mesh-lite", json=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid image format or corrupt base64 string", response.json()["detail"])

    def test_avatar_not_found_404(self):
        response = self.client.get("/api/avatar/non_existent_user")
        self.assertEqual(response.status_code, 404)
        
    def test_delete_avatar_not_found_404(self):
        response = self.client.delete("/api/avatar/non_existent_user")
        self.assertEqual(response.status_code, 404)

if __name__ == "__main__":
    unittest.main()
