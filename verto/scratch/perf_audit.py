import time
import base64
import json
import tracemalloc
import sys
import os

# Ensure parent directory is in Python path before imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from unittest.mock import patch, MagicMock

# Mock mediapipe and ONNX to avoid actual runtime errors in unittest/import env
mock_mp = MagicMock()
sys.modules['mediapipe'] = mock_mp
mock_ort = MagicMock()
sys.modules['onnxruntime'] = mock_ort

# Set environment variables for testing
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TESTING"] = "1" # Runs in-thread to respect patches

import cv2
import numpy as np
import trimesh
from fastapi.testclient import TestClient
from main import app
from services.mesh_lite_service import avatar_cache

def run_in_process_audit():
    print("=" * 60)
    print("VERTO RUNTIME PERFORMANCE & SECURITY AUDIT")
    print("=" * 60)
    
    # Initialize TestClient
    client = TestClient(app)
    
    # Create dummy image: 400x400 BGR black image with a white box in center
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 350), (255, 255, 255), -1)
    _, buffer = cv2.imencode('.jpg', img)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    # Mocked 17 keypoints (matching a normal standing human)
    mock_kps = np.zeros((17, 3), dtype=np.float32)
    # Shoulders (index 5, 6)
    mock_kps[5] = [150.0, 100.0, 0.9]
    mock_kps[6] = [250.0, 100.0, 0.9]
    # Hips (index 11, 12)
    mock_kps[11] = [160.0, 220.0, 0.9]
    mock_kps[12] = [240.0, 220.0, 0.9]
    # Knees (index 13, 14)
    mock_kps[13] = [160.0, 300.0, 0.9]
    mock_kps[14] = [240.0, 300.0, 0.9]
    # Ankles (index 15, 16)
    mock_kps[15] = [160.0, 380.0, 0.9]
    mock_kps[16] = [240.0, 380.0, 0.9]

    # Warm-up / Health check
    resp = client.get("/api/health")
    print(f"Health Endpoint: Status {resp.status_code}, Body: {resp.json()}")

    # 1. Performance Testing
    tracemalloc.start()
    
    # Patch the MediaPipe pose keypoints extraction
    target_patch = 'services.mesh_lite_service.MeshLiteService._mediapipe_extract_keypoints'
    with patch(target_patch, return_value=mock_kps):
        
        # Cold start latency
        t0 = time.perf_counter()
        resp_cold = client.post("/api/mesh-lite", json={"image": img_b64, "user_id": "audit_user_1"})
        cold_latency_ms = (time.perf_counter() - t0) * 1000
        
        print(f"\n[Cold Start] Status: {resp_cold.status_code}")
        if resp_cold.status_code == 200:
            print(f"Cold Start Latency: {cold_latency_ms:.2f} ms")
            print("Response:", resp_cold.json())
            
        # Warm start latency
        t0 = time.perf_counter()
        resp_warm = client.post("/api/mesh-lite", json={"image": img_b64, "user_id": "audit_user_1"})
        warm_latency_ms = (time.perf_counter() - t0) * 1000
        
        print(f"\n[Warm/Cached] Status: {resp_warm.status_code}")
        if resp_warm.status_code == 200:
            print(f"Warm Start Latency: {warm_latency_ms:.2f} ms")
            print("Response:", resp_warm.json())
            
        # GET cached avatar info
        t0 = time.perf_counter()
        resp_get = client.get("/api/avatar/audit_user_1")
        get_latency_ms = (time.perf_counter() - t0) * 1000
        print(f"\n[GET Cache] Status: {resp_get.status_code}")
        if resp_get.status_code == 200:
            print(f"GET Latency: {get_latency_ms:.2f} ms")
            
        # Verify GLB mesh existence and attributes
        glb_path = os.path.join(app.state.static_dir, "meshes", "audit_user_1.glb")
        if os.path.exists(glb_path):
            print(f"\n[GLB Export] GLB file exists at: {glb_path}")
            size_kb = os.path.getsize(glb_path) / 1024
            print(f"GLB Size: {size_kb:.2f} KB")
            
            # Load mesh with trimesh to audit shape
            mesh = trimesh.load(glb_path)
            if isinstance(mesh, trimesh.Scene):
                # If it's a scene, concatenate geometries
                mesh = mesh.dump(concatenate=True)
            print(f"Mesh Vertices: {len(mesh.vertices)}")
            print(f"Mesh Faces: {len(mesh.faces)}")
            print(f"Mesh Watertight: {mesh.is_watertight}")
            print(f"Mesh Volume: {mesh.volume:.4f} m^3 (is_volume={mesh.is_volume})")
        else:
            print("\n[GLB Export] GLB file not found!")

        # DELETE cache
        resp_del = client.delete("/api/avatar/audit_user_1")
        print(f"\n[DELETE Cache] Status: {resp_del.status_code}")
        print(f"GLB deleted? {not os.path.exists(glb_path)}")
        
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"\n[Memory Profiling] Current: {current_mem/1024/1024:.2f} MB, Peak: {peak_mem/1024/1024:.2f} MB")

    # 2. Security Audits
    print("\n" + "="*30 + " SECURITY TESTS " + "="*30)
    
    # Path Traversal Test 1: GET with traversal in path parameter
    resp_pt1 = client.get("/api/avatar/../../bypass")
    print(f"Path Traversal GET /api/avatar/../../bypass: Status {resp_pt1.status_code}")
    
    # Path Traversal Test 2: POST with traversal in user_id field
    with patch(target_patch, return_value=mock_kps):
        resp_pt2 = client.post("/api/mesh-lite", json={"image": img_b64, "user_id": "../../pt_test"})
        print(f"Path Traversal POST user_id: Status {resp_pt2.status_code}, Body: {resp_pt2.json()}")
        # Check if file was written outside static/meshes folder
        potential_outside_path = os.path.join(app.state.static_dir, "meshes", "..", "..", "pt_test.glb")
        print(f"Did path traversal write file outside? {os.path.exists(potential_outside_path)}")
        # Cleanup
        if os.path.exists(potential_outside_path):
            os.remove(potential_outside_path)
            
        sanitized_path = os.path.join(app.state.static_dir, "meshes", "pt_test.glb")
        print(f"Was file written with sanitized user_id name? {os.path.exists(sanitized_path)}")
        if os.path.exists(sanitized_path):
            os.remove(sanitized_path)

    # 3. CPU Utilization and Stress Test (10 concurrent requests simulated)
    print("\n" + "="*30 + " CPU & CONCURRENCY TESTS " + "="*30)
    with patch(target_patch, return_value=mock_kps):
        # We simulate 10 requests sequentially to measure total CPU time and average response latency
        t_start = time.perf_counter()
        cpu_t_start = time.process_time()
        for i in range(10):
            client.post("/api/mesh-lite", json={"image": img_b64, "user_id": f"stress_user_{i}"})
        total_time_ms = (time.perf_counter() - t_start) * 1000
        total_cpu_time = time.process_time() - cpu_t_start
        print(f"10 sequential requests total time: {total_time_ms:.2f} ms (Avg: {total_time_ms/10:.2f} ms/req)")
        print(f"Total CPU processing time: {total_cpu_time:.4f} seconds (Avg CPU: {total_cpu_time/10:.4f} s/req)")
        
        # Cleanup stress users
        for i in range(10):
            client.delete(f"/api/avatar/stress_user_{i}")

if __name__ == "__main__":
    run_in_process_audit()
