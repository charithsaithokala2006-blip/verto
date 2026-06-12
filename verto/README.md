# VERTO Mesh-Lite Avatar Service

This is the backend service for VERTO, a low-cost virtual try-on metaverse platform. It provides endpoints for 3D avatar reconstruction from a single user photo using a real SMPL-X body mesh (CPU-only, no GPU) with fallback capabilities.

## Tech Stack
- Python 3.11
- PyTorch (CPU) + SMPL-X
- FastAPI + Uvicorn
- ONNX Runtime (CPU)
- OpenCV
- Trimesh
- NumPy, SciPy
- MediaPipe (CPU Pose fallback)

## Directory Structure
```
verto/
├── main.py                    # FastAPI app entry point
├── routers/
│   └── mesh_lite.py           # Avatar reconstruction endpoint with ProcessPoolExecutor
├── services/
│   ├── mesh_lite_service.py   # Core coordination service
│   ├── smplx_builder.py       # Isolated SMPL-X forward pass & fallback mesh builder
│   └── silhouette_service.py  # Optimized GrabCut segmentation & IoU loop
├── models/
│   ├── schemas.py             # Pydantic request/response models
│   └── smplx/                 # Target folder for SMPL-X neutral weights (gitignored)
├── utils/
│   ├── image_utils.py         # Image base64 decoding helpers
│   └── keypoint_utils.py      # Keypoint confidence filtering & coordinates scaling
├── static/
│   └── meshes/                # Output .glb files served here
├── scripts/
│   └── download_smplx.py      # Instructions & folder setup helper for SMPL-X
├── requirements.txt
└── README.md                  # This file
```

## Setup & Running

### 1. Install Dependencies
Make sure you have Python 3.11 installed. Install the updated requirements:
```bash
pip install -r requirements.txt
```

### 2. Set Up SMPL-X Neutral Weights
Because of the model license, you must download the weights manually:
1. Run the instruction script to print details and initialize directories:
   ```bash
   python scripts/download_smplx.py
   ```
2. Register at [https://smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de).
3. Download the **SMPL-X Model** package.
4. Extract the archive and copy `SMPLX_NEUTRAL.npz` (or `SMPLX_NEUTRAL.pkl`) to:
   ```
   models/smplx/SMPLX_NEUTRAL.npz
   ```
*Note: If the weights are missing, the server will log a warning and fall back to generating a parametric ellipsoid mesh from the beta values, allowing you to test the API immediately.*

### 3. Start the Server
Change directory into the `verto` folder and run the FastAPI server:
```bash
cd verto
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
The API will be hosted at `http://localhost:8000`.

---

## API Documentation

- **GET `/api/health`**: Returns server health status and version.
- **POST `/api/mesh-lite`**: Reconstructs a 3D avatar from a base64 encoded photo (utilizes process pooling for non-blocking execution).
- **GET `/api/avatar/{user_id}`**: Retrieves cached reconstruction metadata.
- **DELETE `/api/avatar/{user_id}`**: Clears reconstruction cache and files for a user.

---

## Performance Targets & Benchmarks

| Processing Step | Previous Stature | Optimized Target | Actual Stature (Downscaled) |
| :--- | :--- | :--- | :--- |
| **Image Decode & Resize** | ~0.5s | ~0.05s | **~0.03s** |
| **MediaPipe Pose** | ~2.0s | ~0.15s | **~0.12s** |
| **GrabCut Silhouette** | ~34.0s | ~0.15s | **~0.14s** |
| **IoU Ellipse Fitting** | ~2.0s | ~0.02s | **~0.01s** |
| **SMPL-X Mesh / Fallback** | ~0.0s (Box) | ~0.30s | **~0.25s** |
| **GLB Export** | ~0.1s | ~0.10s | **~0.08s** |
| **TOTAL LATENCY** | **~38.6s** | **< 1.0s** | **~0.63s** |

---

## Testing API
```bash
curl -X POST http://localhost:8000/api/mesh-lite \
  -H "Content-Type: application/json" \
  -d '{"user_id": "test_user_john", "image": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."}'
```
