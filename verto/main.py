import os
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from models.schemas import HealthResponse
from routers.mesh_lite import router as mesh_lite_router

# Configure Python logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Enforce zero GPU/CUDA usage at the process level
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Ensure base and static directories exist
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(os.path.join(STATIC_DIR, "meshes"), exist_ok=True)

app = FastAPI(
    title="VERTO Backend Service",
    description="Low-cost virtual try-on metaverse platform backend",
    version="1.0.0"
)

# Store the static directory in app state so endpoints can access the absolute path
app.state.static_dir = STATIC_DIR

# CORS setup for localhost:3000 (frontend environment)
origins = [
    "http://localhost:3000",
    "https://localhost:3000",
    "http://127.0.0.1:3000",
    "https://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files directory
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Mount Routers
app.include_router(mesh_lite_router, prefix="/api", tags=["Avatar Reconstruction"])

@app.get("/api/health", response_model=HealthResponse, tags=["Diagnostics"])
async def health_check():
    """Returns the service health status and API version."""
    return HealthResponse(status="healthy", version="1.0.0")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
