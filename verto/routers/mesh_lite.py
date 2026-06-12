import os
import sys
import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from fastapi import APIRouter, HTTPException, Request, status

from models.schemas import MeshLiteRequest, MeshLiteResponse
from services.mesh_lite_service import MeshLiteService

logger = logging.getLogger(__name__)
router = APIRouter()

# Single service instance initialized once on startup in the parent process
# For multiprocessing, we define a helper function that gets/creates it lazily inside the worker process
_mesh_service_instance = None

def get_mesh_service():
    global _mesh_service_instance
    if _mesh_service_instance is None:
        _mesh_service_instance = MeshLiteService()
    return _mesh_service_instance

def run_reconstruction(image_base64_or_arr: str, user_id: str, static_dir: str) -> dict:
    service = get_mesh_service()
    return service.reconstruct_avatar(image_base64_or_arr, user_id, static_dir)

# Initialize process pool executor with 2 workers for CPU-bound tasks
executor = ProcessPoolExecutor(max_workers=2)

def get_static_dir(request: Request) -> str:
    """Helper to retrieve the static directory path from the FastAPI application state."""
    return request.app.state.static_dir

@router.post("/mesh-lite", response_model=MeshLiteResponse)
async def reconstruct(req: MeshLiteRequest, request: Request):
    """Processes a base64 encoded human photo, performs 17-point keypoint detection,
    fits a 10-dimensional body shape beta vector, optimizes matching silhouette IoU,
    saves a fitted 3D avatar GLB file, and caches results.
    
    Offloads CPU-bound task to a ProcessPoolExecutor to prevent event loop blocking.
    """
    static_dir = get_static_dir(request)
    
    # 1. Check if we should run in-thread (for unittests where mocks are active in main thread)
    in_testing = "unittest" in sys.modules or os.environ.get("TESTING") == "1"
    
    try:
        if in_testing:
            # Run directly in main thread/process to respect unittest patches
            result = run_reconstruction(req.image, req.user_id, static_dir)
        else:
            # Run in the worker process pool
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                executor,
                run_reconstruction,
                req.image,
                req.user_id,
                static_dir
            )
        return result
    except ValueError as e:
        logger.error(f"Reconstruction validation/decoding failed for user '{req.user_id}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image format or corrupt base64 string: {str(e)}"
        )
    except Exception as e:
        logger.exception(f"Unexpected reconstruction pipeline failure for user '{req.user_id}'")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server pipeline error: {str(e)}"
        )

@router.get("/avatar/{user_id}", response_model=MeshLiteResponse)
async def get_avatar(user_id: str):
    """Retrieves cached reconstruction metadata and avatar assets for a user."""
    # We instantiate locally here to sanitize and access cache dictionary
    mesh_service = get_mesh_service()
    try:
        res = mesh_service.get_cached_avatar(user_id)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Avatar data for user '{user_id}' not found."
        )
    return res

@router.delete("/avatar/{user_id}")
async def delete_avatar(user_id: str, request: Request):
    """Clears cached reconstruction data and deletes generated 3D model assets for a user."""
    mesh_service = get_mesh_service()
    static_dir = get_static_dir(request)
    try:
        existed = mesh_service.delete_cached_avatar(user_id, static_dir)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    if not existed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Avatar data for user '{user_id}' not found."
        )
    return {
        "status": "success",
        "message": f"Successfully deleted avatar and cached assets for user '{user_id}'."
    }
