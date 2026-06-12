from pydantic import BaseModel, Field
from typing import List, Dict

class MeshLiteRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded JPEG or PNG image of the person.")
    user_id: str = Field(..., description="Unique identifier of the user.")

class MeshLiteResponse(BaseModel):
    user_id: str = Field(..., description="Unique identifier of the user.")
    beta: List[float] = Field(..., description="10-dimensional SMPL-X shape parameter vector.")
    avatar_glb_url: str = Field(..., description="URL path to the generated 3D avatar GLB file.")
    iou_score: float = Field(..., description="Intersection over Union score of the shape fitting process.")
    processing_time_ms: int = Field(..., description="Time taken to process the request in milliseconds.")
    cached: bool = Field(..., description="Whether the result was served from the in-memory cache.")
    measurements: Dict[str, float] = Field(default=None, description="Physical measurements of the avatar.")

class HealthResponse(BaseModel):
    status: str = Field("healthy", description="Status of the server.")
    version: str = Field("1.0.0", description="API version.")
