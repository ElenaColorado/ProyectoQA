from typing import List, Literal, Optional
from pydantic import BaseModel


class Detection(BaseModel):
    label: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


class PredictResponse(BaseModel):
    verdict: Literal["OK", "DEFECTO"]
    confidence: float
    mode: Literal["a", "b", "c"]
    detections: Optional[List[Detection]] = None  # solo modos b y c
    label: Optional[str] = None                   # solo modo c
    image_size: List[int]                         # [ancho, alto]
    inference_ms: float


class InfoResponse(BaseModel):
    team: str
    station: str
    version: str
    mode: Literal["a", "b", "c"]
    model: str
    timestamp: str