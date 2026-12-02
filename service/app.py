import json
import os
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import UnidentifiedImageError

from model.loader import get_predictor
from service.schemas import InfoResponse, PredictResponse

VERSION = "0.1.0"
TEAM = os.environ.get("TEAM_NAME", "equipo02")
STATION = os.environ.get("STATION", "PC12")
MAX_BYTES = 10 * 1024 * 1024
LOG_PATH = Path("logs/predictions.jsonl")

if not os.environ.get("API_USER") or not os.environ.get("API_PASS"):
    raise RuntimeError("Faltan API_USER y API_PASS en el entorno (.env)")

app = FastAPI(title="IMAVISION PC12 API", version=VERSION)
security = HTTPBasic(auto_error=False)
predictor = get_predictor()


def require_auth(credentials: HTTPBasicCredentials = Depends(security)) -> str:
    user = os.environ["API_USER"].encode()
    pwd = os.environ["API_PASS"].encode()
    ok = False
    if credentials is not None:
        ok_user = secrets.compare_digest(credentials.username.encode(), user)
        ok_pass = secrets.compare_digest(credentials.password.encode(), pwd)
        ok = ok_user and ok_pass
    if not ok:
        raise HTTPException(
            status_code=401,
            detail="Credenciales inválidas",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def write_log(entry: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
def info(_: str = Depends(require_auth)):
    return InfoResponse(
        team=TEAM,
        station=STATION,
        version=VERSION,
        mode=predictor.mode,
        model=predictor.name,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    response_model_exclude_none=True,
)
async def predict(file: UploadFile = File(...), _: str = Depends(require_auth)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Archivo vacío")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Imagen demasiado grande")

    t0 = time.perf_counter()
    try:
        result = predictor.predict(data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="No se pudo leer la imagen")
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    response = PredictResponse(**result, inference_ms=inference_ms)
    write_log(
        {
            "ts": datetime.now(timezone.utc).isoformat(),
            "station": STATION,
            "filename": file.filename,
            "verdict": response.verdict,
            "confidence": response.confidence,
            "mode": response.mode,
            "inference_ms": inference_ms,
        }
    )
    return response