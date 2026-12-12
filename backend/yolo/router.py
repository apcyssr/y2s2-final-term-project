import io

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from .model import detect
from ..model_catalog import YOLO_MODELS, default_id

router = APIRouter(prefix="/api/yolo", tags=["yolo"])
MAX_BYTES = 10 * 1024 * 1024


@router.get("/models")
def list_models():
    return YOLO_MODELS


@router.post("/detect")
def detect_objects(file: UploadFile = File(...),
                   conf: float = Query(0.25, ge=0.05, le=0.95),
                   model: str = Query(default_id("yolo"))):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "이미지 파일만 가능합니다 / image files only")
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "10MB 이하 이미지만 가능합니다 / max 10MB")
    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "이미지를 읽을 수 없습니다 / cannot read image")
    return detect(img, conf, model)
