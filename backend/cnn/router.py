import io
from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from PIL import Image, UnidentifiedImageError
from .model import classify
from ..model_catalog import CNN_MODELS, default_id

router = APIRouter(prefix="/api/cnn", tags=["cnn"])
MAX_BYTES = 10 * 1024 * 1024


@router.get("/models")
def list_models():
    return CNN_MODELS


@router.post("/classify")
def classify_image(file: UploadFile = File(...), model: str = Query(default_id("cnn"))):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "이미지 파일만 가능합니다 / image files only")
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "10MB 이하 이미지만 가능합니다 / max 10MB")
    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "이미지를 읽을 수 없습니다 / cannot read image")
    return classify(img, model)

@router.post("/gradcam")
def gradcam_image(file: UploadFile = File(...), model: str = Query(default_id("cnn"))):
    """판단 근거 히트맵 / heatmap ส่วนที่โมเดลใช้ตัดสิน"""
    from .gradcam import gradcam
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "10MB 이하 이미지만 가능합니다 / max 10MB")
    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "이미지를 읽을 수 없습니다 / cannot read image")
    return gradcam(img, model)
