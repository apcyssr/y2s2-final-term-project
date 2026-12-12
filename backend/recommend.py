"""이미지를 보고 가장 알맞은 모델을 Gemini가 추천
Gemini ดูรูปแล้วแนะนำโมเดลที่เหมาะที่สุด
"""
import io
import json
import os

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from . import auth
from .model_catalog import CATALOG, default_id

router = APIRouter(prefix="/api/recommend", tags=["recommend"])
LANG_NAME = {"en": "English", "ko": "Korean", "th": "Thai"}
TASK_DESC = {
    "cnn": "image classification: decide whether the photo shows a dog, a cat, or neither "
           "(ImageNet classifiers; dog/cat probability = sum of breed classes)",
    "yolo": "object detection: find and box every object of the 80 COCO classes in the photo",
}


def _small_jpeg(data: bytes) -> bytes:
    """토큰 절약을 위해 768px로 축소 / ย่อรูปเหลือ 768px เพื่อประหยัดโทเคน"""
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "이미지를 읽을 수 없습니다 / cannot read image")
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _prompt(task: str, lang: str) -> str:
    models = [{k: m[k] for k in ("id", "name", "default", "params", "score", "metric")}
              | {"note": m["note"]["en"], "speed_1to3": m["speed"]} for m in CATALOG[task]]
    return (
        f"You help a user pick a model for {TASK_DESC[task]}.\n"
        f"Candidate models (JSON):\n{json.dumps(models)}\n\n"
        "Look at the attached image. Consider how clear the subject is, its size in the frame, "
        "the number and size of objects, clutter, lighting and angle. Pick the ONE model that "
        "gives the best result for THIS image; prefer the default model when the image is easy, "
        "because it is faster.\n"
        f"Answer only JSON: {{\"model\": \"<id>\", \"image\": \"<what you see, max 12 words>\", "
        f"\"reason\": \"<why this model, max 2 short sentences>\"}}. "
        f"Write image and reason in {LANG_NAME.get(lang, 'English')}."
    )


def _ask_gemini(img: bytes, prompt: str) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    last = None
    for name in (os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
                 os.getenv("GEMINI_FALLBACK", "gemini-3.5-flash-lite")):
        try:
            r = client.models.generate_content(
                model=name,
                contents=[types.Part.from_bytes(data=img, mime_type="image/jpeg"), prompt],
                config=types.GenerateContentConfig(response_mime_type="application/json",
                                                   temperature=0.2))
            return json.loads(r.text)
        except Exception as e:            # 503/504 등 → 다음 모델 / ลองโมเดลถัดไป
            last = e
    raise last


@router.post("")
def recommend(file: UploadFile = File(...), task: str = Query("cnn"),
              lang: str = Query("en"), _: dict = Depends(auth.current_user)):
    if task not in CATALOG:
        raise HTTPException(422, "task: cnn | yolo")
    img = _small_jpeg(file.file.read())
    try:
        out = _ask_gemini(img, _prompt(task, lang))
        ids = {m["id"] for m in CATALOG[task]}
        if out.get("model") not in ids:
            raise ValueError(f"unknown model {out.get('model')}")
        return {"model": out["model"], "image": str(out.get("image", ""))[:200],
                "reason": str(out.get("reason", ""))[:400], "source": "gemini"}
    except Exception as e:
        # Gemini를 못 쓰면 기본 모델 / ใช้ Gemini ไม่ได้ → ใช้โมเดลเริ่มต้น
        return {"model": default_id(task), "image": "", "reason": "", "source": "fallback",
                "error": str(e)[:200]}
