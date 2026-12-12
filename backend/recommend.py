"""이미지를 보고 가장 알맞은 모델을 Gemini가 추천
Gemini ดูรูปแล้วแนะนำโมเดลที่เหมาะที่สุด
"""
import io
import json
import os

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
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


def _judge_prompt(task: str, lang: str, results: list) -> str:
    """실제 결과를 보고 판정 / ตัดสินจากผลลัพธ์จริงของทุกโมเดล"""
    return (
        f"Task: {TASK_DESC[task]}.\n"
        "Every candidate model was ALREADY RUN on the attached image. Their actual outputs (JSON):\n"
        f"{json.dumps(results, ensure_ascii=False)}\n\n"
        "Look carefully at the image and judge which model's OUTPUT is the most correct for this image: "
        "right object names, a count close to the real number of objects, no objects that are not there "
        "(e.g. 'donut' or 'cake' for apples is wrong), and sensible confidence. "
        "Do NOT prefer a model just because it is the default or smaller — only output quality matters.\n"
        f"Answer only JSON: {{\"model\": \"<id>\", \"image\": \"<what you see, max 12 words>\", "
        f"\"reason\": \"<why its output is best, compare with others, max 2 short sentences>\"}}. "
        f"Write image and reason in {LANG_NAME.get(lang, 'English')}."
    )


AGREE_TEXT = {
    "en": "Gemini is unavailable, so the models voted: {name} agrees most with the other models.",
    "ko": "Gemini를 쓸 수 없어 모델끼리 비교했어요: {name}의 결과가 다른 모델들과 가장 많이 일치해요.",
    "th": "ใช้ Gemini ไม่ได้ จึงให้โมเดลโหวตกัน: ผลของ {name} ตรงกับโมเดลอื่นมากที่สุด",
}


def _agreement(task: str, results: list):
    """Gemini 없이: 다른 모델들과 가장 많이 일치하는 결과를 고름 (앙상블 투표)
    ไม่มี Gemini: เลือกผลที่ตรงกับโมเดลอื่นมากที่สุด (โหวตแบบ ensemble)"""
    if not results:
        return None
    best, best_score = None, -1e9
    for r in results:
        others = [o for o in results if o["model"] != r["model"]]
        if task == "cnn":
            score = sum(o["label"] == r["label"] for o in others) + max(r.get("dog", 0), r.get("cat", 0))
        else:
            labels = r.get("objects", {})
            score = sum(n * sum(lab in o.get("objects", {}) for o in others) / max(len(others), 1)
                        for lab, n in labels.items())
            score += r.get("mean_conf", 0)
        if score > best_score:
            best, best_score = r["model"], score
    return best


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
def recommend(file: UploadFile = File(...), task: str = Query("cnn"), lang: str = Query("en"),
              results: str = Form(""), _: dict = Depends(auth.current_user)):
    """results 가 있으면: 4개 모델의 실제 결과를 Gemini가 사진과 비교해 판정 (더 정확)
    มี results → ให้ Gemini เทียบผลจริงของทั้ง 4 โมเดลกับรูป (แม่นกว่าเดาจากรูปอย่างเดียว)"""
    if task not in CATALOG:
        raise HTTPException(422, "task: cnn | yolo")
    img = _small_jpeg(file.file.read())
    try:
        res_list = json.loads(results) if results else []
    except ValueError:
        res_list = []
    try:
        prompt = _judge_prompt(task, lang, res_list) if res_list else _prompt(task, lang)
        out = _ask_gemini(img, prompt)
        ids = {m["id"] for m in CATALOG[task]}
        if out.get("model") not in ids:
            raise ValueError(f"unknown model {out.get('model')}")
        return {"model": out["model"], "image": str(out.get("image", ""))[:200],
                "reason": str(out.get("reason", ""))[:400],
                "source": "gemini_judge" if res_list else "gemini"}
    except Exception as e:
        # Gemini를 못 쓰면 모델 투표 → 그것도 없으면 기본 모델
        # ใช้ Gemini ไม่ได้ → ให้โมเดลโหวต → ถ้าไม่มีผลเลยใช้โมเดลเริ่มต้น
        voted = _agreement(task, res_list)
        if voted:
            name = next(m["name"] for m in CATALOG[task] if m["id"] == voted)
            return {"model": voted, "image": "", "reason": AGREE_TEXT.get(lang, AGREE_TEXT["en"]).format(name=name),
                    "source": "agreement", "error": str(e)[:200]}
        return {"model": default_id(task), "image": "", "reason": "", "source": "fallback",
                "error": str(e)[:200]}
