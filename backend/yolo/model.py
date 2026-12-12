import base64
import io
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

from ..model_catalog import valid_id

HERE = Path(__file__).parent
WEIGHTS = HERE / "yolov8n.pt"        # 기본 모델 (저장소에 포함) / โมเดลเริ่มต้น (อยู่ใน repo)


@lru_cache(maxsize=2)           # 메모리 절약: 최근 2개 모델만 유지 / เก็บไว้แค่ 2 โมเดลล่าสุด
def _get_model(model_id: str = "yolov8n"):
    # 다른 모델은 처음 쓸 때 Ultralytics가 backend/yolo/ 에 자동 다운로드
    # โมเดลอื่น Ultralytics จะดาวน์โหลดมาไว้ใน backend/yolo/ อัตโนมัติตอนใช้ครั้งแรก
    path = HERE / f"{model_id}.pt"
    if path.exists():
        return YOLO(str(path))
    model = YOLO(f"{model_id}.pt")
    try:
        Path(f"{model_id}.pt").replace(path)       # 루트에 받은 파일을 yolo 폴더로 / ย้ายไฟล์
    except OSError:
        pass
    return model


def _draw(img: Image.Image, objects: list) -> Image.Image:
    """바뀐 이름으로 상자 다시 그리기 / วาดกรอบใหม่ด้วยชื่อที่แก้แล้ว"""
    from PIL import ImageDraw, ImageFont
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    size = max(14, out.width // 40)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                                   # 예전 Pillow / Pillow รุ่นเก่า
        font = ImageFont.load_default()
    palette = ["#E5484D", "#0088FF", "#2EB35C", "#F28C1A", "#9B59B6", "#13A8A8"]
    colors = {}
    for o in objects:
        c = colors.setdefault(o["label"], palette[len(colors) % len(palette)])
        x1, y1, x2, y2 = o["box"]
        d.rectangle([x1, y1, x2, y2], outline=c, width=max(2, out.width // 250))
        text = f'{o["label"]} {o["confidence"]:.2f}'
        tb = d.textbbox((x1, y1), text, font=font)
        ty = max(0, y1 - (tb[3] - tb[1]) - 6)
        d.rectangle([x1, ty, x1 + (tb[2] - tb[0]) + 8, ty + (tb[3] - tb[1]) + 6], fill=c)
        d.text((x1 + 4, ty + 1), text, fill="white", font=font)
    return out


def detect(img: Image.Image, conf: float = 0.25, model_id: str = "yolov8n") -> dict:
    model_id = valid_id("yolo", model_id)
    model = _get_model(model_id)
    rgb_img = img.convert("RGB")
    result = model.predict(rgb_img, conf=conf, verbose=False)[0]

    objects = []
    for box in result.boxes:
        objects.append({
            "label": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        })

    # COCO에 없는 과일(레몬·키위 등) 이름 보정 / แก้ชื่อผลไม้ที่ไม่มีใน COCO (มะนาว กีวี ฯลฯ)
    refined = False
    try:
        from .refine import refine_label
        for o in objects:
            new, p = refine_label(rgb_img, o["label"], o["box"])
            if p is not None:
                o["resnet_prob"] = p
            if new != o["label"]:
                o["yolo_label"], o["label"], refined = o["label"], new, True
    except Exception as e:                              # 보정 실패해도 원래 결과 사용
        print("refine skipped:", e)

    if refined:
        shown = _draw(rgb_img, objects)
    else:
        annotated = result.plot()                       # BGR 배열 (박스가 그려진 이미지)
        shown = Image.fromarray(np.ascontiguousarray(annotated[..., ::-1]))  # BGR → RGB
    buf = io.BytesIO()
    shown.save(buf, format="JPEG", quality=90)

    return {
        "count": len(objects),
        "summary": dict(Counter(o["label"] for o in objects)),
        "objects": objects,
        "refined": refined,
        "image_base64": base64.b64encode(buf.getvalue()).decode(),
        "model": model_id,
    }
