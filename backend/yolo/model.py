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

    annotated = result.plot()                           # BGR 배열 (박스가 그려진 이미지)
    shown = Image.fromarray(np.ascontiguousarray(annotated[..., ::-1]))  # BGR → RGB
    buf = io.BytesIO()
    shown.save(buf, format="JPEG", quality=90)

    return {
        "count": len(objects),
        "summary": dict(Counter(o["label"] for o in objects)),
        "objects": objects,
        "image_base64": base64.b64encode(buf.getvalue()).decode(),
        "model": model_id,
    }
