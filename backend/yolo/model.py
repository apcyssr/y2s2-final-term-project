import base64
import io
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "yolov8n.pt"


@lru_cache(maxsize=1)           # 처음 호출 때 한 번만 로드
def _get_model():
    return YOLO(str(WEIGHTS))


def detect(img: Image.Image, conf: float = 0.25) -> dict:
    model = _get_model()
    result = model.predict(img.convert("RGB"), conf=conf, verbose=False)[0]

    objects = []
    for box in result.boxes:
        objects.append({
            "label": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
            "box": [round(v, 1) for v in box.xyxy[0].tolist()],
        })

    annotated = result.plot()                       # BGR 배열 (박스가 그려진 이미지)
    rgb = np.ascontiguousarray(annotated[..., ::-1])  # BGR → RGB
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)

    return {
        "count": len(objects),
        "summary": dict(Counter(o["label"] for o in objects)),
        "objects": objects,
        "image_base64": base64.b64encode(buf.getvalue()).decode(),
    }
