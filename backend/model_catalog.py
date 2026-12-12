"""선택 가능한 모델 목록 (torch 없이 import 가능) / รายชื่อโมเดลที่เลือกได้ (import ได้โดยไม่ต้องมี torch)

default=True 인 모델이 수업에서 정한 기본 모델 / โมเดล default=True คือโมเดลที่อาจารย์กำหนด
수치: torchvision / Ultralytics 공식 문서 (ImageNet top-1, COCO mAP50-95)
"""

CNN_MODELS = [
    {"id": "resnet18", "name": "ResNet-18", "default": True, "params": "11.7M", "score": 69.8,
     "metric": "ImageNet top-1 %", "speed": 2,
     "note": {"en": "Course default. Light and fast; good for clear, centered photos.",
              "ko": "수업 기본 모델. 가볍고 빠르며 대상이 크고 선명한 사진에 적합.",
              "th": "โมเดลที่อาจารย์กำหนด เบาและเร็ว เหมาะกับรูปที่ชัดและวัตถุอยู่กลางภาพ"}},
    {"id": "resnet50", "name": "ResNet-50", "default": False, "params": "25.6M", "score": 80.9,
     "metric": "ImageNet top-1 %", "speed": 1,
     "note": {"en": "Most accurate here; better for hard images (rare breeds, clutter, odd angles). Slower.",
              "ko": "가장 정확함. 어려운 사진(희귀 품종·복잡한 배경·특이한 각도)에 유리하지만 느림.",
              "th": "แม่นที่สุด เหมาะกับรูปยาก (สายพันธุ์หายาก พื้นหลังรก มุมแปลก) แต่ช้ากว่า"}},
    {"id": "efficientnet_b0", "name": "EfficientNet-B0", "default": False, "params": "5.3M", "score": 77.7,
     "metric": "ImageNet top-1 %", "speed": 2,
     "note": {"en": "Good balance of accuracy and size.",
              "ko": "정확도와 크기의 균형이 좋음.",
              "th": "สมดุลระหว่างความแม่นกับขนาดโมเดล"}},
    {"id": "mobilenet_v3_large", "name": "MobileNetV3-Large", "default": False, "params": "5.5M",
     "score": 75.3, "metric": "ImageNet top-1 %", "speed": 3,
     "note": {"en": "Fastest; made for phones and quick demos.",
              "ko": "가장 빠름. 모바일·빠른 시연용.",
              "th": "เร็วที่สุด ออกแบบมาสำหรับมือถือและการสาธิตเร็ว ๆ"}},
]

YOLO_MODELS = [
    {"id": "yolov8n", "name": "YOLOv8n", "default": True, "params": "3.2M", "score": 37.3,
     "metric": "COCO mAP50-95", "speed": 3,
     "note": {"en": "Course default. Very fast; fine for big, clear objects.",
              "ko": "수업 기본 모델. 매우 빠르며 크고 뚜렷한 물체에 적합.",
              "th": "โมเดลที่อาจารย์กำหนด เร็วมาก เหมาะกับวัตถุใหญ่และชัด"}},
    {"id": "yolo11n", "name": "YOLO11n", "default": False, "params": "2.6M", "score": 39.5,
     "metric": "COCO mAP50-95", "speed": 3,
     "note": {"en": "Newer nano model; a bit more accurate than v8n at the same speed.",
              "ko": "최신 nano 모델. v8n과 비슷한 속도에 조금 더 정확.",
              "th": "รุ่น nano ใหม่กว่า เร็วพอ ๆ กับ v8n แต่แม่นกว่าเล็กน้อย"}},
    {"id": "yolov8s", "name": "YOLOv8s", "default": False, "params": "11.2M", "score": 44.9,
     "metric": "COCO mAP50-95", "speed": 2,
     "note": {"en": "Better for small or many objects (crowds, far-away things). Slower.",
              "ko": "작은 물체·많은 물체(군중, 멀리 있는 것)에 유리. 조금 느림.",
              "th": "เหมาะกับวัตถุเล็กหรือมีหลายชิ้น (ฝูงคน ของที่อยู่ไกล) แต่ช้ากว่า"}},
    {"id": "yolo11s", "name": "YOLO11s", "default": False, "params": "9.4M", "score": 47.0,
     "metric": "COCO mAP50-95", "speed": 2,
     "note": {"en": "Most accurate here; best for busy scenes with small objects.",
              "ko": "가장 정확함. 작은 물체가 많은 복잡한 장면에 최적.",
              "th": "แม่นที่สุด เหมาะกับฉากที่มีวัตถุเล็ก ๆ เยอะ"}},
]

CATALOG = {"cnn": CNN_MODELS, "yolo": YOLO_MODELS}


def default_id(task: str) -> str:
    return next(m["id"] for m in CATALOG[task] if m["default"])


def valid_id(task: str, model_id: str) -> str:
    """없는 모델이면 기본 모델 / ถ้าไม่มีในรายการใช้โมเดลเริ่มต้น"""
    ids = {m["id"] for m in CATALOG[task]}
    return model_id if model_id in ids else default_id(task)
