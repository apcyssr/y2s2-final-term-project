"""YOLO가 'orange'라고 한 상자를 ResNet-18(ImageNet)으로 한 번 더 확인
ตรวจกรอบที่ YOLO บอกว่า 'orange' อีกรอบด้วย ResNet-18 (ImageNet)

이유 / เหตุผล: COCO 80 클래스에는 과일이 banana·apple·orange 뿐이라
레몬·라임·키위도 'orange'로 나옴. ImageNet에는 lemon 등이 있어 다시 이름을 붙이고,
둘 다 확신이 없으면 '알 수 없는 과일'로 표시 (틀린 이름을 자신 있게 보여주지 않음).
COCO มีผลไม้แค่ banana·apple·orange มะนาว/ไลม์/กีวีจึงกลายเป็น 'orange'
ImageNet มี lemon ฯลฯ จึงตั้งชื่อใหม่ได้ ถ้าไม่มั่นใจทั้งคู่จะแสดงว่า 'unknown fruit'
"""
import torch
from PIL import Image

from ..cnn.model import _get_model as _resnet, _preprocess

FRUITS = {948: "apple", 949: "strawberry", 950: "orange", 951: "lemon", 952: "fig",
          953: "pineapple", 954: "banana", 955: "jackfruit", 956: "custard apple", 957: "pomegranate"}
CHECK = {"orange": 950}          # 다시 확인할 YOLO 클래스 → ImageNet 번호 / คลาสที่ตรวจซ้ำ
MIN_P = 0.30                     # 이 이상일 때만 믿음 / เชื่อเมื่อความน่าจะเป็น ≥ 0.30
UNKNOWN = "unknown fruit"


def refine_label(img: Image.Image, label: str, box) -> tuple:
    """(새 이름, 확률) — 바꿀 필요가 없으면 (label, None) / ถ้าไม่ต้องเปลี่ยนคืน (label, None)"""
    if label not in CHECK:
        return label, None
    x1, y1, x2, y2 = (int(v) for v in box)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return label, None
    crop = img.crop((x1, y1, x2, y2)).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(_resnet("resnet18")(_preprocess(crop).unsqueeze(0))[0], dim=0)
    top_p, top_i = (float(v) for v in torch.max(probs, dim=0))
    top_i = int(top_i)
    if top_i in FRUITS and top_p >= MIN_P:          # ResNet이 과일로 확신 / มั่นใจว่าเป็นผลไม้
        return FRUITS[top_i], round(top_p, 4)
    same = float(probs[CHECK[label]])
    if same >= MIN_P:                               # 원래 이름이 맞음 / ชื่อเดิมถูก
        return label, round(same, 4)
    return UNKNOWN, round(top_p, 4)                 # 둘 다 확신 없음 / ไม่มั่นใจ
