from functools import lru_cache
import torch
from torchvision import models, transforms
from PIL import Image

from ..model_catalog import valid_id

DOG = list(range(151, 269))   # ImageNet 개 품종 / สุนัข
CAT = list(range(281, 286))   # ImageNet 고양이 / แมว
THRESHOLD = 0.5               # 합산 확률이 이 값 이상일 때만 dog/cat 판정

_weights = models.ResNet18_Weights.DEFAULT
_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# 선택 가능한 ImageNet 모델 (모두 같은 1,000 클래스라 개/고양이 합산 방식 동일)
# โมเดล ImageNet ที่เลือกได้ (ทุกตัวมี 1,000 คลาสเหมือนกัน จึงรวมค่าหมา/แมวแบบเดียวกัน)
BUILDERS = {
    "resnet18": (models.resnet18, _weights),                       # 기본 (수업) / ค่าเริ่มต้น
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
}


@lru_cache(maxsize=2)           # 메모리 절약: 최근 2개 모델만 유지 / เก็บไว้แค่ 2 โมเดลล่าสุด (ประหยัด RAM)
def _get_model(model_id: str = "resnet18"):
    build, weights = BUILDERS[model_id]
    return build(weights=weights).eval()


def _transform(model_id: str):
    # 기본 모델은 기존 전처리 그대로, 나머지는 각 가중치의 공식 전처리
    # โมเดลเริ่มต้นใช้ preprocessing เดิม ตัวอื่นใช้ของ weights นั้น ๆ
    return _preprocess if model_id == "resnet18" else BUILDERS[model_id][1].transforms()


def classify(img: Image.Image, model_id: str = "resnet18") -> dict:
    model_id = valid_id("cnn", model_id)
    x = _transform(model_id)(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(_get_model(model_id)(x)[0], dim=0)

    dog = float(probs[DOG].sum())
    cat = float(probs[CAT].sum())
    if dog >= THRESHOLD and dog > cat:
        label = "dog"
    elif cat >= THRESHOLD and cat > dog:
        label = "cat"
    else:
        label = "other"

    top_p, top_i = torch.topk(probs, 5)
    categories = _weights.meta["categories"]
    top5 = [{"label": categories[i], "probability": round(p, 4)}
            for p, i in zip(top_p.tolist(), top_i.tolist())]
    return {"label": label, "dog_prob": round(dog, 4),
            "cat_prob": round(cat, 4), "top5": top5, "model": model_id}