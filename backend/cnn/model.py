from functools import lru_cache
import torch
from torchvision import models, transforms
from PIL import Image

DOG = list(range(151, 269))   # ImageNet 개 품종 / สุนัข
CAT = list(range(281, 286))   # ImageNet 고양이 / แมว
THRESHOLD = 0.5               # 합산 확률이 이 값 이상일 때만 dog/cat 판정

_weights = models.ResNet18_Weights.DEFAULT
_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@lru_cache(maxsize=1)           # 처음 호출할 때 한 번만 로드 (서버 시작이 느려지지 않음)
def _get_model():
    return models.resnet18(weights=_weights).eval()


def classify(img: Image.Image) -> dict:
    x = _preprocess(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(_get_model()(x)[0], dim=0)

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
            "cat_prob": round(cat, 4), "top5": top5}