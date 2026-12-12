"""Grad-CAM: 모델이 사진의 어디를 보고 판단했는지 히트맵으로 보여줌
Grad-CAM: แสดง heatmap ว่าโมเดลดูตรงไหนของรูปก่อนตัดสิน

원리 / หลักการ: 마지막 합성곱 층의 특징맵(activation)에, 예측 클래스 점수의 기울기(gradient)
평균을 가중치로 곱해 더한 뒤 ReLU → 빨간 곳일수록 판단에 크게 기여한 영역
ถ่วงน้ำหนัก feature map ชั้น conv สุดท้ายด้วยค่าเฉลี่ย gradient ของคะแนนคลาสที่ทาย → ยิ่งแดงยิ่งมีผล
"""
import base64
import io

import numpy as np
import torch
from PIL import Image

from ..model_catalog import valid_id
from .model import _get_model, _transform, _weights


def _target_layer(model, model_id: str):
    if model_id.startswith("resnet"):
        return model.layer4[-1]             # ResNet 마지막 블록 / บล็อกสุดท้าย
    return model.features[-1]               # EfficientNet · MobileNet


def _jet(x: np.ndarray) -> np.ndarray:
    """0~1 → 파랑-초록-빨강 색 / ไล่สีน้ำเงิน-เขียว-แดง"""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def gradcam(img: Image.Image, model_id: str = "resnet18") -> dict:
    model_id = valid_id("cnn", model_id)
    model = _get_model(model_id)
    rgb = img.convert("RGB")
    x = _transform(model_id)(rgb).unsqueeze(0)
    store = {}

    def fwd_hook(_m, _i, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))   # 텐서 훅 / tensor hook

    handle = _target_layer(model, model_id).register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            logits = model(x)
            cls = int(logits[0].argmax())
            model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
    finally:
        handle.remove()

    act, grad = store["act"][0].detach(), store["grad"][0].detach()      # (C, H, W)
    weights = grad.mean(dim=(1, 2))
    cam = torch.relu((weights[:, None, None] * act).sum(0)).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = Image.fromarray(_jet(cam)).resize(rgb.size, Image.BILINEAR)
    overlay = Image.blend(rgb, heat, 0.45)
    overlay.thumbnail((640, 640))
    buf = io.BytesIO()
    overlay.save(buf, "JPEG", quality=88)
    return {"image_base64": base64.b64encode(buf.getvalue()).decode(), "model": model_id,
            "target": _weights.meta["categories"][cls]}
