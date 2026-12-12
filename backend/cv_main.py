from fastapi import FastAPI

from .cnn.router import router as cnn_router
from .yolo.router import router as yolo_router

app = FastAPI(title="CV service (CNN/YOLO)")


from .version import VERSION


@app.get("/api/health")
def health():
    return {"ok": True, "version": VERSION}

app.include_router(cnn_router)
app.include_router(yolo_router)


@app.post("/api/cv/warmup")
def warmup():
    """시연 전에 기본 모델을 미리 메모리에 올림 / โหลดโมเดลหลักไว้ก่อนสาธิต"""
    import time
    from PIL import Image
    from .cnn.model import classify
    from .yolo.model import detect
    img = Image.new("RGB", (224, 224), (128, 128, 128))
    out = {}
    for name, fn in (("cnn", lambda: classify(img)), ("yolo", lambda: detect(img))):
        t = time.time()
        try:
            fn()
            out[name] = {"ok": True, "seconds": round(time.time() - t, 2)}
        except Exception as e:
            out[name] = {"ok": False, "error": str(e)[:200]}
    return out
