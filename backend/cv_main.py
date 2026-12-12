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
