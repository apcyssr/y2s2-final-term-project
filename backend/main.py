from dotenv import load_dotenv; load_dotenv()

from fastapi import FastAPI, BackgroundTasks, HTTPException
from . import storage, settings
from .schemas import CommentIn
from .agent import generate_reply

app = FastAPI()

from .ml.router import router as ml_router
app.include_router(ml_router)


def process(cid: str):
    storage.update(cid, status="processing")
    try:
        c = storage.get(cid)
        reply = generate_reply(c["content"], settings.config["tone"])
        storage.update(cid, status="completed", reply=reply)
    except Exception as e:
        storage.update(cid, status="failed", error=str(e)[:200])

@app.post("/webhook/comment", status_code=202)
def webhook(c: CommentIn, bg: BackgroundTasks):
    if storage.exists(c.comment_id):
        return {"accepted": False, "comment_id": c.comment_id, "status": "duplicate"}
    storage.add(c.model_dump())
    if settings.config["auto_reply"]:
        bg.add_task(process, c.comment_id)
    return {"accepted": True, "comment_id": c.comment_id, "status": "pending"}

@app.get("/api/comments")
def list_comments(): return storage.all_()

@app.get("/api/comments/{cid}")
def detail(cid: str):
    c = storage.get(cid)
    if not c: raise HTTPException(404, "not found")
    return c

@app.get("/api/settings")
def get_settings(): return settings.config

@app.patch("/api/settings")
def patch_settings(body: dict):
    settings.config.update(body); return settings.config

@app.post("/api/comments/{cid}/retry", status_code=202)   # ตัวเลือก/선택
def retry(cid: str, bg: BackgroundTasks):
    bg.add_task(process, cid); return {"accepted": True}
from .rag.router import router as rag_router
app.include_router(rag_router)
