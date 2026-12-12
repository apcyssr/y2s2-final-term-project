from dotenv import load_dotenv; load_dotenv()

import uuid

from fastapi import FastAPI, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field
from . import storage, settings, auth
from .schemas import CommentIn
from .agent import generate_reply

app = FastAPI()


from .version import VERSION


@app.get("/api/health")
def health():
    return {"ok": True, "version": VERSION}

auth.init_db()
app.include_router(auth.router)
from .support import router as support_router, init_tables as init_support
init_support()
app.include_router(support_router)
from .activity import router as activity_router, init_tables as init_activity
init_activity()
app.include_router(activity_router)
from .admin_tools import router as admin_tools_router
app.include_router(admin_tools_router)

from .ml.router import router as ml_router
app.include_router(ml_router)


def process(cid: str):
    storage.update(cid, status="processing")
    try:
        c = storage.get(cid)
        reply = generate_reply(c["content"], settings.config["tone"])
        storage.update(cid, status="completed", reply=reply)
    except Exception as e:
        storage.update(cid, status="failed", error=str(e)[:400])

@app.post("/webhook/comment", status_code=202)
def webhook(c: CommentIn, bg: BackgroundTasks):
    if storage.exists(c.comment_id):
        return {"accepted": False, "comment_id": c.comment_id, "status": "duplicate"}
    storage.add(c.model_dump())
    if settings.config["auto_reply"]:
        bg.add_task(process, c.comment_id)
    return {"accepted": True, "comment_id": c.comment_id, "status": "pending"}

class AskIn(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


def _visible(c: dict, user: dict) -> bool:
    """관리자는 전체, 일반 사용자는 자기 댓글만 / แอดมินเห็นทั้งหมด ผู้ใช้เห็นของตัวเอง"""
    return user["role"] == "admin" or c.get("user_id") == user["id"]


def _get_visible(cid: str, user: dict) -> dict:
    c = storage.get(cid)
    if not c or not _visible(c, user):
        raise HTTPException(404, "not found")
    return c


@app.post("/api/comments", status_code=202)
def ask(body: AskIn, bg: BackgroundTasks, user: dict = Depends(auth.current_user)):
    """로그인 사용자 질문: 작성자 = 가입한 아이디, ID = uuid4 (서버에서 생성)
    คำถามจากผู้ใช้ที่ล็อกอิน: ผู้เขียน = ไอดีที่สมัคร, ID = uuid4 (สร้างที่เซิร์ฟเวอร์)"""
    if not body.content.strip():
        raise HTTPException(422, "content is blank")
    cid = uuid.uuid4().hex
    storage.add({"comment_id": cid, "post_id": "web", "author": user["username"],
                 "user_id": user["id"], "content": body.content.strip(), "platform": "web"})
    if settings.config["auto_reply"]:
        bg.add_task(process, cid)
    return {"accepted": True, "comment_id": cid, "status": "pending"}


@app.get("/api/comments")
def list_comments(user: dict = Depends(auth.current_user)):
    return [c for c in storage.all_() if _visible(c, user)]


@app.get("/api/comments/{cid}")
def detail(cid: str, user: dict = Depends(auth.current_user)):
    return _get_visible(cid, user)


@app.post("/api/comments/{cid}/retry", status_code=202)   # 본인 또는 관리자 / เจ้าของหรือแอดมิน
def retry(cid: str, bg: BackgroundTasks, user: dict = Depends(auth.current_user)):
    _get_visible(cid, user)
    storage.update(cid, status="pending", error=None)
    bg.add_task(process, cid)
    return {"accepted": True}


class RateIn(BaseModel):
    value: int = Field(ge=-1, le=1)          # 1 = 👍, -1 = 👎, 0 = 취소 / ยกเลิก


@app.post("/api/comments/{cid}/rate")
def rate(cid: str, body: RateIn, user: dict = Depends(auth.current_user)):
    """질문한 본인만 답변 평가 / เฉพาะเจ้าของคำถามให้คะแนนคำตอบได้"""
    c = storage.get(cid)
    if not c or c.get("user_id") != user["id"]:
        raise HTTPException(404, "not found")
    if c["status"] != "completed":
        raise HTTPException(409, "답변이 아직 없습니다 / no reply yet")
    storage.update(cid, rating=body.value or None)
    return storage.get(cid)


# --- admin only / เฉพาะแอดมิน ---
class ReplyIn(BaseModel):
    reply: str = Field(min_length=1, max_length=4000)


@app.patch("/api/comments/{cid}")
def edit_reply(cid: str, body: ReplyIn, admin: dict = Depends(auth.require_admin)):
    """관리자가 답변을 직접 수정 / แอดมินแก้คำตอบเอง"""
    if not storage.get(cid):
        raise HTTPException(404, "not found")
    storage.update(cid, reply=body.reply, status="completed", error=None,
                   edited_by=admin["username"], rating=None)   # 고쳤으니 평가 초기화 / แก้แล้วรีเซ็ตคะแนน
    return storage.get(cid)


@app.delete("/api/comments/{cid}")
def delete_comment(cid: str, _: dict = Depends(auth.require_admin)):
    if not storage.delete(cid):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.delete("/api/comments")
def delete_all_comments(_: dict = Depends(auth.require_admin)):
    storage.clear()
    return {"ok": True}


@app.get("/api/settings")
def get_settings(_: dict = Depends(auth.current_user)):
    return settings.config


@app.patch("/api/settings")
def patch_settings(body: dict, _: dict = Depends(auth.require_admin)):
    body = {k: v for k, v in body.items() if k in ("auto_reply", "tone")}
    settings.config.update(body)
    return settings.config


from .recommend import router as recommend_router
app.include_router(recommend_router)
from .rag.router import router as rag_router
app.include_router(rag_router)
