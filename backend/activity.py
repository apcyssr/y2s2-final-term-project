"""내 기록(CNN·YOLO·ML·RAG 결과) + 관리자 통계
ประวัติของฉัน (ผล CNN·YOLO·ML·RAG) + สถิติสำหรับแอดมิน
"""
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from . import auth
from .auth import _conn, _lock, _now

router = APIRouter(tags=["history"])
MODULES = ("cnn", "yolo", "titanic", "movielens", "rag")


def init_tables():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, username TEXT NOT NULL,
            module TEXT NOT NULL, model TEXT, input_name TEXT, summary TEXT NOT NULL,
            thumb TEXT, created_at TEXT NOT NULL)""")


class HistoryIn(BaseModel):
    module: str
    model: str = Field("", max_length=60)
    input_name: str = Field("", max_length=300)
    summary: str = Field(min_length=1, max_length=600)
    thumb: str = Field("", max_length=80_000)        # 작은 JPEG base64 / รูปย่อ base64


@router.post("/api/history", status_code=201)
def add_history(body: HistoryIn, user: dict = Depends(auth.current_user)):
    if body.module not in MODULES:
        raise HTTPException(422, f"module: {' | '.join(MODULES)}")
    with _lock, _conn() as c:
        c.execute("INSERT INTO history(user_id, username, module, model, input_name, summary, thumb, created_at) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  (user["id"], user["username"], body.module, body.model, body.input_name,
                   body.summary, body.thumb or None, _now()))
        # 사용자당 최근 200개만 보관 / เก็บแค่ 200 รายการล่าสุดต่อคน
        c.execute("DELETE FROM history WHERE user_id=? AND id NOT IN "
                  "(SELECT id FROM history WHERE user_id=? ORDER BY id DESC LIMIT 200)",
                  (user["id"], user["id"]))
    return {"ok": True}


@router.get("/api/history")
def my_history(module: str = Query(""), user: dict = Depends(auth.current_user)):
    q, args = "SELECT * FROM history WHERE user_id=?", [user["id"]]
    if module:
        q, args = q + " AND module=?", args + [module]
    with _conn() as c:
        return [dict(r) for r in c.execute(q + " ORDER BY id DESC LIMIT 100", args)]


@router.delete("/api/history")
def clear_history(user: dict = Depends(auth.current_user)):
    with _lock, _conn() as c:
        c.execute("DELETE FROM history WHERE user_id=?", (user["id"],))
    return {"ok": True}


@router.get("/api/admin/stats")
def stats(days: int = Query(14, ge=1, le=90), _: dict = Depends(auth.require_admin)):
    """모듈별 사용량 · 일별 가입자 · 답변 평가 / การใช้งานแต่ละโมดูล · คนสมัครต่อวัน · คะแนนคำตอบ"""
    start = (datetime.now() - timedelta(days=days - 1)).date()
    with _conn() as c:
        usage = {m: 0 for m in MODULES}
        for r in c.execute("SELECT module, COUNT(*) n FROM history GROUP BY module"):
            usage[r["module"]] = r["n"]
        usage["auto_reply"] = c.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
        per_day = {r["d"]: r["n"] for r in c.execute(
            "SELECT substr(created_at, 1, 10) d, COUNT(*) n FROM users WHERE created_at >= ? GROUP BY d",
            (start.isoformat(),))}
        up = c.execute("SELECT COUNT(*) FROM comments WHERE rating = 1").fetchone()[0]
        down = c.execute("SELECT COUNT(*) FROM comments WHERE rating = -1").fetchone()[0]
    signups = [{"date": (start + timedelta(days=i)).isoformat(),
                "count": per_day.get((start + timedelta(days=i)).isoformat(), 0)} for i in range(days)]
    return {"usage": usage, "signups": signups, "ratings": {"up": up, "down": down}}
