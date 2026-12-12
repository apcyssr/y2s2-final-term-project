"""관리자 문의 (채팅형 티켓) / ติดต่อแอดมิน (ตั๋วแบบแชท)

- 로그인 전(비밀번호 분실 등): 아이디 + 내용으로 문의 → 확인 코드 발급, 코드로 답변 확인
  ยังไม่ล็อกอิน (เช่น ลืมรหัสผ่าน): ส่งไอดี + ข้อความ → ได้รหัสติดตาม ใช้รหัสดูคำตอบ
- 로그인 후: 내 문의를 채팅처럼 주고받음 / ล็อกอินแล้ว: คุยกับแอดมินแบบแชท
- 관리자: 받은 문의함에서 답장·완료 처리 / แอดมิน: ตอบและปิดเรื่องจากกล่องข้อความ
"""
import secrets
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

from . import auth
from .auth import _conn, _lock, _now

router = APIRouter(tags=["support"])
TOPICS = ("password", "account", "bug", "other")


def init_tables():
    with _lock, _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tickets (
            code TEXT PRIMARY KEY,
            user_id INTEGER,
            username TEXT NOT NULL,
            topic TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS ticket_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT NOT NULL,
            sender TEXT NOT NULL,          -- 'user' | 'admin'
            author TEXT NOT NULL,
            text TEXT NOT NULL,
            created_at TEXT NOT NULL);
        """)


def optional_user(authorization: str = Header(default="")) -> Optional[dict]:
    """로그인했으면 사용자, 아니면 None / ล็อกอินแล้วคืนผู้ใช้ ไม่งั้น None"""
    if not authorization:
        return None
    try:
        return auth.current_user(authorization)
    except HTTPException:
        return None


def _ticket(code: str) -> dict:
    with _conn() as c:
        t = c.execute("SELECT * FROM tickets WHERE code=?", (code,)).fetchone()
        if not t:
            raise HTTPException(404, "문의를 찾을 수 없습니다 / ticket not found")
        msgs = c.execute("SELECT sender, author, text, created_at FROM ticket_messages "
                         "WHERE code=? ORDER BY id", (code,)).fetchall()
    return dict(t) | {"messages": [dict(m) for m in msgs]}


def _add_message(code: str, sender: str, author: str, text: str, status: str = None):
    with _lock, _conn() as c:
        c.execute("INSERT INTO ticket_messages(code, sender, author, text, created_at) VALUES (?,?,?,?,?)",
                  (code, sender, author, text, _now()))
        if status:
            c.execute("UPDATE tickets SET updated_at=?, status=? WHERE code=?", (_now(), status, code))
        else:
            c.execute("UPDATE tickets SET updated_at=? WHERE code=?", (_now(), code))


class NewTicket(BaseModel):
    username: str = Field("", max_length=40)
    topic: str = "other"
    message: str = Field(min_length=1, max_length=1000)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@router.post("/api/support/tickets", status_code=201)
def create_ticket(body: NewTicket, user: Optional[dict] = Depends(optional_user)):
    name = user["username"] if user else body.username.strip()
    if not name:
        raise HTTPException(422, "아이디를 입력하세요 / enter your user ID")
    if not body.message.strip():
        raise HTTPException(422, "내용을 입력하세요 / message is blank")
    code = secrets.token_hex(4).upper()                      # 예: 9F3A1C07
    with _lock, _conn() as c:
        c.execute("INSERT INTO tickets(code, user_id, username, topic, status, created_at, updated_at) "
                  "VALUES (?,?,?,?,?,?,?)",
                  (code, user["id"] if user else None, name,
                   body.topic if body.topic in TOPICS else "other", "open", _now(), _now()))
    _add_message(code, "user", name, body.message.strip())
    return {"code": code}


@router.get("/api/support/tickets/{code}")
def get_ticket(code: str):
    """확인 코드로 조회 (로그인 불필요) / ดูด้วยรหัสติดตาม (ไม่ต้องล็อกอิน)"""
    return _ticket(code.strip().upper())


@router.post("/api/support/tickets/{code}/messages", status_code=201)
def user_reply(code: str, body: MessageIn):
    t = _ticket(code.strip().upper())
    _add_message(t["code"], "user", t["username"], body.text.strip(), status="open")
    return _ticket(t["code"])


@router.get("/api/support/my")
def my_tickets(user: dict = Depends(auth.current_user)):
    with _conn() as c:
        codes = [r["code"] for r in c.execute(
            "SELECT code FROM tickets WHERE user_id=? ORDER BY updated_at DESC", (user["id"],))]
    return [_ticket(code) for code in codes]


# --- admin / แอดมิน ---
class StatusIn(BaseModel):
    status: str


@router.get("/api/admin/support")
def inbox(_: dict = Depends(auth.require_admin)):
    with _conn() as c:
        codes = [r["code"] for r in c.execute(
            "SELECT code FROM tickets ORDER BY status = 'resolved', updated_at DESC")]
    return [_ticket(code) for code in codes]


@router.post("/api/admin/support/{code}/reply", status_code=201)
def admin_reply(code: str, body: MessageIn, admin: dict = Depends(auth.require_admin)):
    t = _ticket(code)
    _add_message(t["code"], "admin", admin["username"], body.text.strip(), status="answered")
    return _ticket(t["code"])


@router.patch("/api/admin/support/{code}")
def set_status(code: str, body: StatusIn, _: dict = Depends(auth.require_admin)):
    if body.status not in ("open", "answered", "resolved"):
        raise HTTPException(422, "status: open | answered | resolved")
    _ticket(code)
    with _lock, _conn() as c:
        c.execute("UPDATE tickets SET status=?, updated_at=? WHERE code=?", (body.status, _now(), code))
    return _ticket(code)
