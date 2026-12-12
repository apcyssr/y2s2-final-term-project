"""로그인/회원가입 (SQLite + PBKDF2 비밀번호 해시 + Bearer 토큰)
ระบบล็อกอิน/สมัครสมาชิก (SQLite + แฮชรหัสผ่าน PBKDF2 + โทเคน Bearer)

- 비밀번호는 원문을 저장하지 않고 salt + PBKDF2-SHA256 해시만 저장
  ไม่เก็บรหัสผ่านจริง เก็บแค่ salt + แฮช PBKDF2-SHA256
- 토큰도 DB에는 SHA-256 해시로만 저장 / โทเคนก็เก็บเป็นแฮชเท่านั้น
- 관리자 계정은 환경변수 ADMIN_USERNAME / ADMIN_PASSWORD 로 자동 생성
  บัญชีแอดมินสร้างอัตโนมัติจาก ADMIN_USERNAME / ADMIN_PASSWORD
"""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("DB_PATH", ROOT / "data" / "app.db"))
TOKEN_DAYS = 7
PBKDF2_ROUNDS = 200_000
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
MAX_FAILS, LOCK_MINUTES = 5, 15        # 로그인 잠금 / ล็อกการเข้าสู่ระบบ

_lock = threading.Lock()


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def init_db():
    with _lock, _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            pw_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT NOT NULL,
            last_login TEXT);
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            expires_at TEXT NOT NULL);
        """)
        cols = [r["name"] for r in c.execute("PRAGMA table_info(users)")]
        if "recovery_hash" not in cols:          # 복구 코드 칸 추가 / เพิ่มคอลัมน์รหัสกู้คืน
            c.execute("ALTER TABLE users ADD COLUMN recovery_hash TEXT")
        c.execute("""CREATE TABLE IF NOT EXISTS recover_attempts (
            username TEXT NOT NULL, at TEXT NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS login_failures (
            username TEXT NOT NULL, at TEXT NOT NULL)""")
    _ensure_admin()


# ---------------------------------------------------------------------------
# password / token helpers
# ---------------------------------------------------------------------------
def hash_password(pw: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()
    return f"pbkdf2${PBKDF2_ROUNDS}${salt}${h}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, rounds, salt, h = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), int(rounds)).hex()
        return hmac.compare_digest(calc, h)
    except Exception:
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _public(u) -> dict:
    return {"id": u["id"], "username": u["username"], "role": u["role"],
            "created_at": u["created_at"], "last_login": u["last_login"]}


def _ensure_admin():
    """환경변수에 관리자 정보가 있으면 생성/갱신 / มีค่าใน env → สร้างหรืออัปเดตแอดมิน"""
    name, pw = os.getenv("ADMIN_USERNAME"), os.getenv("ADMIN_PASSWORD")
    if not name or not pw:
        return
    with _lock, _conn() as c:
        row = c.execute("SELECT id FROM users WHERE username=?", (name,)).fetchone()
        if row:
            c.execute("UPDATE users SET role='admin', pw_hash=? WHERE id=?",
                      (hash_password(pw), row["id"]))
        else:
            c.execute("INSERT INTO users(username, pw_hash, role, created_at) VALUES (?,?,?,?)",
                      (name, hash_password(pw), "admin", _now()))


def _new_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    exp = (datetime.now() + timedelta(days=TOKEN_DAYS)).isoformat(timespec="seconds")
    with _lock, _conn() as c:
        c.execute("DELETE FROM sessions WHERE expires_at < ?", (_now(),))
        c.execute("INSERT INTO sessions VALUES (?,?,?)", (_token_hash(token), user_id, exp))
        c.execute("UPDATE users SET last_login=? WHERE id=?", (_now(), user_id))
    return token


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------
def current_user(authorization: str = Header(default="")) -> dict:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "로그인이 필요합니다 / login required")
    token = authorization.split(" ", 1)[1].strip()
    with _conn() as c:
        row = c.execute(
            "SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash=? AND s.expires_at > ?", (_token_hash(token), _now())).fetchone()
    if not row:
        raise HTTPException(401, "세션이 만료되었습니다 / session expired")
    return _public(row)


def require_admin(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "관리자만 가능합니다 / admin only")
    return user


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------
router = APIRouter(tags=["auth"])


class Credentials(BaseModel):
    username: str
    password: str


@router.post("/api/auth/register", status_code=201)
def register(body: Credentials):
    name = body.username.strip()
    if not USERNAME_RE.match(name):
        raise HTTPException(422, "아이디는 영문·숫자·_ 3~20자 / username: 3–20 letters, numbers, _")
    if len(body.password) < 6:
        raise HTTPException(422, "비밀번호는 6자 이상 / password: at least 6 characters")
    recovery = _new_recovery_code()
    try:
        with _lock, _conn() as c:
            cur = c.execute("INSERT INTO users(username, pw_hash, role, created_at, recovery_hash) "
                            "VALUES (?,?,?,?,?)",
                            (name, hash_password(body.password), "user", _now(), hash_password(recovery)))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "이미 있는 아이디입니다 / username already taken")
    token = _new_session(uid)
    # 복구 코드는 이때 한 번만 보여줌 / แสดงรหัสกู้คืนครั้งเดียวตอนสมัคร
    return {"token": token, "user": get_user(uid), "recovery_code": recovery}


def _new_recovery_code() -> str:
    raw = secrets.token_hex(6).upper()                         # 12자리 / 12 ตัว
    return "-".join(raw[i:i + 4] for i in range(0, 12, 4))     # 예: 3F9A-0C21-B7E4


class RecoverIn(BaseModel):
    username: str
    recovery_code: str


@router.post("/api/auth/recover")
def recover(body: RecoverIn):
    """복구 코드가 맞으면 임시 비밀번호 발급 (아이디만으로는 불가 → 남의 계정 탈취 방지)
    รหัสกู้คืนถูก → ได้รหัสผ่านชั่วคราว (ใช้ไอดีอย่างเดียวไม่ได้ กันคนอื่นมารีเซ็ตบัญชีเรา)"""
    name = body.username.strip()
    since = (datetime.now() - timedelta(minutes=15)).isoformat(timespec="seconds")
    with _lock, _conn() as c:
        tries = c.execute("SELECT COUNT(*) FROM recover_attempts WHERE username=? AND at > ?",
                          (name, since)).fetchone()[0]
        if tries >= 5:                                         # 15분에 5번까지 / 5 ครั้งต่อ 15 นาที
            raise HTTPException(429, "시도가 너무 많습니다. 15분 후 다시 시도하세요 / too many tries, wait 15 min")
        c.execute("INSERT INTO recover_attempts VALUES (?,?)", (name, _now()))
        row = c.execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
    code = body.recovery_code.strip().upper().replace(" ", "")
    if not row or not row["recovery_hash"] or not verify_password(code, row["recovery_hash"]):
        raise HTTPException(401, "아이디 또는 복구 코드가 틀렸습니다 / wrong user ID or recovery code")
    temp = secrets.token_urlsafe(8)                            # 임시 비밀번호 / รหัสชั่วคราว
    new_recovery = _new_recovery_code()                        # 쓴 코드는 폐기 / ใช้แล้วเปลี่ยนใหม่
    with _lock, _conn() as c:
        c.execute("UPDATE users SET pw_hash=?, recovery_hash=? WHERE id=?",
                  (hash_password(temp), hash_password(new_recovery), row["id"]))
        c.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))
    return {"temp_password": temp, "recovery_code": new_recovery}


class ChangePwIn(BaseModel):
    old_password: str
    new_password: str


@router.post("/api/auth/change-password")
def change_password(body: ChangePwIn, user: dict = Depends(current_user)):
    """임시 비밀번호로 로그인 후 내 비밀번호 바꾸기 / เปลี่ยนรหัสผ่านของตัวเอง"""
    if len(body.new_password) < 6:
        raise HTTPException(422, "비밀번호는 6자 이상 / password: at least 6 characters")
    with _conn() as c:
        row = c.execute("SELECT pw_hash FROM users WHERE id=?", (user["id"],)).fetchone()
    if not verify_password(body.old_password, row["pw_hash"]):
        raise HTTPException(400, "현재 비밀번호가 틀렸습니다 / current password is wrong")
    with _lock, _conn() as c:
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (hash_password(body.new_password), user["id"]))
    return {"ok": True}


@router.post("/api/auth/login")
def login(body: Credentials):
    name = body.username.strip()
    since = (datetime.now() - timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")
    with _conn() as c:
        fails = c.execute("SELECT at FROM login_failures WHERE username=? AND at > ? ORDER BY at",
                          (name, since)).fetchall()
        row = c.execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
    if len(fails) >= MAX_FAILS:
        # 5번 틀리면 15분 잠금 / ผิด 5 ครั้งล็อก 15 นาที
        unlock = datetime.fromisoformat(fails[0]["at"]) + timedelta(minutes=LOCK_MINUTES)
        mins = max(1, int((unlock - datetime.now()).total_seconds() // 60) + 1)
        raise HTTPException(429, f"로그인 시도가 너무 많아요. {mins}분 후 다시 시도하세요 / "
                                 f"too many failed logins, try again in {mins} min")
    if not row or not verify_password(body.password, row["pw_hash"]):
        with _lock, _conn() as c:
            c.execute("INSERT INTO login_failures VALUES (?,?)", (name, _now()))
        left = MAX_FAILS - len(fails) - 1
        raise HTTPException(401, f"아이디 또는 비밀번호가 틀렸습니다 (남은 횟수 {left}) / "
                                 f"wrong username or password ({left} tries left)")
    with _lock, _conn() as c:
        c.execute("DELETE FROM login_failures WHERE username=?", (name,))
    token = _new_session(row["id"])
    return {"token": token, "user": get_user(row["id"])}


@router.post("/api/auth/logout")
def logout(authorization: str = Header(default="")):
    if authorization.lower().startswith("bearer "):
        with _lock, _conn() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?",
                      (_token_hash(authorization.split(" ", 1)[1].strip()),))
    return {"ok": True}


@router.get("/api/auth/me")
def me(user: dict = Depends(current_user)):
    return user


def get_user(uid: int):
    with _conn() as c:
        row = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return _public(row) if row else None


# --- admin: user management / จัดการผู้ใช้ ---
class RoleIn(BaseModel):
    role: str


@router.get("/api/admin/users")
def list_users(_: dict = Depends(require_admin)):
    with _conn() as c:
        return [_public(r) for r in c.execute("SELECT * FROM users ORDER BY id")]


@router.patch("/api/admin/users/{uid}")
def set_role(uid: int, body: RoleIn, admin: dict = Depends(require_admin)):
    if body.role not in ("user", "admin"):
        raise HTTPException(422, "role: user | admin")
    if uid == admin["id"]:
        raise HTTPException(400, "자기 자신의 권한은 바꿀 수 없습니다 / cannot change your own role")
    with _lock, _conn() as c:
        if not c.execute("UPDATE users SET role=? WHERE id=?", (body.role, uid)).rowcount:
            raise HTTPException(404, "not found")
    return get_user(uid)


class PasswordIn(BaseModel):
    password: str


@router.patch("/api/admin/users/{uid}/password")
def reset_password(uid: int, body: PasswordIn, _: dict = Depends(require_admin)):
    """관리자가 비밀번호 재설정 (기존 로그인 세션은 끊음) / แอดมินรีเซ็ตรหัสผ่าน"""
    if len(body.password) < 6:
        raise HTTPException(422, "비밀번호는 6자 이상 / password: at least 6 characters")
    with _lock, _conn() as c:
        if not c.execute("UPDATE users SET pw_hash=? WHERE id=?", (hash_password(body.password), uid)).rowcount:
            raise HTTPException(404, "not found")
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
    return {"ok": True}


@router.delete("/api/admin/users/{uid}")
def delete_user(uid: int, admin: dict = Depends(require_admin)):
    if uid == admin["id"]:
        raise HTTPException(400, "자기 자신은 삭제할 수 없습니다 / cannot delete yourself")
    with _lock, _conn() as c:
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        if not c.execute("DELETE FROM users WHERE id=?", (uid,)).rowcount:
            raise HTTPException(404, "not found")
    return {"ok": True}
