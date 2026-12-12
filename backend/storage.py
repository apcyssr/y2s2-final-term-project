"""질문(댓글) 저장소 — SQLite (서버를 다시 시작해도 남음)
ที่เก็บคำถาม — SQLite (รีสตาร์ทเซิร์ฟเวอร์แล้วข้อมูลยังอยู่)

예전 메모리 버전과 같은 함수 이름을 그대로 써서 main.py 는 바꿀 필요가 거의 없음
ใช้ชื่อฟังก์ชันเหมือนเวอร์ชันเดิม (หน่วยความจำ) main.py จึงแทบไม่ต้องแก้
"""
from datetime import datetime

from .auth import _conn, _lock

COLS = ["comment_id", "post_id", "author", "user_id", "content", "platform", "created_at",
        "status", "reply", "error", "received_at", "edited_by", "rating"]


def init():
    with _lock, _conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS comments (
            comment_id TEXT PRIMARY KEY, post_id TEXT, author TEXT, user_id INTEGER,
            content TEXT NOT NULL, platform TEXT, created_at TEXT,
            status TEXT NOT NULL DEFAULT 'pending', reply TEXT, error TEXT,
            received_at TEXT NOT NULL, edited_by TEXT, rating INTEGER)""")
        # 재시작 때 처리 중이던 질문은 '실패'로 → 재시도 가능
        # คำถามที่ค้างตอนรีสตาร์ท → ตั้งเป็น 'ล้มเหลว' ให้กดลองใหม่ได้
        c.execute("UPDATE comments SET status='failed', error='server restarted — please retry' "
                  "WHERE status IN ('pending', 'processing')")


def exists(cid):
    return get(cid) is not None


def add(c: dict):
    row = {k: c.get(k) for k in COLS}
    row.update(status="pending", reply=None, error=None, rating=None,
               received_at=datetime.now().isoformat(timespec="seconds"))
    with _lock, _conn() as db:
        db.execute(f"INSERT INTO comments({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})",
                   [row[k] for k in COLS])


def update(cid, **kw):
    kw = {k: v for k, v in kw.items() if k in COLS and k != "comment_id"}
    if not kw:
        return
    with _lock, _conn() as db:           # 삭제된 질문이면 아무 일도 없음 / ถูกลบไปแล้วก็ข้าม
        db.execute(f"UPDATE comments SET {', '.join(k + '=?' for k in kw)} WHERE comment_id=?",
                   [*kw.values(), cid])


def get(cid):
    with _conn() as db:
        r = db.execute("SELECT * FROM comments WHERE comment_id=?", (cid,)).fetchone()
    return dict(r) if r else None


def all_():
    with _conn() as db:
        return [dict(r) for r in db.execute("SELECT * FROM comments ORDER BY received_at, rowid")]


def delete(cid):
    with _lock, _conn() as db:
        return db.execute("DELETE FROM comments WHERE comment_id=?", (cid,)).rowcount > 0


def clear():
    with _lock, _conn() as db:
        db.execute("DELETE FROM comments")


init()
