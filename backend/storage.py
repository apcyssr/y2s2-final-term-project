from datetime import datetime

_db: dict[str, dict] = {}   # หน่วยความจำ: รีสตาร์ทแล้วหาย → ระบุใน README
                            # 메모리 저장: 재시작하면 사라짐 → README에 명시
def exists(cid): return cid in _db

def add(c: dict):
    _db[c["comment_id"]] = {"user_id": None, "edited_by": None, **c, "status": "pending",
        "reply": None, "error": None, "received_at": datetime.now().isoformat(timespec="seconds")}

def update(cid, **kw):
    if cid in _db: _db[cid].update(kw)   # 삭제된 댓글은 무시 / ข้ามถ้าถูกลบไปแล้ว
def get(cid): return _db.get(cid)
def all_(): return list(_db.values())
def delete(cid): return _db.pop(cid, None) is not None
def clear(): _db.clear()
