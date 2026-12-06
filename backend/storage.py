from datetime import datetime

_db: dict[str, dict] = {}   # หน่วยความจำ: รีสตาร์ทแล้วหาย → ระบุใน README
                            # 메모리 저장: 재시작하면 사라짐 → README에 명시
def exists(cid): return cid in _db

def add(c: dict):
    _db[c["comment_id"]] = {**c, "status": "pending", "reply": None,
        "error": None, "received_at": datetime.now().isoformat()}

def update(cid, **kw): _db[cid].update(kw)
def get(cid): return _db.get(cid)
def all_(): return list(_db.values())