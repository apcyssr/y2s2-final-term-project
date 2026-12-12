"""관리자 도구: 시스템 상태 · DB 백업/복원
เครื่องมือแอดมิน: สถานะระบบ · สำรอง/กู้คืนฐานข้อมูล
"""
import os
import sqlite3
import tempfile
import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response

from . import auth
from .auth import DB_PATH, _lock

router = APIRouter(tags=["admin-tools"])


@router.get("/api/admin/status")
def status(_: dict = Depends(auth.require_admin)):
    """Gemini 연결 확인 (생성 요청이 아니라 모델 정보만 조회 → 무료 사용량 거의 안 씀)
    เช็ก Gemini (แค่ดูข้อมูลโมเดล ไม่ได้สั่งสร้างข้อความ → แทบไม่ใช้โควตา)"""
    out = {"db_bytes": DB_PATH.stat().st_size if DB_PATH.exists() else 0, "gemini": {}}
    try:
        from google import genai
        client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        for name in dict.fromkeys([os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
                                   os.getenv("GEMINI_FALLBACK", "gemini-3.5-flash-lite")]):
            t = time.time()
            try:
                client.models.get(model=name)
                out["gemini"][name] = {"ok": True, "ms": int((time.time() - t) * 1000)}
            except Exception as e:
                out["gemini"][name] = {"ok": False, "error": str(e)[:160]}
    except Exception as e:
        out["gemini"]["client"] = {"ok": False, "error": str(e)[:160]}
    return out


@router.get("/api/admin/backup")
def backup(_: dict = Depends(auth.require_admin)):
    """DB 전체를 파일로 내려받기 (사용자·질문·기록·문의) / ดาวน์โหลดฐานข้อมูลทั้งหมดเป็นไฟล์"""
    with tempfile.TemporaryDirectory() as d:
        dst_path = os.path.join(d, "backup.db")
        with _lock:
            src = sqlite3.connect(DB_PATH)
            dst = sqlite3.connect(dst_path)
            src.backup(dst)                     # 쓰는 중에도 안전한 복사 / คัดลอกอย่างปลอดภัย
            dst.close()
            src.close()
        data = open(dst_path, "rb").read()
    name = f"hub_backup_{time.strftime('%Y%m%d_%H%M')}.db"
    return Response(data, media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/api/admin/restore")
def restore(file: UploadFile = File(...), _: dict = Depends(auth.require_admin)):
    """백업 파일로 되돌리기 (Reboot 뒤 데이터 복구용) / กู้คืนจากไฟล์สำรอง (หลัง Reboot)"""
    data = file.file.read()
    if not data.startswith(b"SQLite format 3"):
        raise HTTPException(422, "SQLite 백업 파일이 아닙니다 / not a SQLite backup file")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".db", dir=DB_PATH.parent) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        c = sqlite3.connect(tmp_path)
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        c.close()
        if "users" not in tables:
            raise HTTPException(422, "users 테이블이 없습니다 / no users table in file")
        with _lock:
            os.replace(tmp_path, DB_PATH)       # 한 번에 교체 / สลับไฟล์ทีเดียว
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    # 없는 테이블·관리자 계정 다시 맞추기 / สร้างตารางที่ขาดและบัญชีแอดมินใหม่
    from . import storage, support, activity
    auth.init_db()
    storage.init()
    support.init_tables()
    activity.init_tables()
    with auth._conn() as c:
        counts = {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("users", "comments", "tickets", "history")}
    return {"ok": True, "counts": counts}
