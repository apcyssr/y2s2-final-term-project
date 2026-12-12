"""백엔드 코드 버전 (frontend가 오래된 서버를 찾아 재시작할 때 사용)
เวอร์ชันโค้ด backend (frontend ใช้เช็กว่าเซิร์ฟเวอร์เป็นโค้ดเก่าหรือไม่)"""
import hashlib
from pathlib import Path


def code_version() -> str:
    h = hashlib.sha1()
    for f in sorted(Path(__file__).resolve().parent.rglob("*.py")):
        if "__pycache__" not in f.parts:
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


VERSION = code_version()        # 서버가 시작될 때의 코드 / โค้ดตอนเซิร์ฟเวอร์เริ่ม
