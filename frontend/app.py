import base64
import html
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
import requests

from labels_i18n import tr_with_original   # 클래스명 번역 / แปลชื่อคลาส

API = "http://127.0.0.1:8000"      # webhook, agent, ML (xgboost)
CV_API = "http://127.0.0.1:8001"   # CNN, YOLO (torch)

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = [("backend.main:app", 8000), ("backend.cv_main:app", 8001)]


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.settimeout(0.5)
        return sk.connect_ex(("127.0.0.1", port)) == 0


def _code_version() -> str:
    """backend/*.py 내용의 해시 (백엔드의 /api/health 와 같은 방식)
    แฮชของโค้ด backend (คำนวณแบบเดียวกับ /api/health ของ backend)"""
    import hashlib
    h = hashlib.sha1()
    for f in sorted((ROOT / "backend").rglob("*.py")):
        if "__pycache__" not in f.parts:
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


def _health(port: int):
    """실제로 응답하는지 확인 (포트만 열린 '좀비' 서버 걸러냄) / เช็กว่าตอบได้จริง"""
    try:
        return requests.get(f"http://127.0.0.1:{port}/api/health", timeout=3).json().get("version")
    except Exception:
        return None


def _kill_backend(module: str):
    """예전 코드로 떠 있는 백엔드(자식 프로세스 포함) 종료 / ปิด backend เก่า (รวม process ลูก)"""
    try:
        import psutil
    except ImportError:
        return
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.pid != os.getpid() and module in " ".join(p.info["cmdline"] or []):
                for c in p.children(recursive=True):
                    c.kill()
                p.kill()
        except Exception:
            pass


@st.cache_resource
def _backend_state():
    """서버 프로세스 전체에서 하나만 / มีชุดเดียวต่อทั้งเซิร์ฟเวอร์"""
    import threading
    return {"lock": threading.Lock(), "started": {}}


def _ensure_backends():
    """매 실행마다 확인: 백엔드가 없거나, 응답이 없거나, 예전 코드면(git push) 새로 실행.
    (예전에는 처음 한 번만 확인해서 push 뒤에도 옛 백엔드가 남았음)
    เช็กทุกครั้ง: ไม่มี / ไม่ตอบ / เป็นโค้ดเก่า (หลัง git push) → เปิดใหม่"""
    want = _code_version()
    state = _backend_state()
    with state["lock"]:
        for module, port in BACKENDS:
            if _health(port) == want:
                continue                       # 최신 코드로 잘 돌고 있음 / ปกติ
            ver, at = state["started"].get(module, (None, 0))
            if ver == want and time.time() - at < 240:
                continue                       # 방금 새로 띄움 → 켜지는 중 / กำลังเปิดอยู่
            env = os.environ.copy()
            try:                                # Streamlit Cloud Secrets → 환경변수
                for k, v in st.secrets.items():
                    if isinstance(v, str):
                        env.setdefault(k, v)
            except Exception:
                pass
            if _port_open(port):
                _kill_backend(module)
                for _ in range(20):             # 포트가 풀릴 때까지 / รอให้พอร์ตว่าง
                    if not _port_open(port):
                        break
                    time.sleep(0.5)
            subprocess.Popen([sys.executable, "-m", "uvicorn", module, "--port", str(port)],
                             cwd=ROOT, env=env)
            state["started"][module] = (want, time.time())
    return want


def _wait_backends(timeout: int = 240) -> bool:
    want = _ensure_backends()
    end = time.time() + timeout
    while time.time() < end:
        if all(_health(port) == want for _, port in BACKENDS):
            return True
        time.sleep(1)
    return False


st.set_page_config(page_title="AI & Data Analytics Hub", page_icon="🤖", layout="wide")

# ---------------------------------------------------------------------------
# Theme (Figma 디자인과 같은 색·모양 / สีและรูปทรงเหมือนใน Figma)
# ---------------------------------------------------------------------------
BLUE, GRAY_BG, PURPLE, CIRCLE = "#0088FF", "var(--soft)", "#65558F", "var(--chip)"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600;700&display=swap');
.stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not([role="img"]) {{
    font-family: 'Roboto', sans-serif !important; }}
.stApp {{ background: var(--bg); color: var(--text); }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* 장르 태그·슬라이더 = 파란색 / แท็กและสไลเดอร์เป็นสีฟ้า */
[data-baseweb="tag"] {{ background: {BLUE} !important; border-radius: 16px !important; }}
[data-baseweb="select"] > div, [data-testid="stNumberInput"] > div > div {{ border: none !important; }}
[data-testid="stNumberInput"] button {{ background: {GRAY_BG} !important; border: none !important; }}
[data-testid="stExpander"] details {{ border: none; background: {GRAY_BG}; border-radius: 20px; }}
.block-container {{ max-width: 1200px; background: var(--bg); border-radius: 0;
    padding: 2rem 3rem 3rem; margin-top: 2.5rem; }}
.hub-title {{ font-size: 2.1rem; font-weight: 500; color: var(--text); margin: .2rem 0 1rem; }}
.big-title {{ font-size: 3.6rem; font-weight: 500; text-align: center; margin: .5rem 0 1.5rem; }}
.sec {{ font-size: 1.7rem; font-weight: 600; margin: 1.4rem 0 .6rem; }}
.sec-c {{ font-size: 2.2rem; font-weight: 700; text-align: center; margin: 2rem 0 1rem; }}
.label {{ font-size: 1.1rem; margin: .4rem 0; }}
.muted {{ color: var(--muted); font-size: .95rem; }}

/* primary button = 파란 알약 / ปุ่มสีฟ้าทรงแคปซูล */
.stButton > button[kind="primary"], .stFormSubmitButton > button {{
    background: {BLUE}; border: none; border-radius: 30px; font-weight: 600;
    padding: .5rem 1.8rem; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #0070D6; color: #fff; }}
/* secondary button = 연보라 칩 / ชิปสีม่วงอ่อน */
.stButton > button[kind="secondary"] {{ background: {CIRCLE}; border: none;
    border-radius: 20px; color: var(--text2); font-weight: 500; }}
[class*="st-key-btn_"] button, [class*="st-key-smp_"] button,
[class*="st-key-menu_"] button, [data-testid="stPopover"] > div > button {{ width: 100%; }}

/* inputs = 회색 둥근 칸 / ช่องกรอกสีเทาขอบมน */
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-baseweb="select"] > div, [data-testid="stTextArea"] textarea {{
    background: {GRAY_BG} !important; border: none !important; border-radius: 30px !important; }}
[data-testid="stTextArea"] textarea {{ border-radius: 22px !important; }}
[data-baseweb="input"], [data-baseweb="base-input"] {{ background: transparent !important; border: none !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: {GRAY_BG}; border: 2px dashed var(--line2);
    border-radius: 30px; padding: 2rem; }}

/* cards = 흰색 + 그림자 / การ์ดสีขาวมีเงา */
[class*="st-key-card"] {{ background: var(--card); border-radius: 30px; padding: 1.6rem 2rem;
    box-shadow: 0 0 20px var(--shadow); margin: .4rem 0 1rem; }}

/* home module tiles */
.tile-icon {{ width: 96px; height: 96px; border-radius: 50%; background: {CIRCLE};
    display: flex; align-items: center; justify-content: center; margin: 0 auto .5rem; }}
[class*="st-key-nav_"], [class*="st-key-nav_"] .stButton {{ width: 100%; display: flex; justify-content: center; }}
[class*="st-key-nav_"] button {{ width: 100%; background: transparent !important; justify-content: center;
    font-weight: 600; color: var(--text); }}
[class*="st-key-btn_open"] button {{ width: 100%; }}
[class*="st-key-nav_"] button:hover {{ background: {CIRCLE} !important; }}
.ml-card {{ height: 220px; border-radius: 40px; display: flex; align-items: center;
    justify-content: center; font-size: 2.4rem; font-weight: 600; margin-bottom: .5rem; }}

.dot {{ display: inline-block; width: 14px; height: 14px; border-radius: 50%;
    margin-right: 8px; vertical-align: middle; }}
.chip {{ display: inline-block; background: {GRAY_BG}; border-radius: 16px;
    padding: 3px 12px; margin: 2px 6px 2px 0; font-size: .85rem; }}
.result-big {{ font-size: 2.4rem; font-weight: 700; color: {BLUE}; text-align: center; }}
.result-sub {{ text-align: center; color: var(--muted); }}

/* 1. home banner */
.banner {{ background: var(--banner); border-radius: 20px; padding: 2.2rem 2.6rem; color: var(--text);
    margin: .3rem 0 1.6rem; border-left: 8px solid {BLUE}; }}
.banner h1, .banner-title {{ color: var(--text) !important; font-size: 2.3rem; font-weight: 800; margin: 0 0 .3rem; padding: 0; }}
.banner p {{ color: var(--text2); font-size: 1.1rem; margin: 0 0 1.2rem; }}
.stat {{ display: inline-block; background: var(--card); border-radius: 12px; color: var(--text);
    padding: .45rem 1rem; margin-right: .6rem; font-size: .95rem; border: 1px solid var(--line); }}
.stat b {{ font-size: 1.2rem; margin-right: .3rem; }}

/* 2·3. module tiles + hover */
[class*="st-key-tile_"] {{ background: var(--card); border-radius: 24px; padding: 1.4rem 1.1rem 1.1rem;
    box-shadow: 0 2px 12px rgba(0,0,0,.08); transition: transform .18s, box-shadow .18s; height: 100%; }}
[class*="st-key-tile_"]:hover {{ transform: translateY(-6px); box-shadow: 0 14px 30px rgba(0,0,0,.16); }}
.mod-icon {{ width: 64px; height: 64px; border-radius: 18px; display: flex;
    align-items: center; justify-content: center; margin-bottom: .8rem; }}
.mod-name {{ font-size: 1.15rem; font-weight: 700; color: var(--text); margin-bottom: .3rem; }}
.mod-desc {{ font-size: .88rem; color: var(--muted); min-height: 2.8rem; margin-bottom: .6rem; }}
.ml-card {{ transition: transform .18s, box-shadow .18s; }}
.ml-card:hover {{ transform: translateY(-6px); box-shadow: 0 14px 30px rgba(0,0,0,.16); }}

/* 4. page header */
.ph {{ display: flex; align-items: center; gap: 1.1rem; margin: .4rem 0 1.4rem; }}
.ph-icon {{ width: 68px; height: 68px; border-radius: 20px; display: flex;
    align-items: center; justify-content: center; flex-shrink: 0; }}
.ph-title {{ font-size: 2.1rem; font-weight: 700; color: var(--text); line-height: 1.2; }}
.ph-desc {{ color: var(--muted); font-size: 1rem; margin: .15rem 0 .4rem; }}
.tag {{ display: inline-block; border-radius: 12px; padding: 2px 10px; margin-right: 6px;
    font-size: .8rem; font-weight: 600; }}

/* ML image cards (clickable) */
.img-card {{ display: flex; align-items: center; justify-content: center; height: 300px;
    border-radius: 40px; background-size: cover !important; background-position: center !important;
    color: #fff !important; font-size: 3rem; font-weight: 700; text-decoration: none !important;
    text-shadow: 0 2px 12px rgba(0,0,0,.45); transition: transform .18s, box-shadow .18s; }}
[class*="st-key-mlcard_"] {{ position: relative; }}
[class*="st-key-mlcard_"]:hover .img-card {{ transform: translateY(-6px); box-shadow: 0 16px 34px rgba(0,0,0,.25); }}

/* sample slide (가로 스크롤 + 호버 시 떠오름 / เลื่อนแนวนอน + ชี้แล้วลอย) */
[class*="st-key-slide_"] {{ flex-direction: row !important; flex-wrap: nowrap !important;
    overflow-x: auto; overflow-y: visible; scroll-snap-type: x proximity; scroll-padding: 0 8px;
    gap: 14px !important; padding: 14px 8px 18px; scrollbar-width: thin; }}
[class*="st-key-slide_"] > [data-testid="stLayoutWrapper"] {{ flex: 0 0 150px !important;
    width: 150px !important; min-width: 150px; scroll-snap-align: start; }}
[class*="st-key-scard_"] {{ flex: 0 0 150px !important; width: 150px !important; min-width: 150px;
    scroll-snap-align: start; position: relative; background: var(--card); border-radius: 20px;
    padding: 8px 8px 10px; gap: 6px !important; box-shadow: 0 2px 10px rgba(0,0,0,.10);
    transition: transform .2s, box-shadow .2s; cursor: pointer; }}
[class*="st-key-scard_"]:hover {{ transform: translateY(-8px) scale(1.04);
    box-shadow: 0 16px 30px rgba(0,0,0,.20); }}
[class*="st-key-scard_"][class*="_on"] {{ outline: 3px solid {BLUE}; }}
[class*="st-key-scard_"] [data-testid="stElementContainer"],
[class*="st-key-scard_"] [data-testid="stImage"],
[class*="st-key-scard_"] [data-testid="stImageContainer"],
[class*="st-key-scard_"] [data-testid="stFullScreenFrame"] > div {{ width: 100% !important; }}
[class*="st-key-scard_"] img {{ width: 100% !important; height: 104px; object-fit: cover;
    border-radius: 14px; }}
[class*="st-key-scard_"] [data-testid="stElementContainer"]:has(.stButton) {{
    position: absolute !important; inset: 0; width: 100% !important; height: 100% !important;
    z-index: 3; margin: 0; }}
[class*="st-key-scard_"] .stButton, [class*="st-key-scard_"] .stButton button {{
    width: 100%; height: 100%; opacity: 0; }}
[class*="st-key-scard_"] [data-testid="stImageToolbar"],
[class*="st-key-scard_"] [data-testid="StyledFullScreenButton"] {{ display: none; }}
/* ‹ › 화살표 (JS가 추가) / ปุ่มลูกศร ‹ › (เพิ่มด้วย JS) */
.sl-arrow {{ position: absolute; top: 50%; transform: translateY(-50%); z-index: 10;
    width: 40px; height: 40px; border-radius: 50%; border: none; cursor: pointer;
    background: var(--card); color: var(--text); font-size: 1.6rem; line-height: 1; padding: 0 0 3px;
    box-shadow: 0 3px 12px rgba(0,0,0,.22); transition: opacity .2s, transform .2s; }}
.sl-arrow:hover {{ background: {BLUE}; color: #fff; transform: translateY(-50%) scale(1.1); }}
.sl-prev {{ left: -10px; }}
.sl-next {{ right: -10px; }}
.sl-hide {{ opacity: 0; pointer-events: none; }}
.scard-label {{ text-align: center; font-weight: 600; font-size: .88rem; color: var(--text); }}

[class*="st-key-mlcard_"] [data-testid="stElementContainer"]:has(.stButton) {{
    position: absolute !important; inset: 0; width: 100% !important; height: 100% !important; z-index: 3; }}
[class*="st-key-mlcard_"] .stButton, [class*="st-key-mlcard_"] .stButton button {{
    width: 100%; height: 100%; opacity: 0; cursor: pointer; }}

/* login + user chip */
.role-badge {{ display: inline-block; border-radius: 10px; padding: 1px 9px; font-size: .78rem;
    font-weight: 700; margin-left: 6px; vertical-align: middle; }}
.role-admin {{ background: #E5484D1F; color: #E5484D; }}
.role-user {{ background: #0088FF1F; color: #0088FF; }}
[class*="st-key-login_box"] {{ max-width: 460px; margin: 0 auto; background: var(--card); border-radius: 30px;
    padding: 1.6rem 2rem; box-shadow: 0 0 20px var(--shadow); }}

/* site header (로고·메뉴·정보 띠 / โลโก้·เมนู·แถบข้อมูล) */
.block-container {{ padding-top: 1.4rem; }}
[class*="st-key-logo_home"] button {{ background: transparent !important; border: none !important;
    padding: 0 !important; box-shadow: none !important; min-height: 0; }}
[class*="st-key-logo_home"] button p {{ font-size: 2.1rem !important; font-weight: 900 !important;
    font-style: normal; letter-spacing: -.5px; color: var(--text); white-space: nowrap; }}
[class*="st-key-logo_home"] button:hover p {{ color: {BLUE}; }}
[class*="st-key-hnavbar"] {{ flex-direction: row !important; flex-wrap: wrap; align-items: center;
    gap: .2rem 1.9rem !important; padding: .5rem 0 .3rem; margin-top: .2rem; }}
[class*="st-key-hnavbar"] > div {{ flex: 0 0 auto !important; width: auto !important; }}
[class*="st-key-hnavbar"] > [class*="st-key-hnav_admin"],
[class*="st-key-hnavbar"] > [class*="st-key-hnav_support"] {{ margin-left: auto; }}
[class*="st-key-hnav_"] button {{ background: transparent !important; border: none !important;
    border-radius: 0 !important; padding: .25rem 0 !important; min-height: 0; box-shadow: none !important;
    border-bottom: 3px solid transparent !important; }}
[class*="st-key-hnav_"] button p {{ font-size: 1.08rem; font-weight: 700; color: var(--text); }}
[class*="st-key-hnav_"] button:hover p {{ color: {BLUE}; }}
[class*="st-key-hnav_"][class*="_on"] button {{ border-bottom: 3px solid var(--text) !important; }}
.info-strip {{ background: var(--soft); margin: .2rem -3rem 1.6rem; padding: .75rem 3rem;
    display: flex; gap: 2.6rem; flex-wrap: wrap; font-size: .95rem; color: var(--text);
    border-top: 1px solid var(--line); }}

/* header right: Username 👤  ENG 🌐 (테두리 없는 글자 버튼 / ปุ่มตัวหนังสือไม่มีกรอบ) */
[class*="st-key-hright"] {{ flex-direction: row !important; justify-content: flex-end;
    align-items: center; gap: 1.8rem !important; }}
[class*="st-key-hright"] > div {{ flex: 0 0 auto !important; width: auto !important; }}
[class*="st-key-hright"] [data-testid="stPopover"] > div > button {{ background: transparent !important;
    border: none !important; box-shadow: none !important; padding: 0 !important; width: auto; min-height: 0; }}
[class*="st-key-hright"] [data-testid="stPopover"] > div > button p {{ font-size: 1.2rem; font-weight: 800;
    color: var(--text); display: flex; align-items: center; gap: .7rem; }}
[class*="st-key-hright"] [data-testid="stPopover"] > div > button span[role="img"] {{
    font-size: 2rem !important; color: inherit; }}
[class*="st-key-hright"] [data-testid="stPopover"] > div > button [data-testid="stIconMaterial"] {{
    display: none; }}   /* 화살표 숨김 / ซ่อนลูกศร */
[class*="st-key-hright"] [data-testid="stPopover"] > div > button:hover p {{ color: {BLUE}; }}

/* 슬라이드 스크립트용 숨은 iframe / iframe ที่ซ่อนไว้สำหรับสคริปต์ */
[data-testid="stElementContainer"]:has(iframe[srcdoc*="hub-hidden"]),
[data-testid="stElementContainer"]:has(iframe[srcdoc*="sl-arrow"]) {{ height: 0 !important; overflow: hidden; margin: 0 !important; }}

/* 5. footer */
.footer {{ margin: 3rem -3rem -3rem; padding: 2rem 3rem 2.2rem; background: var(--soft);
    border-radius: 20px 20px 0 0; color: var(--muted); font-size: .92rem; }}
.footer-cols {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.5rem;
    padding-bottom: 1.4rem; border-bottom: 1px solid var(--line); }}
.footer h4 {{ font-size: 1.05rem; font-weight: 700; color: var(--text2); margin: 0 0 .8rem; padding: 0; }}
.footer-cols div div {{ margin: .35rem 0; }}
.footer-bottom {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: .6rem;
    padding-top: 1.2rem; }}
.footer a {{ color: {BLUE}; text-decoration: none; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 테마 4단계 (밝음 / 세피아 / 어두움 / 검정) — CSS 변수로 색을 바꿈
# ธีม 4 ระดับ (สว่าง / ซีเปีย / มืด / ดำ) — เปลี่ยนสีผ่านตัวแปร CSS
# ---------------------------------------------------------------------------
THEMES = {
    "light": dict(bg="#FFFFFF", card="#FFFFFF", text="#1D1B20", text2="#49454F", muted="#6B6B78",
                  soft="#F2F2F7", chip="#ECE6F0", line="#E5E5EA", line2="#BFBFCC",
                  banner="#EAF4FF", shadow="rgba(0,0,0,.15)", swatch_fg="#111111"),
    "sepia": dict(bg="#FBF7EE", card="#FFFCF6", text="#3B3024", text2="#5A4A38", muted="#7D6E5B",
                  soft="#F1E9D8", chip="#E9DEC8", line="#E2D6BF", line2="#C9B998",
                  banner="#F4EAD5", shadow="rgba(80,60,20,.15)", swatch_fg="#111111"),
    "dim": dict(bg="#1E1E1E", card="#262626", text="#ECECEC", text2="#CFCFD4", muted="#A3A3AD",
                soft="#323235", chip="#3A3A40", line="#3A3A3E", line2="#55555C",
                banner="#22303F", shadow="rgba(0,0,0,.55)", swatch_fg="#FFFFFF"),
    "black": dict(bg="#000000", card="#111111", text="#F2F2F2", text2="#D0D0D5", muted="#9A9AA3",
                  soft="#1C1C1E", chip="#2A2A2E", line="#2A2A2E", line2="#48484E",
                  banner="#0D1B2A", shadow="rgba(0,0,0,.7)", swatch_fg="#FFFFFF"),
}
if "theme" not in st.session_state:
    qt = st.query_params.get("theme", "light")
    st.session_state.theme = qt if qt in THEMES else "light"


def _set_theme(name: str):
    st.session_state.theme = name
    st.query_params["theme"] = name


def theme_css() -> str:
    th = THEMES[st.session_state.theme]
    dark = st.session_state.theme in ("dim", "black")
    vars_ = "".join(f"--{k}:{v};" for k, v in th.items())
    return f"""<style>
:root, .stApp {{ {vars_} color-scheme: {"dark" if dark else "light"}; }}
html, body {{ background: var(--bg) !important; }}
/* Streamlit 기본 위젯 글자색 / สีตัวอักษรของวิดเจ็ต Streamlit */
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p, .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"],
.stApp [data-testid="stExpander"] summary, .stApp [data-baseweb="tab"],
.stApp [data-testid="stFileUploaderDropzoneInstructions"], .stApp [data-testid="stFileUploaderFile"],
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ color: var(--text); }}
.stApp [data-testid="stCaptionContainer"] {{ color: var(--muted); }}
.stApp button [data-testid="stMarkdownContainer"] {{ color: inherit; }}
/* :where() = 우선순위 0 → 로고·메뉴·카드 버튼의 개별 스타일이 이김 / ให้สไตล์เฉพาะปุ่มชนะ */
:where(.stButton > button[kind="secondary"], .stDownloadButton > button,
[data-testid="stPopover"] > div > button, [data-testid="stFileUploaderDropzone"] button) {{
    background: var(--chip) !important; color: var(--text) !important; border-color: var(--line) !important; }}
[data-testid="stPopoverBody"], [data-baseweb="popover"] > div, [data-baseweb="menu"], [role="listbox"] {{
    background: var(--card) !important; color: var(--text) !important; }}
[role="option"] {{ color: var(--text) !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"] {{ background: var(--soft) !important; }}
.stApp input, .stApp textarea, [data-baseweb="select"] div {{ color: var(--text) !important;
    -webkit-text-fill-color: var(--text); }}
.stApp input::placeholder, .stApp textarea::placeholder {{ color: var(--muted) !important;
    -webkit-text-fill-color: var(--muted); }}
[data-testid="stForm"] {{ border-color: var(--line) !important; }}
.stApp [data-testid="stExpander"] details, .stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary:hover {{ background: var(--soft) !important; color: var(--text) !important; }}
.stApp [data-testid="stExpander"] summary * {{ color: var(--text) !important; }}
.stApp [data-testid="stExpander"] details {{ border-color: var(--line) !important; }}
/* 알림 상자: 종류별 색을 옅게 섞어 모든 테마에서 읽히게 / กล่องแจ้งเตือนอ่านออกทุกธีม */
.stApp [data-testid="stAlertContainer"] {{
    background: color-mix(in srgb, currentColor 16%, var(--card)) !important; }}
.stApp [data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"],
.stApp [data-testid="stAlertContainer"] p {{ color: var(--text) !important; }}
/* 입력칸·선택칸 배경 (새 Streamlit 구조) / พื้นหลังช่องกรอกและช่องเลือก */
.stApp [data-testid="stSelectbox"] > div > div, .stApp [data-testid="stMultiSelect"] > div > div,
.stApp [data-testid="stTextInputRootElement"], .stApp [data-testid="stTextAreaRootElement"],
.stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stTextInputField"],
.stApp [data-testid="stNumberInputField"] {{
    background: var(--soft) !important; border-color: transparent !important; }}
.stApp [data-testid="stSelectbox"] svg, .stApp [data-testid="stMultiSelect"] svg {{ color: var(--text); fill: currentColor; }}
.stApp [data-testid="stFileUploaderDropzoneInstructions"] * {{ color: var(--muted) !important; }}
[data-baseweb="tab-list"] {{ border-color: var(--line) !important; }}
[data-testid="stHeader"], [data-testid="stToolbar"] {{ color: var(--text); }}
[data-testid="stMetric"] {{ color: var(--text); }}
hr {{ border-color: var(--line) !important; }}
/* 표 (st.dataframe 대신 HTML 표) / ตาราง HTML */
.htable-wrap {{ overflow-x: auto; }}
table.htable {{ width: 100%; border-collapse: collapse; font-size: .9rem; color: var(--text); }}
table.htable th {{ text-align: left; color: var(--muted); font-weight: 600; padding: .45rem .6rem;
    border-bottom: 2px solid var(--line); white-space: nowrap; background: transparent; }}
table.htable td {{ padding: .45rem .6rem; border-bottom: 1px solid var(--line); white-space: nowrap;
    background: transparent; }}
table.htable td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.htable tr:hover td {{ background: var(--soft); }}
table.htable tr.best td {{ font-weight: 700; color: {BLUE}; }}
/* 테마 선택 칸 / ช่องเลือกธีม */
[class*="st-key-themebar"] {{ flex-direction: row !important; gap: 0 !important; }}
[class*="st-key-themebar"] > div {{ flex: 0 0 auto !important; width: auto !important; }}
[class*="st-key-theme_"] button {{ width: 78px; height: 56px; border-radius: 0 !important;
    border: 2px solid #555 !important; font-size: 1.3rem; }}
[class*="st-key-theme_"] button p {{ font-size: 1.35rem !important; font-weight: 800 !important; }}
.st-key-theme_light button {{ background: #FFFFFF !important; color: #111 !important; border-radius: 12px 0 0 12px !important; }}
.st-key-theme_sepia button {{ background: #FBF7EE !important; color: #111 !important; }}
.st-key-theme_dim button {{ background: #262626 !important; color: #fff !important; }}
.st-key-theme_black button {{ background: #000000 !important; color: #fff !important; border-radius: 0 12px 12px 0 !important; }}
.st-key-theme_light_on button, .st-key-theme_sepia_on button,
.st-key-theme_dim_on button, .st-key-theme_black_on button {{ border: 3px solid #4DB6AC !important; }}
.st-key-theme_light_on button {{ background: #FFFFFF !important; color: #111 !important; border-radius: 12px 0 0 12px !important; }}
.st-key-theme_sepia_on button {{ background: #FBF7EE !important; color: #111 !important; }}
.st-key-theme_dim_on button {{ background: #262626 !important; color: #fff !important; }}
.st-key-theme_black_on button {{ background: #000000 !important; color: #fff !important; border-radius: 0 12px 12px 0 !important; }}
/* 로그인 화면 (Olive Young 스타일) / หน้าล็อกอิน */
.auth-title {{ font-size: 2.1rem; font-weight: 800; text-align: center; margin: 1.6rem 0 1.6rem;
    color: var(--text); }}
.stApp [class*="st-key-authbox"] [data-testid="stTextInputRootElement"] {{
    background: var(--card) !important; border: 1px solid var(--line2) !important;
    border-radius: 4px !important; height: 3.4rem; }}
.stApp [class*="st-key-authbox"] [data-testid="stTextInputRootElement"]:focus-within {{
    border-color: var(--text) !important; }}
.stApp [class*="st-key-authbox"] input {{ background: transparent !important; border-radius: 0 !important;
    font-size: 1.05rem !important; padding-left: .9rem !important; }}
.stApp [class*="st-key-authbox"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
.stApp [class*="st-key-authbox"] [data-testid="stFormSubmitButton"] {{ width: 100% !important; }}
.stApp [class*="st-key-authbox"] [data-testid="stTextInputRootElement"] button {{ color: var(--muted) !important; }}
.stApp [class*="st-key-authbox"] [data-testid="stFormSubmitButton"] button {{ width: 100%;
    height: 3.6rem; margin-top: .9rem; border-radius: 4px !important; border: none !important;
    background: var(--text) !important; color: var(--bg) !important; }}
.stApp [class*="st-key-authbox"] [data-testid="stFormSubmitButton"] button p {{
    font-size: 1.2rem; font-weight: 800; color: var(--bg) !important; }}
.stApp [class*="st-key-authbox"] [data-testid="stFormSubmitButton"] button:hover {{ opacity: .85; }}
.stApp [class*="st-key-authlink_"] button {{ background: transparent !important; border: none !important;
    padding: .2rem 0 !important; min-height: 0; box-shadow: none !important; }}
.stApp [class*="st-key-authlink_"] button p {{ font-size: 1.02rem; color: var(--text); }}
.stApp [class*="st-key-authlink_"] button:hover p {{ text-decoration: underline; }}
.stApp [class*="st-key-authright"] {{ align-items: flex-end; }}
.stApp [class*="st-key-authbox"] [data-testid="stCheckbox"] {{ margin-top: .3rem; }}
.stApp [class*="st-key-authcenter"] {{ align-items: center; margin-top: .4rem; }}
.stApp [class*="st-key-authlink_contact"] button p {{ font-weight: 700; color: {BLUE}; }}
/* 📊 막대 그래프 / กราฟแท่ง */
.hb-row {{ display: grid; grid-template-columns: 7.5rem 1fr 2.5rem; align-items: center; gap: .6rem; margin: .45rem 0; }}
.hb-lab {{ color: var(--text); font-size: .92rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.hb-bar {{ background: var(--soft); border-radius: 8px; height: 18px; overflow: hidden; }}
.hb-bar > div {{ background: {BLUE}; height: 100%; border-radius: 8px; }}
.hb-val {{ text-align: right; font-weight: 700; color: var(--text); }}
.vb {{ display: flex; align-items: flex-end; gap: 4px; height: 190px; padding-top: .4rem; }}
.vb-col {{ flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; }}
.vb-bar {{ width: 100%; background: #2EB35C; border-radius: 6px 6px 0 0; }}
.vb-val {{ font-size: .75rem; font-weight: 700; color: var(--text); }}
.vb-lab {{ font-size: .62rem; color: var(--muted); margin-top: 3px; white-space: nowrap; }}
/* 👍👎 */
[class*="st-key-rate_"] {{ flex-direction: row !important; align-items: center; gap: .5rem !important; }}
[class*="st-key-rate_"] > div {{ flex: 0 0 auto !important; width: auto !important; }}
[class*="st-key-rt"] button {{ border-radius: 20px !important; padding: .1rem .8rem !important; min-height: 0; }}
[class*="st-key-rt"][class*="_on_"] button {{ background: {BLUE} !important; }}
/* SHAP */
.sh-row {{ display: grid; grid-template-columns: 10rem 1fr 3.5rem; gap: .6rem; align-items: center; margin: .35rem 0; }}
.sh-lab {{ font-size: .9rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.sh-track {{ position: relative; height: 16px; background: var(--soft); border-radius: 6px; }}
.sh-mid {{ position: absolute; left: 50%; top: -3px; bottom: -3px; width: 2px; background: var(--line2); }}
.sh-bar {{ position: absolute; top: 0; bottom: 0; border-radius: 6px; }}
.sh-val {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; color: var(--text); }}
/* MVC */
.mvc {{ display: flex; align-items: stretch; gap: .6rem; flex-wrap: wrap; }}
.mvc-box {{ flex: 1 1 15rem; background: var(--card); border-radius: 18px; padding: 1rem 1.2rem;
    box-shadow: 0 2px 12px var(--shadow); color: var(--text); }}
.mvc-name {{ font-size: 1.4rem; font-weight: 800; }}
.mvc-desc {{ color: var(--muted); font-size: .9rem; margin: .2rem 0 .4rem; }}
.mvc-box ul {{ margin: 0; padding-left: 1.1rem; font-size: .88rem; }}
.mvc-arrow {{ align-self: center; font-size: 1.8rem; color: var(--muted); }}
/* 📱 mobile */
@media (max-width: 640px) {{
  .block-container {{ padding: 1rem 1rem 2rem !important; }}
  .info-strip {{ margin: .2rem -1rem 1rem; padding: .6rem 1rem; gap: .8rem; font-size: .82rem; }}
  [class*="st-key-logo_home"] button p {{ font-size: 1.35rem !important; }}
  [class*="st-key-hnavbar"] {{ flex-wrap: nowrap !important; overflow-x: auto; gap: 1.1rem !important; }}
  [class*="st-key-hright"] {{ gap: .9rem !important; justify-content: flex-start; }}
  [class*="st-key-hright"] [data-testid="stPopover"] > div > button p {{ font-size: 1rem; }}
  .banner {{ padding: 1.3rem 1.2rem; }}
  .banner h1, .banner-title {{ font-size: 1.6rem !important; }}
  .ph-title {{ font-size: 1.5rem; }}
  .big-title {{ font-size: 2.4rem; }}
  .footer {{ margin: 2rem -1rem -2rem; padding: 1.4rem 1rem; }}
  .footer-cols {{ grid-template-columns: 1fr; }}
  .sh-row {{ grid-template-columns: 7rem 1fr 3rem; }}
  .mvc-arrow {{ display: none; }}
  [class*="st-key-card"] {{ padding: 1.1rem 1rem; border-radius: 20px; }}
}}
.theme-title {{ font-size: 1.3rem; font-weight: 800; margin: 0 0 .6rem; color: var(--text); }}
</style>"""


st.markdown(theme_css(), unsafe_allow_html=True)


def html_table(rows, best_col: str = None, higher_better: bool = True):
    """st.dataframe 대신 테마 색을 따르는 HTML 표 / ตาราง HTML ที่เปลี่ยนสีตามธีม"""
    rows = list(rows or [])
    if not rows:
        return
    cols = list(rows[0].keys())
    best = None
    if best_col and best_col in cols:
        vals = [r[best_col] for r in rows if isinstance(r.get(best_col), (int, float))]
        if vals:
            best = max(vals) if higher_better else min(vals)

    def cell(v):
        if isinstance(v, float):
            return f'<td class="num">{v:.4g}</td>'
        if isinstance(v, int):
            return f'<td class="num">{v}</td>'
        return f"<td>{html.escape(str(v))}</td>"
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = "".join(
        f'<tr class="{"best" if best is not None and r.get(best_col) == best else ""}">'
        + "".join(cell(r.get(c, "")) for c in cols) + "</tr>" for r in rows)
    st.markdown(f'<div class="htable-wrap"><table class="htable"><thead><tr>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 다국어 (English / 한국어 / ไทย) — t("key") 로 현재 언어 문구를 가져옴
# ---------------------------------------------------------------------------
LANGS = {"en": "🇺🇸 English", "ko": "🇰🇷 한국어", "th": "🇹🇭 ไทย"}

TEXT = {
    # common
    "backend_starting": ["Starting backend... (up to 3–4 min the first time)",
                         "백엔드 시작 중... (처음에는 최대 3~4분)",
                         "กำลังเริ่ม backend... (ครั้งแรกอาจถึง 3–4 นาที)"],
    "backend_not_ready": ["Backend is not ready yet. Please refresh in a moment.",
                          "백엔드가 아직 준비되지 않았습니다. 잠시 후 새로고침하세요.",
                          "backend ยังไม่พร้อม กรุณารีเฟรชอีกครั้ง"],
    "req_failed": ["Request failed", "요청 실패", "คำขอล้มเหลว"],
    "conn_failed": ["Cannot connect to backend", "백엔드 연결 실패", "เชื่อมต่อ backend ไม่ได้"],
    "home": ["🏠 Home", "🏠 홈", "🏠 หน้าหลัก"],
    "analyzing": ["Analyzing...", "분석 중...", "กำลังวิเคราะห์..."],
    "probability": ["Probability", "확률", "ความน่าจะเป็น"],
    "details": ["Details", "상세", "รายละเอียด"],
    # home
    "hub": ["AI & Data Analytics Hub", "AI·데이터 분석 허브", "ศูนย์รวม AI และการวิเคราะห์ข้อมูล"],
    "ai_modules": ["AI Modules", "AI 모듈", "โมดูล AI"],
    "m_auto_reply": ["Auto Reply (Gemini)", "자동 답변 (Gemini)", "ตอบกลับอัตโนมัติ (Gemini)"],
    "m_ml": ["Machine Learning", "머신러닝", "แมชชีนเลิร์นนิง"],
    "m_cnn": ["CNN", "CNN", "CNN"],
    "m_yolo": ["YOLO", "YOLO", "YOLO"],
    "m_rag": ["RAG", "RAG", "RAG"],
    "hub_sub": ["Try 5 AI & data analysis models in one place",
                "5가지 AI·데이터 분석 모델을 한곳에서 체험하세요",
                "ทดลองโมเดล AI และการวิเคราะห์ข้อมูล 5 แบบในที่เดียว"],
    "stat_modules": ["Modules", "모듈", "โมดูล"],
    "stat_models": ["Models", "모델", "โมเดล"],
    "open": ["Open →", "열기 →", "เปิด →"],
    "d_auto_reply": ["Gemini replies to comments automatically via webhook",
                     "웹훅으로 들어온 댓글에 Gemini가 자동으로 답변",
                     "Gemini ตอบคอมเมนต์อัตโนมัติผ่าน webhook"],
    "d_ml": ["Titanic survival & MovieLens preference prediction",
             "Titanic 생존·MovieLens 영화 선호 예측",
             "ทำนายการรอดชีวิต Titanic และความชอบหนัง MovieLens"],
    "d_cnn": ["Classify dog vs. cat images", "개·고양이 이미지 분류", "จำแนกรูปหมาและแมว"],
    "d_yolo": ["Detect multiple objects in one image", "이미지 속 여러 객체 탐지",
               "ตรวจจับวัตถุหลายชิ้นในรูปเดียว"],
    "d_rag": ["Ask questions about your uploaded documents", "업로드한 문서 기반 질의응답",
              "ถามตอบจากเอกสารที่อัปโหลด"],
    "made_by": ["Made by", "제작", "จัดทำโดย"],
    "n_home": ["Home", "홈", "หน้าหลัก"],
    "n_auto_reply": ["Auto Reply", "자동 답변", "ตอบอัตโนมัติ"],
    "n_ml": ["Machine Learning", "머신러닝", "แมชชีนเลิร์นนิง"],
    "strip_1": ["⚡ FastAPI + Streamlit web app", "⚡ FastAPI + Streamlit 웹앱", "⚡ เว็บแอป FastAPI + Streamlit"],
    "strip_2": ["🧠 5 AI modules · {n} models", "🧠 AI 모듈 5개 · 모델 {n}개", "🧠 โมดูล AI 5 แบบ · {n} โมเดล"],
    "strip_login": ["🔐 Logged in as", "🔐 로그인:", "🔐 ล็อกอินเป็น"],
    "f_modules": ["AI Modules", "AI 모듈", "โมดูล AI"],
    "f_project": ["Project", "프로젝트", "โปรเจกต์"],
    "f_stack": ["Tech Stack", "기술 스택", "เทคโนโลยี"],
    "f_course": ["Term Project · Dec 2026", "기말 프로젝트 · 2026년 12월", "โปรเจกต์ปลายภาค · ธ.ค. 2026"],
    # auto reply
    "ask_question": ["Ask Question", "질문하기", "ถามคำถาม"],
    "default_q": ["How do I get a refund?", "환불은 어떻게 하나요?", "ขอคืนเงินได้อย่างไร?"],
    "author": ["Author", "작성자", "ผู้เขียน"],
    "comment_id": ["Comment ID", "댓글 ID", "รหัสคอมเมนต์"],
    "send": ["Send", "보내기", "ส่ง"],
    "sent": ["Sent", "전송됨", "ส่งแล้ว"],
    "settings": ["⚙️ Settings", "⚙️ 설정", "⚙️ ตั้งค่า"],
    "auto_toggle": ["Auto reply", "자동 답장", "ตอบอัตโนมัติ"],
    "tone": ["Reply tone", "답변 어조", "น้ำเสียงคำตอบ"],
    "save": ["Save", "저장", "บันทึก"],
    "saved": ["Saved", "저장됨", "บันทึกแล้ว"],
    "refresh": ["↻ Refresh", "↻ 새로고침", "↻ รีเฟรช"],
    "no_comments": ["No comments yet", "댓글이 없습니다", "ยังไม่มีคอมเมนต์"],
    "total": ["Total", "전체", "ทั้งหมด"],
    "pending": ["Pending", "대기", "รอดำเนินการ"],
    "processing": ["Processing", "처리 중", "กำลังประมวลผล"],
    "completed": ["Completed", "완료", "เสร็จแล้ว"],
    "failed": ["Failed", "실패", "ล้มเหลว"],
    "no_reply": ["Not generated yet", "아직 생성되지 않음", "ยังไม่มีคำตอบ"],
    "retry": ["Retry", "재시도", "ลองใหม่"],
    # ML
    "open_titanic": ["Open Titanic →", "Titanic 열기 →", "เปิด Titanic →"],
    "open_movielens": ["Open MovieLens →", "MovieLens 열기 →", "เปิด MovieLens →"],
    "model_cmp": ["Model Comparison (5-Fold CV)", "모델 비교 (5-Fold CV)", "เปรียบเทียบโมเดล (5-Fold CV)"],
    "test_results": ["Test Results", "테스트 결과", "ผลบนชุดทดสอบ"],
    "prediction": ["Prediction", "예측", "ทำนาย"],
    "predict": ["Predict", "예측하기", "ทำนาย"],
    "pred_result": ["Prediction Result", "예측 결과", "ผลการทำนาย"],
    "survived": ["Survived ✅", "생존 ✅", "รอดชีวิต ✅"],
    "not_survived": ["Not survived ❌", "사망 ❌", "ไม่รอดชีวิต ❌"],
    "selected_model": ["Selected model", "선정 모델", "โมเดลที่เลือก"],
    "fig_fail": ["Failed to load figure", "그림 불러오기 실패", "โหลดรูปไม่ได้"],
    "gender": ["Gender", "성별", "เพศ"],
    "age_group": ["Age group", "연령대", "ช่วงอายุ"],
    "occupation": ["Occupation", "직업", "อาชีพ"],
    "genre": ["Genre", "장르", "ประเภทหนัง"],
    "year": ["Release year", "개봉연도", "ปีที่ฉาย"],
    "genre_warn": ["Select at least one genre", "장르를 1개 이상 선택하세요", "เลือกประเภทอย่างน้อย 1 อย่าง"],
    "liked": ["Liked 👍", "좋아함 👍", "ชอบ 👍"],
    "not_liked": ["Not liked 👎", "별로 👎", "ไม่ชอบ 👎"],
    # CNN
    "upload_image": ["Upload Image", "이미지 업로드", "อัปโหลดรูปภาพ"],
    "classify": ["Classify", "분류하기", "จำแนก"],
    "cnn_hint": ["Upload an image and press Classify", "이미지를 올리고 분류하기를 누르세요",
                 "อัปโหลดรูปแล้วกดจำแนก"],
    "pred_class": ["Predicted Class", "예측 클래스", "คลาสที่ทำนาย"],
    "dog": ["🐕 Dog", "🐕 개", "🐕 หมา"],
    "cat": ["🐈 Cat", "🐈 고양이", "🐈 แมว"],
    "other": ["❓ Not a dog or cat", "❓ 개·고양이 아님", "❓ ไม่ใช่หมาหรือแมว"],
    "dog_p": ["Dog", "개", "หมา"],
    "cat_p": ["Cat", "고양이", "แมว"],
    "top5_title": ["🔍 Why this result? — ImageNet Top-5 classes",
                   "🔍 판단 근거 — ImageNet 상위 5개 클래스",
                   "🔍 ทำไมได้ผลนี้? — ImageNet 5 อันดับแรก"],
    "top5_help": ["{model} scores 1,000 ImageNet classes. The Dog % is the sum of 118 dog-breed classes "
                  "and the Cat % is the sum of 5 cat classes; a label is shown only when the sum is 50% or more.",
                  "{model}은 ImageNet 1,000개 클래스의 확률을 계산합니다. 개 확률은 개 품종 118개 클래스의 합, "
                  "고양이 확률은 고양이 5개 클래스의 합이며, 합이 50% 이상일 때만 개/고양이로 판정합니다.",
                  "{model} คำนวณความน่าจะเป็นของ 1,000 คลาสใน ImageNet ค่าหมาคือผลรวมของสายพันธุ์หมา 118 คลาส "
                  "ค่าแมวคือผลรวมของแมว 5 คลาส และจะตัดสินว่าเป็นหมา/แมวก็ต่อเมื่อผลรวมได้ 50% ขึ้นไป"],
    # YOLO
    "conf": ["Confidence threshold", "신뢰도 임계값", "ค่าความเชื่อมั่นขั้นต่ำ"],
    "detect": ["Detect", "탐지하기", "ตรวจจับ"],
    "det_result": ["Detection Result", "탐지 결과", "ผลการตรวจจับ"],
    "original": ["Original", "원본", "ต้นฉบับ"],
    "det_objects": ["Detected Objects", "탐지된 객체", "วัตถุที่ตรวจพบ"],
    "yolo_detail_title": ["🔍 Why this result? — confidence & location of each object",
                          "🔍 판단 근거 — 객체별 신뢰도와 위치",
                          "🔍 ทำไมได้ผลนี้? — ความมั่นใจและตำแหน่งของแต่ละวัตถุ"],
    "yolo_detail_help": ["{model} finds the 80 COCO object classes. Confidence = how sure the model is; "
                         "only boxes above the threshold are shown. x1, y1 = top-left and x2, y2 = bottom-right "
                         "corner of the box (pixels). Objects outside the 80 classes (e.g. balloons) may be "
                         "labeled as the closest class.",
                         "{model}은 COCO 데이터셋의 80개 클래스를 찾습니다. 신뢰도는 모델이 얼마나 확신하는지이며, "
                         "임계값 이상인 박스만 표시합니다. x1, y1은 박스의 왼쪽 위, x2, y2는 오른쪽 아래 좌표(픽셀)입니다. "
                         "80개 클래스에 없는 물체(예: 풍선)는 가장 비슷한 클래스로 잘못 표시될 수 있습니다.",
                         "{model} ค้นหาวัตถุ 80 คลาสของชุดข้อมูล COCO ค่าความมั่นใจคือโมเดลมั่นใจแค่ไหน "
                         "และจะแสดงเฉพาะกรอบที่เกินค่าขั้นต่ำ x1, y1 คือมุมซ้ายบน x2, y2 คือมุมขวาล่างของกรอบ (พิกเซล) "
                         "วัตถุที่ไม่อยู่ใน 80 คลาส (เช่น ลูกโป่ง) อาจถูกทายเป็นคลาสที่ใกล้เคียงที่สุด"],
    "col_object": ["Object", "객체", "วัตถุ"],
    "col_conf": ["Confidence", "신뢰도", "ความมั่นใจ"],
    "col_class": ["Class", "클래스", "คลาส"],
    "col_prob": ["Probability", "확률", "ความน่าจะเป็น"],
    "no_objects": ["No objects detected. Try a lower threshold.",
                   "탐지된 객체가 없습니다. 임계값을 낮춰 보세요.",
                   "ไม่พบวัตถุ ลองลดค่าความเชื่อมั่น"],
    # RAG
    "upload_doc": ["Upload Document", "문서 업로드", "อัปโหลดเอกสาร"],
    "upload": ["Upload", "업로드", "อัปโหลด"],
    "embedding": ["Embedding...", "임베딩 중...", "กำลังทำ embedding..."],
    "chunks": ["chunks", "개 조각", "ชิ้น"],
    "saved_docs": ["📚 Saved documents", "📚 저장된 문서", "📚 เอกสารที่เก็บไว้"],
    "delete_all": ["Delete all", "전체 삭제", "ลบทั้งหมด"],
    "no_docs": ["No documents", "문서가 없습니다", "ยังไม่มีเอกสาร"],
    "q_placeholder": ["Type your question...", "질문을 입력하세요...", "พิมพ์คำถาม..."],
    "topk": ["Chunks to search (top-k)", "검색 조각 수 (top-k)", "จำนวนชิ้นที่ค้นหา (top-k)"],
    "enter_q": ["Please enter a question", "질문을 입력하세요", "กรุณากรอกคำถาม"],
    "answering": ["Generating answer...", "답변 생성 중...", "กำลังสร้างคำตอบ..."],
    "answer": ["Answer", "답변", "คำตอบ"],
    "sources": ["Sources", "출처", "แหล่งอ้างอิง"],
    "source_chunks": ["Source chunks", "근거 조각", "ชิ้นที่ใช้อ้างอิง"],
    # auth (로그인 / ล็อกอิน)
    "login": ["Log in", "로그인", "เข้าสู่ระบบ"],
    "register": ["Sign up", "회원가입", "สมัครสมาชิก"],
    "logout": ["Log out", "로그아웃", "ออกจากระบบ"],
    "username": ["User ID", "아이디", "ไอดีผู้ใช้"],
    "username_help": ["3–20 letters, numbers or _", "영문·숫자·_ 3~20자", "ตัวอักษร ตัวเลข หรือ _ 3–20 ตัว"],
    "password": ["Password", "비밀번호", "รหัสผ่าน"],
    "password2": ["Confirm password", "비밀번호 확인", "ยืนยันรหัสผ่าน"],
    "pw_help": ["At least 6 characters", "6자 이상", "อย่างน้อย 6 ตัวอักษร"],
    "pw_mismatch": ["Passwords do not match", "비밀번호가 일치하지 않습니다", "รหัสผ่านไม่ตรงกัน"],
    "login_sub": ["Log in to try the AI modules", "로그인하고 AI 모듈을 체험하세요",
                  "เข้าสู่ระบบเพื่อทดลองโมดูล AI"],
    "welcome": ["Welcome", "환영합니다", "ยินดีต้อนรับ"],
    "session_expired": ["Your session expired. Please log in again.", "세션이 만료되었습니다. 다시 로그인하세요.",
                        "เซสชันหมดอายุ กรุณาเข้าสู่ระบบใหม่"],
    "role_admin": ["Admin", "관리자", "แอดมิน"],
    "role_user": ["User", "일반 사용자", "ผู้ใช้ทั่วไป"],
    "admin_page": ["🛡️ Admin", "🛡️ 관리자", "🛡️ แอดมิน"],
    "asking_as": ["Asking as", "작성자", "ถามในชื่อ"],
    "id_auto": ["Question ID is created automatically", "질문 ID는 자동으로 만들어집니다",
                "รหัสคำถามสร้างให้อัตโนมัติ"],
    "my_questions": ["My questions", "내 질문", "คำถามของฉัน"],
    "all_questions": ["All questions (admin)", "전체 질문 (관리자)", "คำถามทั้งหมด (แอดมิน)"],
    "edit_reply": ["✏️ Edit reply", "✏️ 답변 수정", "✏️ แก้คำตอบ"],
    "edited_by": ["edited by", "수정:", "แก้โดย"],
    "delete": ["🗑️ Delete", "🗑️ 삭제", "🗑️ ลบ"],
    "deleted": ["Deleted", "삭제됨", "ลบแล้ว"],
    "delete_all_q": ["🗑️ Delete all questions", "🗑️ 질문 전체 삭제", "🗑️ ลบคำถามทั้งหมด"],
    "confirm_delete": ["Yes, delete", "네, 삭제합니다", "ใช่ ลบเลย"],
    "admin_title": ["Admin Dashboard", "관리자 대시보드", "แดชบอร์ดแอดมิน"],
    "admin_sub": ["Manage users, replies and settings", "사용자·답변·설정 관리",
                  "จัดการผู้ใช้ คำตอบ และการตั้งค่า"],
    "users": ["Users", "사용자", "ผู้ใช้"],
    "questions": ["Questions", "질문", "คำถาม"],
    "documents": ["Documents", "문서", "เอกสาร"],
    "role": ["Role", "권한", "สิทธิ์"],
    "joined": ["Joined", "가입일", "วันที่สมัคร"],
    "last_login": ["Last login", "최근 로그인", "เข้าสู่ระบบล่าสุด"],
    "make_admin": ["⬆️ Make admin", "⬆️ 관리자로", "⬆️ ตั้งเป็นแอดมิน"],
    "make_user": ["⬇️ Make user", "⬇️ 일반으로", "⬇️ ตั้งเป็นผู้ใช้"],
    "you": ["(you)", "(나)", "(คุณ)"],
    "manage_q": ["Manage questions", "질문 관리", "จัดการคำถาม"],
    "manage_rag": ["RAG documents", "RAG 문서", "เอกสาร RAG"],
    "admin_only": ["Admins only", "관리자만 볼 수 있습니다", "เฉพาะแอดมิน"],
    "signup_link": ["Sign up with a user ID", "아이디로 회원가입", "สมัครสมาชิกด้วยไอดี"],
    "forgot": ["Forgot password?", "비밀번호를 잊으셨나요?", "ลืมรหัสผ่าน?"],
    "forgot_msg": ["Ask the admin to reset your password. They can set a new one from the Admin page.",
                   "관리자에게 비밀번호 재설정을 요청하세요. 관리자 페이지에서 새 비밀번호를 정할 수 있어요.",
                   "ติดต่อแอดมินเพื่อรีเซ็ตรหัสผ่าน แอดมินตั้งรหัสใหม่ให้ได้จากหน้าแอดมิน"],
    "have_account": ["Already have an account? Log in", "이미 계정이 있나요? 로그인", "มีบัญชีแล้ว? เข้าสู่ระบบ"],
    "reset_pw": ["🔑 New password", "🔑 새 비밀번호", "🔑 ตั้งรหัสใหม่"],
    # contact admin (support chat)
    "contact_admin": ["💬 Contact admin", "💬 관리자 문의", "💬 ติดต่อแอดมิน"],
    "support_sub": ["Chat with the admin about your account, bugs or anything else",
                    "계정·오류 등 무엇이든 관리자와 채팅으로 문의하세요",
                    "คุยกับแอดมินเรื่องบัญชี ปัญหา หรือเรื่องอื่น ๆ"],
    "topic": ["Topic", "주제", "หัวข้อ"],
    "tp_password": ["Password", "비밀번호", "รหัสผ่าน"],
    "tp_account": ["Account", "계정", "บัญชี"],
    "tp_bug": ["Bug report", "오류 신고", "แจ้งปัญหา"],
    "tp_other": ["Other", "기타", "อื่น ๆ"],
    "write_msg": ["Write a message to the admin...", "관리자에게 보낼 메시지...", "พิมพ์ข้อความถึงแอดมิน..."],
    "pw_req": ["Hello, I forgot my password. Could you reset it for me?",
               "안녕하세요, 비밀번호를 잊어버렸어요. 재설정 부탁드립니다.",
               "สวัสดีค่ะ ลืมรหัสผ่าน รบกวนช่วยรีเซ็ตให้หน่อยค่ะ"],
    "send_admin": ["Send to admin", "관리자에게 보내기", "ส่งถึงแอดมิน"],
    "recover_title": ["Reset with your recovery code", "복구 코드로 재설정", "รีเซ็ตด้วยรหัสกู้คืน"],
    "recover_sub": ["Enter your user ID and the recovery code you got at sign-up to get a temporary password.",
                    "가입할 때 받은 복구 코드와 아이디를 넣으면 임시 비밀번호를 받을 수 있어요.",
                    "ใส่ไอดีกับรหัสกู้คืนที่ได้ตอนสมัคร เพื่อรับรหัสผ่านชั่วคราว"],
    "recovery_code": ["Recovery code", "복구 코드", "รหัสกู้คืน"],
    "get_temp": ["Get a temporary password", "임시 비밀번호 받기", "รับรหัสผ่านชั่วคราว"],
    "temp_pw": ["Temporary password", "임시 비밀번호", "รหัสผ่านชั่วคราว"],
    "new_recovery": ["Your NEW recovery code (the old one no longer works)",
                     "새 복구 코드 (예전 코드는 더 이상 쓸 수 없어요)",
                     "รหัสกู้คืนใหม่ (รหัสเดิมใช้ไม่ได้แล้ว)"],
    "change_after": ["Log in with the temporary password, then change it in the 👤 menu.",
                     "임시 비밀번호로 로그인한 뒤 👤 메뉴에서 비밀번호를 바꾸세요.",
                     "ล็อกอินด้วยรหัสชั่วคราว แล้วเปลี่ยนรหัสในเมนู 👤"],
    "no_recovery": ["No recovery code? Chat with the admin below 👇",
                    "복구 코드가 없나요? 아래에서 관리자와 채팅하세요 👇",
                    "ไม่มีรหัสกู้คืน? คุยกับแอดมินด้านล่าง 👇"],
    "recovery_notice": ["Save this recovery code now. If you forget your password, it gives you a temporary one. "
                        "It is shown only once.",
                        "지금 이 복구 코드를 저장하세요. 비밀번호를 잊었을 때 임시 비밀번호를 받을 수 있어요. "
                        "한 번만 보여 줍니다.",
                        "บันทึกรหัสกู้คืนนี้ไว้ตอนนี้ ถ้าลืมรหัสผ่านจะใช้รับรหัสชั่วคราวได้ แสดงแค่ครั้งเดียว"],
    "saved_it": ["I saved it", "저장했어요", "บันทึกแล้ว"],
    "change_pw": ["🔒 Change password", "🔒 비밀번호 변경", "🔒 เปลี่ยนรหัสผ่าน"],
    "cur_pw": ["Current password", "현재 비밀번호", "รหัสผ่านปัจจุบัน"],
    "new_pw": ["New password (6+ characters)", "새 비밀번호 (6자 이상)", "รหัสผ่านใหม่ (6 ตัวขึ้นไป)"],
    "rate_q": ["Was this answer helpful?", "답변이 도움이 되었나요?", "คำตอบนี้มีประโยชน์ไหม?"],
    "user_rating": ["User rating", "사용자 평가", "คะแนนจากผู้ใช้"],
    "ratings": ["Ratings", "답변 평가", "คะแนนคำตอบ"],
    "usage_chart": ["📊 Usage by module", "📊 모듈별 사용량", "📊 การใช้งานแต่ละโมดูล"],
    "signup_chart": ["📈 Sign-ups per day (14 days)", "📈 일별 가입자 (14일)", "📈 คนสมัครต่อวัน (14 วัน)"],
    "low_rated": ["👎 Low-rated answers", "👎 낮은 평가 답변", "👎 คำตอบที่ได้คะแนนต่ำ"],
    "low_rated_none": ["No 👎 answers. Editing an answer clears its rating.",
                       "👎 받은 답변이 없어요. 답변을 고치면 평가가 초기화돼요.",
                       "ไม่มีคำตอบที่ได้ 👎 ถ้าแก้คำตอบ คะแนนจะถูกรีเซ็ต"],
    "export_csv": ["📥 Download Q&A (CSV)", "📥 Q&A 다운로드 (CSV)", "📥 ดาวน์โหลด Q&A (CSV)"],
    "my_history": ["🕘 My history", "🕘 내 기록", "🕘 ประวัติของฉัน"],
    "history_sub": ["Your past CNN, YOLO, ML and RAG results", "지금까지의 CNN·YOLO·ML·RAG 결과",
                    "ผล CNN, YOLO, ML และ RAG ที่ผ่านมา"],
    "all": ["All", "전체", "ทั้งหมด"],
    "module": ["Module", "모듈", "โมดูล"],
    "clear_history": ["🗑️ Clear history", "🗑️ 기록 지우기", "🗑️ ล้างประวัติ"],
    "history_empty": ["No history yet. Try a module and your results will show up here.",
                      "아직 기록이 없어요. 모듈을 사용하면 결과가 여기에 쌓여요.",
                      "ยังไม่มีประวัติ ลองใช้โมดูลแล้วผลจะแสดงที่นี่"],
    "keep_signed": ["Keep me signed in (7 days)", "로그인 상태 유지 (7일)", "จดจำการเข้าสู่ระบบ (7 วัน)"],
    "keep_help": ["Saves a login cookie in this browser so you stay signed in after refreshing. "
                  "Don't use it on a shared computer. Log out to delete it.",
                  "이 브라우저에 로그인 쿠키를 저장해 새로고침해도 로그인이 유지돼요. "
                  "공용 컴퓨터에서는 쓰지 마세요. 로그아웃하면 삭제돼요.",
                  "บันทึก cookie การล็อกอินในเบราว์เซอร์นี้ รีเฟรชแล้วยังล็อกอินอยู่ "
                  "ไม่ควรใช้กับคอมพิวเตอร์สาธารณะ ออกจากระบบแล้ว cookie จะถูกลบ"],
    "n_about": ["🏗️ System", "🏗️ 시스템 구조", "🏗️ โครงสร้างระบบ"],
    "about_title": ["System architecture (MVC)", "시스템 구조 (MVC)", "โครงสร้างระบบ (MVC)"],
    "about_sub": ["How the web app is split into View, Controller and Model, and every API it exposes",
                  "웹앱을 View·Controller·Model로 나눈 구조와 전체 API",
                  "โครงสร้างแบ่งเป็น View · Controller · Model และ API ทั้งหมด"],
    "mvc_view": ["What the user sees and clicks (Streamlit)", "사용자가 보고 누르는 화면 (Streamlit)",
                 "หน้าจอที่ผู้ใช้เห็นและกด (Streamlit)"],
    "mvc_ctrl": ["Receives requests, checks login/permissions, calls the right model (FastAPI)",
                 "요청을 받아 로그인·권한을 확인하고 알맞은 모델을 호출 (FastAPI)",
                 "รับคำขอ ตรวจล็อกอิน/สิทธิ์ แล้วเรียกโมเดลที่ถูกต้อง (FastAPI)"],
    "mvc_model": ["AI models and stored data", "AI 모델과 저장 데이터", "โมเดล AI และข้อมูลที่เก็บไว้"],
    "mvc_flow": ["Flow: Streamlit → HTTP (Bearer token) → FastAPI router → model / SQLite → JSON → Streamlit. "
                 "Two servers: 8000 (webhook, ML, RAG, auth) and 8001 (PyTorch: CNN, YOLO) so xgboost and torch "
                 "never share a process.",
                 "흐름: Streamlit → HTTP(Bearer 토큰) → FastAPI 라우터 → 모델 / SQLite → JSON → Streamlit. "
                 "서버 2개: 8000(웹훅·ML·RAG·인증), 8001(PyTorch: CNN·YOLO) — xgboost와 torch를 한 프로세스에 두지 않음.",
                 "ลำดับ: Streamlit → HTTP (Bearer token) → FastAPI router → โมเดล / SQLite → JSON → Streamlit "
                 "แยก 2 เซิร์ฟเวอร์: 8000 (webhook, ML, RAG, auth) และ 8001 (PyTorch: CNN, YOLO) "
                 "เพื่อไม่ให้ xgboost กับ torch อยู่ใน process เดียวกัน"],
    "api_list": ["API endpoints (live from OpenAPI)", "API 목록 (OpenAPI에서 실시간)", "รายการ API (ดึงสดจาก OpenAPI)"],
    "description": ["Description", "설명", "คำอธิบาย"],
    "sys_status": ["🔥 System status", "🔥 시스템 상태", "🔥 สถานะระบบ"],
    "warmup": ["🔥 Warm up models", "🔥 모델 미리 불러오기", "🔥 วอร์มอัปโมเดล"],
    "warming": ["Loading CNN and YOLO into memory...", "CNN·YOLO를 메모리에 올리는 중...",
                "กำลังโหลด CNN และ YOLO เข้าหน่วยความจำ..."],
    "check_gemini": ["🔌 Check Gemini", "🔌 Gemini 확인", "🔌 เช็ก Gemini"],
    "backup_title": ["💾 Database backup", "💾 데이터베이스 백업", "💾 สำรองฐานข้อมูล"],
    "backup_help": ["Reboot on Streamlit Cloud erases the server disk. Download a backup before rebooting and "
                    "restore it afterwards (users, Q&A, history, chats).",
                    "Streamlit Cloud에서 Reboot하면 서버 디스크가 지워져요. Reboot 전에 백업을 받고 "
                    "그 뒤에 복원하세요 (사용자·Q&A·기록·문의).",
                    "Reboot บน Streamlit Cloud จะล้างดิสก์ของเซิร์ฟเวอร์ ให้ดาวน์โหลดไฟล์สำรองก่อน Reboot "
                    "แล้วกู้คืนหลังจากนั้น (ผู้ใช้ Q&A ประวัติ แชท)"],
    "make_backup": ["Prepare backup", "백업 만들기", "เตรียมไฟล์สำรอง"],
    "download_backup": ["⬇️ Download backup (.db)", "⬇️ 백업 다운로드 (.db)", "⬇️ ดาวน์โหลดไฟล์สำรอง (.db)"],
    "restore_file": ["Restore from a backup file", "백업 파일로 복원", "กู้คืนจากไฟล์สำรอง"],
    "restore": ["Restore", "복원", "กู้คืน"],
    "restored": ["Restored:", "복원 완료:", "กู้คืนแล้ว:"],
    "show_cam": ["🔥 Show Grad-CAM (where the model looked)", "🔥 Grad-CAM 보기 (모델이 본 곳)",
                 "🔥 ดู Grad-CAM (จุดที่โมเดลดู)"],
    "cam_caption": ["Red = areas that most raised the score for '{cls}'", "빨간 곳 = '{cls}' 점수를 가장 높인 영역",
                    "สีแดง = บริเวณที่ทำให้คะแนนของ '{cls}' สูงที่สุด"],
    "shap_title": ["📊 Why this prediction? (SHAP)", "📊 왜 이렇게 예측했나요? (SHAP)", "📊 ทำไมทายแบบนี้? (SHAP)"],
    "shap_help": ["Red pushes toward 'survived', blue toward 'not survived' (XGBoost TreeSHAP, log-odds).",
                  "빨강은 '생존' 쪽, 파랑은 '사망' 쪽으로 미는 정도예요 (XGBoost TreeSHAP, log-odds).",
                  "สีแดงดันไปทาง 'รอด' สีน้ำเงินดันไปทาง 'ไม่รอด' (XGBoost TreeSHAP, log-odds)"],
    "shap_help_mv": ["Red pushes toward 'liked' (rating ≥ 4), blue toward 'not liked' (XGBoost TreeSHAP, log-odds).",
                     "빨강은 '좋아함'(평점 4 이상) 쪽, 파랑은 '안 좋아함' 쪽으로 미는 정도예요 (XGBoost TreeSHAP, log-odds).",
                     "สีแดงดันไปทาง 'ชอบ' (คะแนน ≥ 4) สีน้ำเงินดันไปทาง 'ไม่ชอบ' (XGBoost TreeSHAP, log-odds)"],
    "model_details": ["📈 Model comparison & test results", "📈 모델 비교 · 테스트 결과", "📈 เทียบโมเดลและผลบนชุดทดสอบ"],
    "compare_all": ["⚖️ Compare all 4 models", "⚖️ 4개 모델 모두 비교", "⚖️ เทียบทั้ง 4 โมเดล"],
    "comparing": ["Running", "실행 중", "กำลังรัน"],
    "compare_title": ["⚖️ Model comparison (same image)", "⚖️ 모델 비교 (같은 사진)", "⚖️ เทียบโมเดล (รูปเดียวกัน)"],
    "compare_help": ["★ = course default. The first run of a model includes download/loading time.",
                     "★ = 수업 기본 모델. 처음 쓰는 모델은 다운로드·로딩 시간이 포함돼요.",
                     "★ = โมเดลที่อาจารย์กำหนด รอบแรกของแต่ละโมเดลรวมเวลาดาวน์โหลด/โหลดด้วย"],
    "time_s": ["Time (s)", "시간(초)", "เวลา (วินาที)"],
    "objects": ["Objects", "객체", "วัตถุ"],
    "contact_guest": ["💬 Contact admin (no login needed)", "💬 관리자 문의 (로그인 없이 가능)",
                      "💬 ติดต่อแอดมิน (ไม่ต้องล็อกอิน)"],
    "your_code": ["Your chat code:", "내 문의 코드:", "รหัสแชทของคุณ:"],
    "save_code": ["save it to come back to this chat later", "나중에 이 대화를 다시 보려면 저장하세요",
                  "จดไว้เพื่อกลับมาคุยต่อภายหลัง"],
    "new_chat": ["Start a new chat", "새 문의 시작", "เริ่มแชทใหม่"],
    "have_code": ["Already have a code? Continue your chat", "코드가 있나요? 대화 이어 하기",
                  "มีรหัสแล้ว? คุยต่อ"],
    "open_chat": ["Open", "열기", "เปิด"],
    "enter_id": ["Please enter your user ID first", "먼저 아이디를 입력하세요", "กรุณากรอกไอดีก่อน"],
    "ticket_sent": ["Sent! Keep this code to check the reply:", "전송됨! 답변 확인용 코드를 저장하세요:",
                    "ส่งแล้ว! จดรหัสนี้ไว้เพื่อดูคำตอบ:"],
    "check_reply": ["Check a reply with your code", "코드로 답변 확인", "ดูคำตอบด้วยรหัส"],
    "code": ["Code", "코드", "รหัส"],
    "check": ["Check", "확인", "ตรวจ"],
    "no_reply_yet": ["No reply yet. Please check again later.", "아직 답변이 없어요. 나중에 다시 확인하세요.",
                     "ยังไม่มีคำตอบ ลองเช็กใหม่ภายหลัง"],
    "st_open": ["Waiting", "답변 대기", "รอตอบ"],
    "st_answered": ["Answered", "답변 완료", "ตอบแล้ว"],
    "st_resolved": ["Resolved", "해결됨", "เสร็จสิ้น"],
    "past_chats": ["Past conversations", "지난 문의", "การสนทนาก่อนหน้า"],
    "new_chat_hint": ["Choose a topic and send your first message.", "주제를 고르고 첫 메시지를 보내세요.",
                      "เลือกหัวข้อแล้วส่งข้อความแรก"],
    "inbox": ["💬 Inbox", "💬 문의함", "💬 กล่องข้อความ"],
    "inbox_empty": ["No messages", "문의가 없습니다", "ยังไม่มีข้อความ"],
    "reply": ["Reply", "답장", "ตอบกลับ"],
    "mark_resolved": ["✅ Mark resolved", "✅ 해결 처리", "✅ ปิดเรื่อง"],
    "reopen": ["↩ Reopen", "↩ 다시 열기", "↩ เปิดใหม่"],
    "pw_hint_admin": ["Tip: reset this user's password with 🔑 in the Users table, then reply with the new one.",
                      "팁: 사용자 표의 🔑로 비밀번호를 바꾼 뒤 새 비밀번호를 답장하세요.",
                      "เคล็ดลับ: ตั้งรหัสใหม่ด้วย 🔑 ในตารางผู้ใช้ แล้วตอบกลับพร้อมรหัสใหม่"],
    "pw_changed": ["Password changed", "비밀번호를 바꿨습니다", "เปลี่ยนรหัสผ่านแล้ว"],
    # theme
    "theme": ["Color theme", "색상 테마", "ธีมสี"],
    "th_light": ["Light", "밝게", "สว่าง"],
    "th_sepia": ["Sepia", "세피아", "ซีเปีย"],
    "th_dim": ["Dim", "어둡게", "มืด"],
    "th_black": ["Black", "검정", "ดำ"],
    # model choice + AI recommend
    "model": ["Model", "모델", "โมเดล"],
    "default_model": ["course default", "수업 기본", "ค่าเริ่มต้นของวิชา"],
    "ai_recommend": ["✨ AI recommend", "✨ AI 추천", "✨ ให้ AI แนะนำ"],
    "recommending": ["Running all 4 models, then Gemini compares their results with the image...",
                     "4개 모델을 모두 실행한 뒤 Gemini가 사진과 결과를 비교하는 중...",
                     "กำลังรันทั้ง 4 โมเดล แล้วให้ Gemini เทียบผลกับรูป..."],
    "rec_title": ["AI recommends", "AI 추천 모델", "AI แนะนำ"],
    "use_model": ["Use this model", "이 모델 사용", "ใช้โมเดลนี้"],
    "rec_using": ["✅ Already using it", "✅ 이미 사용 중", "✅ ใช้อยู่แล้ว"],
    "rec_fail": ["AI recommendation is unavailable right now, so the course default is suggested.",
                 "지금은 AI 추천을 쓸 수 없어 수업 기본 모델을 제안합니다.",
                 "ตอนนี้ใช้ AI แนะนำไม่ได้ จึงเสนอโมเดลเริ่มต้นของวิชาแทน"],
    "used_model": ["Model used", "사용한 모델", "โมเดลที่ใช้"],
    "speed": ["speed", "속도", "ความเร็ว"],
    # samples (데모용 샘플 / ไฟล์ตัวอย่างสำหรับสาธิต)
    "or_sample": ["…or try a sample", "…또는 샘플로 체험하기", "…หรือลองใช้ไฟล์ตัวอย่าง"],
    "use": ["Use", "사용", "ใช้"],
    "using_sample": ["Using", "사용 중", "กำลังใช้"],
    "url_ph": ["🔗 Paste an image URL (https://...)", "🔗 이미지 주소 붙여넣기 (https://...)",
               "🔗 วางลิงก์รูปภาพ (https://...)"],
    "load": ["Load", "불러오기", "โหลด"],
    "url_fail": ["Could not load the image", "이미지를 불러오지 못했습니다", "โหลดรูปไม่ได้"],
    "url_bad": ["Invalid or blocked URL", "잘못되었거나 허용되지 않는 주소입니다", "ลิงก์ไม่ถูกต้องหรือไม่อนุญาต"],
    "url_too_big": ["Image is larger than 10MB", "이미지가 10MB보다 큽니다", "รูปใหญ่เกิน 10MB"],
    "url_not_image": ["This link is not an image. Right-click the picture → Copy image address",
                      "이미지 주소가 아닙니다. 사진 우클릭 → 이미지 주소 복사를 사용하세요",
                      "ลิงก์นี้ไม่ใช่รูปภาพ ให้คลิกขวาที่รูป → คัดลอกที่อยู่รูปภาพ"],
    "s_dog": ["Samoyed", "사모예드", "ซามอยด์"],
    "s_corgi": ["Corgi", "코기", "คอร์กี้"],
    "s_shepherd": ["German Shepherd", "저먼 셰퍼드", "เยอรมันเชพเพิร์ด"],
    "s_cat": ["Tabby cat", "고등어 고양이", "แมวลายสลิด"],
    "s_persian": ["Persian", "페르시안", "เปอร์เซีย"],
    "s_golden": ["Golden Retriever", "골든 리트리버", "โกลเด้น รีทรีฟเวอร์"],
    "s_kitten": ["Kitten", "아기 고양이", "ลูกแมว"],
    "s_sports_car": ["Sports car", "스포츠카", "รถสปอร์ต"],
    "s_zebra": ["Zebra", "얼룩말", "ม้าลาย"],
    "s_desk": ["Office desk", "사무실 책상", "โต๊ะทำงาน"],
    "s_elephants": ["Elephants", "코끼리 떼", "ฝูงช้าง"],
    "s_pizza": ["Pizza", "피자", "พิซซ่า"],
    "s_beagles": ["Beagles", "비글", "บีเกิล"],
    "s_airport": ["Airport", "공항", "สนามบิน"],
    "s_bike": ["Cyclist", "자전거 타는 사람", "คนปั่นจักรยาน"],
    "s_teddy": ["Teddy bear", "곰 인형", "ตุ๊กตาหมี"],
    "s_siamese": ["Siamese", "샴", "วิเชียรมาศ"],
    "s_fruits": ["Fruits", "과일", "ผลไม้"],
    "s_street_bus": ["Street & bus", "거리와 버스", "ถนนและรถบัส"],
    "s_beach_kites": ["Beach & kites", "해변과 연", "ชายหาดและว่าว"],
    "sample_doc": ["📄 Upload sample document (shop FAQ)", "📄 샘플 문서 업로드 (쇼핑몰 FAQ)",
                   "📄 อัปโหลดเอกสารตัวอย่าง (FAQ ร้านค้า)"],
    "download_sample": ["⬇️ View sample file", "⬇️ 샘플 파일 보기", "⬇️ ดูไฟล์ตัวอย่าง"],
    "sample_qs": ["Sample questions", "예시 질문", "คำถามตัวอย่าง"],
    "sq1": ["How do I get a refund?", "환불은 어떻게 하나요?", "ขอคืนเงินได้อย่างไร?"],
    "sq2": ["Is shipping free?", "배송비는 무료인가요?", "ส่งฟรีไหม?"],
    "sq3": ["When do my points expire?", "적립금은 언제 소멸되나요?", "แต้มสมาชิกหมดอายุเมื่อไร?"],
}

if "lang" not in st.session_state:
    ql = st.query_params.get("lang", "ko")
    st.session_state.lang = ql if ql in LANGS else "ko"


def t(key: str) -> str:
    lang = st.session_state.get("lang", "ko")
    return TEXT[key][list(LANGS).index(lang if lang in LANGS else "ko")]


LANG_SHORT = {"en": "ENG", "ko": "한", "th": "ไทย"}


def _set_lang(code: str):
    st.session_state.lang = code
    st.query_params["lang"] = code


with st.spinner(t("backend_starting")):
    _ready = _wait_backends()
if not _ready:
    st.warning(t("backend_not_ready"))

# ---------------------------------------------------------------------------
# 🍪 로그인 유지 (쿠키, 7일) — 새로고침해도 다시 로그인하지 않음
# 🍪 จำการล็อกอิน (cookie 7 วัน) — รีเฟรชแล้วไม่ต้องล็อกอินใหม่
# ---------------------------------------------------------------------------
COOKIE = "hub_token"
COOKIE_DAYS = 7


def _cookie_js(value: str, max_age: int) -> str:
    return (f"<script>window.parent.document.cookie = '{COOKIE}={value}; path=/; "
            f"max-age={max_age}; SameSite=Lax';</script>")


def _resume_session(tok: str) -> bool:
    try:
        _r = requests.get(API + "/api/auth/me", headers={"Authorization": f"Bearer {tok}"}, timeout=5)
        if _r.ok:
            st.session_state.token, st.session_state.user = tok, _r.json()
            return True
    except Exception:
        pass
    return False


# ① 브라우저 JS가 쿠키를 읽어 ?resume= 로 넘겨준 경우 (Streamlit Cloud는 서버에서 쿠키를 못 읽음)
# ① JS อ่าน cookie แล้วส่งมาทาง ?resume= (บน Streamlit Cloud เซิร์ฟเวอร์อ่าน cookie เองไม่ได้)
_resume = st.query_params.get("resume")
if _resume:
    del st.query_params["resume"]                 # 주소창에서 바로 지움 / ลบออกจาก URL ทันที
    if not st.session_state.get("token") and not _resume_session(_resume):
        st.session_state.cookie_action = "clear"  # 만료된 쿠키 삭제 / ลบ cookie ที่หมดอายุ
# ② 로컬·Docker 에서는 서버가 쿠키를 바로 읽을 수 있음 / local·Docker อ่าน cookie ได้เลย
if (not st.session_state.get("token") and not st.session_state.get("logged_out")
        and not st.session_state.get("cookie_checked")):
    st.session_state.cookie_checked = True
    try:
        _tok = None if os.getenv("HUB_DISABLE_CTX_COOKIES") else st.context.cookies.get(COOKIE)
    except Exception:
        _tok = None
    if _tok:
        _resume_session(_tok)

# 쿠키가 있으면 ?resume= 로 한 번 다시 불러오기 (15초에 한 번까지 → 무한 새로고침 방지)
# มี cookie → โหลดใหม่พร้อม ?resume= หนึ่งครั้ง (ไม่เกิน 1 ครั้ง/15 วินาที กันรีเฟรชวนซ้ำ)
RESUME_JS = """<script>
(function () {
  const P = window.parent;
  const m = P.document.cookie.match(/(?:^|; )%s=([^;]+)/);
  if (!m) return;
  const k = 'hub_resume_at', last = +(P.sessionStorage.getItem(k) || 0);
  if (Date.now() - last < 15000) return;
  P.sessionStorage.setItem(k, String(Date.now()));
  const u = new URL(P.location.href);
  u.searchParams.set('resume', m[1]);
  // iframe(sandbox)에서는 이동이 막혀서, 부모 페이지에 스크립트를 넣어 실행
  // iframe ถูก sandbox ห้ามเปลี่ยนหน้า จึงฝังสคริปต์ให้หน้าหลักเป็นคนสั่ง
  const sc = P.document.createElement('script');
  sc.textContent = 'location.replace(' + JSON.stringify(u.toString()) + ')';
  P.document.body.appendChild(sc);
})();
</script>""" % COOKIE


def auth_headers() -> dict:
    tok = st.session_state.get("token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def call(method, path, timeout=10, base=None, quiet=False, **kw):
    try:
        r = requests.request(method, (base or API) + path, timeout=timeout,
                             headers=auth_headers(), **kw)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        if e.response.status_code == 401 and st.session_state.get("token"):
            st.session_state.pop("token", None)      # 세션 만료 → 로그인 화면 / หมดอายุ → หน้าล็อกอิน
            st.session_state.pop("user", None)
            st.session_state.auth_msg = t("session_expired")
            st.rerun()
        detail = ""
        try:
            detail = e.response.json().get("detail", "")
        except Exception:
            detail = e.response.text[:300]
        if not quiet:
            st.error(f"{t('req_failed')} ({e.response.status_code}): {detail}")
        return None
    except Exception as e:
        st.error(f"{t('conn_failed')}: {e}")
        return None


# ---------------------------------------------------------------------------
# Navigation — URL ?page=...&lang=... 로 유지
# ---------------------------------------------------------------------------
PAGES = ["home", "auto_reply", "ml", "ml_titanic", "ml_movielens", "cnn", "yolo", "rag", "admin", "support",
         "history", "about"]

if "page" not in st.session_state:
    qp = st.query_params.get("page", "home")
    st.session_state.page = qp if qp in PAGES else "home"


def go(page: str):
    st.session_state.page = page
    st.query_params["page"] = page


def svg(paths: str, size: int = 48, color: str = PURPLE) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round">{paths}</svg>')


ICONS = {
    "auto_reply": '<path d="M4 5h16v11H9l-5 4z"/><path d="M8 9h8"/><path d="M8 12h5"/>',
    "ml": '<path d="M4 20h16"/><path d="M7 16v-4"/><path d="M12 16V8"/><path d="M17 16V5"/>',
    "cnn": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/>'
           '<path d="M21 16l-5-5-8 9"/>',
    "yolo": '<path d="M4 8V4h4"/><path d="M16 4h4v4"/><path d="M20 16v4h-4"/><path d="M8 20H4v-4"/>'
            '<rect x="8.5" y="8.5" width="7" height="7" rx="1"/>',
    "rag": '<path d="M13 3H6v18h5"/><path d="M13 3l5 5v3"/><circle cx="16" cy="16" r="3"/>'
           '<path d="M18.2 18.2L21 21"/>',
}
MODULES = ["auto_reply", "ml", "cnn", "yolo", "rag"]
# 모듈별 색·모델 태그 / สีและชื่อโมเดลของแต่ละโมดูล
META = {
    "auto_reply": ("#4F6BED", ["Gemini", "Webhook"]),
    "ml": ("#F28C1A", ["XGBoost", "scikit-learn"]),
    "cnn": ("#2EB35C", ["ResNet-18", "PyTorch"]),
    "yolo": ("#E5484D", ["YOLOv8n", "Ultralytics"]),
    "rag": ("#13A8A8", ["LangChain", "Gemini Embedding"]),
}
GITHUB = "https://github.com/apcyssr/y2s2-final-term-project"
ASSETS = Path(__file__).resolve().parent / "assets"   # frontend/assets/ 에 이미지 넣기
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".avif": "image/avif"}


@st.cache_data
def img_uri(name: str):
    """frontend/assets/<name>.* 이미지를 data URI로 / แปลงรูปเป็น data URI (ไม่มีไฟล์ → None)"""
    for p in sorted(ASSETS.glob(name + ".*")):
        if p.suffix.lower() in MIME:
            return f"data:{MIME[p.suffix.lower()]};base64,{base64.b64encode(p.read_bytes()).decode()}"
    return None


# ---------------------------------------------------------------------------
# 샘플 파일 (frontend/samples/) — 인터넷에서 파일을 찾지 않고 바로 시연
# ไฟล์ตัวอย่าง — สาธิตได้ทันทีโดยไม่ต้องหาไฟล์จากอินเทอร์เน็ต
# ---------------------------------------------------------------------------
SAMPLES = Path(__file__).resolve().parent / "samples"
# 10장씩, 종류를 섞어서 / อย่างละ 10 รูป คละประเภท
CNN_SAMPLES = ["dog.jpg", "cat.jpg", "sports_car.jpg", "corgi.jpg", "persian.jpg",
               "golden.jpg", "fruits.jpg", "siamese.jpg", "shepherd.jpg", "kitten.jpg"]
YOLO_SAMPLES = ["street_bus.jpg", "zebra.jpg", "desk.jpg", "beach_kites.jpg", "elephants.jpg",
                "pizza.jpg", "beagles.jpg", "airport.jpg", "bike.jpg", "teddy.jpg"]
RAG_SAMPLE = "shop_faq.md"
MAX_URL_BYTES = 10 * 1024 * 1024   # URL 이미지 최대 10MB / รูปจากลิงก์ไม่เกิน 10MB


class SampleFile:
    """업로드 파일처럼 쓸 수 있는 객체 (name, type, getvalue)
    ใช้แทนไฟล์ที่อัปโหลดได้เหมือนกัน"""

    def __init__(self, name: str, data: bytes = None, mime: str = None):
        self.name = name
        if data is None:                     # samples/ 폴더의 파일
            p = SAMPLES / name
            data, mime = p.read_bytes(), MIME.get(p.suffix.lower(), "text/markdown")
        self.type = mime
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


@st.cache_data
def thumb(name: str) -> bytes:
    """슬라이드용 작은 썸네일 / รูปย่อสำหรับสไลด์"""
    from io import BytesIO
    from PIL import Image
    im = Image.open(SAMPLES / name).convert("RGB")
    im.thumbnail((320, 320))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _set_source(key: str, src):
    """샘플/URL 선택 → 업로더 비우기 / เลือกตัวอย่างหรือลิงก์ → ล้างช่องอัปโหลด"""
    st.session_state[f"{key}_src"] = src
    st.session_state[f"{key}_upk"] = st.session_state.get(f"{key}_upk", 0) + 1


def _safe_url(url: str) -> bool:
    """http(s)이고 내부망(localhost 등)이 아닌 주소만 허용
    อนุญาตเฉพาะ http(s) ที่ไม่ใช่เครือข่ายภายใน (กันการเรียก backend ภายใน)"""
    import ipaddress
    from urllib.parse import urlparse
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        return False
    try:
        for info in socket.getaddrinfo(u.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if not ip.is_global:
                return False
    except Exception:
        return False
    return True


def fetch_image(url: str):
    """URL에서 이미지를 받아 JPEG로 변환 / โหลดรูปจากลิงก์แล้วแปลงเป็น JPEG"""
    from io import BytesIO
    from urllib.parse import urljoin, urlparse
    from PIL import Image
    headers = {"User-Agent": "Mozilla/5.0 (AI-Data-Hub demo)"}
    for _ in range(4):                       # 리다이렉트도 매번 검사 / ตรวจทุกครั้งที่ redirect
        if not _safe_url(url):
            raise ValueError(t("url_bad"))
        r = requests.get(url, headers=headers, timeout=10, stream=True, allow_redirects=False)
        if r.is_redirect:
            url = urljoin(url, r.headers.get("Location", ""))
            continue
        r.raise_for_status()
        data = b""
        for chunk in r.iter_content(64 * 1024):
            data += chunk
            if len(data) > MAX_URL_BYTES:
                raise ValueError(t("url_too_big"))
        break
    else:
        raise ValueError(t("url_bad"))
    try:
        im = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise ValueError(t("url_not_image"))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=92)
    name = Path(urlparse(url).path).stem or "web_image"
    return SampleFile(f"{name[:40]}.jpg", buf.getvalue(), "image/jpeg")


def _load_url(key: str):
    url = st.session_state.get(f"{key}_url", "").strip()
    if not url:
        return
    try:
        _set_source(key, fetch_image(url))
        st.session_state.pop(f"{key}_url_err", None)
    except ValueError as e:
        st.session_state[f"{key}_url_err"] = str(e)
    except Exception:
        st.session_state[f"{key}_url_err"] = t("url_fail")


SLIDE_JS = """
<script>
(function () {
  const doc = window.parent.document;
  function update(sl) {
    const w = sl.parentElement, p = w.querySelector(':scope > .sl-prev'),
          n = w.querySelector(':scope > .sl-next');
    if (!p) return;
    const max = sl.scrollWidth - sl.clientWidth;
    p.classList.toggle('sl-hide', sl.scrollLeft <= 12);
    n.classList.toggle('sl-hide', sl.scrollLeft >= max - 12);
  }
  function setup() {
    doc.querySelectorAll('[class*="st-key-slide_"]').forEach(function (sl) {
      const w = sl.parentElement;
      if (!w.querySelector(':scope > .sl-arrow')) {          // ‹ › 버튼 / ปุ่มลูกศร
        w.style.position = 'relative';
        [['prev', '\u2039', -1], ['next', '\u203A', 1]].forEach(function (a) {
          const b = doc.createElement('button');
          b.type = 'button'; b.className = 'sl-arrow sl-' + a[0]; b.textContent = a[1];
          b.onclick = function () {
            sl.scrollBy({left: a[2] * sl.clientWidth * 0.8, behavior: 'smooth'});
          };
          w.appendChild(b);
        });
      }
      if (!sl.dataset.slideReady) {                        // 마우스 휠 → 가로 / ล้อเมาส์ → แนวนอน
        sl.dataset.slideReady = '1';
        sl.addEventListener('wheel', function (e) {
          if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
          const max = sl.scrollWidth - sl.clientWidth;
          if ((e.deltaY < 0 && sl.scrollLeft > 0) || (e.deltaY > 0 && sl.scrollLeft < max)) {
            e.preventDefault();
            sl.scrollLeft += e.deltaY;
          }
        }, {passive: false});
        sl.addEventListener('scroll', function () { update(sl); });
      }
      update(sl);
    });
  }
  setup();
  new MutationObserver(setup).observe(doc.body, {childList: true, subtree: true});
})();
</script>
"""


def run_js(html_code: str):
    """보이지 않는 iframe에서 JS 실행 / รัน JS ใน iframe ที่ซ่อนไว้"""
    html_code = "<!--hub-hidden-->" + html_code
    if hasattr(st, "iframe"):            # 새 Streamlit / Streamlit รุ่นใหม่
        st.iframe(html_code, height=1)
    else:                                # 예전 Streamlit / รุ่นเก่า
        import streamlit.components.v1 as components
        components.html(html_code, height=0)


def slide_controls():
    """슬라이드에 ‹ › 버튼 + 마우스 휠 스크롤 추가 / เพิ่มปุ่มลูกศรและเลื่อนด้วยล้อเมาส์"""
    run_js(SLIDE_JS)


def image_input(key: str, samples: list):
    """업로드 / 이미지 URL / 샘플 슬라이드 — 가장 마지막에 고른 것을 사용
    อัปโหลด / ลิงก์รูป / สไลด์ตัวอย่าง — ใช้อันที่เลือกล่าสุด"""
    up = st.file_uploader(t("upload_image"), type=["jpg", "jpeg", "png", "webp"],
                          key=f"{key}_up{st.session_state.get(f'{key}_upk', 0)}",
                          label_visibility="collapsed")
    if up:
        st.session_state.pop(f"{key}_src", None)

    # 🔗 이미지 URL / ลิงก์รูปภาพ
    u1, u2 = st.columns([4, 1.3])
    u1.text_input("URL", key=f"{key}_url", placeholder=t("url_ph"),
                  label_visibility="collapsed", on_change=_load_url, args=(key,))
    u2.button(t("load"), key=f"btn_{key}_url", on_click=_load_url, args=(key,))
    if st.session_state.get(f"{key}_url_err"):
        st.error(st.session_state[f"{key}_url_err"])

    # 🖼️ 샘플 슬라이드 (마우스를 올리면 떠오름) / สไลด์ตัวอย่าง (ชี้แล้วลอยขึ้น)
    st.markdown(f'<div class="muted">{t("or_sample")}</div>', unsafe_allow_html=True)
    src = None if up else st.session_state.get(f"{key}_src")
    with st.container(key=f"slide_{key}"):
        for name in samples:
            stem = Path(name).stem
            on = "_on" if (src is not None and src.name == name) else ""
            with st.container(key=f"scard_{key}_{stem}{on}"):
                st.image(thumb(name))
                st.markdown(f'<div class="scard-label">{html.escape(t("s_" + stem))}</div>',
                            unsafe_allow_html=True)
                st.button(t("use"), key=f"smp_{key}_{stem}",
                          on_click=lambda n=name: _set_source(key, SampleFile(n)))

    slide_controls()
    if up:
        return up
    return src


sys.path.insert(0, str(ROOT))
from backend.model_catalog import CATALOG, default_id   # noqa: E402  (torch 없이 import 가능)

# 모델 수 자동 계산 / นับจำนวนโมเดลอัตโนมัติ
# ML 2 (Titanic XGBoost, MovieLens) + CNN + YOLO + Gemini 2 (답변 LLM, 임베딩 / LLM ตอบคำถาม, embedding)
N_MODELS = 2 + len(CATALOG["cnn"]) + len(CATALOG["yolo"]) + 2


def _recommend(key: str, task: str, up):
    """4개 모델을 실제로 돌린 결과를 Gemini가 사진과 비교해 추천 (추측이 아니라 판정)
    รันทั้ง 4 โมเดลจริง แล้วให้ Gemini เทียบผลกับรูป (ตัดสินจากผลจริง ไม่ใช่เดา)"""
    conf = st.session_state.get("yolo_conf", 0.25) if task == "yolo" else 0.25
    with st.spinner(t("recommending")):
        raw = get_compare(task, up, conf, progress=False)
        res = call("POST", "/api/recommend", timeout=90,
                   params={"task": task, "lang": st.session_state.lang},
                   data={"results": json.dumps(compare_payload(task, raw))},
                   files={"file": (up.name, up.getvalue(), up.type or "image/jpeg")})
    st.session_state[f"{key}_rec"] = (up.name, res) if res else None


def _use_model(key: str, model_id: str):
    st.session_state[f"{key}_model"] = model_id


def _thumb_b64(data: bytes, size: int = 200) -> str:
    """기록용 작은 썸네일 / รูปย่อสำหรับประวัติ"""
    try:
        from io import BytesIO
        from PIL import Image
        im = Image.open(BytesIO(data)).convert("RGB")
        im.thumbnail((size, size))
        buf = BytesIO()
        im.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def record(module: str, summary: str, model: str = "", input_name: str = "", image: bytes = None):
    """🕘 내 기록에 저장 (실패해도 화면은 그대로) / บันทึกลงประวัติ (ถ้าพลาดก็ไม่กระทบหน้า)"""
    call("POST", "/api/history", quiet=True,
         json={"module": module, "model": model, "input_name": input_name[:300],
               "summary": summary[:600], "thumb": _thumb_b64(image) if image else ""})


def model_name(task: str, mid: str) -> str:
    return next((m["name"] for m in CATALOG[task] if m["id"] == mid), mid)


def model_help(task: str, model_id: str, text_key: str) -> str:
    """설명 문구를 이번에 사용한 모델에 맞춤 / ปรับคำอธิบายให้ตรงกับโมเดลที่ใช้รอบนี้"""
    m = next((x for x in CATALOG[task] if x["id"] == model_id), None) or \
        next(x for x in CATALOG[task] if x["default"])
    info = (f'**{m["name"]}** · {m["params"]} params · {m["metric"]} {m["score"]} · '
            f'{t("speed")} {"⚡" * m["speed"]} — {m["note"][st.session_state.lang]}')
    return info + "\n\n" + t(text_key).format(model=m["name"])


def model_picker(key: str, task: str, up) -> str:
    """모델 선택 (기본 = 수업 모델) + AI 추천 / เลือกโมเดล (ค่าเริ่มต้น = ของวิชา) + AI แนะนำ"""
    models = {m["id"]: m for m in CATALOG[task]}
    skey = f"{key}_model"
    if st.session_state.get(skey) not in models:
        st.session_state[skey] = default_id(task)
    lang = st.session_state.lang

    def name(mid):
        m = models[mid]
        return m["name"] + (f'  ·  {t("default_model")}' if m["default"] else "")

    st.markdown(f'<div class="label" style="margin-top:.8rem">{t("model")}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2], vertical_alignment="center")
    c1.selectbox(t("model"), list(models), key=skey, format_func=name, label_visibility="collapsed")
    c2.button(t("ai_recommend"), key=f"btn_{key}_rec", disabled=up is None,
              on_click=_recommend, args=(key, task, up))
    m = models[st.session_state[skey]]
    st.caption(f'{m["params"]} params · {m["metric"]} {m["score"]} · {t("speed")} {"⚡" * m["speed"]}'
               f' — {m["note"][lang]}')

    rec = st.session_state.get(f"{key}_rec")
    if up is not None and rec and rec[0] == up.name:
        r = rec[1]
        rm = models.get(r["model"], models[default_id(task)])
        if r.get("source") in ("gemini", "gemini_judge", "agreement"):
            with st.container(key=f"card_{key}_rec"):
                img_line = f'<div class="muted">🖼️ {html.escape(r["image"])}</div>' if r.get("image") else ""
                st.markdown(f'<div class="muted">✨ {t("rec_title")}</div>'
                            f'<div style="font-size:1.4rem;font-weight:800">{html.escape(rm["name"])}</div>'
                            f'{img_line}<div style="margin-top:.3rem">{html.escape(r.get("reason", ""))}</div>',
                            unsafe_allow_html=True)
                if rm["id"] == st.session_state[skey]:
                    st.caption(t("rec_using"))
                else:
                    st.button(t("use_model"), key=f"btn_{key}_userec", type="primary",
                              on_click=_use_model, args=(key, rm["id"]))
        else:
            st.info(t("rec_fail"))
    return st.session_state[skey]


def icon_html(key: str, size: int, color: str) -> str:
    """auto_reply 는 Gemini 로고(있으면), 나머지는 SVG 아이콘"""
    if key == "auto_reply" and img_uri("gemini"):
        return f'<img src="{img_uri("gemini")}" width="{size}" height="{size}">'
    return svg(ICONS[key], size, color)


def link_card(page: str, label: str, img: str, fallback: str):
    """클릭하면 해당 페이지로 이동하는 이미지 카드 (새로고침 없이 → 로그인 유지)
    การ์ดรูปภาพที่กดแล้วไปหน้านั้น (ไม่รีโหลดหน้า → ยังล็อกอินอยู่)"""
    uri = img_uri(img)
    bg = (f"background-image:linear-gradient(rgba(0,0,0,.25),rgba(0,0,0,.45)),url('{uri}')"
          if uri else f"background:{fallback}")
    with st.container(key=f"mlcard_{page}"):
        st.markdown(f'<div class="img-card" style="{bg}">{html.escape(label)}</div>',
                    unsafe_allow_html=True)
        st.button(label, key=f"go_{page}", on_click=go, args=(page,))

st.markdown("<style>" + "".join(
    f'.st-key-open_{k} button {{ background: {c} !important; color: #fff !important; '
    f'border: none !important; border-radius: 20px !important; font-weight: 600 !important; width: 100%; }}'
    for k, (c, _) in META.items()) + "</style>", unsafe_allow_html=True)


def tags(names, color):
    return "".join(f'<span class="tag" style="background:{color}1F;color:{color}">'
                   f'{html.escape(n)}</span>' for n in names)


def page_header(key: str):
    """4. 아이콘 + 제목 + 설명 + 모델 태그 / ไอคอน + ชื่อ + คำอธิบาย + แท็กโมเดล
    CNN·YOLO는 선택 가능한 모델을 모두 표시 (★ = 수업 기본) / แสดงทุกโมเดลที่เลือกได้ (★ = ค่าเริ่มต้น)"""
    color, models = META[key]
    if key in CATALOG:
        lib = models[-1]                                # PyTorch / Ultralytics
        models = [("★ " if m["default"] else "") + m["name"] for m in CATALOG[key]] + [lib]
    st.markdown(
        f'<div class="ph"><div class="ph-icon" style="background:{color}1F">'
        f'{icon_html(key, 38, color)}</div><div>'
        f'<div class="ph-title">{html.escape(t("m_" + key))}</div>'
        f'<div class="ph-desc">{html.escape(t("d_" + key))}</div>{tags(models, color)}'
        f'</div></div>', unsafe_allow_html=True)


def footer():
    """회색 하단 (3단) / ส่วนท้ายสีเทา 3 คอลัมน์"""
    mods = "".join(f"<div>{html.escape(t('m_' + k))}</div>" for k in NAV)
    stack = "".join(f"<div>{x}</div>" for x in
                    ["FastAPI · Uvicorn", "Streamlit", "PyTorch · Ultralytics",
                     "XGBoost · scikit-learn", "LangChain · Gemini"])
    st.markdown(
        f'<div class="footer"><div class="footer-cols">'
        f'<div><h4>{t("f_modules")}</h4>{mods}</div>'
        f'<div><h4>{t("f_project")}</h4><div>{t("f_course")}</div>'
        f'<div><a href="{GITHUB}" target="_blank">GitHub ↗</a></div>'
        f'<div>Docker · Streamlit Community Cloud</div></div>'
        f'<div><h4>{t("f_stack")}</h4>{stack}</div></div>'
        f'<div class="footer-bottom"><div><b>{LOGO}</b></div>'
        f'<div>{t("made_by")} <b>Saensiri Apichaya</b> · 2555046</div></div></div>',
        unsafe_allow_html=True)


def is_admin() -> bool:
    return (st.session_state.get("user") or {}).get("role") == "admin"


def role_badge(role: str) -> str:
    return f'<span class="role-badge role-{role}">{t("role_" + role)}</span>'


def logout():
    call("POST", "/api/auth/logout", quiet=True)
    for k in ("token", "user", "cnn_res", "yolo_res"):
        st.session_state.pop(k, None)
    st.session_state.logged_out = True          # 이 탭에서는 쿠키로 자동 로그인 안 함
    st.session_state.cookie_action = "clear"
    go("home")


def theme_menu():
    """테마 4단계 선택 (readawrite 방식) / เลือกธีม 4 ระดับ"""
    cur = st.session_state.theme
    with st.popover(":material/contrast:"):
        st.markdown(f'<div class="theme-title">{t("theme")}</div>', unsafe_allow_html=True)
        with st.container(key="themebar"):
            for name in THEMES:
                st.button("T", key=f"theme_{name}{'_on' if name == cur else ''}",
                          on_click=_set_theme, args=(name,), help=t("th_" + name))


def lang_menu():
    """ENG / 한 / ไทย + 🌐 — 누르면 언어 선택 / กดแล้วเลือกภาษา"""
    cur = st.session_state.get("lang", "ko")
    with st.popover(f"{LANG_SHORT[cur]} :material/language:"):
        for code, name in LANGS.items():
            st.button(("✓ " if code == cur else "") + name, key=f"menu_lang_{code}",
                      on_click=_set_lang, args=(code,))


NAV = ["auto_reply", "ml", "cnn", "yolo", "rag"]
LOGO = "AI & Data Analytics Hub"


def user_menu():
    """아이디 + 사람 아이콘 — 누르면 메뉴 / ชื่อผู้ใช้ + ไอคอนคน — กดแล้วเปิดเมนู"""
    user = st.session_state.get("user") or {}
    with st.popover(f'{user.get("username", "")} :material/person_outline:'):
        st.markdown(f'**{html.escape(user.get("username", ""))}** {role_badge(user.get("role", "user"))}',
                    unsafe_allow_html=True)
        if is_admin():
            st.button(t("admin_page"), key="menu_admin", on_click=go, args=("admin",))
        else:
            st.button(t("contact_admin"), key="menu_support", on_click=go, args=("support",))
        st.button(t("my_history"), key="menu_history", on_click=go, args=("history",))
        with st.expander(t("change_pw")):
            with st.form("chpw_form", border=False, clear_on_submit=True):
                old = st.text_input(t("cur_pw"), type="password", key="chpw_old")
                new = st.text_input(t("new_pw"), type="password", key="chpw_new")
                if st.form_submit_button(t("save")):
                    if call("POST", "/api/auth/change-password",
                            json={"old_password": old, "new_password": new}):
                        st.success(t("pw_changed"))
        st.button(t("logout"), key="menu_logout", on_click=logout)


def site_header(show_nav: bool = True):
    """위: 로고(클릭 → 홈) + 사용자 + 언어 / 아래: 메뉴 + 회색 정보 띠
    บน: โลโก้ (กด → หน้าหลัก) + ผู้ใช้ + ภาษา / ล่าง: เมนู + แถบข้อมูลสีเทา"""
    c1, c2 = st.columns([4, 5], vertical_alignment="center")
    c1.button(LOGO, key="logo_home", on_click=go, args=("home",))
    with c2, st.container(key="hright"):
        if st.session_state.get("token"):
            user_menu()
        theme_menu()
        lang_menu()
    if not show_nav:
        st.markdown(f'<div class="info-strip"><span>{t("strip_1")}</span><span>{t("strip_2").format(n=N_MODELS)}</span></div>',
                    unsafe_allow_html=True)
        return
    page = st.session_state.page
    section = "ml" if page.startswith("ml") else page
    with st.container(key="hnavbar"):
        for k in ["home"] + NAV + ["about"]:
            label = t("n_" + k) if "n_" + k in TEXT else t("m_" + k)
            st.button(label, key=f"hnav_{k}{'_on' if section == k else ''}", on_click=go, args=(k,))
        if is_admin():
            n_open = sum(1 for x in (call("GET", "/api/admin/support", quiet=True) or [])
                         if x["status"] == "open")
            st.button(t("admin_page") + (f" · 💬 {n_open}" if n_open else ""),
                      key=f"hnav_admin{'_on' if section == 'admin' else ''}", on_click=go, args=("admin",))
        else:
            st.button(t("contact_admin"), key=f"hnav_support{'_on' if section == 'support' else ''}",
                      on_click=go, args=("support",))
    user = st.session_state.get("user") or {}
    st.markdown(f'<div class="info-strip"><span>{t("strip_1")}</span><span>{t("strip_2").format(n=N_MODELS)}</span>'
                f'<span>{t("strip_login")} <b>{html.escape(user.get("username", ""))}</b></span></div>',
                unsafe_allow_html=True)


def top_bar(back=None):
    """모든 페이지 위쪽 헤더 (+ ML 하위 페이지는 ← ML) / ส่วนหัวทุกหน้า"""
    site_header()
    code = st.session_state.get("recovery_notice")
    if code:                                       # 가입 직후 복구 코드 안내 / แจ้งรหัสกู้คืนหลังสมัคร
        with st.container(key="card_recovery_notice"):
            st.warning(f'🔑 {t("recovery_notice")}\n\n### `{code}`')
            st.button(t("saved_it"), key="btn_saved_it", type="primary",
                      on_click=lambda: st.session_state.pop("recovery_notice", None))
    if back:
        st.button(f"← {back[1]}", key="back_btn", on_click=go, args=(back[0],))


def title(text: str):
    st.markdown(f'<div class="hub-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def sec(text: str, center: bool = False):
    st.markdown(f'<div class="{"sec-c" if center else "sec"}">{html.escape(text)}</div>',
                unsafe_allow_html=True)


def centered_button(label: str, key: str) -> bool:
    _, mid, _ = st.columns([2, 1, 2])
    with mid:
        return st.button(label, key=f"btn_{key}", type="primary")


def result_card(key: str, label: str, value: str, sub: str = ""):
    with st.container(key=f"card_{key}"):
        st.markdown(f'<div class="result-sub">{label}</div>'
                    f'<div class="result-big">{value}</div>'
                    f'<div class="result-sub">{sub}</div>', unsafe_allow_html=True)


def prob_text(p: float) -> str:
    return f'{t("probability")} {p * 100:.1f}%'


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home():
    top_bar()
    # 1. banner
    st.markdown(
        f'<div class="banner"><div class="banner-title">{html.escape(t("hub"))}</div><p>{html.escape(t("hub_sub"))}</p>'
        f'<span class="stat"><b>5</b>{t("stat_modules")}</span>'
        f'<span class="stat"><b>{N_MODELS}</b>{t("stat_models")}</span>'
        f'<span class="stat">FastAPI + Streamlit</span></div>', unsafe_allow_html=True)
    sec(t("ai_modules"))
    # 2. module cards
    cols = st.columns(len(MODULES))
    for col, key in zip(cols, MODULES):
        color, _ = META[key]
        with col, st.container(key=f"tile_{key}"):
            st.markdown(
                f'<div class="mod-icon" style="background:{color}1F">{icon_html(key, 34, color)}</div>'
                f'<div class="mod-name">{html.escape(t("m_" + key))}</div>'
                f'<div class="mod-desc">{html.escape(t("d_" + key))}</div>', unsafe_allow_html=True)
            st.button(t("open"), key=f"open_{key}", on_click=go, args=(key,))


STATUS_COLOR = {"completed": "#2EB35C", "failed": "#E5484D",
                "processing": "#F2A11A", "pending": "#D9D9D9"}


def page_auto_reply():
    top_bar()
    page_header("auto_reply")
    g = img_uri("gemini")
    logo = f' <img src="{g}" width="34" style="vertical-align:-4px">' if g else " ✨"
    st.markdown(f'<div class="sec-c">{html.escape(t("ask_question"))}{logo}</div>',
                unsafe_allow_html=True)
    user = st.session_state.user
    with st.container(key="ask_box"):
        content = st.text_area("content", t("default_q"), label_visibility="collapsed")
        c1, c3 = st.columns([6, 1.2])
        # 작성자 = 로그인한 아이디, ID = 서버에서 uuid 생성
        # ผู้เขียน = ไอดีที่ล็อกอิน, ID = เซิร์ฟเวอร์สร้าง uuid ให้
        c1.markdown(f'<div class="muted" style="margin-top:.6rem">✍️ {t("asking_as")}: '
                    f'<b>{html.escape(user["username"])}</b> {role_badge(user["role"])} · '
                    f'🆔 {t("id_auto")}</div>', unsafe_allow_html=True)
        send = c3.button(t("send"), key="btn_send", type="primary")
        if send:
            res = call("POST", "/api/comments", json={"content": content})
            if res:
                st.success(f'{t("sent")} · ID {res["comment_id"]}')

    if is_admin():
        settings_box()

    h1, h2 = st.columns([6, 1.3])
    with h1:
        sec(t("all_questions") if is_admin() else t("my_questions"))
    with h2:
        st.write("")
        if st.button(t("refresh"), key="refresh_btn"):
            st.rerun()

    data = call("GET", "/api/comments")
    if data is None:
        return
    if not data:
        st.info(t("no_comments"))
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("total"), len(data))
    for col, s_ in zip((c2, c3, c4), ("pending", "completed", "failed")):
        col.metric(t(s_), sum(1 for d in data if d["status"] == s_))
    for d in reversed(data):
        comment_card(d)


def settings_box():
    """자동 답장 설정 (관리자만) / ตั้งค่าตอบอัตโนมัติ (เฉพาะแอดมิน)"""
    with st.expander(t("settings")):
        s = call("GET", "/api/settings")
        if s:
            auto = st.toggle(t("auto_toggle"), value=s["auto_reply"], key="set_auto")
            tone = st.text_input(t("tone"), value=s["tone"], key="set_tone")
            if st.button(t("save"), type="primary", key="set_save"):
                if call("PATCH", "/api/settings", json={"auto_reply": auto, "tone": tone}):
                    st.success(t("saved"))


def _rate(cid: str, value: int):
    call("POST", f"/api/comments/{cid}/rate", json={"value": value})


def comment_card(d: dict):
    cid = d["comment_id"]
    with st.container(key=f"card_c_{cid}"):
        top_l, top_r = st.columns([4, 1])
        top_l.markdown(f'**{html.escape(d["content"])}**')
        status = t(d["status"]) if d["status"] in TEXT else d["status"]
        top_r.markdown(f'<span class="dot" style="background:{STATUS_COLOR.get(d["status"], "#D9D9D9")}">'
                       f'</span><i>{status}</i>', unsafe_allow_html=True)
        st.write(d["reply"] or t("no_reply"))
        edited = (f' · ✏️ {t("edited_by")} {html.escape(d["edited_by"])}'
                  if d.get("edited_by") else "")
        st.markdown(f'<div class="muted" style="text-align:right">👤 {html.escape(d["author"])} · '
                    f'🆔 {html.escape(cid[:8])}… · {html.escape(d.get("received_at", "")[:16].replace("T", " "))}'
                    f'{edited}</div>', unsafe_allow_html=True)
        if d["error"]:
            st.error(d["error"])
        rating = d.get("rating")
        mine = d.get("user_id") == (st.session_state.get("user") or {}).get("id")
        if d["status"] == "completed" and d.get("reply") and mine:
            # 👍👎 답변 평가 (질문한 본인) / ให้คะแนนคำตอบ (เจ้าของคำถาม)
            with st.container(key=f"rate_{cid}"):
                st.markdown(f'<span class="muted">{t("rate_q")}</span>', unsafe_allow_html=True)
                for v, icon in ((1, "👍"), (-1, "👎")):
                    on = "_on" if rating == v else ""
                    st.button(icon, key=f"rt{v}{on}_{cid}", on_click=_rate, args=(cid, 0 if rating == v else v))
        elif rating:
            st.markdown(f'<span class="muted">{t("user_rating")}: {"👍" if rating == 1 else "👎"}</span>',
                        unsafe_allow_html=True)
        b2, b3, b1, _ = st.columns([1.7, 1.2, 1.2, 4])
        if d["error"] or d["status"] == "failed":
            if b1.button(t("retry"), key="r" + cid):
                call("POST", f"/api/comments/{cid}/retry")
                st.rerun()
        if is_admin():
            # 관리자: 답변 수정 / 삭제 — แอดมิน: แก้คำตอบ / ลบ
            with b2.popover(t("edit_reply")):
                new = st.text_area(t("answer"), d["reply"] or "", key=f"edit_{cid}", height=180)
                if st.button(t("save"), key=f"save_{cid}", type="primary"):
                    if call("PATCH", f"/api/comments/{cid}", json={"reply": new}):
                        st.rerun()
            with b3.popover(t("delete")):
                if st.button(t("confirm_delete"), key=f"del_{cid}", type="primary"):
                    if call("DELETE", f"/api/comments/{cid}"):
                        st.rerun()


def page_ml():
    top_bar()
    page_header("ml")
    c1, c2 = st.columns(2)
    with c1:
        link_card("ml_titanic", "Titanic", "titanic", "linear-gradient(135deg,#F6C28B,#7FA7D9)")
    with c2:
        link_card("ml_movielens", "MovieLens", "movielens", "linear-gradient(135deg,#1E3C72,#2A5298)")


def metrics_block(m: dict, key: str):
    # 접기 안에서는 좁아서 위아래로 배치 / ในส่วนที่พับไว้พื้นที่แคบ จึงเรียงบนลงล่าง
    st.markdown(f'<div class="label">{t("model_cmp")}</div>', unsafe_allow_html=True)
    with st.container(key=f"card_{key}_cv"):
        html_table(m["cv_comparison"], best_col="F1-Score")
    st.markdown(f'<div class="label">{t("test_results")}</div>', unsafe_allow_html=True)
    with st.container(key=f"card_{key}_test"):
        html_table(m["test_result"])


def ml_header(title: str, model_name: str):
    top_bar(back=("ml", "ML"))
    st.markdown(f'<div class="big-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="text-align:center;margin:-1rem 0 .4rem">{tags(META["ml"][1], META["ml"][0])}</div>',
                unsafe_allow_html=True)
    if model_name:
        st.markdown(f'<div class="muted" style="text-align:center;margin-bottom:1.2rem">{t("selected_model")}: '
                    f'<b>{html.escape(model_name)}</b></div>', unsafe_allow_html=True)


def eda_block(ds: str, names: list):
    """EDA 그림 4장 (2열) / กราฟ EDA 4 รูป (2 คอลัมน์)"""
    with st.expander("📊 EDA"):
        figs = st.columns(2)
        for i, fig in enumerate(names):
            try:
                r = requests.get(f"{API}/api/ml/{ds}/figure/{fig}", timeout=10)
                r.raise_for_status()
                figs[i % 2].image(r.content, caption=fig)
            except Exception:
                figs[i % 2].warning(f"{t('fig_fail')}: {fig}")


def page_titanic():
    ml_header("Titanic", "XGBoost (Tuned)")
    # ① 입력 → ② 결과 + SHAP → ③ 모델 비교 (접기) / กรอก → ผล + SHAP → เทียบโมเดล (พับไว้)
    sec(t("prediction"), center=True)
    c1, c2, c3 = st.columns(3)
    pclass = c1.selectbox("Pclass", [1, 2, 3], index=2)
    sex = c2.selectbox("Sex", ["male", "female"])
    age = c3.number_input("Age", 0.0, 100.0, 30.0)
    c4, c5, c6 = st.columns(3)
    sibsp = c4.number_input("SibSp", 0, 10, 0)
    parch = c5.number_input("Parch", 0, 10, 0)
    fare = c6.number_input("Fare", 0.0, 600.0, 10.0)
    c7, c8, _ = st.columns(3)
    embarked = c7.selectbox("Embarked", ["S", "C", "Q"])
    title_ = c8.selectbox("Title", ["Mr", "Miss", "Mrs", "Master", "Rare"])
    inp = {"pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
           "parch": parch, "fare": fare, "embarked": embarked, "title": title_}
    if centered_button(t("predict"), "ti_predict"):
        res = call("POST", "/api/ml/predict", json=inp)
        st.session_state.ti_res = (inp, res) if res else None
        if res:
            record("titanic", f'{"survived" if res["survived"] else "not survived"} · '
                              f'{res["probability"] * 100:.1f}%', "XGBoost (Tuned)",
                   f"Pclass {pclass}, {sex}, age {age:g}, SibSp {sibsp}, Parch {parch}, "
                   f"fare {fare:g}, {embarked}, {title_}")
    saved = st.session_state.get("ti_res")
    if saved and saved[0] == inp:          # 입력이 바뀌면 이전 결과 숨김 / เปลี่ยนค่าแล้วซ่อนผลเก่า
        res = saved[1]
        result_card("ti_res", t("pred_result"),
                    t("survived") if res["survived"] else t("not_survived"),
                    prob_text(res["probability"]))
        if res.get("shap"):
            shap_block(res["shap"], "titanic")
    with st.expander(t("model_details")):
        m = call("GET", "/api/ml/metrics")
        if m:
            metrics_block(m, "ti")
    eda_block("titanic", ["ti_survived_count", "ti_survival_by_sex", "ti_survival_by_pclass", "ti_survival_by_age"])

AGES = {1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44",
        45: "45-49", 50: "50-55", 56: "56+"}
OCCS = {0: "other", 1: "academic/educator", 2: "artist", 3: "clerical/admin",
        4: "college/grad student", 5: "customer service", 6: "doctor/health care",
        7: "executive/managerial", 8: "farmer", 9: "homemaker", 10: "K-12 student",
        11: "lawyer", 12: "programmer", 13: "retired", 14: "sales/marketing",
        15: "scientist", 16: "self-employed", 17: "technician/engineer",
        18: "tradesman/craftsman", 19: "unemployed", 20: "writer"}
GENRE_LIST = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
              "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
              "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def page_movielens():
    mm = call("GET", "/api/ml/movielens/metrics")
    mname = str((mm or {}).get("model_name", ""))
    ml_header("MovieLens", mname)
    sec(t("prediction"), center=True)
    m1, m2, m3 = st.columns(3)
    mv_gender = m1.selectbox(t("gender"), ["M", "F"], key="mv_gender")
    mv_age = m2.selectbox(t("age_group"), list(AGES), format_func=AGES.get, key="mv_age")
    mv_occ = m3.selectbox(t("occupation"), list(OCCS), format_func=OCCS.get, key="mv_occ")
    g1, g2 = st.columns([2, 1])
    mv_genres = g1.multiselect(t("genre"), GENRE_LIST, default=["Comedy"], key="mv_genres")
    mv_year = g2.number_input(t("year"), 1900, 2030, 1995, key="mv_year")
    inp = {"gender": mv_gender, "age": mv_age, "occupation": mv_occ,
           "genres": mv_genres, "year": mv_year}
    if centered_button(t("predict"), "mv_predict"):
        if not mv_genres:
            st.warning(t("genre_warn"))
        else:
            res = call("POST", "/api/ml/movielens/predict", json=inp)
            st.session_state.mv_res = (inp, res) if res else None
            if res:
                record("movielens", f'{"liked" if res["liked"] else "not liked"} · '
                                    f'{res["probability"] * 100:.1f}%', mname,
                       f"{mv_gender}, age {AGES[mv_age]}, {OCCS[mv_occ]}, {'/'.join(mv_genres)}, {mv_year}")
    saved = st.session_state.get("mv_res")
    if saved and saved[0] == inp:
        res = saved[1]
        result_card("mv_res", t("pred_result"),
                    t("liked") if res["liked"] else t("not_liked"),
                    prob_text(res["probability"]))
        if res.get("shap"):
            shap_block(res["shap"], "movielens")
    with st.expander(t("model_details")):
        if mm:
            metrics_block(mm, "mv")
    eda_block("movielens", ["rating_dist", "liked_by_gender", "liked_by_age", "genre_mean"])


def page_cnn():
    top_bar()
    page_header("cnn")
    left, right = st.columns(2, gap="large")
    with left:
        sec(t("upload_image"))
        up = image_input("cnn", CNN_SAMPLES)
        model = model_picker("cnn", "cnn", up)
        if up:
            if st.button(t("classify"), key="btn_cnn", type="primary"):
                with st.spinner(t("analyzing")):
                    res = call("POST", "/api/cnn/classify", base=CV_API, timeout=120,
                               params={"model": model},
                               files={"file": (up.name, up.getvalue(), up.type)})
                st.session_state.cnn_res = ((up.name, model), res) if res else None
                if res:
                    record("cnn", f'{res["label"]} · dog {res["dog_prob"] * 100:.1f}% · '
                                  f'cat {res["cat_prob"] * 100:.1f}%', model_name("cnn", model), up.name,
                           up.getvalue())
    with right:
        sec(t("prediction"))
        if up:   # 선택한 이미지를 결과 위에 표시 / แสดงรูปที่เลือกไว้เหนือผลทำนาย
            st.image(up.getvalue(), caption=f'✅ {t("using_sample")}: {up.name}', width=360)
        saved = st.session_state.get("cnn_res")
        with st.container(key="card_cnn"):
            if not up or not saved or saved[0] != (up.name, model):
                st.markdown(f'<div class="muted">{t("cnn_hint")}</div>', unsafe_allow_html=True)
            else:
                res = saved[1]
                label = t(res["label"]) if res["label"] in ("dog", "cat", "other") else res["label"]
                mname = next(m["name"] for m in CATALOG["cnn"] if m["id"] == res.get("model", model))
                st.markdown(f'<div class="muted">{t("pred_class")}</div>'
                            f'<div style="font-size:2.2rem;font-weight:700">{label}</div>'
                            f'<div class="muted">{t("used_model")}: <b>{mname}</b></div>',
                            unsafe_allow_html=True)
                st.progress(float(res["dog_prob"]), text=f'{t("dog_p")} {res["dog_prob"] * 100:.1f}%')
                st.progress(float(res["cat_prob"]), text=f'{t("cat_p")} {res["cat_prob"] * 100:.1f}%')
                with st.expander(t("top5_title")):
                    st.caption(model_help("cnn", res.get("model", model), "top5_help"))
                    html_table([{t("col_class"): tr_with_original(r["label"], st.session_state.lang),
                                 t("col_prob"): f'{r["probability"] * 100:.1f}%'}
                                for r in res["top5"]])
                # 🔥 Grad-CAM
                cam_key = (up.name, model)
                if st.button(t("show_cam"), key="btn_cnn_cam"):
                    with st.spinner(t("analyzing")):
                        cam = call("POST", "/api/cnn/gradcam", base=CV_API, timeout=120,
                                   params={"model": model}, files={"file": (up.name, up.getvalue(), up.type)})
                    st.session_state.cnn_cam = (cam_key, cam) if cam else None
                cam = st.session_state.get("cnn_cam")
                if cam and cam[0] == cam_key:
                    st.image(base64.b64decode(cam[1]["image_base64"]),
                             caption=t("cam_caption").format(cls=cam[1]["target"]))
    if up:
        compare_block("cnn", up)


def page_yolo():
    top_bar()
    page_header("yolo")
    left, right = st.columns(2, gap="large")
    with left:
        sec(t("upload_image"))
        yup = image_input("yolo", YOLO_SAMPLES)
        model = model_picker("yolo", "yolo", yup)
        conf = st.slider(t("conf"), 0.05, 0.95, 0.25, 0.05, key="yolo_conf")
        if yup:
            if st.button(t("detect"), key="btn_yolo", type="primary"):
                with st.spinner(t("analyzing")):
                    res = call("POST", "/api/yolo/detect", base=CV_API, timeout=120,
                               params={"conf": conf, "model": model},
                               files={"file": (yup.name, yup.getvalue(), yup.type)})
                st.session_state.yolo_res = ((yup.name, model), res) if res else None
                if res:
                    objs = ", ".join(f"{k} ×{v}" for k, v in res["summary"].items()) or "0"
                    record("yolo", f'{res["count"]} objects · {objs} · conf {conf}', model_name("yolo", model),
                           yup.name, base64.b64decode(res["image_base64"]))
    saved = st.session_state.get("yolo_res")
    res = saved[1] if (yup and saved and saved[0] == (yup.name, model)) else None
    with right:
        sec(t("det_result"))
        if res:
            mname = next(m["name"] for m in CATALOG["yolo"] if m["id"] == res.get("model", model))
            st.image(base64.b64decode(res["image_base64"]), caption=f'{t("used_model")}: {mname}')
        elif yup:
            st.image(yup.getvalue(), caption=f'{t("original")}: {yup.name}')
        else:
            st.markdown(f'<div class="ml-card" style="background:var(--soft)">'
                        f'{svg(ICONS["yolo"], 64, "var(--muted)")}</div>', unsafe_allow_html=True)
    if res:
        sec(t("det_objects"))
        with st.container(key="card_yolo"):
            if res["count"] == 0:
                st.info(t("no_objects"))
            else:
                colors = ["#0088FF", "#2EB35C", "#F28C1A", "#9B59B6", "#E5484D"]
                for i, (lab, n) in enumerate(res["summary"].items()):
                    a, b = st.columns([5, 1])
                    a.markdown(f'<span class="dot" style="background:{colors[i % len(colors)]}"></span>'
                               f'{html.escape(tr_with_original(lab, st.session_state.lang))}', unsafe_allow_html=True)
                    b.markdown(f'**{n}**')
                with st.expander(t("yolo_detail_title")):
                    st.caption(model_help("yolo", res.get("model", model), "yolo_detail_help"))
                    rows = [{t("col_object"): tr_with_original(o["label"], st.session_state.lang),
                             t("col_conf"): f'{o["confidence"] * 100:.1f}%',
                             "x1": round(o["box"][0]), "y1": round(o["box"][1]),
                             "x2": round(o["box"][2]), "y2": round(o["box"][3])}
                            for o in res["objects"]]
                    html_table(rows)
    if yup:
        compare_block("yolo", yup, conf)


def page_rag():
    top_bar()
    page_header("rag")
    sec(t("upload_doc"))
    c1, c2 = st.columns([5, 1])
    rup = c1.file_uploader(t("upload_doc"), type=["pdf", "txt", "md"],
                           key="rag_up", label_visibility="collapsed")
    with c2:
        st.write("")
        do_upload = st.button(t("upload"), key="btn_rag_upload", type="primary", disabled=not rup)
    # 샘플 문서 / เอกสารตัวอย่าง
    s1, s2 = st.columns([3, 2])
    use_sample = s1.button(t("sample_doc"), key="smp_rag_doc")
    s2.download_button(t("download_sample"), (SAMPLES / RAG_SAMPLE).read_bytes(),
                       file_name=RAG_SAMPLE, mime="text/markdown", key="smp_rag_dl")
    if use_sample:
        rup, do_upload = SampleFile(RAG_SAMPLE), True
    if rup and do_upload:
        with st.spinner(t("embedding")):
            res = call("POST", "/api/rag/upload", timeout=180,
                       files={"file": (rup.name, rup.getvalue(), rup.type)})
        if res:
            st.success(f'{res["filename"]}: {res["chunks"]} {t("chunks")}')

    docs = call("GET", "/api/rag/documents")
    if docs is not None:
        with st.expander(f'{t("saved_docs")} ({len(docs["documents"])})'):
            if docs["documents"]:
                html_table(docs["documents"])
                if is_admin() and st.button(t("delete_all"), key="rag_reset_btn"):
                    call("DELETE", "/api/rag/documents")
                    st.rerun()
            else:
                st.info(t("no_docs"))

    sec(t("ask_question"))
    st.markdown(f'<div class="muted">{t("sample_qs")}</div>', unsafe_allow_html=True)
    for col, qk in zip(st.columns(3), ("sq1", "sq2", "sq3")):
        col.button(t(qk), key=f"smp_q_{qk}", on_click=st.session_state.__setitem__,
                   args=("rag_q", t(qk)))
    q1, q2 = st.columns([5, 1])
    q = q1.text_input(t("ask_question"), key="rag_q", placeholder=t("q_placeholder"),
                      label_visibility="collapsed")
    ask = q2.button(t("send"), key="btn_rag_ask", type="primary")
    k = st.slider(t("topk"), 1, 8, 4, key="rag_k")
    if ask:
        if not q.strip():
            st.warning(t("enter_q"))
        else:
            with st.spinner(t("answering")):
                res = call("POST", "/api/rag/ask", timeout=90, json={"question": q, "k": k})
            if res:
                record("rag", str(res["answer"])[:300], "Gemini", q)
                sec(t("answer"))
                with st.container(key="card_rag"):
                    st.markdown(f"**{html.escape(q)}**")
                    st.write(res["answer"])
                    chips = "".join(f'<span class="chip">{html.escape(s_["filename"])} · '
                                    f'{s_["score"]}</span>' for s_ in res["sources"])
                    st.markdown(f'<span class="muted">{t("sources")}&nbsp;</span>{chips}',
                                unsafe_allow_html=True)
                    with st.expander(t("source_chunks")):
                        for s_ in res["sources"]:
                            st.caption(f'{s_["filename"]} · score {s_["score"]}')
                            st.write(s_["text"])


def _do_auth(kind: str, username: str, password: str, remember: bool = False):
    res = call("POST", f"/api/auth/{kind}", json={"username": username, "password": password})
    if res:
        st.session_state.token = res["token"]
        st.session_state.user = res["user"]
        st.session_state.pop("logged_out", None)
        if remember:                                 # 사용자가 동의했을 때만 쿠키 / ตั้ง cookie เมื่อผู้ใช้ยินยอม
            st.session_state.cookie_action = "set"
        if res.get("recovery_code"):                 # 회원가입 직후 한 번만 / แสดงครั้งเดียวหลังสมัคร
            st.session_state.recovery_notice = res["recovery_code"]
        st.session_state.pop("auth_msg", None)
        st.rerun()


def _auth_mode(mode: str):
    st.session_state.auth_mode = mode
    st.session_state.pop("show_guest", None)


def _toggle_guest(topic: str):
    """'비밀번호 분실' / '관리자 문의' 열고 닫기 / เปิด-ปิดแชทติดต่อแอดมิน"""
    cur = st.session_state.get("show_guest")
    st.session_state.show_guest = None if cur == topic else topic


def page_login():
    """로그인 / 회원가입 (Olive Young 스타일: 가운데 제목, 네모 입력칸, 검은 버튼)
    หน้าเข้าสู่ระบบ / สมัครสมาชิก (สไตล์ Olive Young)"""
    site_header(show_nav=False)
    mode = st.session_state.get("auth_mode", "login")
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid, st.container(key="authbox"):
        st.markdown(f'<div class="auth-title">{t("login") if mode == "login" else t("register")}</div>',
                    unsafe_allow_html=True)
        if st.session_state.get("auth_msg"):
            st.warning(st.session_state.auth_msg)
        if mode == "login":
            with st.form("login_form", border=False):
                u = st.text_input(t("username"), key="li_user", placeholder=t("username"),
                                  label_visibility="collapsed")
                p = st.text_input(t("password"), type="password", key="li_pw", placeholder=t("password"),
                                  label_visibility="collapsed")
                keep = st.checkbox(t("keep_signed"), key="li_keep", help=t("keep_help"))
                if st.form_submit_button(t("login")):
                    _do_auth("login", u, p, keep)
            a, b = st.columns(2)
            a.button(t("signup_link"), key="authlink_signup", on_click=_auth_mode, args=("register",))
            with b, st.container(key="authright"):
                st.button(t("forgot"), key="authlink_forgot", on_click=_toggle_guest, args=("password",))
            with st.container(key="authcenter"):
                st.button(t("contact_guest"), key="authlink_contact", on_click=_toggle_guest, args=("other",))
            if st.session_state.get("show_guest") == "password":
                recover_box()
                st.markdown(f'<div class="muted" style="text-align:center;margin:.8rem 0">'
                            f'{t("no_recovery")}</div>', unsafe_allow_html=True)
            if st.session_state.get("show_guest"):
                guest_chat(st.session_state.show_guest)
        else:
            with st.form("register_form", border=False):
                u = st.text_input(t("username"), key="su_user", placeholder=t("username"),
                                  label_visibility="collapsed")
                st.caption(t("username_help"))
                p = st.text_input(t("password"), type="password", key="su_pw", placeholder=t("password"),
                                  label_visibility="collapsed")
                st.caption(t("pw_help"))
                p2 = st.text_input(t("password2"), type="password", key="su_pw2", placeholder=t("password2"),
                                   label_visibility="collapsed")
                keep = st.checkbox(t("keep_signed"), key="su_keep", help=t("keep_help"))
                if st.form_submit_button(t("register")):
                    if p != p2:
                        st.error(t("pw_mismatch"))
                    else:
                        _do_auth("register", u, p, keep)
            st.button(t("have_account"), key="authlink_login", on_click=_auth_mode, args=("login",))


# ---------------------------------------------------------------------------
# 관리자 문의 (채팅) / ติดต่อแอดมิน (แชท)
# ---------------------------------------------------------------------------
TOPIC_KEYS = ["password", "account", "bug", "other"]
STATUS_DOT = {"open": "🟠", "answered": "🔵", "resolved": "🟢"}


def render_chat(ticket: dict):
    for m in ticket["messages"]:
        admin = m["sender"] == "admin"
        with st.chat_message("assistant" if admin else "user", avatar="🛡️" if admin else "🧑"):
            st.markdown(m["text"])
            st.caption(f'{m["author"]} · {m["created_at"][:16].replace("T", " ")}')


def status_label(status: str) -> str:
    return f'{STATUS_DOT.get(status, "⚪")} {t("st_" + status)}'


def recover_box():
    """복구 코드로 임시 비밀번호 받기 / ใช้รหัสกู้คืนรับรหัสผ่านชั่วคราว"""
    with st.container(key="card_recover"):
        st.markdown(f'<div style="font-size:1.25rem;font-weight:800">🔑 {t("recover_title")}</div>'
                    f'<div class="muted">{t("recover_sub")}</div>', unsafe_allow_html=True)
        with st.form("recover_form", border=False):
            u = st.text_input(t("username"), key="rc_user", placeholder=t("username"),
                              label_visibility="collapsed")
            c = st.text_input(t("recovery_code"), key="rc_code", placeholder="XXXX-XXXX-XXXX",
                              label_visibility="collapsed")
            if st.form_submit_button(t("get_temp")):
                res = call("POST", "/api/auth/recover", json={"username": u, "recovery_code": c})
                if res:
                    st.session_state.recover_result = res
        r = st.session_state.get("recover_result")
        if r:
            st.success(f'{t("temp_pw")}: **{r["temp_password"]}**\n\n'
                       f'{t("new_recovery")}: **{r["recovery_code"]}**\n\n{t("change_after")}')


def _guest_open(code: str):
    st.session_state.guest_code = code.strip().upper()


def _guest_reset():
    st.session_state.pop("guest_code", None)


def guest_chat(topic: str):
    """로그인 없이 관리자와 채팅 (확인 코드로 이어서 대화)
    คุยกับแอดมินได้โดยไม่ต้องล็อกอิน (ใช้รหัสเพื่อคุยต่อ)"""
    with st.container(key="card_guest"):
        st.markdown(f'<div style="font-size:1.25rem;font-weight:800">{t("contact_admin")}</div>',
                    unsafe_allow_html=True)
        code = st.session_state.get("guest_code")
        if code:
            tk = call("GET", f"/api/support/tickets/{code}")
            if not tk:
                _guest_reset()
                return
            st.success(f'{t("your_code")} **{code}** — {t("save_code")}')
            st.markdown(f'**{t("tp_" + tk["topic"])}** · {status_label(tk["status"])} · {html.escape(tk["username"])}')
            render_chat(tk)
            if not any(m["sender"] == "admin" for m in tk["messages"]):
                st.caption(t("no_reply_yet"))
            text = st.chat_input(t("write_msg"), key="guest_more")
            if text and call("POST", f"/api/support/tickets/{code}/messages", json={"text": text}):
                st.rerun()
            a, b = st.columns(2)
            a.button(t("refresh"), key="guest_refresh")
            b.button(t("new_chat"), key="guest_new", on_click=_guest_reset)
        else:
            if topic == "password":
                st.info(t("forgot_msg"))
            st.text_input(t("username"), key="guest_user", placeholder=t("username"),
                          label_visibility="collapsed")
            st.selectbox(t("topic"), TOPIC_KEYS, index=TOPIC_KEYS.index(topic),
                         format_func=lambda k: t("tp_" + k), key=f"guest_topic_{topic}")
            if topic == "password":
                st.caption(f'💡 {t("pw_req")}')
            text = st.chat_input(t("write_msg"), key="guest_first")
            if text:
                user = st.session_state.get("guest_user", "").strip()
                if not user:
                    st.warning(t("enter_id"))
                else:
                    res = call("POST", "/api/support/tickets",
                               json={"username": user, "topic": st.session_state[f"guest_topic_{topic}"],
                                     "message": text})
                    if res:
                        _guest_open(res["code"])
                        st.rerun()
            with st.expander(t("have_code")):
                c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
                c1.text_input(t("code"), key="guest_code_in")
                c2.button(t("open_chat"), key="guest_code_open",
                          on_click=lambda: _guest_open(st.session_state.get("guest_code_in", "")))


def page_support():
    """로그인 사용자의 관리자 채팅 / แชทกับแอดมินของผู้ใช้ที่ล็อกอิน"""
    top_bar()
    st.markdown(
        f'<div class="ph"><div class="ph-icon" style="background:#4F6BED1F;font-size:2rem">💬</div><div>'
        f'<div class="ph-title">{html.escape(t("contact_admin")[2:])}</div>'
        f'<div class="ph-desc">{html.escape(t("support_sub"))}</div></div></div>', unsafe_allow_html=True)
    tickets = call("GET", "/api/support/my") or []
    active = next((x for x in tickets if x["status"] != "resolved"), None)
    with st.container(key="card_support"):
        if active:
            st.markdown(f'**{t("tp_" + active["topic"])}** · {status_label(active["status"])} · '
                        f'<span class="muted">{active["code"]}</span>', unsafe_allow_html=True)
            render_chat(active)
            text = st.chat_input(t("write_msg"), key="sup_input")
            if text:
                if call("POST", f'/api/support/tickets/{active["code"]}/messages', json={"text": text}):
                    st.rerun()
        else:
            st.caption(t("new_chat_hint"))
            topic = st.selectbox(t("topic"), TOPIC_KEYS, index=3, format_func=lambda k: t("tp_" + k),
                                 key="sup_topic")
            text = st.chat_input(t("write_msg"), key="sup_new")
            if text:
                if call("POST", "/api/support/tickets", json={"topic": topic, "message": text}):
                    st.rerun()
    past = [x for x in tickets if x["status"] == "resolved"]
    if past:
        with st.expander(f'{t("past_chats")} ({len(past)})'):
            for tk in past:
                st.markdown(f'**{t("tp_" + tk["topic"])}** · {status_label(tk["status"])} · '
                            f'<span class="muted">{tk["code"]}</span>', unsafe_allow_html=True)
                render_chat(tk)
    if st.button(t("refresh"), key="sup_refresh"):
        st.rerun()


def admin_inbox():
    """관리자 문의함 / กล่องข้อความของแอดมิน"""
    tickets = call("GET", "/api/admin/support") or []
    n_open = sum(1 for x in tickets if x["status"] == "open")
    sec(f'{t("inbox")} ({n_open} / {len(tickets)})')
    if not tickets:
        st.info(t("inbox_empty"))
        return
    for tk in tickets:
        title = (f'{STATUS_DOT.get(tk["status"], "⚪")} {tk["username"]} · {t("tp_" + tk["topic"])} · '
                 f'{tk["code"]} · {tk["updated_at"][:16].replace("T", " ")}')
        with st.expander(title, expanded=tk["status"] == "open"):
            render_chat(tk)
            if tk["topic"] == "password":
                st.caption(t("pw_hint_admin"))
            with st.form(f"rep_{tk['code']}", border=False, clear_on_submit=True):
                txt = st.text_area(t("reply"), key=f"rep_txt_{tk['code']}", height=80)
                if st.form_submit_button(t("reply")) and txt.strip():
                    call("POST", f'/api/admin/support/{tk["code"]}/reply', json={"text": txt})
                    st.rerun()
            to = "open" if tk["status"] == "resolved" else "resolved"
            if st.button(t("reopen") if to == "open" else t("mark_resolved"), key=f"st_{tk['code']}"):
                call("PATCH", f'/api/admin/support/{tk["code"]}', json={"status": to})
                st.rerun()


def hbar_chart(items):
    """가로 막대 그래프 (테마 색 사용) / กราฟแท่งแนวนอน (ใช้สีตามธีม)"""
    top = max([v for _, v in items] + [1])
    rows = "".join(
        f'<div class="hb-row"><div class="hb-lab">{html.escape(str(k))}</div>'
        f'<div class="hb-bar"><div style="width:{v / top * 100:.1f}%"></div></div>'
        f'<div class="hb-val">{v}</div></div>' for k, v in items)
    st.markdown(f'<div class="hb">{rows}</div>', unsafe_allow_html=True)


def vbar_chart(items):
    """세로 막대 그래프 (날짜별) / กราฟแท่งแนวตั้ง (รายวัน)"""
    top = max([v for _, v in items] + [1])
    cols = "".join(
        f'<div class="vb-col" title="{html.escape(k)}: {v}"><div class="vb-val">{v or ""}</div>'
        f'<div class="vb-bar" style="height:{max(v / top * 100, 2 if v else 0):.1f}%"></div>'
        f'<div class="vb-lab">{html.escape(k)}</div></div>' for k, v in items)
    st.markdown(f'<div class="vb">{cols}</div>', unsafe_allow_html=True)


def comments_csv(comments) -> bytes:
    """📥 Q&A CSV (엑셀에서 한글·태국어 안 깨지게 utf-8-sig) / ไฟล์ CSV เปิดใน Excel ได้"""
    import csv
    import io
    cols = ["received_at", "author", "content", "reply", "status", "rating", "edited_by", "comment_id"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for c in comments:
        w.writerow({k: c.get(k) for k in cols})
    return buf.getvalue().encode("utf-8-sig")


HIST_ICON = {"cnn": "🐾", "yolo": "🎯", "titanic": "🚢", "movielens": "🎬", "rag": "📄"}


def page_history():
    """🕘 내 기록 / ประวัติของฉัน"""
    top_bar()
    st.markdown(
        f'<div class="ph"><div class="ph-icon" style="background:#6750A41F;font-size:2rem">🕘</div><div>'
        f'<div class="ph-title">{html.escape(t("my_history")[2:])}</div>'
        f'<div class="ph-desc">{html.escape(t("history_sub"))}</div></div></div>', unsafe_allow_html=True)
    opts = ["", "cnn", "yolo", "titanic", "movielens", "rag"]
    names = {"": t("all"), "cnn": "CNN", "yolo": "YOLO", "titanic": "Titanic", "movielens": "MovieLens",
             "rag": "RAG"}
    c1, _, c3 = st.columns([2, 3, 1.4], vertical_alignment="bottom")
    mod = c1.selectbox(t("module"), opts, format_func=names.get, key="hist_mod")
    rows = call("GET", "/api/history", params={"module": mod}) or []
    with c3.popover(t("clear_history"), disabled=not rows):
        if st.button(t("confirm_delete"), key="hist_clear", type="primary"):
            call("DELETE", "/api/history")
            st.rerun()
    if not rows:
        st.info(t("history_empty"))
        return
    for h in rows:
        with st.container(key=f"card_h_{h['id']}"):
            a, b = st.columns([1, 4]) if h.get("thumb") else (None, st.container())
            if a is not None:
                a.image(base64.b64decode(h["thumb"]))
            b.markdown(f'<div class="muted">{HIST_ICON.get(h["module"], "•")} <b>{names.get(h["module"])}</b> · '
                       f'{html.escape(h["created_at"][:16].replace("T", " "))}'
                       f'{" · " + html.escape(h["model"]) if h.get("model") else ""}</div>'
                       f'<div style="font-size:1.15rem;font-weight:700;margin:.2rem 0">'
                       f'{html.escape(h["summary"])}</div>'
                       f'<div class="muted">{html.escape(h.get("input_name") or "")}</div>',
                       unsafe_allow_html=True)


def shap_block(sh: dict, kind: str = "titanic"):
    """SHAP 막대 (빨강 = 생존/좋아함 쪽, 파랑 = 반대) / แท่ง SHAP (แดง = รอด/ชอบ, น้ำเงิน = ตรงข้าม)"""
    if kind == "movielens":
        names = {"gender": t("gender"), "age": t("age_group"), "occupation": t("occupation"),
                 "genres": t("genre"), "year": t("year")}
        fmt = {"age": lambda v: AGES.get(int(v), v), "occupation": lambda v: OCCS.get(int(v), v)}
        help_key = "shap_help_mv"
    else:
        names = {"pclass": "Pclass", "sex": "Sex", "age": "Age", "sibsp": "SibSp", "parch": "Parch",
                 "fare": "Fare", "embarked": "Embarked", "title": "Title"}
        fmt, help_key = {}, "shap_help"
    top = max([abs(i["shap"]) for i in sh["items"]] + [1e-6])
    rows = ""
    for i in sh["items"]:
        w = abs(i["shap"]) / top * 50
        pos = i["shap"] >= 0
        val = str(fmt.get(i["feature"], lambda v: v)(i["value"]))
        bar = (f'<div class="sh-bar" style="left:50%;width:{w:.1f}%;background:#E5484D"></div>' if pos else
               f'<div class="sh-bar" style="left:{50 - w:.1f}%;width:{w:.1f}%;background:#0088FF"></div>')
        rows += (f'<div class="sh-row"><div class="sh-lab">{html.escape(names.get(i["feature"], i["feature"]))} = '
                 f'<b>{html.escape(val)}</b></div><div class="sh-track"><div class="sh-mid"></div>'
                 f'{bar}</div><div class="sh-val">{i["shap"]:+.2f}</div></div>')
    with st.container(key=f"card_shap_{kind}"):
        st.markdown(f'<div style="font-weight:800;font-size:1.15rem">{t("shap_title")}</div>'
                    f'<div class="muted" style="margin-bottom:.6rem">{t(help_key)}</div>{rows}',
                    unsafe_allow_html=True)



def run_all_models(task: str, up, conf: float = 0.25, progress: bool = True) -> list:
    """4개 모델을 같은 사진으로 실행 (결과 원본 저장) / รันทั้ง 4 โมเดลด้วยรูปเดียวกัน"""
    import time as _t
    out = []
    bar = st.progress(0.0, text=t("comparing")) if progress else None
    for i, m in enumerate(CATALOG[task]):
        t0 = _t.time()
        if task == "cnn":
            r = call("POST", "/api/cnn/classify", base=CV_API, timeout=180, params={"model": m["id"]},
                     files={"file": (up.name, up.getvalue(), up.type)})
        else:
            r = call("POST", "/api/yolo/detect", base=CV_API, timeout=180,
                     params={"model": m["id"], "conf": conf},
                     files={"file": (up.name, up.getvalue(), up.type)})
        if bar:
            bar.progress((i + 1) / len(CATALOG[task]), text=f'{t("comparing")} {m["name"]}')
        if r:
            if task == "yolo":
                r = {k: v for k, v in r.items() if k != "image_base64"}     # 메모리 절약 / ประหยัดหน่วยความจำ
            out.append({"id": m["id"], "name": m["name"], "default": m["default"],
                        "sec": round(_t.time() - t0, 2), "res": r})
    if bar:
        bar.empty()
    return out


def _cmp_key(task: str, up, conf: float):
    return (up.name, conf if task == "yolo" else None)


def get_compare(task: str, up, conf: float = 0.25, force: bool = False, progress: bool = True) -> list:
    """같은 사진·같은 설정이면 다시 실행하지 않음 / รูปและค่าเดิม → ไม่รันซ้ำ"""
    key = f"{task}_cmp"
    saved = st.session_state.get(key)
    if not force and saved and saved[0] == _cmp_key(task, up, conf):
        return saved[1]
    raw = run_all_models(task, up, conf, progress)
    st.session_state[key] = (_cmp_key(task, up, conf), raw)
    return raw


def compare_rows(task: str, raw: list) -> list:
    rows = []
    for x in raw:
        r, name = x["res"], ("★ " if x["default"] else "") + x["name"]
        if task == "cnn":
            rows.append({t("model"): name, t("pred_class"): r["label"], t("dog_p"): f'{r["dog_prob"] * 100:.1f}%',
                         t("cat_p"): f'{r["cat_prob"] * 100:.1f}%', "Top-1": r["top5"][0]["label"],
                         t("time_s"): x["sec"]})
        else:
            rows.append({t("model"): name, t("det_objects"): r["count"],
                         t("objects"): ", ".join(f"{k} ×{v}" for k, v in r["summary"].items()) or "—",
                         t("time_s"): x["sec"]})
    return rows


def compare_payload(task: str, raw: list) -> list:
    """AI 판정용 요약 / สรุปผลส่งให้ AI ตัดสิน"""
    out = []
    for x in raw:
        r = x["res"]
        if task == "cnn":
            out.append({"model": x["id"], "label": r["label"], "dog": r["dog_prob"], "cat": r["cat_prob"],
                        "top3": [f'{y["label"]} {y["probability"]:.2f}' for y in r["top5"][:3]]})
        else:
            confs = [o["confidence"] for o in r.get("objects", [])]
            out.append({"model": x["id"], "count": r["count"], "objects": r["summary"],
                        "mean_conf": round(sum(confs) / len(confs), 3) if confs else 0})
    return out


def compare_block(task: str, up, conf: float = 0.25):
    """⚖️ 같은 사진으로 4개 모델 비교 / เทียบ 4 โมเดลด้วยรูปเดียวกัน"""
    if st.button(t("compare_all"), key=f"btn_{task}_cmp"):
        get_compare(task, up, conf, force=True)
    saved = st.session_state.get(f"{task}_cmp")
    if saved and saved[0] == _cmp_key(task, up, conf):
        rec = st.session_state.get(f"{task}_rec")
        pick = rec[1]["model"] if rec and rec[0] == up.name and rec[1] else None
        with st.container(key=f"card_{task}_cmp"):
            st.markdown(f'<div style="font-weight:800;font-size:1.15rem">{t("compare_title")}</div>'
                        f'<div class="muted">{t("compare_help")}'
                        f'{" · ✨ = " + t("rec_title") if pick else ""}</div>', unsafe_allow_html=True)
            rows = compare_rows(task, saved[1])
            if pick:
                for row, x in zip(rows, saved[1]):
                    if x["id"] == pick:
                        row[t("model")] = "✨ " + row[t("model")]
            html_table(rows)


def page_about():
    """🏗️ 시스템 구조 (MVC) + API 목록 / โครงสร้างระบบ (MVC) + รายการ API"""
    top_bar()
    st.markdown(
        f'<div class="ph"><div class="ph-icon" style="background:#13A8A81F;font-size:2rem">🏗️</div><div>'
        f'<div class="ph-title">{html.escape(t("about_title"))}</div>'
        f'<div class="ph-desc">{html.escape(t("about_sub"))}</div></div></div>', unsafe_allow_html=True)
    layers = [
        ("View", "#4F6BED", t("mvc_view"), ["frontend/app.py (Streamlit)", "labels_i18n.py",
                                           "4 themes · 3 languages", "samples/ (20 images, 1 doc)"]),
        ("Controller", "#F28C1A", t("mvc_ctrl"), ["backend/main.py · cv_main.py (FastAPI)",
                                                  "*/router.py (ml · cnn · yolo · rag)",
                                                  "auth.py · support.py · activity.py · admin_tools.py",
                                                  "recommend.py (Gemini)"]),
        ("Model", "#2EB35C", t("mvc_model"), ["ML: XGBoost · MovieLens (.pkl)",
                                             "CNN ×4 · YOLO ×4 (PyTorch · Ultralytics)",
                                             "RAG: LangChain + Gemini Embedding",
                                             "SQLite: users · comments · history · tickets"]),
    ]
    boxes = "".join(
        f'<div class="mvc-box" style="border-top:6px solid {c}"><div class="mvc-name" style="color:{c}">{n}</div>'
        f'<div class="mvc-desc">{html.escape(d)}</div><ul>{"".join(f"<li>{html.escape(x)}</li>" for x in items)}</ul>'
        f'</div>' + ('<div class="mvc-arrow">⇄</div>' if n != "Model" else "")
        for n, c, d, items in layers)
    st.markdown(f'<div class="mvc">{boxes}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="muted" style="margin:.6rem 0 1.4rem">{t("mvc_flow")}</div>', unsafe_allow_html=True)

    sec(t("api_list"))
    for title_, base in (("Port 8000 — Webhook · ML · RAG · Auth", API), ("Port 8001 — CNN · YOLO", CV_API)):
        try:
            spec = requests.get(base + "/openapi.json", timeout=5).json()
        except Exception:
            st.warning(f"{title_}: {t('conn_failed')}")
            continue
        rows = []
        for path, ops in spec.get("paths", {}).items():
            for method, op in ops.items():
                rows.append({"Method": method.upper(), "Path": path,
                             "Tag": ", ".join(op.get("tags", [])) or "core",
                             t("description"): (op.get("summary") or "")})
        with st.expander(f"{title_} · {len(rows)} endpoints"):
            html_table(rows)


def system_status():
    """🔥 시스템 상태 + 워밍업 (관리자) / สถานะระบบ + วอร์มอัป (แอดมิน)"""
    sec(t("sys_status"))
    with st.container(key="card_status"):
        cols = st.columns(2)
        for col, (name, port) in zip(cols, BACKENDS):
            ok = _health(port)
            col.markdown(f'{"✅" if ok else "❌"} <b>{name}</b> · port {port}'
                         f'<div class="muted">version {ok or "—"}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button(t("warmup"), key="btn_warmup", type="primary"):
            with st.spinner(t("warming")):
                st.session_state.warm = call("POST", "/api/cv/warmup", base=CV_API, timeout=300)
        if c2.button(t("check_gemini"), key="btn_gemini"):
            st.session_state.gem = call("GET", "/api/admin/status", timeout=30)
        w = st.session_state.get("warm")
        if w:
            st.markdown(" · ".join(f'{"✅" if v.get("ok") else "❌"} {k.upper()} '
                                   f'{v.get("seconds", "")}s' for k, v in w.items()))
        g = st.session_state.get("gem")
        if g:
            st.markdown(" · ".join(f'{"✅" if v.get("ok") else "❌"} {k}' +
                                   (f' ({v["ms"]} ms)' if v.get("ok") else f' — {v.get("error", "")[:80]}')
                                   for k, v in g.get("gemini", {}).items()))
            st.caption(f'DB: {g.get("db_bytes", 0) / 1024:.1f} KB')


def backup_block():
    """💾 DB 백업/복원 / สำรอง-กู้คืนฐานข้อมูล"""
    sec(t("backup_title"))
    st.caption(t("backup_help"))
    a, b = st.columns(2, gap="large")
    with a:
        if st.button(t("make_backup"), key="btn_backup"):
            try:
                r = requests.get(API + "/api/admin/backup", headers=auth_headers(), timeout=30)
                r.raise_for_status()
                st.session_state.backup_bytes = r.content
            except Exception as e:
                st.error(f"{t('req_failed')}: {e}")
        if st.session_state.get("backup_bytes"):
            st.download_button(t("download_backup"), st.session_state.backup_bytes,
                               file_name=f"hub_backup_{time.strftime('%Y%m%d_%H%M')}.db",
                               mime="application/octet-stream", key="dl_backup")
    with b:
        f = st.file_uploader(t("restore_file"), type=["db"], key="restore_up")
        if f and st.button(t("restore"), key="btn_restore", type="primary"):
            res = call("POST", "/api/admin/restore", timeout=60,
                       files={"file": (f.name, f.getvalue(), "application/octet-stream")})
            if res:
                st.success(t("restored") + " " + ", ".join(f"{k} {v}" for k, v in res["counts"].items()))


def page_admin():
    """관리자 대시보드 / แดชบอร์ดแอดมิน"""
    top_bar()
    if not is_admin():
        st.error(t("admin_only"))
        return
    st.markdown(
        f'<div class="ph"><div class="ph-icon" style="background:#E5484D1F;font-size:2rem">🛡️</div><div>'
        f'<div class="ph-title">{html.escape(t("admin_title"))}</div>'
        f'<div class="ph-desc">{html.escape(t("admin_sub"))}</div></div></div>',
        unsafe_allow_html=True)
    users = call("GET", "/api/admin/users") or []
    comments = call("GET", "/api/comments") or []
    docs = (call("GET", "/api/rag/documents") or {}).get("documents", [])
    system_status()
    stats = call("GET", "/api/admin/stats", params={"days": 14}) or {}
    m = st.columns(6)
    m[0].metric(t("users"), len(users))
    m[1].metric(t("role_admin"), sum(u["role"] == "admin" for u in users))
    m[2].metric(t("questions"), len(comments))
    m[3].metric(t("failed"), sum(c["status"] == "failed" for c in comments))
    m[4].metric(t("documents"), len(docs))
    r = stats.get("ratings", {})
    m[5].metric(f'{t("ratings")} 👍 / 👎', f'{r.get("up", 0)} / {r.get("down", 0)}')

    # 📊 그래프 / กราฟ
    if stats:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            sec(t("usage_chart"))
            with st.container(key="card_usage"):
                names = {"auto_reply": t("n_auto_reply"), "titanic": "Titanic", "movielens": "MovieLens",
                         "cnn": "CNN", "yolo": "YOLO", "rag": "RAG"}
                hbar_chart([(names.get(k, k), v) for k, v in
                            sorted(stats["usage"].items(), key=lambda x: -x[1])])
        with c2:
            sec(t("signup_chart"))
            with st.container(key="card_signups"):
                vbar_chart([(x["date"][5:], x["count"]) for x in stats["signups"]])

    # 👎 낮은 평가 답변 → 바로 수정 / คำตอบคะแนนต่ำ → แก้ได้ทันที
    low = [c for c in comments if c.get("rating") == -1]
    sec(f'{t("low_rated")} ({len(low)})')
    if low:
        for d in reversed(low):
            comment_card(d)
    else:
        st.caption(t("low_rated_none"))

    # 사용자 관리 / จัดการผู้ใช้
    sec(t("users"))
    me = st.session_state.user
    with st.container(key="card_admin_users"):
        h = st.columns([0.6, 2.2, 1.4, 2.2, 2.2, 1.8, 1.1, 1.1])
        for col, lab in zip(h, ["#", t("username"), t("role"), t("joined"), t("last_login"), "", "", ""]):
            col.markdown(f'<span class="muted">{lab}</span>', unsafe_allow_html=True)
        for u in users:
            c = st.columns([0.6, 2.2, 1.4, 2.2, 2.2, 1.8, 1.1, 1.1])
            mine = u["id"] == me["id"]
            c[0].markdown(f'<span class="muted">{u["id"]}</span>', unsafe_allow_html=True)
            c[1].markdown(f'**{html.escape(u["username"])}** {t("you") if mine else ""}')
            c[2].markdown(role_badge(u["role"]), unsafe_allow_html=True)
            c[3].write((u["created_at"] or "")[:16].replace("T", " "))
            c[4].write((u["last_login"] or "-")[:16].replace("T", " "))
            with c[7].popover("🔑"):                  # 비밀번호 재설정 / รีเซ็ตรหัสผ่าน
                npw = st.text_input(t("reset_pw"), type="password", key=f"npw_{u['id']}")
                if st.button(t("save"), key=f"npw_save_{u['id']}", type="primary"):
                    if call("PATCH", f"/api/admin/users/{u['id']}/password", json={"password": npw}):
                        st.success(t("pw_changed"))
            if not mine:
                to = "user" if u["role"] == "admin" else "admin"
                if c[5].button(t("make_" + to), key=f"role_{u['id']}"):
                    call("PATCH", f"/api/admin/users/{u['id']}", json={"role": to})
                    st.rerun()
                with c[6].popover("🗑️"):
                    if st.button(t("confirm_delete"), key=f"udel_{u['id']}", type="primary"):
                        call("DELETE", f"/api/admin/users/{u['id']}")
                        st.rerun()

    # 문의함 / กล่องข้อความจากผู้ใช้
    admin_inbox()

    # 자동 답장 설정 / ตั้งค่าตอบอัตโนมัติ
    settings_box()

    # 질문·문서 일괄 관리 / จัดการคำถามและเอกสาร
    sec(t("manage_q"))
    a, b, _ = st.columns([2, 2, 3])
    with st.container():
        st.download_button(t("export_csv"), comments_csv(comments), file_name="qa_export.csv",
                           mime="text/csv", key="dl_csv", disabled=not comments)
    with a.popover(t("delete_all_q")):
        if st.button(t("confirm_delete"), key="qdel_all", type="primary"):
            call("DELETE", "/api/comments")
            st.rerun()
    with b.popover(f'{t("delete_all")} · {t("manage_rag")}'):
        if st.button(t("confirm_delete"), key="ragdel_all", type="primary"):
            call("DELETE", "/api/rag/documents")
            st.rerun()
    st.button(f'→ {t("m_auto_reply")}', key="go_ar", on_click=go, args=("auto_reply",))
    backup_block()


ROUTES = {
    "home": page_home, "auto_reply": page_auto_reply, "ml": page_ml,
    "ml_titanic": page_titanic, "ml_movielens": page_movielens,
    "cnn": page_cnn, "yolo": page_yolo, "rag": page_rag, "admin": page_admin, "support": page_support,
    "history": page_history, "about": page_about,
}
_ca = st.session_state.pop("cookie_action", None)
if _ca == "set" and st.session_state.get("token"):
    run_js(_cookie_js(st.session_state.token, COOKIE_DAYS * 86400))
elif _ca == "clear":
    run_js(_cookie_js("", 0))
if not st.session_state.get("token"):
    if not st.session_state.get("logged_out") and _ca != "clear":
        run_js(RESUME_JS)                 # 쿠키가 있으면 자동 로그인 / มี cookie → ล็อกอินอัตโนมัติ
    page_login()                      # 로그인 전에는 로그인 화면만 / ยังไม่ล็อกอิน → หน้าล็อกอิน
else:
    ROUTES[st.session_state.page]()
footer()
