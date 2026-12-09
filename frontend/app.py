import base64
import html
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
import requests

API = "http://127.0.0.1:8000"      # webhook, agent, ML (xgboost)
CV_API = "http://127.0.0.1:8001"   # CNN, YOLO (torch)

ROOT = Path(__file__).resolve().parent.parent
BACKENDS = [("backend.main:app", 8000), ("backend.cv_main:app", 8001)]


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.settimeout(0.5)
        return sk.connect_ex(("127.0.0.1", port)) == 0


@st.cache_resource
def _launch_backends():
    """배포 환경용: 백엔드가 안 떠 있으면 같은 컨테이너에서 직접 실행.
    (이미 uvicorn을 따로 켜 둔 로컬 환경에서는 건너뜀 / ถ้าเปิดไว้แล้วจะข้าม)"""
    env = os.environ.copy()
    try:                                    # Streamlit Cloud Secrets → 환경변수
        for k, v in st.secrets.items():
            if isinstance(v, str):
                env.setdefault(k, v)
    except Exception:
        pass
    procs = []
    for module, port in BACKENDS:
        if not _port_open(port):
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", module, "--port", str(port)],
                cwd=ROOT, env=env))
    return procs


def _wait_backends(timeout: int = 120) -> bool:
    _launch_backends()
    end = time.time() + timeout
    while time.time() < end:
        if all(_port_open(port) for _, port in BACKENDS):
            return True
        time.sleep(1)
    return False


st.set_page_config(page_title="AI & Data Analytics Hub", page_icon="🤖", layout="wide")

# ---------------------------------------------------------------------------
# Theme (Figma 디자인과 같은 색·모양 / สีและรูปทรงเหมือนใน Figma)
# ---------------------------------------------------------------------------
BLUE, GRAY_BG, PURPLE, CIRCLE = "#0088FF", "#F2F2F7", "#65558F", "#ECE6F0"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea {{ font-family: 'Roboto', sans-serif !important; }}
.stApp {{ background: #FEF7FF; }}
.block-container {{ max-width: 1200px; background: #fff; border-radius: 28px;
    padding: 2rem 3rem 3rem; margin-top: 2.5rem; }}
.hub-title {{ font-size: 2.1rem; font-weight: 500; color: #1D1B20; margin: .2rem 0 1rem; }}
.big-title {{ font-size: 3.6rem; font-weight: 500; text-align: center; margin: .5rem 0 1.5rem; }}
.sec {{ font-size: 1.7rem; font-weight: 600; margin: 1.4rem 0 .6rem; }}
.sec-c {{ font-size: 2.2rem; font-weight: 700; text-align: center; margin: 2rem 0 1rem; }}
.label {{ font-size: 1.1rem; margin: .4rem 0; }}
.muted {{ color: #6B6B78; font-size: .95rem; }}

/* primary button = 파란 알약 / ปุ่มสีฟ้าทรงแคปซูล */
.stButton > button[kind="primary"], .stFormSubmitButton > button {{
    background: {BLUE}; border: none; border-radius: 30px; font-weight: 600;
    padding: .5rem 1.8rem; color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: #0070D6; color: #fff; }}
/* secondary button = 연보라 칩 / ชิปสีม่วงอ่อน */
.stButton > button[kind="secondary"] {{ background: {CIRCLE}; border: none;
    border-radius: 20px; color: #49454F; font-weight: 500; }}
[class*="st-key-btn_"] button {{ width: 100%; }}

/* inputs = 회색 둥근 칸 / ช่องกรอกสีเทาขอบมน */
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-baseweb="select"] > div, [data-testid="stTextArea"] textarea {{
    background: {GRAY_BG} !important; border: none !important; border-radius: 30px !important; }}
[data-testid="stTextArea"] textarea {{ border-radius: 22px !important; }}
[data-baseweb="input"], [data-baseweb="base-input"] {{ background: transparent !important; border: none !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: {GRAY_BG}; border: 2px dashed #BFBFCC;
    border-radius: 30px; padding: 2rem; }}

/* cards = 흰색 + 그림자 / การ์ดสีขาวมีเงา */
[class*="st-key-card"] {{ background: #fff; border-radius: 30px; padding: 1.6rem 2rem;
    box-shadow: 0 0 20px rgba(0,0,0,.18); margin: .4rem 0 1rem; }}

/* home module tiles */
.tile-icon {{ width: 96px; height: 96px; border-radius: 50%; background: {CIRCLE};
    display: flex; align-items: center; justify-content: center; margin: 0 auto .5rem; }}
[class*="st-key-nav_"] button {{ width: 100%; background: transparent !important;
    font-weight: 600; color: #1D1B20; }}
[class*="st-key-nav_"] button:hover {{ background: {CIRCLE} !important; }}
.ml-card {{ height: 220px; border-radius: 40px; display: flex; align-items: center;
    justify-content: center; font-size: 2.4rem; font-weight: 600; margin-bottom: .5rem; }}

.dot {{ display: inline-block; width: 14px; height: 14px; border-radius: 50%;
    margin-right: 8px; vertical-align: middle; }}
.chip {{ display: inline-block; background: {GRAY_BG}; border-radius: 16px;
    padding: 3px 12px; margin: 2px 6px 2px 0; font-size: .85rem; }}
.result-big {{ font-size: 2.4rem; font-weight: 700; color: {BLUE}; text-align: center; }}
.result-sub {{ text-align: center; color: #6B6B78; }}
</style>
""", unsafe_allow_html=True)

with st.spinner("백엔드 시작 중... (처음에는 1~2분) / กำลังเริ่ม backend (ครั้งแรก 1-2 นาที)"):
    _ready = _wait_backends()
if not _ready:
    st.warning("백엔드가 아직 준비되지 않았습니다. 잠시 후 새로고침하세요. / backend ยังไม่พร้อม ลองรีเฟรชอีกครั้ง")


def call(method, path, timeout=10, base=None, **kw):
    try:
        r = requests.request(method, (base or API) + path, timeout=timeout, **kw)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = ""
        try:
            detail = e.response.json().get("detail", "")
        except Exception:
            detail = e.response.text[:300]
        st.error(f"요청 실패 / คำขอล้มเหลว ({e.response.status_code}): {detail}")
        return None
    except Exception as e:
        st.error(f"백엔드 연결 실패 / เชื่อมต่อ backend ไม่ได้: {e}")
        return None


# ---------------------------------------------------------------------------
# Navigation (페이지 이동 / การเปลี่ยนหน้า) — URL ?page=... 로도 유지
# ---------------------------------------------------------------------------
PAGES = ["home", "auto_reply", "ml", "ml_titanic", "ml_movielens", "cnn", "yolo", "rag"]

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
MODULES = [("auto_reply", "Auto Reply (Gemini)"), ("ml", "Machine Learning"),
           ("cnn", "CNN"), ("yolo", "YOLO"), ("rag", "RAG")]


def header(title: str, back=None):
    """모든 페이지 위쪽: 🏠 Home 버튼 + 제목 / ส่วนหัวทุกหน้า: ปุ่ม Home + ชื่อหน้า"""
    cols = st.columns([1.2, 1.2, 8]) if back else st.columns([1.2, 9.2])
    cols[0].button("🏠 Home", key="home_btn", on_click=go, args=("home",))
    if back:
        cols[1].button(f"← {back[1]}", key="back_btn", on_click=go, args=(back[0],))
    st.markdown(f'<div class="hub-title">{title}</div>', unsafe_allow_html=True)


def sec(text: str, center: bool = False):
    st.markdown(f'<div class="{"sec-c" if center else "sec"}">{text}</div>', unsafe_allow_html=True)


def centered_button(label: str, key: str) -> bool:
    _, mid, _ = st.columns([2, 1, 2])
    with mid:
        return st.button(label, key=f"btn_{key}", type="primary")


def result_card(key: str, label: str, value: str, sub: str = ""):
    with st.container(key=f"card_{key}"):
        st.markdown(f'<div class="result-sub">{label}</div>'
                    f'<div class="result-big">{value}</div>'
                    f'<div class="result-sub">{sub}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home():
    st.markdown('<div class="hub-title">AI &amp; Data Analytics Hub</div>', unsafe_allow_html=True)
    sec("AI Modules →")
    cols = st.columns(len(MODULES))
    for col, (key, label) in zip(cols, MODULES):
        with col:
            st.markdown(f'<div class="tile-icon">{svg(ICONS[key])}</div>', unsafe_allow_html=True)
            st.button(label, key=f"nav_{key}", on_click=go, args=(key,))


STATUS_COLOR = {"completed": "#2EB35C", "failed": "#E5484D",
                "processing": "#F2A11A", "pending": "#D9D9D9"}


def page_auto_reply():
    header("Auto Reply (Gemini)")
    sec("Ask Question ✨", center=True)
    with st.container(key="ask_box"):
        content = st.text_area("content", "환불은 어떻게 하나요?", label_visibility="collapsed")
        c1, c2, c3 = st.columns([3, 3, 1.2])
        author = c1.text_input("author", "user1")
        cid = c2.text_input("comment_id", f"t{int(time.time())}")
        with c3:
            st.write("")
            st.write("")
            send = st.button("send", key="btn_send", type="primary")
        if send:
            res = call("POST", "/webhook/comment", json={
                "comment_id": cid, "post_id": "p1", "author": author, "content": content})
            if res:
                st.success("전송됨 / ส่งแล้ว")

    with st.expander("⚙️ Settings / ตั้งค่า"):
        s = call("GET", "/api/settings")
        if s:
            auto = st.toggle("자동 답장 / ตอบอัตโนมัติ", value=s["auto_reply"])
            tone = st.text_input("답변 어조 / น้ำเสียง", value=s["tone"])
            if st.button("저장 / บันทึก", type="primary"):
                if call("PATCH", "/api/settings", json={"auto_reply": auto, "tone": tone}):
                    st.success("저장됨 / บันทึกแล้ว")

    h1, h2 = st.columns([6, 1])
    with h1:
        sec("Q&amp;A")
    with h2:
        st.write("")
        if st.button("🔄", key="refresh_btn", help="새로고침 / รีเฟรช"):
            st.rerun()

    data = call("GET", "/api/comments")
    if data is None:
        return
    if not data:
        st.info("댓글이 없습니다 / ยังไม่มีคอมเมนต์")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체 / ทั้งหมด", len(data))
    for col, s_ in zip((c2, c3, c4), ("pending", "completed", "failed")):
        col.metric(s_, sum(1 for d in data if d["status"] == s_))
    for d in reversed(data):
        with st.container(key=f"card_c_{d['comment_id']}"):
            top_l, top_r = st.columns([4, 1])
            top_l.markdown(f'**{html.escape(d["content"])}**')
            top_r.markdown(f'<span class="dot" style="background:{STATUS_COLOR.get(d["status"], "#D9D9D9")}">'
                           f'</span><i>{d["status"].upper()}</i>', unsafe_allow_html=True)
            st.write(d["reply"] or "아직 생성되지 않음 / ยังไม่มีคำตอบ")
            st.markdown(f'<div class="muted" style="text-align:right">{html.escape(d["author"])} · '
                        f'{html.escape(d["comment_id"])}</div>', unsafe_allow_html=True)
            if d["error"]:
                st.error(d["error"])
                if st.button("재시도 / ลองใหม่", key="r" + d["comment_id"]):
                    call("POST", f'/api/comments/{d["comment_id"]}/retry')
                    st.rerun()


def page_ml():
    header("Machine Learning")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="ml-card" style="background:linear-gradient(135deg,#F6C28B,#7FA7D9)">'
                    '🚢 Titanic</div>', unsafe_allow_html=True)
        st.button("Open Titanic →", key="btn_open_titanic", type="primary",
                  on_click=go, args=("ml_titanic",))
    with c2:
        st.markdown('<div class="ml-card" style="background:#D9D9D9">🎬 MovieLens</div>',
                    unsafe_allow_html=True)
        st.button("Open MovieLens →", key="btn_open_movielens", type="primary",
                  on_click=go, args=("ml_movielens",))


def metrics_block(m: dict, key: str):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="label">Model Comparison (5-Fold CV)</div>', unsafe_allow_html=True)
        with st.container(key=f"card_{key}_cv"):
            st.dataframe(m["cv_comparison"])
    with c2:
        st.markdown('<div class="label">Test Results</div>', unsafe_allow_html=True)
        with st.container(key=f"card_{key}_test"):
            st.dataframe(m["test_result"])


def page_titanic():
    header("", back=("ml", "ML"))
    st.markdown('<div class="big-title">Titanic</div>', unsafe_allow_html=True)
    m = call("GET", "/api/ml/metrics")
    if m:
        metrics_block(m, "ti")
    sec("Prediction", center=True)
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
    title = c8.selectbox("Title", ["Mr", "Miss", "Mrs", "Master", "Rare"])
    if centered_button("Predict", "ti_predict"):
        res = call("POST", "/api/ml/predict", json={
            "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
            "parch": parch, "fare": fare, "embarked": embarked, "title": title})
        if res:
            result_card("ti_res", "Prediction Result",
                        "Survived ✅" if res["survived"] else "Not survived ❌",
                        f'Probability {res["probability"] * 100:.1f}%')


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
    header("", back=("ml", "ML"))
    st.markdown('<div class="big-title">MovieLens</div>', unsafe_allow_html=True)
    mm = call("GET", "/api/ml/movielens/metrics")
    if mm:
        st.markdown(f'<div class="muted" style="text-align:center">선정 모델 / โมเดลที่เลือก: '
                    f'<b>{html.escape(str(mm["model_name"]))}</b></div>', unsafe_allow_html=True)
        metrics_block(mm, "mv")
    with st.expander("📊 EDA"):
        figs = st.columns(2)
        for i, fig in enumerate(["rating_dist", "liked_by_gender", "liked_by_age", "genre_mean"]):
            try:
                r = requests.get(f"{API}/api/ml/movielens/figure/{fig}", timeout=10)
                r.raise_for_status()
                figs[i % 2].image(r.content, caption=fig)
            except Exception:
                figs[i % 2].warning(f"그림 불러오기 실패 / โหลดรูปไม่ได้: {fig}")

    sec("Prediction", center=True)
    m1, m2, m3 = st.columns(3)
    mv_gender = m1.selectbox("Gender / 성별", ["M", "F"], key="mv_gender")
    mv_age = m2.selectbox("Age / 연령대", list(AGES), format_func=AGES.get, key="mv_age")
    mv_occ = m3.selectbox("Occupation / 직업", list(OCCS), format_func=OCCS.get, key="mv_occ")
    g1, g2 = st.columns([2, 1])
    mv_genres = g1.multiselect("Genre / 장르", GENRE_LIST, default=["Comedy"], key="mv_genres")
    mv_year = g2.number_input("Year / 개봉연도", 1900, 2030, 1995, key="mv_year")
    if centered_button("Predict", "mv_predict"):
        if not mv_genres:
            st.warning("장르를 1개 이상 선택하세요 / เลือกประเภทอย่างน้อย 1 อย่าง")
        else:
            res = call("POST", "/api/ml/movielens/predict", json={
                "gender": mv_gender, "age": mv_age, "occupation": mv_occ,
                "genres": mv_genres, "year": mv_year})
            if res:
                result_card("mv_res", "Prediction Result",
                            "Liked 👍" if res["liked"] else "Not liked 👎",
                            f'Probability {res["probability"] * 100:.1f}%')


def page_cnn():
    header("CNN")
    left, right = st.columns(2, gap="large")
    with left:
        sec("Upload Image")
        up = st.file_uploader("이미지 업로드 / อัปโหลดรูป", type=["jpg", "jpeg", "png", "webp"],
                              key="cnn_up", label_visibility="collapsed")
        if up:
            st.image(up, width=320)
            if st.button("Classify", key="btn_cnn", type="primary"):
                with st.spinner("분석 중... / กำลังวิเคราะห์..."):
                    res = call("POST", "/api/cnn/classify", base=CV_API, timeout=60,
                               files={"file": (up.name, up.getvalue(), up.type)})
                st.session_state.cnn_res = (up.name, res) if res else None
    with right:
        sec("Prediction")
        saved = st.session_state.get("cnn_res")
        with st.container(key="card_cnn"):
            if not up or not saved or saved[0] != up.name:
                st.markdown('<div class="muted">이미지를 올리고 Classify를 누르세요 / '
                            'อัปโหลดรูปแล้วกด Classify</div>', unsafe_allow_html=True)
            else:
                res = saved[1]
                label = {"dog": "🐕 Dog / 개 / หมา", "cat": "🐈 Cat / 고양이 / แมว",
                         "other": "❓ Other / 개·고양이 아님"}[res["label"]]
                st.markdown(f'<div class="muted">Predicted Class</div>'
                            f'<div style="font-size:2.2rem;font-weight:700">{label}</div>',
                            unsafe_allow_html=True)
                st.progress(float(res["dog_prob"]), text=f'Dog {res["dog_prob"] * 100:.1f}%')
                st.progress(float(res["cat_prob"]), text=f'Cat {res["cat_prob"] * 100:.1f}%')
                with st.expander("Top-5"):
                    st.dataframe(res["top5"])


def page_yolo():
    header("YOLO")
    left, right = st.columns(2, gap="large")
    with left:
        sec("Upload Image")
        yup = st.file_uploader("이미지 업로드 / อัปโหลดรูป", type=["jpg", "jpeg", "png", "webp"],
                               key="yolo_up", label_visibility="collapsed")
        conf = st.slider("Confidence / 신뢰도 임계값", 0.05, 0.95, 0.25, 0.05, key="yolo_conf")
        if yup:
            if st.button("Detect", key="btn_yolo", type="primary"):
                with st.spinner("분석 중... / กำลังวิเคราะห์..."):
                    res = call("POST", "/api/yolo/detect", base=CV_API, timeout=60,
                               params={"conf": conf},
                               files={"file": (yup.name, yup.getvalue(), yup.type)})
                st.session_state.yolo_res = (yup.name, res) if res else None
    saved = st.session_state.get("yolo_res")
    res = saved[1] if (yup and saved and saved[0] == yup.name) else None
    with right:
        sec("Detection Result")
        if res:
            st.image(base64.b64decode(res["image_base64"]))
        elif yup:
            st.image(yup, caption="원본 / ต้นฉบับ")
        else:
            st.markdown(f'<div class="ml-card" style="background:#D9D9D9;font-size:1rem;'
                        f'color:#6B6B78">{svg(ICONS["yolo"], 64, "#6B6B78")}</div>',
                        unsafe_allow_html=True)
    if res:
        sec("Detected Objects")
        with st.container(key="card_yolo"):
            if res["count"] == 0:
                st.info("탐지된 객체가 없습니다. 임계값을 낮춰 보세요 / ไม่พบวัตถุ ลองลดค่าความเชื่อมั่น")
            else:
                colors = ["#0088FF", "#2EB35C", "#F28C1A", "#9B59B6", "#E5484D"]
                for i, (lab, n) in enumerate(res["summary"].items()):
                    a, b = st.columns([5, 1])
                    a.markdown(f'<span class="dot" style="background:{colors[i % len(colors)]}"></span>'
                               f'{html.escape(str(lab))}', unsafe_allow_html=True)
                    b.markdown(f'**{n}**')
                with st.expander("상세 / รายละเอียด"):
                    st.dataframe(res["objects"])


def page_rag():
    header("RAG")
    sec("Upload Document")
    c1, c2 = st.columns([5, 1])
    rup = c1.file_uploader("문서 업로드 (PDF/TXT/MD) / อัปโหลดเอกสาร", type=["pdf", "txt", "md"],
                           key="rag_up", label_visibility="collapsed")
    with c2:
        st.write("")
        do_upload = st.button("Upload", key="btn_rag_upload", type="primary", disabled=not rup)
    if rup and do_upload:
        with st.spinner("임베딩 중... / กำลังทำ embedding..."):
            res = call("POST", "/api/rag/upload", timeout=180,
                       files={"file": (rup.name, rup.getvalue(), rup.type)})
        if res:
            st.success(f'{res["filename"]}: {res["chunks"]}개 조각 / {res["chunks"]} chunks')

    docs = call("GET", "/api/rag/documents")
    if docs is not None:
        with st.expander(f'📚 저장된 문서 / เอกสารที่เก็บไว้ ({len(docs["documents"])})'):
            if docs["documents"]:
                st.dataframe(docs["documents"])
                if st.button("전체 삭제 / ลบทั้งหมด", key="rag_reset_btn"):
                    call("DELETE", "/api/rag/documents")
                    st.rerun()
            else:
                st.info("문서가 없습니다 / ยังไม่มีเอกสาร")

    sec("Ask Question")
    q1, q2 = st.columns([5, 1])
    q = q1.text_input("질문 / คำถาม", key="rag_q", placeholder="Type your question...",
                      label_visibility="collapsed")
    ask = q2.button("send", key="btn_rag_ask", type="primary")
    k = st.slider("검색 조각 수 (top-k) / จำนวนชิ้นที่ค้นหา", 1, 8, 4, key="rag_k")
    if ask:
        if not q.strip():
            st.warning("질문을 입력하세요 / กรอกคำถาม")
        else:
            with st.spinner("답변 생성 중... / กำลังตอบ..."):
                res = call("POST", "/api/rag/ask", timeout=90, json={"question": q, "k": k})
            if res:
                sec("Answer")
                with st.container(key="card_rag"):
                    st.markdown(f"**{html.escape(q)}**")
                    st.write(res["answer"])
                    chips = "".join(f'<span class="chip">{html.escape(s_["filename"])} · '
                                    f'{s_["score"]}</span>' for s_ in res["sources"])
                    st.markdown(f'<span class="muted">Sources&nbsp;</span>{chips}',
                                unsafe_allow_html=True)
                    with st.expander("근거 조각 / ชิ้นที่ใช้อ้างอิง"):
                        for s_ in res["sources"]:
                            st.caption(f'{s_["filename"]} · score {s_["score"]}')
                            st.write(s_["text"])


ROUTES = {
    "home": page_home, "auto_reply": page_auto_reply, "ml": page_ml,
    "ml_titanic": page_titanic, "ml_movielens": page_movielens,
    "cnn": page_cnn, "yolo": page_yolo, "rag": page_rag,
}
ROUTES[st.session_state.page]()
