import base64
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

st.set_page_config(page_title="Comment Agent", layout="wide")
st.title("💬 Comment Reply Dashboard")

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


tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["📋 Dashboard", "⚙️ Settings", "🧪 Send test", "🚢 ML", "🐕 CNN", "🎯 YOLO", "📄 RAG"])

with tab1:
    if st.button("🔄 새로고침 / รีเฟรช"):
        st.rerun()
    data = call("GET", "/api/comments")
    if data is None:
        pass
    elif not data:
        st.info("댓글이 없습니다 / ยังไม่มีคอมเมนต์")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("전체", len(data))
        for col, s in zip((c2, c3, c4), ("pending", "completed", "failed")):
            col.metric(s, sum(1 for d in data if d["status"] == s))
        for d in reversed(data):
            icon = {"completed": "✅", "failed": "❌", "processing": "⏳", "pending": "🕐"}[d["status"]]
            with st.expander(f'{icon} {d["comment_id"]} | {d["author"]} | {d["status"]}'):
                st.write("**댓글:**", d["content"])
                st.write("**AI 답장:**", d["reply"] or "아직 생성되지 않음 / ยังไม่มีคำตอบ")
                if d["error"]:
                    st.error(d["error"])
                    if st.button("재시도 / ลองใหม่", key="r" + d["comment_id"]):
                        call("POST", f'/api/comments/{d["comment_id"]}/retry')
                        st.rerun()

with tab2:
    s = call("GET", "/api/settings")
    if s:
        auto = st.toggle("자동 답장 / ตอบอัตโนมัติ", value=s["auto_reply"])
        tone = st.text_input("답변 어조 / น้ำเสียง", value=s["tone"])
        if st.button("저장 / บันทึก"):
            if call("PATCH", "/api/settings", json={"auto_reply": auto, "tone": tone}):
                st.success("저장됨 / บันทึกแล้ว")

with tab3:
    cid = st.text_input("comment_id", "t1")
    author = st.text_input("author", "user1")
    content = st.text_area("content", "환불은 어떻게 하나요?")
    if st.button("전송 / ส่ง"):
        res = call("POST", "/webhook/comment", json={
            "comment_id": cid, "post_id": "p1", "author": author, "content": content})
        if res:
            st.json(res)

with tab4:
    st.subheader("Titanic 생존 예측 / ทำนายการรอดชีวิต")
    m = call("GET", "/api/ml/metrics")
    if m:
        st.write("**모델 비교 (5-Fold CV) / เปรียบเทียบโมเดล**")
        st.dataframe(m["cv_comparison"])
        st.write("**최종 모델 test 성능 / ผลบน test**")
        st.dataframe(m["test_result"])
    c1, c2, c3 = st.columns(3)
    pclass = c1.selectbox("Pclass", [1, 2, 3], index=2)
    sex = c2.selectbox("Sex", ["male", "female"])
    age = c3.number_input("Age", 0.0, 100.0, 30.0)
    c4, c5, c6 = st.columns(3)
    sibsp = c4.number_input("SibSp", 0, 10, 0)
    parch = c5.number_input("Parch", 0, 10, 0)
    fare = c6.number_input("Fare", 0.0, 600.0, 10.0)
    embarked = st.selectbox("Embarked", ["S", "C", "Q"])
    title = st.selectbox("Title", ["Mr", "Miss", "Mrs", "Master", "Rare"])
    if st.button("예측 / ทำนาย"):
        res = call("POST", "/api/ml/predict", json={
            "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
            "parch": parch, "fare": fare, "embarked": embarked, "title": title})
        if res:
            st.success(("생존 ✅ " if res["survived"] else "사망 ❌ ") + f'확률 {res["probability"]*100:.1f}%')

    st.divider()
    st.subheader("🎬 MovieLens 영화 선호 예측 / ทำนายว่าจะชอบหนังหรือไม่")
    mm = call("GET", "/api/ml/movielens/metrics")
    if mm:
        st.write(f'**선정 모델 / โมเดลที่เลือก: {mm["model_name"]}**')
        st.write("**모델 비교 (5-Fold CV) / เปรียบเทียบโมเดล**")
        st.dataframe(mm["cv_comparison"])
        st.write("**test 성능 / ผลบน test**")
        st.dataframe(mm["test_result"])
    for fig in ["rating_dist", "liked_by_gender", "liked_by_age", "genre_mean"]:
        try:
            r = requests.get(f"{API}/api/ml/movielens/figure/{fig}", timeout=10)
            r.raise_for_status()
            st.image(r.content, caption=fig)
        except Exception:
            st.warning(f"그림 불러오기 실패 / โหลดรูปไม่ได้: {fig}")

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
    m1, m2, m3 = st.columns(3)
    mv_gender = m1.selectbox("성별 / เพศ", ["M", "F"], key="mv_gender")
    mv_age = m2.selectbox("연령대 / ช่วงอายุ", list(AGES), format_func=AGES.get, key="mv_age")
    mv_occ = m3.selectbox("직업 / อาชีพ", list(OCCS), format_func=OCCS.get, key="mv_occ")
    mv_genres = st.multiselect("장르 / ประเภทหนัง", GENRE_LIST, default=["Comedy"], key="mv_genres")
    mv_year = st.number_input("개봉연도 / ปีที่ฉาย", 1900, 2030, 1995, key="mv_year")
    if st.button("영화 선호 예측 / ทำนาย", key="mv_btn"):
        if not mv_genres:
            st.warning("장르를 1개 이상 선택하세요 / เลือกประเภทอย่างน้อย 1 อย่าง")
        else:
            res = call("POST", "/api/ml/movielens/predict", json={
                "gender": mv_gender, "age": mv_age, "occupation": mv_occ,
                "genres": mv_genres, "year": mv_year})
            if res:
                st.success(("좋아함 👍 " if res["liked"] else "별로 👎 ") + f'확률 {res["probability"]*100:.1f}%')

with tab5:
    st.subheader("🐕🐈 CNN 이미지 분류 (ResNet-18) / จำแนกรูปหมา-แมว")
    up = st.file_uploader("이미지 업로드 / อัปโหลดรูป",
                          type=["jpg", "jpeg", "png", "webp"], key="cnn_up")
    if up:
        st.image(up, width=320)
        if st.button("분류 / จำแนก", key="cnn_btn"):
            with st.spinner("분석 중... / กำลังวิเคราะห์..."):
                res = call("POST", "/api/cnn/classify", base=CV_API, timeout=60,
                           files={"file": (up.name, up.getvalue(), up.type)})
            if res:
                icon = {"dog": "🐕 개 / หมา", "cat": "🐈 고양이 / แมว",
                        "other": "❓ 개·고양이 아님 / ไม่ใช่หมาหรือแมว"}[res["label"]]
                st.success(icon)
                c1, c2 = st.columns(2)
                c1.metric("개 확률 / หมา", f'{res["dog_prob"]*100:.1f}%')
                c2.metric("고양이 확률 / แมว", f'{res["cat_prob"]*100:.1f}%')
                st.write("**Top-5**")
                st.dataframe(res["top5"])

with tab6:
    st.subheader("🎯 YOLOv8n 객체 탐지 / ตรวจจับวัตถุหลายชิ้น")
    yup = st.file_uploader("이미지 업로드 / อัปโหลดรูป",
                           type=["jpg", "jpeg", "png", "webp"], key="yolo_up")
    conf = st.slider("신뢰도 임계값 / ค่าความเชื่อมั่นขั้นต่ำ", 0.05, 0.95, 0.25, 0.05, key="yolo_conf")
    if yup:
        st.image(yup, caption="원본 / ต้นฉบับ", width=320)
        if st.button("탐지 / ตรวจจับ", key="yolo_btn"):
            with st.spinner("분석 중... / กำลังวิเคราะห์..."):
                res = call("POST", "/api/yolo/detect", base=CV_API, timeout=60,
                           params={"conf": conf},
                           files={"file": (yup.name, yup.getvalue(), yup.type)})
            if res:
                if res["count"] == 0:
                    st.info("탐지된 객체가 없습니다. 임계값을 낮춰 보세요 / ไม่พบวัตถุ ลองลดค่าความเชื่อมั่น")
                else:
                    st.success(f'{res["count"]}개 탐지 / พบ {res["count"]} ชิ้น')
                st.image(base64.b64decode(res["image_base64"]), caption="탐지 결과 / ผลตรวจจับ")
                if res["summary"]:
                    st.write("**클래스별 개수 / จำนวนตามประเภท**", res["summary"])
                    st.dataframe(res["objects"])

with tab7:
    st.subheader("📄 RAG 문서 Q&A / ถามตอบจากเอกสาร")
    rup = st.file_uploader("문서 업로드 (PDF/TXT/MD) / อัปโหลดเอกสาร",
                           type=["pdf", "txt", "md"], key="rag_up")
    if rup and st.button("업로드·임베딩 / อัปโหลดและทำ embedding", key="rag_upload_btn"):
        with st.spinner("임베딩 중... / กำลังทำ embedding..."):
            res = call("POST", "/api/rag/upload", timeout=180,
                       files={"file": (rup.name, rup.getvalue(), rup.type)})
        if res:
            st.success(f'{res["filename"]}: {res["chunks"]}개 조각 / {res["chunks"]} chunks')

    docs = call("GET", "/api/rag/documents")
    if docs is not None:
        st.write("**저장된 문서 / เอกสารที่เก็บไว้**")
        if docs["documents"]:
            st.dataframe(docs["documents"])
            if st.button("전체 삭제 / ลบทั้งหมด", key="rag_reset_btn"):
                call("DELETE", "/api/rag/documents")
                st.rerun()
        else:
            st.info("문서가 없습니다 / ยังไม่มีเอกสาร")

    st.divider()
    q = st.text_input("질문 / คำถาม", key="rag_q")
    k = st.slider("검색 조각 수 (top-k) / จำนวนชิ้นที่ค้นหา", 1, 8, 4, key="rag_k")
    if st.button("질문하기 / ถาม", key="rag_ask_btn"):
        if not q.strip():
            st.warning("질문을 입력하세요 / กรอกคำถาม")
        else:
            with st.spinner("답변 생성 중... / กำลังตอบ..."):
                res = call("POST", "/api/rag/ask", timeout=90,
                           json={"question": q, "k": k})
            if res:
                st.write("**답변 / คำตอบ**")
                st.write(res["answer"])
                with st.expander("근거 조각 / ชิ้นที่ใช้อ้างอิง"):
                    for s_ in res["sources"]:
                        st.caption(f'{s_["filename"]} · score {s_["score"]}')
                        st.write(s_["text"])
