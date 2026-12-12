# AI & Data Analytics Hub (y2s2-final-term-project)

[한국어](README.md) | [English](README.en.md) | **ไทย**

เว็บแอปรวม AI และการวิเคราะห์ข้อมูล สร้างด้วย FastAPI (backend) + Streamlit (frontend) — Term-Project

- ชื่อ: Saensiri Apichaya (2555046) สาขาบิ๊กดาต้า
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- **ลิงก์เว็บ (Streamlit Community Cloud): https://apichaya-ai-site-for-final.streamlit.app/**

![หน้าแรก](docs/screenshots/v3_02_home.png)

## สารบัญ
1. [ฟีเจอร์](#s1)
2. [โครงสร้าง (MVC)](#s2)
3. [วิธีรัน](#s3)
4. [สรุป API](#s4)
5. [ผลการทดสอบ (หน้าจอ)](#s5)
6. [ความปลอดภัยและการเก็บข้อมูล](#s6)
7. [ข้อจำกัดและวิธีแก้](#s7)

---

<a id="s1"></a>

## 1. ฟีเจอร์

### 1-1. โมดูล AI 5 ตัว (ตามโจทย์)

| # | โมดูล | คำอธิบาย | ไฟล์หลัก |
|---|-------|----------|----------|
| 1 | ตอบอัตโนมัติด้วย Gemini | คำถาม → LangChain agent (tool `search_faq` ที่เขียนเอง) → คำตอบจาก Gemini และยังมี `POST /webhook/comment` สำหรับภายนอก | `backend/main.py`, `agent.py`, `tools.py` |
| 2 | Machine Learning | ทำนายการรอดชีวิต Titanic + ความชอบหนัง MovieLens เทียบ 6 โมเดลด้วย 5-Fold CV และจูน XGBoost | `backend/ml/` |
| 3 | CNN | แยกหมา/แมว (ค่าเริ่มต้น: **ResNet-18**) | `backend/cnn/` |
| 4 | YOLO | ตรวจจับวัตถุ (ค่าเริ่มต้น: **YOLOv8n**) ปรับค่า confidence ได้ | `backend/yolo/` |
| 5 | RAG | อัปโหลด PDF/TXT/MD → Gemini embedding → ถามตอบจากเอกสาร (LangChain) | `backend/rag/` |

### 1-2. เลือกโมเดล · AI แนะนำ · อธิบายผล
- **เลือกโมเดล**: โมเดลที่อาจารย์กำหนดเป็นค่าเริ่มต้น (★) และเลือกโมเดลอื่นได้ → รวม **12 โมเดล**
  - CNN: ★ResNet-18 · ResNet-50 · EfficientNet-B0 · MobileNetV3-Large
  - YOLO: ★YOLOv8n · YOLO11n · YOLOv8s · YOLO11s (ดาวน์โหลดอัตโนมัติตอนใช้ครั้งแรก)
  - ML: XGBoost (Titanic) · โมเดลที่เลือกของ MovieLens / Gemini: LLM ตอบคำถาม + embedding ของ RAG
- **⚖️ เทียบ 4 โมเดล**: รันทั้ง 4 โมเดลกับรูปเดียวกัน แล้วแสดงผลและเวลาในตาราง
- **✨ AI แนะนำ**: Gemini ดูรูปและ**ผลลัพธ์จริง**ของทั้ง 4 โมเดล แล้วเลือกตัวที่แม่นที่สุด ถ้าใช้ Gemini ไม่ได้จะให้โมเดล**โหวต** (ผลที่ตรงกับโมเดลอื่นมากที่สุด)
- **🔥 Grad-CAM (CNN)**: heatmap ว่าโมเดลดูตรงไหนของรูป
- **📊 SHAP (Titanic · MovieLens)**: ตัวแปรไหนดันไปทาง รอด/ไม่รอด (หรือ ชอบ/ไม่ชอบ) (TreeSHAP ของ XGBoost ผลรวมตรงกับความน่าจะเป็นที่ทำนาย)
- **แสดงเหตุผล**: CNN แสดง ImageNet Top-5, YOLO แสดงความมั่นใจและพิกัดของแต่ละวัตถุ — ข้อความอธิบายเปลี่ยนตามโมเดลที่ใช้

### 1-3. ผู้ใช้ · แอดมิน
- **ล็อกอิน/สมัครสมาชิก** (สไตล์ Olive Young), **จดจำการเข้าสู่ระบบ (คุกกี้ 7 วัน เฉพาะเมื่อผู้ใช้ติ๊กเลือก)**
- **รหัสผ่าน**: เก็บเป็น PBKDF2 hash, ผิด 5 ครั้งล็อก 15 นาที, เปลี่ยนได้จากเมนู 👤, ขอรหัสชั่วคราวด้วย**รหัสกู้คืน**ที่ได้ตอนสมัคร
- **💬 ติดต่อแอดมิน (แชท)**: ใช้ได้แม้ไม่ล็อกอิน (กรณีลืมรหัส) คุยต่อได้ด้วยรหัสเรื่อง
- **🕘 ประวัติของฉัน**: เก็บผล CNN · YOLO · Titanic · MovieLens · RAG แยกตามผู้ใช้ และกรองได้
- **👍👎 ให้คะแนนคำตอบ**: คนถามให้คะแนนคำตอบของ Gemini → แอดมินแก้คำตอบที่ได้คะแนนต่ำได้ทันที
- **🛡️ แดชบอร์ดแอดมิน**: กราฟการใช้งานแต่ละโมดูลและผู้สมัครรายวัน, เปลี่ยนสิทธิ์/ลบ/รีเซ็ตรหัสผู้ใช้, กล่องข้อความ, ตั้งค่าตอบอัตโนมัติ, 📥 CSV ของ Q&A, 🔥 วอร์มโมเดล, 🔌 ตรวจ Gemini, 💾 สำรอง/กู้คืน DB

### 1-4. หน้าจอ (UI)
- **Header**: โลโก้ (กดแล้วกลับหน้าแรกเสมอ) · เมนู (หน้าแรก · ตอบอัตโนมัติ · ML · CNN · YOLO · RAG · 🏗️ โครงสร้างระบบ) · `ไอดี 👤` · ธีม ◐ · `ENG/한/ไทย 🌐`
- **3 ภาษา**: English / 한국어 / ไทย (ข้อความหน้าจอ + แปลชื่อคลาสใน `labels_i18n.py`) AI ตอบ**เป็นภาษาเดียวกับที่ถาม**
- **4 ธีม**: สว่าง · ซีเปีย · มืด · ดำ (แบบ readawrite) — ตาราง กราฟ และกล่องแจ้งเตือนเปลี่ยนสีตามธีม
- **ไฟล์ตัวอย่าง**: รูป CNN และ YOLO อย่างละ 10 รูป (คละประเภท) แบบสไลด์ (ปุ่ม ‹ ›, ล้อเมาส์, ปัด), วางลิงก์รูปได้, เอกสารตัวอย่าง RAG (FAQ ร้านค้า 3 ภาษา)
- **📱 รองรับมือถือ**, เก็บหน้า/ภาษา/ธีมไว้ใน URL (`?page=cnn&lang=th&theme=dim`)
- ออกแบบใน Figma ก่อน แล้วทำจริงด้วย CSS ของ Streamlit

---

<a id="s2"></a>

## 2. โครงสร้าง (MVC)

![MVC](docs/screenshots/v3_03_system_mvc.png)

```
y2s2-final-term-project/
├── backend/
│   ├── main.py           # เซิร์ฟเวอร์ 1 (port 8000): ถามตอบ/webhook / ML / RAG / ล็อกอิน·แอดมิน
│   ├── cv_main.py        # เซิร์ฟเวอร์ 2 (port 8001): CNN / YOLO (PyTorch)
│   ├── auth.py           # สมัคร ล็อกอิน ล็อกบัญชี รหัสกู้คืน จัดการผู้ใช้
│   ├── support.py        # ติดต่อแอดมิน (แชท)
│   ├── activity.py       # ประวัติของฉัน · สถิติแอดมิน
│   ├── admin_tools.py    # สถานะระบบ · สำรอง/กู้คืน DB
│   ├── recommend.py      # ✨ AI แนะนำโมเดล (Gemini ตัดสิน / โมเดลโหวต)
│   ├── model_catalog.py  # รายชื่อโมเดล CNN/YOLO ที่เลือกได้ (ค่าเริ่มต้น = โมเดลในคลาส)
│   ├── storage.py        # เก็บคำถาม (SQLite)
│   ├── version.py        # hash เวอร์ชันโค้ด (/api/health)
│   ├── agent.py  tools.py  schemas.py  settings.py   # Gemini agent
│   ├── ml/    (train.py, predict.py + SHAP, eda_titanic.py, router.py, MovieLens, figures/)
│   ├── cnn/   (model.py, gradcam.py, router.py)
│   ├── yolo/  (model.py, router.py, yolov8n.pt)
│   └── rag/   (service.py, router.py)
├── frontend/
│   ├── app.py            # View (Streamlit): ล็อกอิน + 12 หน้า, 3 ภาษา, 4 ธีม
│   ├── labels_i18n.py    # ตารางแปลชื่อคลาส (COCO 80 / ImageNet หมา แมว ผลไม้)
│   ├── samples/          # รูปตัวอย่าง 20 รูป + shop_faq.md
│   ├── assets/           # รูปการ์ด
│   └── .streamlit/config.toml
├── data/app.db           # SQLite (สร้างตอนรัน ไม่อัปขึ้น GitHub)
├── docs/screenshots/
├── Dockerfile  .dockerignore  requirements.txt  packages.txt  .env.example
└── README.md  README.en.md  README.th.md
```

| ชั้น | หน้าที่ | ไฟล์ |
|------|--------|------|
| **View** | หน้าจอที่ผู้ใช้เห็นและกด | `frontend/app.py` (Streamlit) |
| **Controller** | รับคำขอ ตรวจล็อกอิน/สิทธิ์ แล้วเรียกโมเดลที่ถูกต้อง | `router.py` แต่ละตัว, `main.py`, `cv_main.py`, `auth.py`, `support.py`, `activity.py`, `admin_tools.py` (FastAPI) |
| **Model** | โมเดล AI, ตรรกะ, ข้อมูล | `model.py`, `service.py`, `predict.py`, `agent.py`, `gradcam.py`, `storage.py` (SQLite) |

**ลำดับการทำงาน**: Streamlit → HTTP (Bearer token) → FastAPI router → โมเดล / SQLite → JSON → Streamlit

### ทำไมแยกเป็น 2 เซิร์ฟเวอร์
บน macOS การโหลด xgboost กับ torch ในโปรเซสเดียวกันทำให้เกิด segmentation fault จึงให้ ML · RAG · ถามตอบ อยู่ที่ port 8000 และ CNN · YOLO อยู่ที่ port 8001 Streamlit จะเปิดทั้งสองเซิร์ฟเวอร์ให้อัตโนมัติ และ**ทุกครั้งที่รันจะเช็กเวอร์ชันโค้ดจาก `/api/health` ถ้าเซิร์ฟเวอร์ยังเป็นโค้ดเก่าหลัง push จะรีสตาร์ทให้เอง**

---

<a id="s3"></a>

## 3. วิธีรัน

### 3-1. รันบนเครื่อง
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # ใส่ GOOGLE_API_KEY, ADMIN_USERNAME, ADMIN_PASSWORD
cd frontend && streamlit run app.py     # ต้องรันในโฟลเดอร์ frontend ธีม (config.toml) ถึงจะทำงาน
```
Streamlit จะเปิด backend ทั้งสอง (8000, 8001) เอง เอกสาร API: `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8001/docs`

### 3-2. Docker
```bash
docker build -t y2s2-final-term-project .
docker run --rm -p 8502:8501 --env-file .env y2s2-final-term-project
# เปิดเบราว์เซอร์: http://localhost:8502
```

### 3-3. Deploy: Streamlit Community Cloud (ฟรี ลิงก์ถาวร)
1. push โค้ดล่าสุดขึ้น GitHub
2. https://share.streamlit.io → **Create app** → Repository `apcyssr/y2s2-final-term-project`, Branch `main`, Main file `frontend/app.py`
3. **Advanced settings** → Python 3.12, **Secrets**:
```toml
GOOGLE_API_KEY = "..."
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "รหัสที่เดายาก"
```
4. **Deploy** → ครั้งแรกใช้เวลาสักครู่ (ติดตั้งแพ็กเกจและโหลดโมเดล)

- `packages.txt`: ไลบรารีระบบที่ YOLO (OpenCV) ต้องใช้ (`libgl1`, `libglib2.0-0`)
- `--extra-index-url` ใน `requirements.txt` ใช้ติดตั้ง **torch แบบ CPU อย่างเดียว**
- Secrets ส่งจาก `st.secrets` → ตัวแปรสภาพแวดล้อม → backend (`_ensure_backends` ใน `frontend/app.py`)
- **ก่อนพรีเซนต์**: กด 🔥 **วอร์มโมเดล** ในหน้าแอดมิน เพื่อไม่ต้องรอโหลดครั้งแรก

### 3-4. (ทางเลือก) Docker + Cloudflare Tunnel
```bash
cloudflared tunnel --url http://127.0.0.1:8502
```

---

<a id="s4"></a>

## 4. สรุป API

ดูรายการทั้งหมดได้ที่หน้า **🏗️ โครงสร้างระบบ** ในแอป (ดึงจาก OpenAPI แบบสด) หรือที่ `/docs` (8000: 47 ตัว, 8001: 7 ตัว)

| กลุ่ม | endpoint หลัก | สิทธิ์ |
|------|--------------|-------|
| ล็อกอิน | `POST /api/auth/register` · `login` · `logout` · `recover` · `change-password`, `GET /api/auth/me` | ทุกคน / ล็อกอิน |
| ถามตอบ | `POST /api/comments`, `GET /api/comments`, `POST /api/comments/{id}/rate`, `POST /webhook/comment` | ล็อกอิน / webhook ภายนอก |
| ML | `POST /api/ml/predict` (+SHAP), `POST /api/ml/movielens/predict`, `GET /api/ml/*/metrics`, `GET /api/ml/{titanic|movielens}/figure/{name}` (EDA) | ทุกคน |
| RAG | `POST /api/rag/upload`, `POST /api/rag/ask`, `GET/DELETE /api/rag/documents` | ล็อกอิน / ลบ: แอดมิน |
| CNN·YOLO (8001) | `POST /api/cnn/classify?model=`, `POST /api/cnn/gradcam`, `POST /api/yolo/detect?model=&conf=`, `GET /api/*/models`, `POST /api/cv/warmup` | ทุกคน |
| AI แนะนำ | `POST /api/recommend?task=cnn\|yolo` (+ ผลของ 4 โมเดล) | ล็อกอิน |
| ประวัติ · ติดต่อ | `GET/POST/DELETE /api/history`, `POST /api/support/tickets`, `GET /api/support/tickets/{code}` | ล็อกอิน / รหัสเรื่อง |
| แอดมิน | `/api/admin/users`, `/api/admin/stats`, `/api/admin/support`, `/api/admin/status`, `/api/admin/backup`, `/api/admin/restore`, `PATCH/DELETE /api/comments/{id}`, `PATCH /api/settings` | แอดมิน |
| สถานะ | `GET /api/health` (เวอร์ชันโค้ด) | ทุกคน |

---

<a id="s5"></a>

## 5. ผลการทดสอบ

> ทุกรูปเป็นเวอร์ชันล่าสุด ตอบอัตโนมัติ CNN และ RAG แคปจากเว็บที่ deploy ส่วนที่เหลือแคปจากโค้ดเดียวกันที่รันบนเครื่อง

### 5-1. ตอบอัตโนมัติ (Gemini + agent)
agent ค้น FAQ ด้วย `search_faq` (คืนเงินได้ภายใน 7 วันหลังซื้อ) แล้วตอบตามนั้น **เป็นภาษาเดียวกับคำถาม ไม่ว่าหน้าเว็บจะเป็นภาษาอะไร** เช่น หน้าเว็บภาษาเกาหลีแต่ถามเป็นภาษาไทยก็ตอบภาษาไทย ถามภาษาอังกฤษก็ตอบภาษาอังกฤษ โค้ดจะดูภาษาจากตัวอักษรของคำถาม (เกาหลี ไทย อังกฤษ) แล้วระบุใน prompt ถ้าคำตอบออกมาเป็นภาษาอื่นจะให้ตอบใหม่อีกครั้ง และให้คะแนนคำตอบด้วย 👍👎 ได้

![ตอบอัตโนมัติ - หน้าเว็บเกาหลี ถามภาษาไทย](docs/screenshots/v3_23_autoreply_ko_ui.png)
![ตอบอัตโนมัติ - ถามภาษาอังกฤษ](docs/screenshots/v3_24_autoreply_en.png)

### 5-2. ML — Titanic + SHAP
ใน 5-Fold CV **XGBoost (Tuned)** ดีที่สุด (FN+FP 27.6, FPR 0.1111, Recall 0.7749) จึงเลือกใช้ ผลบน test: **accuracy 0.8493, ทายผิด 63 คน, FPR 0.1015** ตัวอย่าง (ชั้น 3, ชาย, 30 ปี, Mr, S, ค่าตั๋ว 10) → **ไม่รอด โอกาสรอด 10.0%** ใน SHAP ตัวที่ดันไปทาง "ไม่รอด" มากที่สุดคือ Title=Mr (−0.71), Fare (−0.53), Pclass=3 (−0.48) (ค่าฐาน + ผลรวม SHAP → 10.0% ตรงกัน)

![เทียบโมเดล Titanic](docs/screenshots/v3_16_titanic_metrics.png)
EDA (ผู้โดยสาร 891 คน): อัตรารอดรวม 38.4%, ผู้หญิง 74.2% เทียบผู้ชาย 18.9%, ชั้น 1 63.0% เทียบชั้น 3 24.2%, อายุ 0–12 ปี 58.0% แสดงว่าเพศ ชั้นที่นั่ง และอายุ มีผลต่อการรอดมาก ซึ่งตรงกับผล SHAP (Title=Mr, Pclass=3)

![Titanic EDA](docs/screenshots/v3_28_titanic_eda.png)
![Titanic](docs/screenshots/v3_15_titanic_result.png)
![Titanic SHAP](docs/screenshots/v3_04_titanic_shap.png)

### 5-3. ML — MovieLens
ทำนายว่าให้คะแนน ≥ 4 (ชอบ) หรือไม่ เทียบ 6 โมเดลแล้วเลือก **XGBoost** ผล test **accuracy 0.6345, Recall 0.7833, Precision 0.6531, F1 0.7123** ตัวอย่าง (ชาย, ต่ำกว่า 18, other, Comedy, 1995) → **ชอบ 58.2%** ใน SHAP ช่วงอายุ Under 18 (+0.40) ดันไปทาง "ชอบ" ส่วนปีที่ฉาย 1995 (−0.24) และ Comedy (−0.17) ดันไปทางตรงข้าม

ทั้งสองหน้า ML เรียงเป็น **กรอก → ผลทำนาย → SHAP** ไว้ด้านบน ส่วนตารางเทียบโมเดล ผลบนชุดทดสอบ (และ EDA) พับไว้ด้านล่าง

![เทียบโมเดล MovieLens](docs/screenshots/v3_18_movielens_metrics.png)
![ทำนาย MovieLens](docs/screenshots/v3_17_movielens_result.png)
![MovieLens SHAP](docs/screenshots/v3_13_movielens_shap.png)

### 5-4. CNN
รูปตัวอย่าง 'วิเชียรมาศ' → ResNet-18 ทายว่า **แมว 100.0%** (ImageNet Top-1: Siamese cat) ใน ⚖️ เทียบ 4 โมเดล ทุกตัวทายว่าแมวแต่มั่นใจไม่เท่ากัน: ResNet-18 100.0%, EfficientNet-B0 92.0%, MobileNetV3-Large 76.7%, ResNet-50 52.2%

![ผล CNN](docs/screenshots/v3_25_cnn_result.png)
![CNN เทียบ 4 โมเดล](docs/screenshots/v3_26_cnn_compare.png)

### 5-5. YOLO
รูปตัวอย่าง 'ถนนและรถบัส' ค่า **0.20** ได้รถบัส 1 + คน 4 + **stop sign 0.31** (จริง ๆ เป็นป้ายห้ามจอด → ตรวจผิด) ส่วน **0.45** เหลือรถบัส 1 + คน 3 แสดงว่าเพิ่มค่า threshold แล้วกรองผลผิดได้ (คนที่ถูกตัดขอบ 0.24 ก็หายไปด้วย) เมื่อเทียบ 4 โมเดลกับรูปเดียวกัน YOLOv8n เจอคน 3 คน ส่วน YOLO11n, YOLOv8s, YOLO11s เจอ 4 คน จากที่เคยทดสอบรูปแอปเปิลแล้ว YOLOv8n ทายเป็น donut จึงปรับ ✨ AI แนะนำ ให้ "ตัดสินจากผลจริง"

![YOLO 0.20](docs/screenshots/v3_19_yolo_020.png)
![YOLO 0.45](docs/screenshots/v3_20_yolo_045.png)
![YOLO เทียบ 4 โมเดล](docs/screenshots/v3_21_yolo_compare.png)

### 5-6. RAG
อัปโหลดเอกสารตัวอย่าง `shop_faq.md` แล้วถาม "How can I get a refund?" → ตอบจากเอกสาร (score 0.7381): **ภายใน 14 วันหลังได้รับของ ผ่าน My Page → Orders → Request refund (ยังไม่ใช้และอยู่ในแพ็กเกจเดิม)** ใต้คำตอบจะแสดงข้อความอ้างอิงและคะแนนความคล้าย

![คำตอบ RAG](docs/screenshots/v3_27_rag_answer.png)

### 5-7. ล็อกอิน (v3)
หัวข้ออยู่ตรงกลาง ช่องกรอกสี่เหลี่ยม ปุ่มสีดำ มีช่องจดจำการเข้าสู่ระบบ สมัครสมาชิก ลืมรหัส และติดต่อแอดมินโดยไม่ต้องล็อกอิน

![ล็อกอิน](docs/screenshots/v3_01_login.png)

### 5-8. ติดต่อแอดมิน · ประวัติของฉัน
![แชทติดต่อแอดมิน](docs/screenshots/v3_07_contact_admin.png)
![ประวัติของฉัน](docs/screenshots/v3_08_history.png)

### 5-9. แดชบอร์ดแอดมิน
สถานะระบบ (เวอร์ชัน backend ทั้งสอง วอร์มโมเดล) กราฟการใช้งานและผู้สมัคร คำตอบคะแนนต่ำ จัดการผู้ใช้ กล่องข้อความ CSV และสำรอง DB

![แดชบอร์ดแอดมิน](docs/screenshots/v3_11_admin.png)

### 5-10. ธีม · ภาษา · มือถือ
![เมนูธีม](docs/screenshots/v3_09_theme_menu.png)
![ธีมมืด](docs/screenshots/v3_10_dark_home.png)
![หน้าจอภาษาไทย](docs/screenshots/v3_22_thai_home.png)

<img src="docs/screenshots/v3_12_mobile.png" width="300" alt="มือถือ">

### 5-11. หลักฐาน Deploy · Docker
![log ของ Streamlit Cloud](docs/screenshots/v2_02_cloud_logs.png)
![8000 /docs](docs/screenshots/12_docs_8000.png)
![8001 /docs](docs/screenshots/13_docs_8001.png)
![Docker build](docs/screenshots/18_docker_build.png)

---

<a id="s6"></a>

## 6. ความปลอดภัยและการเก็บข้อมูล

| หัวข้อ | วิธี |
|-------|-----|
| รหัสผ่าน | ไม่เก็บตัวจริง — salt + **PBKDF2-SHA256 200,000 รอบ** |
| ล็อกอิน | Bearer token สุ่ม (7 วัน) เก็บใน DB เฉพาะ hash SHA-256 |
| กันการเดารหัส | ล็อกอินผิด 5 ครั้ง → ล็อก 15 นาที, รหัสกู้คืนลองได้ 5 ครั้งต่อ 15 นาที |
| ลืมรหัส | **รหัสกู้คืน** ที่แสดงครั้งเดียวตอนสมัคร → รหัสชั่วคราว (ใช้แล้วทิ้ง) / หรือติดต่อแอดมิน |
| สิทธิ์ | ผู้ใช้ทั่วไปเห็นเฉพาะคำถามและประวัติของตัวเอง API แอดมินตอบ 403 จากฝั่งเซิร์ฟเวอร์ |
| คุกกี้ | เก็บเฉพาะเมื่อติ๊ก "จดจำการเข้าสู่ระบบ" และลบเมื่อออกจากระบบ |
| ลิงก์รูป | http(s) เท่านั้น บล็อกที่อยู่ภายใน (localhost ฯลฯ) จำกัด 10MB |
| ข้อมูล | SQLite `data/app.db` (users · sessions · comments · history · tickets) |

---

<a id="s7"></a>

## 7. ข้อจำกัดและวิธีแก้

- **ข้อมูลหายเมื่อ Reboot บน Streamlit Cloud**: ดิสก์ของแพลนฟรีเป็นแบบชั่วคราว กด Reboot แล้ว `data/app.db` จะถูกลบ (อัปเดตด้วย git push ข้อมูลยังอยู่) → ในหน้าแอดมิน 💾 **ดาวน์โหลดไฟล์สำรอง → กู้คืนหลัง Reboot** การเก็บถาวรด้วย DB ภายนอกอย่าง Supabase เป็นงานในอนาคต
- **เอกสาร RAG** อยู่ใน vector store บนหน่วยความจำ ต้องอัปโหลดใหม่เมื่อเซิร์ฟเวอร์รีสตาร์ท
- **คุกกี้**: บน Streamlit Cloud เซิร์ฟเวอร์อ่านคุกกี้เองไม่ได้ จึงให้ JS ในเบราว์เซอร์อ่านคุกกี้แล้วส่งผ่าน `?resume=` ครั้งเดียวและลบออกจาก URL ทันที ตอนรีเฟรชอาจเห็นหน้าล็อกอินประมาณ 1 วินาที
- **โควตาฟรีของ Gemini**: ถ้าเกินจะสลับไป `gemini-3.5-flash-lite` อัตโนมัติ ถ้าเกินทั้งคู่จะแสดงข้อความแจ้งสั้น ๆ และ AI แนะนำจะใช้การโหวตของโมเดลแทน
- **ข้อจำกัดคลาสของโมเดล pretrained**: ตามโจทย์ CNN และ YOLO ใช้โมเดล pretrained โดยไม่เทรนเพิ่ม YOLO (COCO 80) อาจทายวัตถุที่ไม่อยู่ใน 80 คลาส เช่น มะนาวหรือกีวี เป็นคลาสที่คล้ายกัน การ fine-tune ด้วยข้อมูลเหล่านี้เป็นงานในอนาคต
- **หน่วยความจำ**: แพลนฟรี RAM จำกัด จึงเก็บโมเดล CNN และ YOLO ไว้ในหน่วยความจำแค่ 2 ตัวล่าสุด โมเดลที่ใช้ครั้งแรกอาจช้า (ดาวน์โหลดและโหลด)
- รูปตัวอย่างมาจากคลังสาธารณะ (ImageNet sample images, ตัวอย่างของ TensorFlow/PyTorch) ใช้เพื่อสาธิตในคลาสเท่านั้น
