# AI & Data Analytics Hub (y2s2-final-term-project)

[한국어](README.md) | **English** | [ไทย](README.th.md)

An integrated AI & data analytics web app built with FastAPI (backend) + Streamlit (frontend) — Term-Project

- Name: Saensiri Apichaya (2555046), Dept. of Big Data
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- **Deploy URL (Streamlit Community Cloud): https://apichaya-ai-site-for-final.streamlit.app/**

![Home](docs/screenshots/v3_02_home.png)

## Contents
1. [Features](#s1)
2. [Architecture (MVC)](#s2)
3. [How to run](#s3)
4. [API overview](#s4)
5. [Test results (screens)](#s5)
6. [Security & data storage](#s6)
7. [Limitations & workarounds](#s7)

---

<a id="s1"></a>

## 1. Features

### 1-1. Five AI modules (required)

| # | Module | Description | Main files |
|---|--------|-------------|------------|
| 1 | Gemini auto-reply | Question → LangChain agent (custom tool `search_faq`) → Gemini answer. External `POST /webhook/comment` kept | `backend/main.py`, `agent.py`, `tools.py` |
| 2 | Machine learning | Titanic survival + MovieLens preference prediction, 6 models compared with 5-Fold CV, tuned XGBoost | `backend/ml/` |
| 3 | CNN | Dog/cat classification (default: **ResNet-18**) | `backend/cnn/` |
| 4 | YOLO | Object detection (default: **YOLOv8n**), adjustable confidence threshold | `backend/yolo/` |
| 5 | RAG | Upload PDF/TXT/MD → Gemini embeddings → document-grounded Q&A (LangChain) | `backend/rag/` |

### 1-2. Model choice · AI recommendation · Explainability
- **Model choice**: the course models are the defaults (★), other models can be selected → **12 models** in total
  - CNN: ★ResNet-18 · ResNet-50 · EfficientNet-B0 · MobileNetV3-Large
  - YOLO: ★YOLOv8n · YOLO11n · YOLOv8s · YOLO11s (downloaded automatically on first use)
  - ML: XGBoost (Titanic) · selected MovieLens model / Gemini: answer LLM + RAG embeddings
- **⚖️ Compare 4 models**: runs all 4 models on the same image and shows results and timing in one table
- **✨ AI recommendation**: Gemini looks at the image and the **actual outputs** of all 4 models and picks the most accurate one. Without Gemini, the models **vote** (the result most other models agree with)
- **🔥 Grad-CAM (CNN)**: heatmap of where the model looked
- **📊 SHAP (Titanic · MovieLens)**: which features pushed toward survived/died (or liked/not liked) (XGBoost built-in TreeSHAP; the sum matches the predicted probability)
- **Evidence shown**: CNN ImageNet Top-5, YOLO per-object confidence and coordinates — help text changes to match the model used

### 1-3. Users · Admin
- **Login / sign-up** (Olive Young style), **keep me signed in (7-day cookie, only when the user ticks it)**
- **Passwords**: PBKDF2 hashes, 15-minute lock after 5 failures, change from the 👤 menu, temporary password via the **recovery code** given at sign-up
- **💬 Contact admin (chat)**: works without login (for forgotten passwords), continue with a ticket code
- **🕘 My history**: CNN · YOLO · Titanic · MovieLens · RAG results saved per user, with a filter
- **👍👎 Answer ratings**: the asker rates the Gemini answer → admin fixes low-rated answers directly
- **🛡️ Admin dashboard**: usage per module and daily sign-up charts, user role / delete / password reset, inbox, auto-reply settings, 📥 Q&A CSV, 🔥 model warm-up, 🔌 Gemini check, 💾 DB backup/restore

### 1-4. UI
- **Header**: logo (always goes home) · menu (Home · Auto-reply · ML · CNN · YOLO · RAG · 🏗️ System) · `username 👤` · theme ◐ · `ENG/한/ไทย 🌐`
- **3 languages**: English / 한국어 / ไทย (UI text + translated class names in `labels_i18n.py`). The AI answers **in the language of the question**
- **4 themes**: light · sepia · dim · black (readawrite style) — tables, charts and alerts follow the theme
- **Sample files**: 10 mixed images each for CNN and YOLO in a slider (‹ › buttons, mouse wheel, swipe), paste an image URL, RAG sample document (shop FAQ in 3 languages)
- **📱 Mobile layout**, page / language / theme kept in the URL (`?page=cnn&lang=th&theme=dim`)
- Designed in Figma first, then implemented with Streamlit CSS

---

<a id="s2"></a>

## 2. Architecture (MVC)

![MVC](docs/screenshots/v3_03_system_mvc.png)

```
y2s2-final-term-project/
├── backend/
│   ├── main.py           # Server 1 (port 8000): Q&A/webhook / ML / RAG / auth & admin
│   ├── cv_main.py        # Server 2 (port 8001): CNN / YOLO (PyTorch)
│   ├── auth.py           # sign-up, login, lockout, recovery code, admin user management
│   ├── support.py        # contact admin (chat tickets)
│   ├── activity.py       # my history · admin stats
│   ├── admin_tools.py    # system status · DB backup/restore
│   ├── recommend.py      # ✨ AI model recommendation (Gemini judge / model vote)
│   ├── model_catalog.py  # selectable CNN/YOLO models (default = course model)
│   ├── storage.py        # question storage (SQLite)
│   ├── version.py        # code version hash (/api/health)
│   ├── agent.py  tools.py  schemas.py  settings.py   # Gemini agent
│   ├── ml/    (train.py, predict.py + SHAP, eda_titanic.py, router.py, MovieLens, figures/)
│   ├── cnn/   (model.py, gradcam.py, router.py)
│   ├── yolo/  (model.py, router.py, yolov8n.pt)
│   └── rag/   (service.py, router.py)
├── frontend/
│   ├── app.py            # View (Streamlit): login + 12 pages, 3 languages, 4 themes
│   ├── labels_i18n.py    # class name translations (COCO 80 / ImageNet dogs, cats, fruits)
│   ├── samples/          # 20 sample images + shop_faq.md
│   ├── assets/           # card images
│   └── .streamlit/config.toml
├── data/app.db           # SQLite (created at runtime, not pushed to GitHub)
├── docs/screenshots/
├── Dockerfile  .dockerignore  requirements.txt  packages.txt  .env.example
└── README.md  README.en.md  README.th.md
```

| Layer | Role | Files |
|-------|------|-------|
| **View** | What the user sees and clicks | `frontend/app.py` (Streamlit) |
| **Controller** | Receives requests, checks login/permissions, calls the right model | each `router.py`, `main.py`, `cv_main.py`, `auth.py`, `support.py`, `activity.py`, `admin_tools.py` (FastAPI) |
| **Model** | AI models, business logic, data | `model.py`, `service.py`, `predict.py`, `agent.py`, `gradcam.py`, `storage.py` (SQLite) |

**Flow**: Streamlit → HTTP (Bearer token) → FastAPI router → model / SQLite → JSON → Streamlit

### Why two servers
On macOS, importing xgboost and torch in the same process caused a segmentation fault. So ML · RAG · Q&A run on port 8000 and CNN · YOLO on port 8001. Streamlit starts both servers automatically and, **on every run, checks the code version from `/api/health` and restarts any server still running old code after a push**.

---

<a id="s3"></a>

## 3. How to run

### 3-1. Local
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in GOOGLE_API_KEY, ADMIN_USERNAME, ADMIN_PASSWORD
cd frontend && streamlit run app.py     # run inside frontend so the theme (config.toml) applies
```
Streamlit starts both backends (8000, 8001). API docs: `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8001/docs`

### 3-2. Docker
```bash
docker build -t y2s2-final-term-project .
docker run --rm -p 8502:8501 --env-file .env y2s2-final-term-project
# browser: http://localhost:8502
```

### 3-3. Deploy: Streamlit Community Cloud (free, fixed URL)
1. Push the latest code to GitHub
2. https://share.streamlit.io → **Create app** → Repository `apcyssr/y2s2-final-term-project`, Branch `main`, Main file `frontend/app.py`
3. **Advanced settings** → Python 3.12, **Secrets**:
```toml
GOOGLE_API_KEY = "..."
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "a hard-to-guess password"
```
4. **Deploy** → the first start takes a few minutes (package install and model loading).

- `packages.txt`: system libraries for YOLO (OpenCV) (`libgl1`, `libglib2.0-0`)
- `--extra-index-url` in `requirements.txt` installs **CPU-only torch**
- Secrets are passed from `st.secrets` → environment variables → backends (`_ensure_backends` in `frontend/app.py`)
- **Before the demo**: press 🔥 **Warm up models** on the admin page to remove the first-load delay.

### 3-4. (Alternative) Docker + Cloudflare Tunnel
```bash
cloudflared tunnel --url http://127.0.0.1:8502
```

---

<a id="s4"></a>

## 4. API overview

The full list is on the app's **🏗️ System** page (live from OpenAPI) or at `/docs`. (8000: 47 endpoints, 8001: 7)

| Group | Main endpoints | Access |
|-------|----------------|--------|
| Auth | `POST /api/auth/register` · `login` · `logout` · `recover` · `change-password`, `GET /api/auth/me` | public / login |
| Q&A | `POST /api/comments`, `GET /api/comments`, `POST /api/comments/{id}/rate`, `POST /webhook/comment` | login / external webhook |
| ML | `POST /api/ml/predict` (+SHAP), `POST /api/ml/movielens/predict`, `GET /api/ml/*/metrics`, `GET /api/ml/{titanic|movielens}/figure/{name}` (EDA) | public |
| RAG | `POST /api/rag/upload`, `POST /api/rag/ask`, `GET/DELETE /api/rag/documents` | login / delete: admin |
| CNN·YOLO (8001) | `POST /api/cnn/classify?model=`, `POST /api/cnn/gradcam`, `POST /api/yolo/detect?model=&conf=`, `GET /api/*/models`, `POST /api/cv/warmup` | public |
| AI recommend | `POST /api/recommend?task=cnn\|yolo` (+ results of 4 models) | login |
| History · Support | `GET/POST/DELETE /api/history`, `POST /api/support/tickets`, `GET /api/support/tickets/{code}` | login / code |
| Admin | `/api/admin/users`, `/api/admin/stats`, `/api/admin/support`, `/api/admin/status`, `/api/admin/backup`, `/api/admin/restore`, `PATCH/DELETE /api/comments/{id}`, `PATCH /api/settings` | admin |
| Status | `GET /api/health` (code version) | public |

---

<a id="s5"></a>

## 5. Test results

> All screens are from the latest version. Auto-reply, CNN and RAG were captured on the deployed site; the rest from the same code run locally.

### 5-1. Auto-reply (Gemini + agent)
The agent finds the FAQ (refund within 7 days of purchase) with `search_faq` and answers from it, **in the language of the question, whatever the UI language is**: on the Korean UI a Thai question gets a Thai answer, an English question an English one. The code detects the language from the question's script (Hangul, Thai, Latin), sets it in the prompt, and regenerates once if the answer comes back in another language. Each answer can be rated with 👍👎.

![Auto-reply - Korean UI, Thai question](docs/screenshots/v3_23_autoreply_ko_ui.png)
![Auto-reply - English question](docs/screenshots/v3_24_autoreply_en.png)

### 5-2. ML — Titanic + SHAP
In 5-Fold CV, **XGBoost (Tuned)** was best (FN+FP 27.6, FPR 0.1111, Recall 0.7749) and was selected. On the test set: **accuracy 0.8493, 63 errors, FPR 0.1015**. Example (3rd class, male, 30, Mr, S, fare 10) → **died, survival probability 10.0%**. In SHAP, Title=Mr (−0.71), Fare (−0.53) and Pclass=3 (−0.48) pushed most strongly toward "died" (base value + sum of SHAP → 10.0%, matching).

![Titanic model comparison](docs/screenshots/v3_16_titanic_metrics.png)
EDA (891 passengers): overall survival 38.4%, women 74.2% vs men 18.9%, 1st class 63.0% vs 3rd class 24.2%, ages 0–12 58.0% — sex, class and age had a large effect on survival, which matches the SHAP result (Title=Mr, Pclass=3).

![Titanic EDA](docs/screenshots/v3_28_titanic_eda.png)
![Titanic](docs/screenshots/v3_15_titanic_result.png)
![Titanic SHAP](docs/screenshots/v3_04_titanic_shap.png)

### 5-3. ML — MovieLens
Predicts rating ≥ 4 (likes). After comparing 6 models, **XGBoost** was selected; test **accuracy 0.6345, Recall 0.7833, Precision 0.6531, F1 0.7123**. Example (male, under 18, other, Comedy, 1995) → **likes 58.2%**. In SHAP, age group Under 18 (+0.40) pushed toward "liked", while release year 1995 (−0.24) and Comedy (−0.17) pushed the other way.

Both ML pages now put **input → prediction → SHAP** at the top, with the model comparison, test results (and EDA) folded below.

![MovieLens model comparison](docs/screenshots/v3_18_movielens_metrics.png)
![MovieLens prediction](docs/screenshots/v3_17_movielens_result.png)
![MovieLens SHAP](docs/screenshots/v3_13_movielens_shap.png)

### 5-4. CNN
Sample 'Siamese cat' → ResNet-18 says **cat 100.0%** (ImageNet Top-1: Siamese cat). In ⚖️ compare 4 models, all four said cat but with different confidence: ResNet-18 100.0%, EfficientNet-B0 92.0%, MobileNetV3-Large 76.7%, ResNet-50 52.2%.

![CNN result](docs/screenshots/v3_25_cnn_result.png)
![CNN compare 4 models](docs/screenshots/v3_26_cnn_compare.png)

### 5-5. YOLO
On the 'street & bus' sample, threshold **0.20** gave 1 bus + 4 people + **stop sign 0.31** (actually a no-parking sign → false positive), while **0.45** kept only 1 bus + 3 people — raising the threshold filters false positives (the cut-off person at 0.24 also drops out). Comparing 4 models on the same photo, YOLOv8n found 3 people and YOLO11n, YOLOv8s and YOLO11s found 4. An earlier test where YOLOv8n called apples "donut" led to changing ✨ AI recommendation to "judge the actual outputs".

![YOLO 0.20](docs/screenshots/v3_19_yolo_020.png)
![YOLO 0.45](docs/screenshots/v3_20_yolo_045.png)
![YOLO compare 4 models](docs/screenshots/v3_21_yolo_compare.png)

### 5-6. RAG
After uploading the sample document `shop_faq.md`, asking "How can I get a refund?" → grounded in the document (score 0.7381): **within 14 days of delivery via My Page → Orders → Request refund (unused, original packaging)**. The source chunks and similarity scores are shown under the answer.

![RAG answer](docs/screenshots/v3_27_rag_answer.png)

### 5-7. Login (v3)
Centered title, square inputs, black button. Keep-me-signed-in checkbox, sign-up, forgot password, contact admin without login.

![Login](docs/screenshots/v3_01_login.png)

### 5-8. Contact admin · My history
![Contact admin chat](docs/screenshots/v3_07_contact_admin.png)
![My history](docs/screenshots/v3_08_history.png)

### 5-9. Admin dashboard
System status (versions of both backends, warm-up), usage and sign-up charts, low-rated answers, user management, inbox, CSV and DB backup.

![Admin dashboard](docs/screenshots/v3_11_admin.png)

### 5-10. Themes · Languages · Mobile
![Theme menu](docs/screenshots/v3_09_theme_menu.png)
![Dark theme](docs/screenshots/v3_10_dark_home.png)
![Thai UI](docs/screenshots/v3_22_thai_home.png)

<img src="docs/screenshots/v3_12_mobile.png" width="300" alt="Mobile">

### 5-11. Deployment · Docker evidence
![Streamlit Cloud logs](docs/screenshots/v2_02_cloud_logs.png)
![8000 /docs](docs/screenshots/12_docs_8000.png)
![8001 /docs](docs/screenshots/13_docs_8001.png)
![Docker build](docs/screenshots/18_docker_build.png)

---

<a id="s6"></a>

## 6. Security & data storage

| Item | Approach |
|------|----------|
| Passwords | never stored in plain text — salt + **PBKDF2-SHA256, 200,000 iterations** |
| Login | random Bearer token (7 days); only its SHA-256 hash is stored |
| Brute-force protection | 5 failed logins → 15-minute lock; recovery codes limited to 5 tries per 15 minutes |
| Forgotten password | **recovery code** shown once at sign-up → temporary password (used code is discarded) / or contact admin |
| Permissions | users see only their own questions and history; admin-only APIs return 403 on the server |
| Cookies | stored only when the user ticks "keep me signed in", deleted on logout |
| Image URLs | http(s) only, internal addresses (localhost etc.) blocked, 10 MB limit |
| Data | SQLite `data/app.db` (users · sessions · comments · history · tickets) |

---

<a id="s7"></a>

## 7. Limitations & workarounds

- **Data reset on Streamlit Cloud reboot**: the free plan disk is temporary, so a Reboot erases `data/app.db` (updating with git push keeps it). → On the admin page, 💾 **download a backup → restore after the reboot**. Permanent storage with an external DB such as Supabase is future work.
- **RAG documents** live in an in-memory vector store and must be re-uploaded after a server restart.
- **Cookies**: on Streamlit Cloud the server cannot read cookies directly, so browser JS reads the cookie, passes it once as `?resume=`, and removes it from the URL right away. The login screen may show for about a second on refresh.
- **Gemini free quota**: when exceeded, it switches to `gemini-3.5-flash-lite` automatically; if both are exceeded, a short notice is shown. AI recommendation falls back to the model vote.
- **Class limits of pretrained models**: as the assignment requires, CNN and YOLO use pretrained models without extra training. YOLO (COCO 80) may detect objects outside its 80 classes, such as lemon or kiwi, as similar classes. Fine-tuning on such data is future work.
- **Memory**: the free plan has limited RAM, so only the 2 most recent CNN and YOLO models are kept in memory. A model used for the first time can be slow (download and loading).
- Sample images come from public repositories (ImageNet sample images, TensorFlow/PyTorch examples) and are used only for the class demo.
