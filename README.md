# y2s2-final-term-project

FastAPI(backend) + Streamlit(frontend) 기반 AI·데이터 분석 통합 웹앱 (Term-Project)
เว็บแอปรวม AI และการวิเคราะห์ข้อมูล: FastAPI (backend) + Streamlit (frontend)

- 이름 / ชื่อ: Saensiri Apichaya (2555046), 빅데이터과
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- **Deploy URL (Streamlit Community Cloud): https://apichaya-ai-site-for-final.streamlit.app/**

## 1. 기능 / ฟีเจอร์ (5 modules)

| # | 모듈 | 설명 | 주요 파일 |
|---|------|------|-----------|
| 1 | Gemini 댓글 자동 답변 | `POST /webhook/comment` → LangChain 에이전트(커스텀 tool `search_faq`)가 Gemini로 답변 생성 | `backend/main.py`, `agent.py`, `tools.py` |
| 2 | 머신러닝 | Titanic 생존 예측 + MovieLens 선호 예측, 6개 모델 비교(5-Fold CV), XGBoost 튜닝 | `backend/ml/` |
| 3 | CNN | ResNet-18 개/고양이 분류 | `backend/cnn/` |
| 4 | YOLO | YOLOv8n 객체 탐지 (신뢰도 임계값 조절) | `backend/yolo/` |
| 5 | RAG | PDF/TXT/MD 업로드 → 임베딩 → 문서 기반 Q&A (LangChain + Gemini) | `backend/rag/` |

### 1-1. 화면(UI) / หน้าจอ
- **홈 허브**: 배너 + 모듈 카드 5개(모듈별 색·아이콘·설명). 카드를 누르면 해당 페이지로 이동
- **모든 페이지 상단**: 🏠 홈 버튼, 언어 선택(🇺🇸 English / 🇰🇷 한국어 / 🇹🇭 ไทย), 페이지별 모델 태그(ResNet-18, YOLOv8n, XGBoost 등)
- **URL 유지**: `?page=cnn&lang=th` 처럼 페이지·언어가 URL에 저장되어 새로고침해도 유지
- **판단 근거 표시**: CNN은 ImageNet Top-5, YOLO는 객체별 신뢰도·박스 좌표(x1, y1, x2, y2)를 설명과 함께 표시
- 디자인은 Figma로 먼저 설계한 뒤 Streamlit CSS로 구현 (`frontend/.streamlit/config.toml` 테마)

### 1-2. 다국어 / หลายภาษา
- **화면 문구**: `frontend/app.py`의 `TEXT` 사전 ([English, 한국어, ไทย])
- **클래스 이름 번역**: `frontend/labels_i18n.py` — YOLO(COCO 80개 전체), CNN(ImageNet 개 118 + 고양이 5개). 예: `Siamese cat → 샴 고양이 / แมววิเชียรมาศ`. 번역이 없는 클래스는 영어 그대로 표시
- **AI 답변 언어**: 자동 답변(Gemini 에이전트)과 RAG는 **질문한 언어로 답변** (FAQ·문서가 한국어여도 번역해서 답변). `search_faq`는 한국어·영어·태국어 키워드로 검색 (예: 환불 / refund / คืนเงิน)

## 2. 구조 (MVC) / โครงสร้าง

```
term-project/
├── backend/
│   ├── main.py          # 서버 1 (port 8000): 댓글 / ML / RAG
│   ├── cv_main.py       # 서버 2 (port 8001): CNN / YOLO
│   ├── agent.py  tools.py  schemas.py  storage.py  settings.py
│   ├── ml/   (train, predict, router, MovieLens)   # Model + Controller
│   ├── cnn/  (model.py, router.py)
│   ├── yolo/ (model.py, router.py)
│   └── rag/  (service.py, router.py)
├── frontend/
│   ├── app.py           # View (Streamlit: 홈 + 7개 페이지, 3개 언어)
│   ├── labels_i18n.py   # 클래스 이름 번역표 (COCO / ImageNet)
│   ├── assets/          # 카드 이미지 (titanic.*, movielens.*, gemini.*)
│   └── .streamlit/config.toml   # 테마 색상
├── .streamlit/config.toml   # 테마 (Streamlit Cloud용)
├── Dockerfile  .dockerignore  requirements.txt  packages.txt  .env.example
└── README.md
```

- **Model**: 모델/서비스 로직 (`model.py`, `service.py`, `train.py`, `agent.py`)
- **View**: `frontend/app.py` (Streamlit)
- **Controller**: 각 `router.py` (FastAPI 라우터)

### 서버를 2개로 나눈 이유 / ทำไมแยก 2 เซิร์ฟเวอร์
macOS에서 xgboost와 torch를 한 프로세스에서 함께 불러오면 segmentation fault가 발생했습니다. 그래서 ML/RAG/댓글은 8000번, CNN/YOLO는 8001번 서버로 분리했습니다. Streamlit이 시작할 때 두 서버를 자동으로 함께 실행합니다.
บน macOS การ import xgboost กับ torch ในโปรเซสเดียวกันทำให้ crash จึงแยกเป็น 2 เซิร์ฟเวอร์

## 3. 실행 방법 / วิธีรัน

### 3-1. 로컬
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # GOOGLE_API_KEY 입력
cd frontend && streamlit run app.py     # frontend 안에서 실행해야 테마(config.toml)가 적용됨
```
카드 이미지는 `frontend/assets/`에 `titanic.jpg`, `movielens.avif`, `gemini.webp` 처럼 넣습니다 (확장자는 jpg·png·webp·avif 가능). 파일이 없으면 그라데이션 색으로 표시됩니다.
Streamlit이 백엔드 2개(8000, 8001)를 자동 실행합니다. API 문서: `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8001/docs`

### 3-2. Docker
```bash
docker build -t y2s2-final-term-project .
docker run --rm -p 8502:8501 --env-file .env y2s2-final-term-project
# 브라우저: http://localhost:8502
```

### 3-3. 외부 공개: Streamlit Community Cloud (무료, 고정 URL) / Deploy
과제에서 안내한 https://share.streamlit.io 에 배포합니다. Streamlit 앱(`frontend/app.py`)이 시작할 때 같은 서버 안에서 FastAPI 백엔드 2개(8000, 8001)를 직접 실행하므로, 하나의 앱으로 전체 서비스가 동작합니다.

1. GitHub에 최신 코드 push (`requirements.txt`, `packages.txt`, `.streamlit/config.toml` 포함)
2. https://share.streamlit.io → **Create app** → Repository `apcyssr/y2s2-final-term-project`, Branch `main`, Main file `frontend/app.py`
3. **Advanced settings** → Python 3.12, **Secrets**에 아래 입력
```toml
GOOGLE_API_KEY = "..."
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
```
4. **Deploy** → 첫 실행은 패키지 설치와 모델 로딩 때문에 몇 분 걸립니다.

- `packages.txt`: YOLO(OpenCV)에 필요한 시스템 라이브러리(`libgl1`, `libglib2.0-0`)
- `requirements.txt`의 `--extra-index-url`로 **CPU 전용 torch**를 설치해 용량·메모리를 줄입니다.
- Secrets는 `st.secrets` → 환경변수로 옮겨 백엔드에 전달됩니다 (`frontend/app.py`의 `_launch_backends`).
- 한동안 접속이 없으면 앱이 잠들고, 다시 접속하면 깨어납니다.

### 3-4. (대안) Docker + Cloudflare Tunnel / ทางเลือก
```bash
cloudflared tunnel --url http://127.0.0.1:8502
```
출력되는 `https://....trycloudflare.com` 주소로 접속합니다. 실행할 때마다 주소가 바뀝니다.

환경 변수(`.env.example`): `GOOGLE_API_KEY`, `GEMINI_MODEL=gemini-3.5-flash`, `GEMINI_FALLBACK=gemini-3.5-flash-lite`, `EMBED_MODEL=gemini-embedding-001`
`.env`와 API 키는 GitHub에 올리지 않습니다 (`.gitignore`).

## 4. 테스트 결과 / ผลการทดสอบ

아래 화면은 모두 배포 주소(https://apichaya-ai-site-for-final.streamlit.app/)에서 캡처했습니다.
ภาพด้านล่างแคปจาก URL ที่ deploy บน Streamlit Community Cloud

### 4-0. 배포 / Deploy
홈 화면은 배너와 모듈 카드 5개로 구성되며, 카드를 누르면 각 모듈 페이지로 이동합니다. Streamlit Cloud 로그에서 FastAPI 백엔드 2개가 함께 실행된 것(`Uvicorn running on http://127.0.0.1:8000`, `...:8001`)과 각 API 호출이 `200 OK`로 처리된 것을 확인했습니다.

![홈 화면](docs/screenshots/v2_01_home.png)
![Streamlit Cloud 로그](docs/screenshots/v2_02_cloud_logs.png)

### 4-1. 댓글 자동 답변 (Gemini + Webhook)
"환불은 어떻게 하나요?"를 보내면 에이전트가 `search_faq` 툴로 찾은 FAQ(구매 후 7일 이내 환불)를 근거로 한국어로 답했고, 상태가 `완료(completed)`로 바뀌었습니다. 같은 내용을 영어("How do I get a refund?")로 보내면 **영어로** "refund within 7 days of purchase"라고 답해, 질문 언어에 맞춰 답하는 것을 확인했습니다.

![자동 답변 - 한국어](docs/screenshots/v2_03_autoreply_ko.png)
![자동 답변 - 영어 질문](docs/screenshots/v2_04_autoreply_en.png)

### 4-2. ML — Titanic
ML 페이지에서 Titanic / MovieLens 카드를 눌러 이동합니다. 5-Fold CV에서 **XGBoost (Tuned)**가 오분류 수(FN+FP) 27.6, FPR 0.1111, Recall 0.7749로 가장 좋아 최종 모델로 선정했고, test.csv(gendermodel.csv 정답) 평가 결과는 **정확도 0.8493, 오분류 63건, FPR 0.1015**입니다. 예시 입력(3등석, 남성, 30세, Mr, S, Fare 10)은 **사망, 생존 확률 10.0%**로 예측했습니다.

![ML 카드](docs/screenshots/v2_05_ml_cards.png)
![Titanic 모델 비교](docs/screenshots/v2_06_titanic_metrics.png)
![Titanic 예측](docs/screenshots/v2_07_titanic_predict.png)

### 4-3. ML — MovieLens
pydata-book의 두 번째 데이터셋으로 MovieLens를 사용해 평점 4 이상(좋아함) 여부를 예측합니다. 6개 모델 비교 후 **XGBoost**를 선정했고, test 결과는 **정확도 0.6345, Recall 0.7833, Precision 0.6531, F1 0.7123**입니다. 예시 입력(남성, Under 18, other, Comedy, 1995)은 **좋아함, 확률 58.2%**로 예측했습니다.

![MovieLens 모델 비교](docs/screenshots/v2_08_movielens_metrics.png)
![MovieLens 예측](docs/screenshots/v2_09_movielens_predict.png)

### 4-4. CNN (ResNet-18, 사전 학습)
샴 고양이 사진을 **고양이(확률 100.0%)**로 분류했습니다. "판단 근거"에서 ImageNet Top-1이 **샴 고양이 (Siamese cat) 100.0%**이며, 고양이 5개 클래스의 확률을 합산해 판정했다는 설명을 함께 보여 줍니다.

![CNN 결과](docs/screenshots/v2_10_cnn.png)

### 4-5. YOLOv8n (사전 학습)
같은 사진을 신뢰도 임계값만 바꿔 비교했습니다.
- **0.20**: 사람 4명 + `frisbee` 1개 → 물바가지를 frisbee(0.38)로, 겹친 사람을 person(0.35)으로 잡은 **낮은 신뢰도의 오탐**이 포함됨
- **0.45**: 사람 3명(0.78, 0.77, 0.63)만 남음 → 임계값을 올리면 오탐이 걸러짐

사전 학습 YOLOv8n은 COCO 80개 클래스만 알기 때문에, 학습하지 않은 물체는 가장 비슷한 클래스로 인식될 수 있습니다.

![YOLO 0.20](docs/screenshots/v2_11_yolo_020.png)
![YOLO 0.45](docs/screenshots/v2_12_yolo_045.png)

### 4-6. RAG
한국어 문서 `test_rag.txt`를 업로드·임베딩한 뒤 영어로 "How can I get refund?"라고 질문하자, 문서 근거(score 0.6831)로 **"Refunds are available within 7 days of purchase."**라고 영어로 답했습니다. 출처 칩과 "근거 조각"에서 실제로 사용한 문서 내용을 확인할 수 있습니다.

![RAG 업로드·질문](docs/screenshots/v2_13_rag_upload.png)
![RAG 답변](docs/screenshots/v2_14_rag_answer.png)

### 4-7. 다국어 / หลายภาษา
오른쪽 위에서 English / 한국어 / ไทย를 바꾸면 화면 문구가 모두 바뀝니다 (위 4-0은 English, 아래는 ไทย).

![태국어 화면](docs/screenshots/v2_15_lang_th.png)

### 4-8. (이전) 로컬·Docker·Tunnel 실행 증빙
- API 문서(Swagger): 8000(댓글·ML·RAG), 8001(CNN·YOLO)

![8000 /docs](docs/screenshots/12_docs_8000.png)
![8001 /docs](docs/screenshots/13_docs_8001.png)
![Docker build](docs/screenshots/18_docker_build.png)
![Cloudflare Tunnel](docs/screenshots/19_cloudflare_tunnel.png)

## 5. 한계 / ข้อจำกัด
- (대안) Cloudflare 임시 터널은 Mac이 켜져 있고 Docker 컨테이너가 실행 중일 때만 접속되며, 주소가 실행할 때마다 바뀝니다.
- Streamlit Community Cloud 무료 플랜은 메모리가 제한되어 있어, torch·YOLO를 처음 불러올 때 느리거나 메모리 부족으로 재시작될 수 있습니다. 이 경우 Docker + Cloudflare Tunnel(3-4)로 시연합니다.
- 댓글 데이터는 메모리(`backend/storage.py`)에 저장되어 서버 재시작 시 사라집니다 (DB 미사용).
- RAG 문서는 메모리 벡터 스토어(`InMemoryVectorStore`)에 저장되어 서버 재시작 시 사라집니다.
- CNN(ResNet-18)과 YOLO(YOLOv8n)는 과제 요구사항대로 **추가 학습 없이 사전 학습 모델**을 사용합니다. 그래서 학습하지 않은 물체(예: 풍선)는 가장 비슷한 클래스(예: traffic light, apple)로 잘못 인식될 수 있고, 이때 신뢰도는 0.3 안팎으로 낮게 나옵니다. 임계값을 0.5로 올리면 대부분 걸러지며, 정확도를 더 높이려면 해당 물체 데이터로 파인튜닝하는 것이 향후 과제입니다.
- 클래스 이름 번역은 COCO 80개와 ImageNet 개·고양이 123개만 제공합니다. 나머지 ImageNet 클래스는 영어로 표시됩니다.
- YOLO 결과 이미지 위의 박스 글자는 백엔드가 그리므로 영어로 표시됩니다.
- 카드 이미지(`frontend/assets/`)는 수업 시연용으로만 사용합니다. 파일이 없으면 그라데이션 색으로 표시됩니다.

## 🔐 Login & Admin / 로그인·관리자 / ล็อกอินและแอดมิน
- 회원가입·로그인 후 모든 모듈 사용 가능 (SQLite `data/app.db`, PBKDF2 비밀번호 해시, Bearer 토큰 7일)
- 질문 작성자 = 가입한 아이디, 질문 ID = 서버에서 생성한 `uuid4`
- 관리자 계정은 환경변수 / Streamlit Secrets 의 `ADMIN_USERNAME`, `ADMIN_PASSWORD` 로 자동 생성
- 관리자 기능: 사용자 권한 변경·삭제, 답변 직접 수정, 질문 삭제, 자동 답장 설정, RAG 문서 전체 삭제

## 🧠 Model choice & AI recommendation / 모델 선택·AI 추천 / เลือกโมเดลและ AI แนะนำ
- CNN: ResNet-18 (수업 기본) · ResNet-50 · EfficientNet-B0 · MobileNetV3-Large
- YOLO: YOLOv8n (수업 기본) · YOLO11n · YOLOv8s · YOLO11s (처음 사용할 때 자동 다운로드)
- ✨ AI 추천: Gemini가 업로드한 이미지를 보고 가장 알맞은 모델과 이유를 제안 (`POST /api/recommend`)
- 🌓 테마 4단계: 밝게 · 세피아 · 어둡게 · 검정

## 🧪 Explainability & admin tools / 설명 가능성·관리 도구 / อธิบายผลและเครื่องมือแอดมิน
- CNN **Grad-CAM** 히트맵 · Titanic **SHAP** (XGBoost TreeSHAP) · CNN/YOLO **4개 모델 비교**
- 🏗️ **System** 페이지: MVC 구조 + OpenAPI 실시간 API 목록
- 관리자: 🔥 모델 워밍업 · Gemini 연결 확인 · 💾 DB 백업/복원 (Streamlit Cloud Reboot 대비)
- 📱 모바일 화면 대응
