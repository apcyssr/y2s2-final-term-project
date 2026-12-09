# y2s2-final-term-project

FastAPI(backend) + Streamlit(frontend) 기반 AI·데이터 분석 통합 웹앱 (Term-Project)
เว็บแอปรวม AI และการวิเคราะห์ข้อมูล: FastAPI (backend) + Streamlit (frontend)

- 이름 / ชื่อ: Saensiri Apichaya (2555046), 빅데이터과
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- Deploy URL (Streamlit Community Cloud): https://APP-NAME.streamlit.app  ← 배포 후 실제 주소로 수정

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
│   ├── assets/          # 카드 이미지 (titanic.*, movielens.*, gemini.*) — GitHub 미포함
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

아래 화면은 휴대폰(LTE)에서 Cloudflare Tunnel 주소로 접속해 캡처한 것입니다.
ภาพด้านล่างแคปจากมือถือ (LTE) ผ่าน URL ของ tunnel

### 4-1. ML — Titanic
5-Fold CV에서 XGBoost (Tuned)가 오분류 수(FN+FP) 27.6으로 가장 낮았고, 최종 test 정확도는 0.8493 (오분류 63건)입니다. 예시 입력(1등석, 여성, 25세, Miss)은 생존 확률 58.6%로 예측했습니다.

![Titanic 모델 비교](docs/screenshots/05_titanic_compare.png)
![Titanic 예측](docs/screenshots/06_titanic_predict.png)

### 4-2. ML — MovieLens
선정 모델은 XGBoost이며 test 정확도 0.6345, 재현율 0.7833입니다. 예시 입력(여성, 25-34, academic/educator, Adventure, 1995)은 "별로" 확률 43.2%로 예측했습니다.

![MovieLens 모델 비교](docs/screenshots/07_movielens_compare.png)
![MovieLens 예측](docs/screenshots/08_movielens_predict.png)

### 4-3. CNN (ResNet-18)
고양이 사진은 `cat`(고양이 확률 81.4%, Top-1 Persian cat), 강아지 사진은 `dog`(개 확률 92.84%, Top-1 Pembroke)로 분류했습니다. 이 모델은 ImageNet 사전학습 ResNet-18의 개(151–268)/고양이(281–285) 클래스만 사용하므로, 만화·밈 스타일 이미지(아래 휴대폰 캡처)는 "개·고양이 아님"으로 나올 수 있습니다 (한계).
ภาพแมวจริงจำแนกเป็น cat 81.4% ภาพสุนัขเป็น dog 92.84% ส่วนภาพมีม/การ์ตูนอาจไม่ถูกจำแนก (ข้อจำกัด)

![CNN 고양이 (UI)](docs/screenshots/14_cnn_cat_ui.png)
![CNN 강아지 (API /docs, port 8001)](docs/screenshots/15_cnn_dog_api.png)
![CNN 밈 이미지 업로드](docs/screenshots/09_cnn_upload.png)
![CNN 밈 이미지 결과](docs/screenshots/10_cnn_result.png)

### 4-4. YOLOv8n
인형 사진에서 `teddy bear` 1개를 신뢰도 0.47로, 여러 사람이 있는 사진에서는 `person`·`frisbee` 등 5개를 탐지했습니다 (임계값 0.25).

![YOLO 다중 객체](docs/screenshots/16_yolo_multi.png)
![YOLO 입력](docs/screenshots/03_yolo_input.png)
![YOLO 결과](docs/screenshots/04_yolo_result.png)

### 4-5. RAG
`rag_test.txt`(1 chunk)를 업로드·임베딩한 뒤 "생일 할인은 몇 %?"라고 질문하자 문서 내용에 근거해 "30%"라고 답했고, 근거 조각(score 0.6375)이 함께 표시되었습니다.

![RAG 업로드](docs/screenshots/01_rag_upload.png)
![RAG 답변](docs/screenshots/02_rag_answer.png)

문서에 있는 질문("환불은 며칠 이내에 가능한가요?")에는 문서 근거로 "구매 후 7일 이내 환불 가능합니다."라고 답하고 근거 조각(score 0.7784)을 보여 줍니다.

![RAG 환불 질문](docs/screenshots/17_rag_refund.png)

### 4-6. 댓글 자동 답변 (Dashboard)
`POST /webhook/comment`로 댓글을 보내면 백그라운드에서 Gemini 답변이 생성되어 `processing → completed`로 바뀝니다. 응답이 지연되면 모델 fallback(`gemini-3.5-flash-lite`)을 사용하고, 실패 시 `failed`로 기록하며 재시도 API를 제공합니다.

![Dashboard completed](docs/screenshots/11_dashboard_completed.png)

### 4-7. API 문서 (Swagger)
- 서버 1 (port 8000): 댓글 / ML / RAG
- 서버 2 (port 8001): CNN / YOLO

![8000 /docs](docs/screenshots/12_docs_8000.png)
![8001 /docs](docs/screenshots/13_docs_8001.png)

### 4-8. 배포 증빙 / หลักฐานการ deploy
Docker 이미지 빌드가 성공했고(`docker build`), Cloudflare Tunnel로 외부 접속 주소가 발급되었습니다. 위 4-1~4-5의 휴대폰 캡처는 이 터널 주소로 접속한 것입니다. 터널 주소는 실행할 때마다 바뀝니다.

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
- 카드 이미지(`frontend/assets/`)는 저작권 문제로 GitHub에 올리지 않습니다 (`.gitignore`). 배포 화면에서는 그라데이션 색으로 표시됩니다.
