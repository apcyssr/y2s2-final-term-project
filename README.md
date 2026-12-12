# AI & Data Analytics Hub (y2s2-final-term-project)

**한국어** | [English](README.en.md) | [ไทย](README.th.md)

FastAPI(backend) + Streamlit(frontend) 기반 AI·데이터 분석 통합 웹앱 (Term-Project)

- 이름: Saensiri Apichaya (2555046), 빅데이터과
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- **Deploy URL (Streamlit Community Cloud): https://apichaya-ai-site-for-final.streamlit.app/**

![홈 화면](docs/screenshots/v3_02_home.png)

## 목차
1. [기능 요약](#s1)
2. [구조 (MVC)](#s2)
3. [실행 방법](#s3)
4. [API 요약](#s4)
5. [테스트 결과 (화면)](#s5)
6. [보안·데이터 저장](#s6)
7. [한계와 해결 방법](#s7)

---

<a id="s1"></a>

## 1. 기능 요약

### 1-1. AI 모듈 5개 (과제 필수)

| # | 모듈 | 설명 | 주요 파일 |
|---|------|------|-----------|
| 1 | Gemini 자동 답변 | 질문 → LangChain 에이전트(커스텀 tool `search_faq`) → Gemini 답변. 외부용 `POST /webhook/comment`도 유지 | `backend/main.py`, `agent.py`, `tools.py` |
| 2 | 머신러닝 | Titanic 생존 예측 + MovieLens 선호 예측, 6개 모델 5-Fold CV 비교, XGBoost 튜닝 | `backend/ml/` |
| 3 | CNN | 개/고양이 분류 (기본: **ResNet-18**) | `backend/cnn/` |
| 4 | YOLO | 객체 탐지 (기본: **YOLOv8n**), 신뢰도 임계값 조절 | `backend/yolo/` |
| 5 | RAG | PDF/TXT/MD 업로드 → Gemini 임베딩 → 문서 기반 Q&A (LangChain) | `backend/rag/` |

### 1-2. 모델 선택 · AI 추천 · 설명 가능성
- **모델 선택**: 수업에서 정한 모델을 기본(★)으로 두고 다른 모델도 고를 수 있음 → 총 **12개 모델**
  - CNN: ★ResNet-18 · ResNet-50 · EfficientNet-B0 · MobileNetV3-Large
  - YOLO: ★YOLOv8n · YOLO11n · YOLOv8s · YOLO11s (처음 쓸 때 자동 다운로드)
  - ML: XGBoost(Titanic) · MovieLens 선정 모델 / Gemini: 답변 LLM + RAG 임베딩
- **⚖️ 4개 모델 비교**: 같은 사진으로 4개 모델을 모두 실행해 결과·시간을 표로 비교
- **✨ AI 추천**: 4개 모델을 **실제로 실행한 결과**와 사진을 Gemini가 비교해 가장 정확한 모델을 고름. Gemini를 쓸 수 없으면 모델끼리 **투표**(다른 모델과 가장 많이 일치하는 결과)
- **🔥 Grad-CAM (CNN)**: 모델이 사진의 어디를 보고 판단했는지 히트맵
- **📊 SHAP (Titanic · MovieLens)**: 어떤 변수가 생존/사망(또는 좋아함/안 좋아함) 쪽으로 밀었는지 (XGBoost 내장 TreeSHAP, 합이 예측 확률과 일치)
- **판단 근거 표시**: CNN ImageNet Top-5, YOLO 객체별 신뢰도·좌표 — 설명 문구도 그 회차에 쓴 모델 이름으로 바뀜

### 1-3. 사용자 · 관리자
- **로그인/회원가입** (Olive Young 스타일), **로그인 상태 유지(7일 쿠키, 사용자가 체크할 때만)**
- **비밀번호**: PBKDF2 해시 저장, 5번 틀리면 15분 잠금, 👤 메뉴에서 변경, 가입 때 받은 **복구 코드**로 임시 비밀번호 발급
- **💬 관리자 문의 (채팅)**: 로그인 없이도 가능(비밀번호 분실 시), 문의 코드로 이어서 대화
- **🕘 내 기록**: CNN·YOLO·Titanic·MovieLens·RAG 결과를 사용자별로 저장·필터
- **👍👎 답변 평가**: 질문한 본인이 Gemini 답변을 평가 → 관리자가 낮은 평가 답변을 바로 수정
- **🛡️ 관리자 대시보드**: 모듈별 사용량·일별 가입자 그래프, 사용자 권한 변경·삭제·비밀번호 재설정, 문의함, 자동 답장 설정, 📥 Q&A CSV, 🔥 모델 워밍업, 🔌 Gemini 확인, 💾 DB 백업/복원

### 1-4. 화면(UI)
- **헤더**: 로고(누르면 항상 홈) · 메뉴(홈·자동 답변·머신러닝·CNN·YOLO·RAG·🏗️ 시스템 구조) · `아이디 👤` · 테마 ◐ · `ENG/한/ไทย 🌐`
- **다국어 3개**: English / 한국어 / ไทย (화면 문구 + 모델 클래스 이름 번역 `labels_i18n.py`). AI 답변은 **질문한 언어로** 답함
- **테마 4단계**: 밝게 · 세피아 · 어둡게 · 검정 (readawrite 방식) — 표·그래프·알림 상자까지 테마 색을 따름
- **샘플 파일**: CNN·YOLO 각 10장(종류를 섞음) 가로 슬라이드(‹ › 버튼·마우스 휠·스와이프), 이미지 URL 붙여넣기, RAG 샘플 문서(3개 언어 쇼핑몰 FAQ)
- **📱 모바일 대응**, URL에 페이지·언어·테마 유지 (`?page=cnn&lang=th&theme=dim`)
- 디자인은 Figma로 먼저 설계한 뒤 Streamlit CSS로 구현

---

<a id="s2"></a>

## 2. 구조 (MVC)

![MVC](docs/screenshots/v3_03_system_mvc.png)

```
y2s2-final-term-project/
├── backend/
│   ├── main.py           # 서버 1 (port 8000): 질문·웹훅 / ML / RAG / 인증·관리자
│   ├── cv_main.py        # 서버 2 (port 8001): CNN / YOLO (PyTorch)
│   ├── auth.py           # 회원가입·로그인·잠금·복구 코드·관리자 사용자 관리
│   ├── support.py        # 관리자 문의 (채팅 티켓)
│   ├── activity.py       # 내 기록 · 관리자 통계
│   ├── admin_tools.py    # 시스템 상태 · DB 백업/복원
│   ├── recommend.py      # ✨ AI 모델 추천 (Gemini 판정 / 모델 투표)
│   ├── model_catalog.py  # 선택 가능한 CNN·YOLO 모델 목록 (기본 = 수업 모델)
│   ├── storage.py        # 질문 저장 (SQLite)
│   ├── version.py        # 코드 버전 해시 (/api/health)
│   ├── agent.py  tools.py  schemas.py  settings.py   # Gemini 에이전트
│   ├── ml/    (train.py, predict.py + SHAP, eda_titanic.py, router.py, MovieLens, figures/)
│   ├── cnn/   (model.py, gradcam.py, router.py)
│   ├── yolo/  (model.py, router.py, yolov8n.pt)
│   └── rag/   (service.py, router.py)
├── frontend/
│   ├── app.py            # View (Streamlit): 로그인 + 12개 페이지, 3개 언어, 4개 테마
│   ├── labels_i18n.py    # 클래스 이름 번역표 (COCO 80 / ImageNet 개·고양이·과일)
│   ├── samples/          # 샘플 이미지 20장 + shop_faq.md
│   ├── assets/           # 카드 이미지
│   └── .streamlit/config.toml
├── data/app.db           # SQLite (실행 중 생성, GitHub에 올리지 않음)
├── docs/screenshots/
├── Dockerfile  .dockerignore  requirements.txt  packages.txt  .env.example
└── README.md
```

| 계층 | 역할 | 파일 |
|------|------|------|
| **View** | 사용자가 보고 누르는 화면 | `frontend/app.py` (Streamlit) |
| **Controller** | 요청을 받아 로그인·권한을 확인하고 알맞은 모델 호출 | 각 `router.py`, `main.py`, `cv_main.py`, `auth.py`, `support.py`, `activity.py`, `admin_tools.py` (FastAPI) |
| **Model** | AI 모델·비즈니스 로직·데이터 | `model.py`, `service.py`, `predict.py`, `agent.py`, `gradcam.py`, `storage.py` (SQLite) |

**흐름**: Streamlit → HTTP (Bearer 토큰) → FastAPI 라우터 → 모델 / SQLite → JSON → Streamlit

### 서버를 2개로 나눈 이유
macOS에서 xgboost와 torch를 한 프로세스에서 함께 불러오면 segmentation fault가 발생했습니다. 그래서 ML·RAG·질문은 8000번, CNN·YOLO는 8001번 서버로 분리했습니다. Streamlit이 시작할 때 두 서버를 자동으로 실행하고, **매 실행마다 `/api/health`의 코드 버전을 확인해 push 뒤 예전 코드로 남아 있는 서버는 자동으로 재시작**합니다.

---

<a id="s3"></a>

## 3. 실행 방법

### 3-1. 로컬
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # GOOGLE_API_KEY, ADMIN_USERNAME, ADMIN_PASSWORD 입력
cd frontend && streamlit run app.py     # frontend 안에서 실행해야 테마(config.toml)가 적용됨
```
Streamlit이 백엔드 2개(8000, 8001)를 자동 실행합니다. API 문서: `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8001/docs`

### 3-2. Docker
```bash
docker build -t y2s2-final-term-project .
docker run --rm -p 8502:8501 --env-file .env y2s2-final-term-project
# 브라우저: http://localhost:8502
```

### 3-3. 배포: Streamlit Community Cloud (무료, 고정 URL)
1. GitHub에 최신 코드 push
2. https://share.streamlit.io → **Create app** → Repository `apcyssr/y2s2-final-term-project`, Branch `main`, Main file `frontend/app.py`
3. **Advanced settings** → Python 3.12, **Secrets**:
```toml
GOOGLE_API_KEY = "..."
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "추측하기 어려운 비밀번호"
```
4. **Deploy** → 첫 실행은 패키지 설치·모델 로딩 때문에 몇 분 걸립니다.

- `packages.txt`: YOLO(OpenCV)에 필요한 시스템 라이브러리 (`libgl1`, `libglib2.0-0`)
- `requirements.txt`의 `--extra-index-url`로 **CPU 전용 torch** 설치
- Secrets는 `st.secrets` → 환경변수로 백엔드에 전달 (`frontend/app.py`의 `_ensure_backends`)
- **시연 전**: 관리자 페이지에서 🔥 **모델 미리 불러오기**를 눌러 첫 로딩 시간을 없앱니다.

### 3-4. (대안) Docker + Cloudflare Tunnel
```bash
cloudflared tunnel --url http://127.0.0.1:8502
```

---

<a id="s4"></a>

## 4. API 요약

전체 목록은 앱의 **🏗️ 시스템 구조** 페이지(OpenAPI에서 실시간)나 `/docs`에서 볼 수 있습니다. (8000: 47개, 8001: 7개)

| 분류 | 주요 엔드포인트 | 권한 |
|------|----------------|------|
| 인증 | `POST /api/auth/register` · `login` · `logout` · `recover` · `change-password`, `GET /api/auth/me` | 공개 / 로그인 |
| 질문·답변 | `POST /api/comments`, `GET /api/comments`, `POST /api/comments/{id}/rate`, `POST /webhook/comment` | 로그인 / 외부 웹훅 |
| ML | `POST /api/ml/predict` (+SHAP), `POST /api/ml/movielens/predict`, `GET /api/ml/*/metrics`, `GET /api/ml/{titanic|movielens}/figure/{name}` (EDA) | 공개 |
| RAG | `POST /api/rag/upload`, `POST /api/rag/ask`, `GET/DELETE /api/rag/documents` | 로그인 / 삭제는 관리자 |
| CNN·YOLO (8001) | `POST /api/cnn/classify?model=`, `POST /api/cnn/gradcam`, `POST /api/yolo/detect?model=&conf=`, `GET /api/*/models`, `POST /api/cv/warmup` | 공개 |
| AI 추천 | `POST /api/recommend?task=cnn\|yolo` (+ 4개 모델 결과) | 로그인 |
| 기록·문의 | `GET/POST/DELETE /api/history`, `POST /api/support/tickets`, `GET /api/support/tickets/{code}` | 로그인 / 코드 |
| 관리자 | `/api/admin/users`, `/api/admin/stats`, `/api/admin/support`, `/api/admin/status`, `/api/admin/backup`, `/api/admin/restore`, `PATCH/DELETE /api/comments/{id}`, `PATCH /api/settings` | 관리자 |
| 상태 | `GET /api/health` (코드 버전) | 공개 |

---

<a id="s5"></a>

## 5. 테스트 결과

> 모든 화면은 최신 버전입니다. 자동 답변·CNN·RAG는 배포 주소에서, 나머지는 같은 코드를 로컬에서 실행해 캡처했습니다.

### 5-1. 자동 답변 (Gemini + 에이전트)
에이전트가 `search_faq`로 FAQ(구매 후 7일 이내 환불)를 찾아 그 근거로 답합니다. **화면 언어와 상관없이 질문한 언어로** 답합니다: 한국어 화면에서 태국어로 물으면 태국어, 영어로 물으면 영어로 답합니다. 질문의 글자(한글·태국 문자·영문)로 언어를 판단해 프롬프트에 지정하고, 다른 언어로 답하면 한 번 더 생성합니다. 답변 아래 👍👎로 평가할 수 있습니다.

![자동 답변 - 한국어 화면, 태국어 질문](docs/screenshots/v3_23_autoreply_ko_ui.png)
![자동 답변 - 영어 질문](docs/screenshots/v3_24_autoreply_en.png)

### 5-2. ML — Titanic + SHAP
5-Fold CV에서 **XGBoost (Tuned)**가 FN+FP 27.6, FPR 0.1111, Recall 0.7749로 가장 좋아 선정. test 결과 **정확도 0.8493, 오분류 63건, FPR 0.1015**. 예시(3등석, 남성, 30세, Mr, S, Fare 10) → **사망, 생존 확률 10.0%**. SHAP에서 Title=Mr(−0.71), Fare(−0.53), Pclass=3(−0.48)이 사망 쪽으로 가장 크게 작용했습니다 (기준값 + SHAP 합 → 확률 10.0%로 일치).

![Titanic 모델 비교](docs/screenshots/v3_16_titanic_metrics.png)
EDA(891명): 전체 생존율 38.4%, 여성 74.2% vs 남성 18.9%, 1등석 63.0% vs 3등석 24.2%, 0–12세 58.0%로 성별·객실 등급·나이가 생존에 큰 영향을 줬습니다. 이는 SHAP 결과(Title=Mr, Pclass=3)와도 맞습니다.

![Titanic EDA](docs/screenshots/v3_28_titanic_eda.png)
![Titanic](docs/screenshots/v3_15_titanic_result.png)
![Titanic SHAP](docs/screenshots/v3_04_titanic_shap.png)

### 5-3. ML — MovieLens
평점 4 이상(좋아함) 예측. 6개 모델 비교 후 **XGBoost** 선정, test **정확도 0.6345, Recall 0.7833, Precision 0.6531, F1 0.7123**. 예시(남성, Under 18, other, Comedy, 1995) → **좋아함 58.2%**. SHAP에서 연령대 Under 18(+0.40)이 좋아함 쪽, 개봉연도 1995(−0.24)와 Comedy(−0.17)가 반대쪽으로 작용했습니다.

ML 두 페이지 모두 **입력 → 예측 결과 → SHAP** 순서로 위에 두고, 모델 비교표·테스트 결과(와 EDA)는 아래에 접어 두었습니다.

![MovieLens 모델 비교](docs/screenshots/v3_18_movielens_metrics.png)
![MovieLens 예측](docs/screenshots/v3_17_movielens_result.png)
![MovieLens SHAP](docs/screenshots/v3_13_movielens_shap.png)

### 5-4. CNN
샘플 '샴 고양이' → ResNet-18이 **고양이 100.0%** (ImageNet Top-1: Siamese cat). ⚖️ 4개 모델 비교에서는 모두 고양이로 맞혔지만 확신도가 달랐습니다: ResNet-18 100.0%, EfficientNet-B0 92.0%, MobileNetV3-Large 76.7%, ResNet-50 52.2%.

![CNN 결과](docs/screenshots/v3_25_cnn_result.png)
![CNN 4개 모델 비교](docs/screenshots/v3_26_cnn_compare.png)

### 5-5. YOLO
샘플 '거리와 버스'에서 임계값 **0.20**은 버스 1 + 사람 4 + **stop sign 0.31**(실제로는 주차 금지 표지판 → 오탐)이고, **0.45**는 버스 1 + 사람 3만 남아 임계값을 올리면 오탐이 걸러짐을 확인했습니다 (가장자리에 잘린 사람 0.24도 함께 빠짐). 같은 사진을 4개 모델로 비교하면 YOLOv8n은 사람 3명, YOLO11n·YOLOv8s·YOLO11s는 4명을 찾았습니다. 이전에 사과 상자 사진에서 YOLOv8n이 donut으로 잘못 찾은 경험을 바탕으로 ✨ AI 추천을 "실제 결과로 판정"하도록 개선했습니다.

![YOLO 0.20](docs/screenshots/v3_19_yolo_020.png)
![YOLO 0.45](docs/screenshots/v3_20_yolo_045.png)
![YOLO 4개 모델 비교](docs/screenshots/v3_21_yolo_compare.png)

### 5-6. RAG
샘플 문서 `shop_faq.md`를 올리고 "How can I get a refund?"라고 물으면 → 문서 근거(score 0.7381)로 **배송 후 14일 이내, My Page → Orders → Request refund (미사용·원래 포장)**라고 답합니다. 답 아래에 근거 조각과 유사도 점수가 함께 나옵니다.

![RAG 답변](docs/screenshots/v3_27_rag_answer.png)

### 5-7. 로그인 (v3)
가운데 제목, 네모 입력칸, 검은 버튼. 로그인 상태 유지 체크박스, 아이디로 회원가입, 비밀번호 분실, 로그인 없이 관리자 문의.

![로그인](docs/screenshots/v3_01_login.png)

### 5-8. 관리자 문의 · 내 기록
![관리자 문의 채팅](docs/screenshots/v3_07_contact_admin.png)
![내 기록](docs/screenshots/v3_08_history.png)

### 5-9. 관리자 대시보드
시스템 상태(백엔드 2개 버전·워밍업), 사용량·가입자 그래프, 낮은 평가 답변, 사용자 관리, 문의함, CSV·DB 백업.

![관리자 대시보드](docs/screenshots/v3_11_admin.png)

### 5-10. 테마 · 다국어 · 모바일
![테마 메뉴](docs/screenshots/v3_09_theme_menu.png)
![어두운 테마](docs/screenshots/v3_10_dark_home.png)
![태국어 화면](docs/screenshots/v3_22_thai_home.png)

<img src="docs/screenshots/v3_12_mobile.png" width="300" alt="모바일">

### 5-11. 배포 · Docker 증빙
![Streamlit Cloud 로그](docs/screenshots/v2_02_cloud_logs.png)
![8000 /docs](docs/screenshots/12_docs_8000.png)
![8001 /docs](docs/screenshots/13_docs_8001.png)
![Docker build](docs/screenshots/18_docker_build.png)

---

<a id="s6"></a>

## 6. 보안·데이터 저장

| 항목 | 방식 |
|------|------|
| 비밀번호 | 원문 저장 안 함 — salt + **PBKDF2-SHA256 20만 회** 해시 |
| 로그인 | 랜덤 Bearer 토큰(7일), DB에는 SHA-256 해시만 저장 |
| 무차별 대입 방지 | 로그인 5회 실패 → 15분 잠금, 복구 코드도 15분에 5회 |
| 비밀번호 분실 | 가입 때 1회만 보여주는 **복구 코드** → 임시 비밀번호(사용한 코드는 폐기) / 또는 관리자 문의 |
| 권한 | 일반 사용자는 자기 질문·기록만, 관리자 전용 API는 서버에서 403 |
| 쿠키 | 사용자가 "로그인 상태 유지"를 체크할 때만 저장, 로그아웃 시 삭제 |
| URL 이미지 | http(s)만, 내부망(localhost 등) 차단, 10MB 제한 |
| 데이터 | SQLite `data/app.db` (users · sessions · comments · history · tickets) |

---

<a id="s7"></a>

## 7. 한계와 해결 방법

- **Streamlit Cloud Reboot 시 데이터 초기화**: 무료 플랜 디스크는 임시라 Reboot하면 `data/app.db`가 지워집니다 (git push로 업데이트할 때는 유지). → 관리자 페이지 💾 **백업 다운로드 → Reboot 뒤 복원**. 영구 저장은 Supabase 같은 외부 DB가 향후 과제입니다.
- **RAG 문서**는 메모리 벡터 스토어라 서버 재시작 시 다시 업로드해야 합니다.
- **쿠키**: Streamlit Cloud는 서버가 쿠키를 직접 읽지 못해서, 브라우저 JS가 쿠키를 읽어 `?resume=`으로 한 번 전달하고 바로 주소에서 지웁니다. 새로고침 때 로그인 화면이 1초쯤 보일 수 있습니다.
- **Gemini 무료 사용량**: 초과하면 `gemini-3.5-flash-lite`로 자동 전환하고, 둘 다 초과하면 짧은 안내 문구를 보여 줍니다. AI 추천은 모델 투표로 대체됩니다.
- **사전 학습 모델의 클래스 한계**: CNN·YOLO는 과제 요구대로 추가 학습 없이 사전 학습 모델을 사용합니다. YOLO(COCO 80)는 레몬·키위처럼 80개 클래스에 없는 물체를 비슷한 클래스로 인식할 수 있습니다. 근본적으로는 해당 데이터로 파인튜닝하는 것이 향후 과제입니다.
- **메모리**: 무료 플랜 RAM이 제한되어 CNN·YOLO 모델은 최근 2개씩만 메모리에 유지합니다. 처음 쓰는 모델은 다운로드·로딩 때문에 느릴 수 있습니다.
- 샘플 이미지는 공개 저장소(ImageNet sample images, TensorFlow·PyTorch 예제)에서 가져와 수업 시연용으로만 사용합니다.
