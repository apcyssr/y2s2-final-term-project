# y2s2-final-term-project

FastAPI(backend) + Streamlit(frontend) 기반 AI·데이터 분석 통합 웹앱 (Term-Project)
เว็บแอปรวม AI และการวิเคราะห์ข้อมูล: FastAPI (backend) + Streamlit (frontend)

- 이름 / ชื่อ: Saensiri Apichaya (2555046), 빅데이터과
- GitHub: https://github.com/apcyssr/y2s2-final-term-project
- Deploy URL: (시연 시 Cloudflare Tunnel 주소 기재 / ใส่ URL ของ tunnel ตอนสาธิต)

## 1. 기능 / ฟีเจอร์ (5 modules)

| # | 모듈 | 설명 | 주요 파일 |
|---|------|------|-----------|
| 1 | Gemini 댓글 자동 답변 | `POST /webhook/comment` → LangChain 에이전트(커스텀 tool `search_faq`)가 Gemini로 답변 생성 | `backend/main.py`, `agent.py`, `tools.py` |
| 2 | 머신러닝 | Titanic 생존 예측 + MovieLens 선호 예측, 6개 모델 비교(5-Fold CV), XGBoost 튜닝 | `backend/ml/` |
| 3 | CNN | ResNet-18 개/고양이 분류 | `backend/cnn/` |
| 4 | YOLO | YOLOv8n 객체 탐지 (신뢰도 임계값 조절) | `backend/yolo/` |
| 5 | RAG | PDF/TXT/MD 업로드 → 임베딩 → 문서 기반 Q&A (LangChain + Gemini) | `backend/rag/` |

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
├── frontend/app.py      # View (Streamlit, 7 tabs)
├── Dockerfile  .dockerignore  requirements.txt  .env.example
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
streamlit run frontend/app.py
```
Streamlit이 백엔드 2개(8000, 8001)를 자동 실행합니다. API 문서: `http://127.0.0.1:8000/docs`, `http://127.0.0.1:8001/docs`

### 3-2. Docker
```bash
docker build -t y2s2-final-term-project .
docker run --rm -p 8502:8501 --env-file .env y2s2-final-term-project
# 브라우저: http://localhost:8502
```

### 3-3. 외부 공개 (무료, 시연용) / เปิดให้เข้าถึงจากภายนอก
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
- 무료 공개 방식은 Cloudflare 임시 터널이므로 Mac이 켜져 있고 Docker 컨테이너가 실행 중일 때만 접속됩니다. 주소는 실행할 때마다 바뀝니다.
- Streamlit Community Cloud 무료 플랜에서는 CPU/메모리 제한 때문에 torch·YOLO 백엔드가 안정적으로 동작하지 않아 사용하지 않았습니다.
- 댓글 데이터는 파일 저장 방식입니다 (DB 미사용).
- RAG 문서는 메모리 벡터 스토어(`InMemoryVectorStore`)에 저장되어 서버 재시작 시 사라집니다.
