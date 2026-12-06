# Term-Project: AI·데이터 분석 통합 웹앱

FastAPI(백엔드) + Streamlit(프런트엔드) 통합 웹앱.

| 모듈 | 내용 | 위치 |
|---|---|---|
| 1. 자동 댓글 답변 | Webhook + LangChain Agent(custom tool) + Gemini | backend/main.py, agent.py, tools.py |
| 2. 머신러닝 | Titanic, MovieLens: 6개 모델 비교, XGBoost 튜닝 | backend/ml/ |
| 3. CNN | ResNet-18 개/고양이 분류 | backend/cnn/ |
| 4. YOLO | YOLOv8n 객체 탐지 | backend/yolo/ |
| 5. RAG | 문서 업로드, embedding, 검색, Gemini 답변 | backend/rag/ |

## 구조 (MVC)
- Model: agent.py, ml/predict.py, cnn/model.py, yolo/model.py, rag/service.py, storage.py
- Controller: main.py, 각 폴더의 router.py
- View: frontend/app.py (Streamlit 탭 7개)

## 서버 구성
- backend.main (8000): Webhook, Agent, ML, RAG
- backend.cv_main (8001): CNN, YOLO
- macOS에서 xgboost와 torch를 한 프로세스에 올리면 segmentation fault가 발생해 서버를 분리했습니다.

## 실행
    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env        # GOOGLE_API_KEY 입력
    uvicorn backend.main:app --port 8000
    uvicorn backend.cv_main:app --port 8001
    streamlit run frontend/app.py

## 한계
- 댓글·RAG 문서는 메모리에 저장되어 서버 재시작 시 사라집니다.
- Gemini 일시 오류(503/504)에 대비해 RAG는 대체 모델로 자동 전환합니다.
- 첫 CNN/YOLO 호출은 모델 로드로 느릴 수 있습니다.

## 테스트 결과 / 스크린샷
(TODO)

## 배포 URL
(TODO)
