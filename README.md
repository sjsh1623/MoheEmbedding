# Kanana Embedding Server

Mac M1 Pro 환경에서 Kakao의 **kanana-nano-2.1b-embedding** 모델을 사용한 FastAPI 기반 로컬 임베딩 서버입니다.

## 특징

- Kakao의 최신 Kanana-Nano-2.1B 임베딩 모델 사용
- CPU 환경 최적화 (MPS 지원)
- Lazy initialization으로 빠른 서버 시작
- L2 정규화된 임베딩 벡터 생성
- CORS 지원으로 웹 애플리케이션과 통합 가능
- 배치 처리 지원

## 시스템 요구사항

- Python 3.9+ (Python 3.9, 3.10, 3.11, 3.12, 3.13 지원)
- Mac M1 Pro (권장: 16GB+ RAM)
- 약 5-6GB 디스크 공간 (모델 및 의존성 포함)

## 설치 방법

### 1. 가상환경 생성

```bash
# Python 3.9 이상으로 가상환경 생성
python3 -m venv venv

# 가상환경 활성화
source venv/bin/activate  # Mac/Linux
```

### 2. 의존성 설치

```bash
pip install -r requirements.txt
```

설치되는 주요 패키지:
- `fastapi`: 웹 프레임워크
- `uvicorn`: ASGI 서버
- `transformers`: Hugging Face 모델 로드
- `torch`: PyTorch 딥러닝 프레임워크
- `datasets`: 데이터셋 처리 (모델 요구사항)
- `accelerate`: 모델 로딩 가속화

## 실행 방법

**중요: 반드시 가상환경을 먼저 활성화해야 합니다!**

```bash
# 1. 가상환경 활성화
source venv/bin/activate

# 2. 서버 실행 (아래 두 방법 중 하나 선택)
```

### 방법 1: uvicorn으로 실행

```bash
uvicorn main:app --host 0.0.0.0 --port 6000
```

### 방법 2: Python으로 직접 실행

```bash
python main.py
```

### 서버 시작 로그 예시

```
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
✅ Kanana Embedding Server is running on port 6000
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:6000
```

## API 사용법

### 1. 헬스 체크

서버가 정상적으로 실행 중인지 확인합니다.

```bash
curl http://localhost:6000/
```

**응답:**
```json
{
  "status": "ok",
  "message": "Kanana Embedding Server is running"
}
```

### 2. 임베딩 생성

텍스트 배열을 입력받아 L2 정규화된 임베딩 벡터를 반환합니다.

**요청:**
```bash
curl -X POST http://localhost:6000/embed \
  -H "Content-Type: application/json" \
  -d '["아늑한 카페", "분위기 좋은 음악"]'
```

**응답:**
```json
{
  "embeddings": [
    [-0.0149, 0.0065, 0.0007, -0.0094, ...],
    [0.0123, -0.0045, 0.0089, 0.0021, ...]
  ]
}
```

임베딩 벡터는 L2 정규화되어 있어 코사인 유사도 계산에 바로 사용할 수 있습니다.

### 3. 서버 상태 확인

모델 로드 상태를 포함한 서버 상태를 확인합니다.

```bash
curl http://localhost:6000/health
```

**응답:**
```json
{
  "status": "healthy",
  "model_status": "loaded"
}
```

`model_status`는 `"not loaded"` 또는 `"loaded"` 값을 가집니다.

## Python에서 사용하기

### 기본 사용법

```python
import requests
import numpy as np

# 임베딩 생성
texts = ["아늑한 카페", "분위기 좋은 음악", "맛있는 음식"]

response = requests.post(
    "http://localhost:6000/embed",
    json=texts
)

embeddings = response.json()["embeddings"]
embeddings_array = np.array(embeddings)

print(f"임베딩 차원: {embeddings_array.shape}")
# 출력: 임베딩 차원: (3, 2048)
```

### 유사도 계산 예시

```python
import numpy as np
import requests

def get_embeddings(texts):
    """텍스트 리스트의 임베딩을 가져옵니다."""
    response = requests.post(
        "http://localhost:6000/embed",
        json=texts
    )
    return np.array(response.json()["embeddings"])

# 쿼리와 문서들
query = "분위기 좋은 카페 추천해줘"
documents = [
    "아늑한 분위기의 카페입니다",
    "맛있는 파스타 레스토랑",
    "조용하고 편안한 카페"
]

# 임베딩 생성
query_embedding = get_embeddings([query])[0]
doc_embeddings = get_embeddings(documents)

# 코사인 유사도 계산 (L2 정규화되어 있으므로 내적만으로 계산)
similarities = np.dot(doc_embeddings, query_embedding)

# 결과 출력
for doc, score in zip(documents, similarities):
    print(f"유사도: {score:.4f} - {doc}")
```

출력 예시:
```
유사도: 0.8523 - 아늑한 분위기의 카페입니다
유사도: 0.8234 - 조용하고 편안한 카페
유사도: 0.6721 - 맛있는 파스타 레스토랑
```

## 에러 처리

### 400 Bad Request
빈 배열을 전송한 경우:
```json
{
  "detail": "Empty text array"
}
```

### 500 Internal Server Error
임베딩 생성 실패 시:
```json
{
  "detail": "embedding failed"
}
```

서버 로그에서 상세한 에러 정보를 확인할 수 있습니다.

## 성능 및 최적화

### 첫 요청 시 모델 로딩

- 첫 요청 시 모델이 자동으로 다운로드 및 로드됩니다 (약 5-10초 소요)
- 모델은 메모리에 캐시되어 이후 요청은 즉시 처리됩니다

### 로그 예시

```
2025-10-21 16:51:06,829 - INFO - Loading Kanana model...
2025-10-21 16:51:13,394 - INFO - Kanana model loaded successfully
2025-10-21 16:51:16,360 - INFO - Successfully embedded 2 texts
```

### 배치 처리

여러 텍스트를 한 번에 처리하면 효율적입니다:

```python
# 좋은 예: 배치 처리
texts = ["텍스트1", "텍스트2", "텍스트3", ...]
embeddings = get_embeddings(texts)

# 피해야 할 예: 개별 처리
for text in texts:
    embedding = get_embeddings([text])  # 비효율적
```

## 모델 정보

### Kanana-Nano-2.1B-Embedding

- **개발**: Kakao Corp
- **모델 크기**: 2.1B 파라미터
- **임베딩 차원**: 2048
- **특징**: 한국어와 영어에 최적화된 양방향 임베딩 모델
- **정규화**: L2 normalization 적용
- **Hugging Face**: [kakaocorp/kanana-nano-2.1b-embedding](https://huggingface.co/kakaocorp/kanana-nano-2.1b-embedding)

### 모델 라이선스

모델 사용 전 [Hugging Face 모델 페이지](https://huggingface.co/kakaocorp/kanana-nano-2.1b-embedding)에서 라이선스를 확인하세요.

## 프로젝트 구조

```
MoheEmbedding/
├── main.py              # FastAPI 애플리케이션
├── requirements.txt     # Python 의존성
├── README.md           # 프로젝트 문서
└── venv/               # 가상환경 (git에서 제외)
```

## 개발 정보

### 주요 코드 구조

**main.py:main.py:1-50**
- FastAPI 애플리케이션 설정
- CORS 미들웨어 설정
- 모델 lazy loading

**main.py:62-103**
- `/embed` 엔드포인트: 임베딩 생성
- L2 정규화 적용
- 배치 처리 지원

## 문제 해결

### Python 버전 문제

Python 3.9 이상을 사용하세요. Python 3.14는 일부 패키지 호환성 문제가 있을 수 있습니다:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 메모리 부족

모델이 약 4-5GB의 RAM을 사용합니다. 메모리가 부족한 경우:
- 다른 애플리케이션을 종료하세요
- 배치 크기를 줄이세요

### 포트 충돌

6000번 포트가 이미 사용 중인 경우 다른 포트를 사용할 수 있습니다:

```bash
# 다른 포트로 실행 (예: 8001)
uvicorn main:app --host 0.0.0.0 --port 8001
```

또는 사용 중인 포트를 확인하고 종료:

```bash
# 포트를 사용 중인 프로세스 확인
lsof -i :6000

# 프로세스 종료 (PID는 위 명령에서 확인)
kill -9 <PID>
```

## 라이선스

이 프로젝트는 MIT 라이선스를 따릅니다. 단, 사용되는 Kanana 모델은 별도의 라이선스가 적용됩니다.

## 기여

버그 리포트나 기능 제안은 이슈를 통해 제출해주세요.

## 참고 자료

- [Kakao Kanana 모델](https://huggingface.co/kakaocorp/kanana-nano-2.1b-embedding)
- [FastAPI 문서](https://fastapi.tiangolo.com/)
- [Transformers 문서](https://huggingface.co/docs/transformers/)
