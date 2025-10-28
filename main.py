#!/usr/bin/env python3
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModel
from typing import List, Optional
from pydantic import BaseModel
from contextlib import asynccontextmanager
import logging
import sys
import torch.nn.functional as F

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# 전역 모델 변수 (lazy initialization)
model: Optional[AutoModel] = None

def load_model():
    """모델을 로드하는 함수 (lazy initialization)"""
    global model
    if model is None:
        try:
            logger.info("Loading Kanana model...")

            # Kanana 모델 로드
            model = AutoModel.from_pretrained(
                "kakaocorp/kanana-nano-2.1b-embedding",
                trust_remote_code=True
            ).to("cpu")

            logger.info("Kanana model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    return model

@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작 및 종료 시 실행"""
    # Startup
    logger.info("✅ Kanana Embedding Server is running on port 6000")
    yield
    # Shutdown (필요시 정리 코드 추가)
    logger.info("Shutting down...")

# FastAPI 앱 생성
app = FastAPI(title="Kanana Embedding Server", lifespan=lifespan)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """헬스 체크 엔드포인트"""
    return {"status": "ok", "message": "Kanana Embedding Server is running"}

@app.post("/embed")
async def embed(texts: List[str]):
    """
    텍스트 배열을 받아서 임베딩 벡터를 반환하는 엔드포인트

    Args:
        texts: 임베딩할 텍스트 배열

    Returns:
        embeddings: 각 텍스트에 대한 임베딩 벡터 배열
    """
    try:
        # 빈 배열 체크
        if not texts:
            raise HTTPException(status_code=400, detail="Empty text array")

        # 모델 로드 (lazy initialization)
        embedding_model = load_model()

        # 임베딩 생성 (Kanana 모델의 encode 메소드 사용)
        # instruction="" 는 일반 텍스트 임베딩을 의미
        embeddings = embedding_model.encode(
            texts,
            instruction="",
            max_length=512
        )

        # L2 정규화
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # tensor를 리스트로 변환
        embeddings_list = embeddings.cpu().tolist()

        logger.info(f"Successfully embedded {len(texts)} texts")

        return {"embeddings": embeddings_list}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Embedding failed: {str(e)}")
        raise HTTPException(status_code=500, detail="embedding failed")

@app.get("/health")
async def health():
    """서버 상태 확인"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6000)
