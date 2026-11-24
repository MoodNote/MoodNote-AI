"""
FastAPI service for Vietnamese emotion analysis. Run with `python -m src.api.app`.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..inference.predictor import EmotionPredictor
from ..utils.config_schema import APIConfig, ModelConfig
from ..utils.emotion_constants import DEFAULT_EMOTION_LABELS
from ..utils.logger import get_logger, setup_logger
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    DiaryAnalysisRequest,
    DiaryAnalysisResponse,
    Envelope,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

API_VERSION = "1.1.0"
API_CONFIG = "configs/api_config.yaml"
MODEL_CONFIG = "configs/model_config.yaml"

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the model at startup. If that fails the API still starts, degraded."""
    setup_logger()
    app.state.predictor = None
    try:
        app.state.predictor = EmotionPredictor.from_config(
            APIConfig.from_yaml(API_CONFIG), ModelConfig.from_yaml(MODEL_CONFIG)
        )
    except Exception:
        logger.exception("Failed to load the model; the API runs degraded, predictions return 503")
    yield


app = FastAPI(
    title="MoodNote AI - Emotion Classification API",
    description="Vietnamese emotion classification API using PhoBERT",
    version=API_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Errors get the response envelope too, without data."""
    return JSONResponse(
        status_code=exc.status_code, content={"success": False, "message": exc.detail}
    )


def _ok(data: Any, message: str = "OK") -> dict[str, Any]:
    """Wrap a payload in the success envelope."""
    return {"success": True, "message": message, "data": data}


def _predictor(request: Request) -> EmotionPredictor:
    """The loaded predictor, or 503 if the model is not loaded."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


# Endpoints are plain `def`: FastAPI runs them in a thread pool, so inference does not block
# the event loop (and /health) while it runs.


@app.get("/", tags=["General"], response_model=Envelope[dict[str, str]])
def root() -> dict[str, Any]:
    """Root endpoint"""
    return _ok({"version": API_VERSION, "docs": "/docs"}, "Welcome to MoodNote AI API")


@app.get("/health", tags=["General"], response_model=Envelope[HealthResponse])
def health(request: Request) -> dict[str, Any]:
    """Health check: degraded while the model is not loaded."""
    predictor = getattr(request.app.state, "predictor", None)
    loaded = predictor is not None
    return _ok(
        {
            "status": "healthy" if loaded else "degraded",
            "model_loaded": loaded,
            "device": predictor.device if loaded else "unknown",
        }
    )


@app.get("/model/info", tags=["Model"], response_model=Envelope[ModelInfoResponse])
def model_info(request: Request) -> dict[str, Any]:
    """Information about the loaded model"""
    predictor = _predictor(request)
    return _ok(
        {
            "model_name": "PhoBERT",
            "model_path": predictor.model_path,
            "num_labels": len(DEFAULT_EMOTION_LABELS),
            "emotion_labels": DEFAULT_EMOTION_LABELS,
            "device": predictor.device,
        }
    )


@app.post("/predict", tags=["Prediction"], response_model=Envelope[PredictionResponse])
def predict(body: PredictionRequest, request: Request) -> dict[str, Any]:
    """Predict the emotion, scores and keywords of a single text."""
    predictor = _predictor(request)
    try:
        result = predictor.predict(body.text)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from e
    return _ok(result, "Prediction successful")


@app.post("/predict/batch", tags=["Prediction"], response_model=Envelope[BatchPredictionResponse])
def predict_batch(body: BatchPredictionRequest, request: Request) -> dict[str, Any]:
    """Predict several texts, each exactly like POST /predict."""
    predictor = _predictor(request)
    try:
        predictions = predictor.predict_batch(body.texts)
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}") from e
    return _ok(
        {"predictions": predictions, "count": len(predictions)}, "Batch prediction successful"
    )


@app.post("/predict/diary", tags=["Prediction"], response_model=Envelope[DiaryAnalysisResponse])
def predict_diary(body: DiaryAnalysisRequest, request: Request) -> dict[str, Any]:
    """
    Phân tích cảm xúc cho toàn bộ đoạn nhật ký: tách câu, phân loại từng câu, rồi tổng hợp
    kết quả chung cho cả đoạn kèm kết quả từng câu.
    """
    predictor = _predictor(request)
    try:
        result = predictor.predict_diary(body.text, body.keyword_count)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.exception("Diary analysis failed")
        raise HTTPException(status_code=500, detail=f"Phân tích thất bại: {e}") from e
    return _ok(result, "Phân tích nhật ký thành công")


if __name__ == "__main__":
    server = APIConfig.from_yaml(API_CONFIG).api
    uvicorn.run(
        "src.api.app:app",
        host=server.host,
        port=server.port,
        reload=server.reload,
        workers=1 if server.reload else server.workers,  # uvicorn reloads a single worker only
    )
