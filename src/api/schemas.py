"""
Request and response bodies of the API.
"""

from pydantic import BaseModel, ConfigDict, Field


class Envelope[T](BaseModel):
    """Wrapper of every successful response."""

    success: bool
    message: str
    data: T


class PredictionRequest(BaseModel):
    """Single prediction request"""

    text: str = Field(..., description="Vietnamese text to analyze", min_length=1)

    model_config = ConfigDict(
        json_schema_extra={"example": {"text": "Hôm nay tôi rất vui và hạnh phúc"}}
    )


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""

    texts: list[str] = Field(..., description="List of Vietnamese texts to analyze", min_length=1)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "texts": ["Hôm nay tôi rất vui", "Tôi cảm thấy buồn", "Điều này khiến tôi tức giận"]
            }
        }
    )


class DiaryAnalysisRequest(BaseModel):
    """
    Yêu cầu phân tích đoạn nhật ký.

    Các field khác Backend gửi kèm (allow_training, input_method, word_count, entry_date, tags)
    được nhận và bỏ qua.
    """

    text: str = Field(..., description="Đoạn nhật ký tiếng Việt cần phân tích", min_length=1)
    keyword_count: int = Field(default=10, ge=3, le=10, description="Số từ khóa trích xuất (3-10)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "text": "Hôm nay tôi rất mệt mỏi. Công việc quá nhiều khiến tôi căng thẳng. Nhưng tối về nhà thấy gia đình, tôi lại vui hơn.",
                "keyword_count": 5,
            }
        }
    )


class PredictionResponse(BaseModel):
    """Prediction of one text"""

    text: str
    emotion: str
    confidence: float
    probabilities: dict[str, float]
    sentiment_score: float
    intensity: float
    keywords: list[str]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""

    predictions: list[PredictionResponse]
    count: int


class SentencePrediction(BaseModel):
    """Kết quả phân tích từng câu trong đoạn nhật ký"""

    index: int
    text: str
    emotion: str
    confidence: float
    sentiment_score: float
    intensity: float
    probabilities: dict[str, float]


class DiaryAnalysisResponse(BaseModel):
    """Kết quả phân tích toàn bộ đoạn nhật ký"""

    overall_emotion: str
    overall_confidence: float
    overall_sentiment: float
    overall_intensity: float
    emotion_distribution: dict[str, float]
    keywords: list[str]
    sentence_count: int
    sentences: list[SentencePrediction]


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    model_loaded: bool
    device: str


class ModelInfoResponse(BaseModel):
    """Model information response"""

    model_name: str
    model_path: str
    num_labels: int
    emotion_labels: dict[int, str]
    device: str
