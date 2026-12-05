from types import SimpleNamespace

import pytest
import yaml
from conftest import load_config, run_cli
from fastapi.testclient import TestClient

from src.api.app import API_VERSION, app

# What MoodNote-Backend posts to /predict/diary, and the fields it reads back.
BACKEND_DIARY_REQUEST = {
    "text": "Hôm nay tôi rất buồn. Nhưng tối về nhà thấy gia đình, tôi lại vui hơn.",
    "allow_training": True,
    "input_method": "TEXT",
    "word_count": 17,
    "entry_date": "2026-10-05",
    "tags": [{"name": "gia đình", "type": "LIFE"}],
}
BACKEND_DIARY_FIELDS = {
    "overall_emotion",
    "overall_confidence",
    "overall_sentiment",
    "overall_intensity",
    "emotion_distribution",
    "keywords",
    "sentence_count",
}


@pytest.fixture
def client(predictor, monkeypatch):
    # A bare TestClient does not run the lifespan, so no real model is loaded.
    monkeypatch.setattr(app.state, "predictor", predictor, raising=False)
    return TestClient(app)


@pytest.fixture
def client_without_model(monkeypatch):
    monkeypatch.setattr(app.state, "predictor", None, raising=False)
    return TestClient(app)


def test_root_reports_version(client):
    body = client.get("/").json()
    assert body["success"] is True
    assert body["data"]["version"] == API_VERSION


def test_health_reports_loaded_model(client):
    data = client.get("/health").json()["data"]
    assert data == {"status": "healthy", "model_loaded": True, "device": "cpu"}


def test_health_reports_degraded_without_model(client_without_model):
    data = client_without_model.get("/health").json()["data"]
    assert data == {"status": "degraded", "model_loaded": False, "device": "unknown"}


def test_model_info(client):
    data = client.get("/model/info").json()["data"]
    assert data["model_path"] == "models/fake"
    assert data["emotion_labels"]["6"] == "Other"


def test_predict_response_shape(client):
    response = client.post("/predict", json={"text": "Hôm nay tôi rất vui"})
    assert response.status_code == 200
    data = response.json()["data"]
    assert set(data) == {
        "text",
        "emotion",
        "confidence",
        "probabilities",
        "sentiment_score",
        "intensity",
        "keywords",
    }
    assert data["emotion"] == "Enjoyment"


def test_predict_without_model_is_503(client_without_model):
    response = client_without_model.post("/predict", json={"text": "xin chào"})
    assert response.status_code == 503
    assert response.json() == {"success": False, "message": "Model not loaded"}


def test_predict_rejects_empty_text(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_batch_predict(client):
    response = client.post("/predict/batch", json={"texts": ["vui quá đi", "buồn quá đi"]})
    data = response.json()["data"]
    assert data["count"] == 2
    assert [p["emotion"] for p in data["predictions"]] == ["Enjoyment", "Sadness"]


def test_diary_accepts_the_backend_request(client):
    response = client.post("/predict/diary", json=BACKEND_DIARY_REQUEST)
    assert response.status_code == 200
    data = response.json()["data"]
    assert set(data) >= BACKEND_DIARY_FIELDS
    assert [s["index"] for s in data["sentences"]] == [0, 1]


def test_diary_of_only_whitespace_is_422(client):
    response = client.post("/predict/diary", json={"text": "  \n  "})
    assert response.status_code == 422
    assert response.json()["success"] is False


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/predict", {}),
        ("/predict", {"text": None}),
        ("/predict/batch", {"texts": []}),
        ("/predict/diary", {"text": "vui", "keyword_count": 2}),
        ("/predict/diary", {"text": "vui", "keyword_count": 11}),
    ],
)
def test_invalid_bodies_are_422_in_fastapi_format(client, path, body):
    # The spec keeps FastAPI's validation format for these; they are the only errors without
    # the envelope.
    response = client.post(path, json=body)
    assert response.status_code == 422
    assert set(response.json()) == {"detail"}


def test_unknown_route_gets_the_error_envelope(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.json() == {"success": False, "message": "Not Found"}


def test_blank_texts_are_predicted_not_rejected(client):
    # The spec only asks for at least one character.
    single = client.post("/predict", json={"text": "   "})
    batch = client.post("/predict/batch", json={"texts": ["", "vui"]})
    assert single.status_code == batch.status_code == 200
    assert single.json()["data"]["keywords"] == []
    assert batch.json()["data"]["count"] == 2


@pytest.mark.parametrize(("extra", "count"), [({}, 10), ({"keyword_count": 3}, 3)])
def test_diary_keyword_count_reaches_the_extractor(client, predictor, monkeypatch, extra, count):
    counts = []
    monkeypatch.setattr(
        predictor.keyword_extractor, "extract", lambda text, n: counts.append(n) or []
    )
    client.post("/predict/diary", json={"text": "Vui quá. Buồn quá.", **extra})
    assert counts == [count]


@pytest.mark.parametrize(("reload", "workers"), [(True, 1), (False, 3)])
def test_cli_serves_the_app_with_the_api_config(tmp_path, monkeypatch, reload, workers):
    config = load_config("api_config.yaml")
    config["api"] |= {"reload": reload, "workers": 3}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "api_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append((app, kwargs)))

    run_cli(monkeypatch, "src.api.app")

    server = {"host": config["api"]["host"], "port": config["api"]["port"], "reload": reload}
    assert calls == [("src.api.app:app", server | {"workers": workers})]


@pytest.mark.parametrize(
    ("method", "path", "body", "message"),
    [
        ("predict", "/predict", {"text": "vui"}, "Prediction failed: boom"),
        ("predict_batch", "/predict/batch", {"texts": ["vui"]}, "Batch prediction failed: boom"),
        ("predict_diary", "/predict/diary", {"text": "vui"}, "Phân tích thất bại: boom"),
    ],
)
def test_prediction_errors_are_500(client, predictor, monkeypatch, method, path, body, message):
    def fail(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(predictor, method, fail)
    response = client.post(path, json=body)
    assert response.status_code == 500
    assert response.json() == {"success": False, "message": message}


@pytest.fixture
def start(monkeypatch):
    """
    A TestClient that runs the real lifespan with EmotionPredictor.from_config replaced; use it
    as a context manager. setup_logger is skipped (it would write under logs/) and app.state
    is restored afterwards.
    """
    monkeypatch.setattr("src.api.app.setup_logger", lambda: None)
    monkeypatch.setattr(app.state, "predictor", None, raising=False)

    def client(from_config):
        monkeypatch.setattr(
            "src.api.app.EmotionPredictor", SimpleNamespace(from_config=from_config)
        )
        return TestClient(app)

    return client


def test_startup_loads_the_model(start, predictor):
    with start(lambda api, model_cfg: predictor) as client:
        assert client.get("/health").json()["data"]["status"] == "healthy"
        assert client.post("/predict", json={"text": "vui quá"}).status_code == 200


def test_startup_failure_leaves_the_api_degraded(start):
    def from_config(api, model_cfg):
        raise OSError("models/config.json not found")

    with start(from_config) as client:
        assert client.get("/health").json()["data"]["status"] == "degraded"
        assert client.post("/predict", json={"text": "vui quá"}).status_code == 503
