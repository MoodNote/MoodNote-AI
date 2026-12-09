"""
The model the API serves reproduces the VSMEC test predictions recorded for its ablation run.

That pins it to the evaluated run (another run of the same scenario disagrees on ~10% of the test
set) and checks that serving preprocesses text exactly as training did. It needs the downloaded
model and the raw VSMEC test set, so it is skipped where they are missing (CI).
"""

import numpy as np
import pandas as pd
import pytest
from conftest import CONFIG_DIR

from src.inference.predictor import EmotionPredictor
from src.utils.config_schema import APIConfig, ModelConfig
from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import read_json

ROOT = CONFIG_DIR.parent
API = APIConfig.from_yaml(CONFIG_DIR / "api_config.yaml")
RAW_TEST = ROOT / "data" / "real" / "raw" / "test.csv"
RUN_RECORD = ROOT / "reports" / "ablation" / "combined_seed42.json"


@pytest.mark.skipif(
    not (ROOT / API.model.path / "config.json").is_file() or not RAW_TEST.is_file(),
    reason="served model or raw VSMEC test set not downloaded",
)
def test_served_model_reproduces_its_run(monkeypatch):
    monkeypatch.chdir(ROOT)  # api_config paths are relative to the repo root
    predictor = EmotionPredictor.from_config(
        API, ModelConfig.from_yaml(CONFIG_DIR / "model_config.yaml")
    )
    texts = pd.read_csv(RAW_TEST)["Sentence"].tolist()
    served = [LABEL2ID[r["emotion"]] for r in predictor.predict_batch(texts)]
    expected = read_json(RUN_RECORD)["test"]["predictions"]
    # The run was scored in fp16 on Colab and serving runs in fp32, which may flip a borderline
    # prediction or two; a different model would flip far more.
    assert np.mean(np.array(served) == np.array(expected)) >= 0.99
