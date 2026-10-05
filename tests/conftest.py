"""Shared fixtures and fake-data builders."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import write_jsonl

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(name: str) -> dict[str, Any]:
    """The repo's real configs/<name> as a dict."""
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


@pytest.fixture
def write_config(tmp_path: Path) -> Callable[..., Path]:
    """
    Copy configs/<name> to tmp_path with some top-level blocks updated, e.g.
    write_config("training_config.yaml", ablation={"real_dir": "..."}).
    """

    def write(name: str, **blocks: dict[str, Any]) -> Path:
        config = load_config(name)
        for block, values in blocks.items():
            config[block].update(values)
        path = tmp_path / name
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        return path

    return write


def make_pool(per_label: int = 10) -> pd.DataFrame:
    """A filtered pool: `per_label` rows per label, generators alternating."""
    rows = []
    for label in LABEL2ID:
        for i in range(per_label):
            model = ("llama", "qwen")[i % 2]
            rows.append(
                {
                    "id": f"{model}-{label}-{i:04d}",
                    "text": f"Nhật ký số {i} của nhãn {label}.",
                    "label": label,
                    "model": model,
                    "model_id": f"org/{model}",
                    "van_phong": "nghiêm túc, trầm tư",
                    "do_dai": "ngắn (2-3 câu, khoảng 30-60 chữ)",
                    "ngu_canh": "gia đình",
                }
            )
    return pd.DataFrame(rows)


def write_pool(data_dir: Path, pool: pd.DataFrame) -> None:
    """Write `pool` where the QA steps read it: <data_dir>/filtered/pool.jsonl."""
    (data_dir / "filtered").mkdir(parents=True, exist_ok=True)
    write_jsonl(data_dir / "filtered" / "pool.jsonl", pool.to_dict("records"))
