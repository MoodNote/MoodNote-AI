"""Shared fixtures and fake-data builders."""

import runpy
import string
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import (
    BatchEncoding,
    PhobertTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
)

from src.data.ablation import SYNTHETIC_TEST_FILE
from src.inference.predictor import EmotionPredictor
from src.utils.config_schema import ModelConfig, TrainingConfig, load_validated_configs
from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import write_jsonl

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(name: str) -> dict[str, Any]:
    """The repo's real configs/<name> as a dict."""
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


def run_cli(monkeypatch: pytest.MonkeyPatch, module: str, *args: str) -> None:
    """
    Run `python -m <module> <args>` in this process, skipping setup_logger (it writes logs/).

    runpy executes the module afresh, so only what it imports from other modules can be
    monkeypatched; its own functions run for real.
    """
    monkeypatch.setattr("src.utils.logger.setup_logger", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", [module, *args])
    with warnings.catch_warnings():
        # runpy warns that the tests already imported the module it is about to re-run.
        warnings.filterwarnings("ignore", ".*found in sys.modules", RuntimeWarning)
        runpy.run_module(module, run_name="__main__")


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


SELF_HARM_CORPORA = {
    "vsmec": ("Sentence", ["đói muốn chết mà quán đóng cửa", "hôm nay đi học vui lắm luôn"]),
    "vihsd": ("free_text", ["mày đi chết đi đồ tồi", "bài hát này hay quá trời"]),
    "victsd": ("Comment", ["đọc tin vụ tự tử mà buồn ghê", "giá xăng lại tăng nữa rồi"]),
}


@pytest.fixture
def self_harm_config(tmp_path: Path) -> Path:
    """
    configs/self_harm_config.yaml over tiny corpora in tmp_path (each: one death-related text,
    nine plain ones of 5+ words, one blank), data under tmp_path/self_harm, test sizes 1 per
    group and 1 real text per corpus.
    """
    corpora = {}
    for name, (column, (death, plain)) in SELF_HARM_CORPORA.items():
        path = tmp_path / f"{name}.csv"
        texts = [death, *(f"{plain} lần {i}" for i in range(9)), ""]
        pd.DataFrame({column: texts}).to_csv(path, index=False)
        corpora[name] = {"files": [str(path)], "column": column}
    config = load_config("self_harm_config.yaml")
    config |= {"data_dir": str(tmp_path / "self_harm"), "corpora": corpora}
    config["test"] |= {"real_count": 3, "edited_per_group": 1, "synthetic_per_group": 1}
    path = tmp_path / "self_harm_config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


class FakeLLM:
    """LLM client: replies `reply(messages)` (default "out <n>"), records every batch."""

    def __init__(self, reply: Callable[[list[dict[str, str]]], str] | None = None) -> None:
        self.reply = reply or (lambda messages: f"out {len(self.calls)}")
        self.calls: list[dict[str, Any]] = []

    def generate(self, batch_messages: list, **kwargs: Any) -> list[tuple[str, bool]]:
        self.calls.append({"batch": batch_messages, **kwargs})
        return [(self.reply(messages), False) for messages in batch_messages]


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


FAKE_LABEL_KEYWORDS = {"vui": LABEL2ID["Enjoyment"], "buồn": LABEL2ID["Sadness"]}


class FakeTokenizer:
    """Encodes each text as the id of the first FAKE_LABEL_KEYWORDS word in it, Other if none."""

    def __call__(self, texts: list[str], **kwargs: Any) -> BatchEncoding:
        ids = [
            next(
                (i for word, i in FAKE_LABEL_KEYWORDS.items() if word in text.lower()),
                LABEL2ID["Other"],
            )
            for text in texts
        ]
        return BatchEncoding({"input_ids": torch.tensor(ids).unsqueeze(1)})


class FakeModel(torch.nn.Module):
    """Logit 3 for the label FakeTokenizer encoded, 0 for the others; records each batch size."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        self.batch_sizes.append(len(input_ids))
        return SimpleNamespace(logits=F.one_hot(input_ids[:, 0], len(LABEL2ID)).float() * 3)


@pytest.fixture
def predictor() -> EmotionPredictor:
    """EmotionPredictor over FakeModel + FakeTokenizer, at most 2 texts per forward pass."""
    return EmotionPredictor(
        FakeModel(),
        FakeTokenizer(),
        ModelConfig.model_validate(load_config("model_config.yaml")),
        device="cpu",
        max_batch_size=2,
        model_path="models/fake",
    )


def tiny_model(
    vocab_size: int = 20, max_position_embeddings: int = 16
) -> RobertaForSequenceClassification:
    """A randomly initialised RoBERTa classifier small enough to build instantly; nothing downloaded."""
    config = RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=max_position_embeddings,
        num_labels=7,
    )
    return RobertaForSequenceClassification(config)


@pytest.fixture
def tiny_phobert(tmp_path: Path) -> Path:
    """
    A PhoBERT-shaped checkpoint in tmp_path/phobert: the real PhobertTokenizer class over a
    letters-only vocabulary (no BPE merges, so every word splits into letters) and a tiny_model
    with PhoBERT's 258 positions, enough for max_seq_length 256.
    """
    vocab, merges = tmp_path / "vocab.txt", tmp_path / "bpe.codes"
    vocab.write_text("".join(f"{c} 1\n{c}@@ 1\n" for c in string.ascii_lowercase), encoding="utf-8")
    merges.write_text("", encoding="utf-8")
    tokenizer = PhobertTokenizer(str(vocab), str(merges))
    path = tmp_path / "phobert"
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    tiny_model(len(tokenizer), max_position_embeddings=258).save_pretrained(path)
    return path


@pytest.fixture
def tiny_run(
    tmp_path: Path,
    write_config: Callable[..., Path],
    tiny_phobert: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ModelConfig, TrainingConfig]:
    """
    Configs for a real 2-epoch training run of tiny_phobert on 14-row CSVs (every label twice, two
    lengths) standing in for every ablation split and the test set. The working directory moves to
    tmp_path, where the runners' relative models/ paths then land.
    """
    data_dir = tmp_path / "ablation"
    frame = pd.DataFrame(
        [
            {"text": f"hôm_nay {name.lower()}" + " lắm" * repeat, "label": label}
            for repeat in (0, 3)
            for name, label in LABEL2ID.items()
        ]
    )
    for scenario in ("real_only", "synthetic_only", "combined"):
        (data_dir / scenario).mkdir(parents=True)
        for split in ("train", "validation"):
            frame.to_csv(data_dir / scenario / f"{split}.csv", index=False)
    frame.to_csv(data_dir / SYNTHETIC_TEST_FILE, index=False)
    frame.to_csv(tmp_path / "test.csv", index=False)

    write_config("model_config.yaml", model={"name": str(tiny_phobert)})
    write_config("api_config.yaml")
    write_config(
        "training_config.yaml",
        training={
            "num_epochs": 2,
            "batch_size": 4,
            "gradient_accumulation_steps": 1,
            "fp16": False,
            # Big enough that training visibly moves the probabilities away from the initial ones.
            "learning_rate": 0.01,
        },
        logging={"log_steps": 1},
        wandb={"enabled": False},
        ablation={"ablation_dir": str(data_dir), "test_path": str(tmp_path / "test.csv")},
    )
    monkeypatch.chdir(tmp_path)
    model_cfg, training_cfg, _ = load_validated_configs(tmp_path)
    return model_cfg, training_cfg
