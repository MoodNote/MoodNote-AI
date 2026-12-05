import pandas as pd
import pytest
from conftest import CONFIG_DIR, run_cli

from src.data.ablation import SYNTHETIC_TEST_FILE, build_ablation_datasets, split_synthetic
from src.utils.config_schema import SplitRatios
from src.utils.emotion_constants import LABEL2ID

DATAGEN_CONFIG = CONFIG_DIR / "datagen_config.yaml"
RATIOS = SplitRatios(train=0.7, validation=0.15, test=0.15)
PER_STRATUM = 20


def _synthetic() -> pd.DataFrame:
    """20 rows per (label, model) stratum; like the real pool, only qwen writes Disgust."""
    rows = [
        {"id": f"{model}-{label}-{i:04d}", "model": model, "label": label}
        for label in LABEL2ID
        for model in ("llama", "qwen")
        if not (model == "llama" and label == "Disgust")
        for i in range(PER_STRATUM)
    ]
    return pd.DataFrame(rows)


def test_split_synthetic_ratios_and_strata():
    synthetic = _synthetic()
    split = split_synthetic(synthetic, RATIOS, seed=42)

    assert split.index.equals(synthetic.index)
    assert split.value_counts().to_dict() == {"train": 182, "validation": 39, "test": 39}
    per_stratum = split.groupby([synthetic["label"], synthetic["model"]]).value_counts()
    assert per_stratum.unstack().notna().all().all()  # every stratum lands in every split


def test_split_synthetic_is_seeded():
    synthetic = _synthetic()
    assert split_synthetic(synthetic, RATIOS, 42).equals(split_synthetic(synthetic, RATIOS, 42))
    assert not split_synthetic(synthetic, RATIOS, 42).equals(split_synthetic(synthetic, RATIOS, 7))


@pytest.fixture
def ablation_paths(tmp_path, write_config):
    """Fake real/synthetic data and a training config pointing at it."""
    real_dir, synthetic_dir = tmp_path / "real", tmp_path / "synthetic"
    real_dir.mkdir()
    synthetic_dir.mkdir()
    for split in ("train", "validation"):
        pd.DataFrame(
            {"text": [f"real {split} {i}" for i in range(7)], "label": list(range(7))}
        ).to_csv(real_dir / f"{split}.csv", index=False)

    accepted = _synthetic()
    accepted.to_csv(synthetic_dir / "accepted.csv", index=False)
    pd.DataFrame(
        {"text": "syn " + accepted["id"], "label": accepted["label"].map(LABEL2ID)}
    ).to_csv(synthetic_dir / "processed.csv", index=False)

    config = write_config(
        "training_config.yaml",
        ablation={
            "real_dir": str(real_dir),
            "synthetic_dir": str(synthetic_dir),
            "ablation_dir": str(tmp_path / "ablation"),
        },
    )
    return config, synthetic_dir, tmp_path / "ablation"


def test_build_ablation_datasets(ablation_paths):
    config, synthetic_dir, out_dir = ablation_paths
    build_ablation_datasets(str(config), str(DATAGEN_CONFIG))

    def read(scenario, split):
        return pd.read_csv(out_dir / scenario / f"{split}.csv")

    real_train, syn_train = read("real_only", "train"), read("synthetic_only", "train")
    assert real_train["text"].str.startswith("real").all()
    assert syn_train["text"].str.startswith("syn").all()
    assert len(syn_train) == 182
    for split in ("train", "validation"):
        combined, real, syn = (read(s, split) for s in ("combined", "real_only", "synthetic_only"))
        assert sorted(combined["text"]) == sorted([*real["text"], *syn["text"]])
    assert len(pd.read_csv(out_dir / SYNTHETIC_TEST_FILE)) == 39
    assert (synthetic_dir / "split.csv").exists()


def test_existing_split_is_reused(ablation_paths):
    config, synthetic_dir, out_dir = ablation_paths
    split = pd.DataFrame({"id": _synthetic()["id"], "split": "validation"})
    split.loc[:9, "split"] = "train"
    split.to_csv(synthetic_dir / "split.csv", index=False)

    build_ablation_datasets(str(config), str(DATAGEN_CONFIG))
    assert len(pd.read_csv(out_dir / "synthetic_only" / "train.csv")) == 10


def test_stale_split_is_rejected(ablation_paths):
    config, synthetic_dir, _ = ablation_paths
    pd.DataFrame({"id": ["other-id"], "split": ["train"]}).to_csv(
        synthetic_dir / "split.csv", index=False
    )
    with pytest.raises(ValueError, match="does not cover exactly"):
        build_ablation_datasets(str(config), str(DATAGEN_CONFIG))


def test_misaligned_accepted_and_processed_is_rejected(ablation_paths):
    config, synthetic_dir, _ = ablation_paths
    processed = pd.read_csv(synthetic_dir / "processed.csv")
    processed.iloc[::-1].to_csv(synthetic_dir / "processed.csv", index=False)
    with pytest.raises(ValueError, match="not row-aligned"):
        build_ablation_datasets(str(config), str(DATAGEN_CONFIG))


def test_cli_builds_the_datasets(ablation_paths, monkeypatch):
    config, _, out_dir = ablation_paths

    run_cli(
        monkeypatch,
        "src.data.ablation",
        *("--training-config", str(config), "--datagen-config", str(DATAGEN_CONFIG)),
    )

    for scenario in ("real_only", "synthetic_only", "combined"):
        assert (out_dir / scenario / "train.csv").exists()
    assert (out_dir / SYNTHETIC_TEST_FILE).exists()
