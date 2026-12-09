from types import SimpleNamespace

import pandas as pd
from conftest import run_cli

from src.data.real.download_vsmec import SPLITS, VSMEC_REPO, VSMEC_REVISION, download_vsmec


def test_download_vsmec_saves_each_split_of_the_pinned_revision(tmp_path, monkeypatch):
    loads = []

    def load_dataset(repo, revision):
        loads.append((repo, revision))
        return {
            split: SimpleNamespace(
                to_pandas=lambda split=split: pd.DataFrame(
                    {"Sentence": [f"câu {split}"], "Emotion": ["Enjoyment"]}
                )
            )
            for split in SPLITS
        }

    monkeypatch.setattr("src.data.real.download_vsmec.load_dataset", load_dataset)

    download_vsmec(str(tmp_path / "raw"))

    assert loads == [(VSMEC_REPO, VSMEC_REVISION)]
    for split in SPLITS:
        frame = pd.read_csv(tmp_path / "raw" / f"{split}.csv")
        assert frame.to_dict("records") == [{"Sentence": f"câu {split}", "Emotion": "Enjoyment"}]


def test_cli_downloads_into_data_real_raw(tmp_path, monkeypatch):
    frame = pd.DataFrame({"Sentence": ["câu"], "Emotion": ["Enjoyment"]})
    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda repo, revision: {
            split: SimpleNamespace(to_pandas=lambda: frame) for split in SPLITS
        },
    )
    monkeypatch.chdir(tmp_path)

    run_cli(monkeypatch, "src.data.real.download_vsmec")

    raw_dir = tmp_path / "data" / "real" / "raw"
    assert sorted(p.name for p in raw_dir.iterdir()) == sorted(f"{s}.csv" for s in SPLITS)
