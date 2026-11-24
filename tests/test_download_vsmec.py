from types import SimpleNamespace

import pandas as pd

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
