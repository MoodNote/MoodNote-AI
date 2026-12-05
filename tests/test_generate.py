from collections import Counter

import pytest
from conftest import run_cli

from src.data.synthetic.generate import clean_output, generate
from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import read_jsonl, write_jsonl


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Hôm nay trời đẹp.\n", "Hôm nay trời đẹp."),
        ('"Hôm nay trời đẹp."', "Hôm nay trời đẹp."),
        ("“ Hôm nay trời đẹp. ”", "Hôm nay trời đẹp."),
        ("<think>\nlet me plan\n</think>\n\nHôm nay trời đẹp.", "Hôm nay trời đẹp."),
        ('Anh ấy nói "chào" rồi đi.', 'Anh ấy nói "chào" rồi đi.'),
    ],
)
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


@pytest.fixture
def batches(monkeypatch):
    """Stand in for HFClient; returns the size of every batch it was asked to generate."""
    sizes = []

    class FakeClient:
        def __init__(self, model_id, load_in_4bit):
            pass

        def generate(self, batch_messages, **kwargs):
            sizes.append(len(batch_messages))
            # Quoted and padded like a raw LLM reply; the second entry of a batch hits the cap.
            return [('  "Nhật ký."  ', i == 1) for i in range(len(batch_messages))]

    monkeypatch.setattr("src.data.synthetic.generate.HFClient", FakeClient)
    return sizes


@pytest.fixture
def no_client(monkeypatch):
    def load(model_id, load_in_4bit):
        pytest.fail("the model was loaded although nothing was left to generate")

    monkeypatch.setattr("src.data.synthetic.generate.HFClient", load)


@pytest.fixture
def config(write_config):
    return str(write_config("datagen_config.yaml", generation={"batch_size": 2}))


def test_generate_rejects_an_unknown_model(tmp_path, config):
    with pytest.raises(ValueError, match="Unknown model 'gpt'"):
        generate("gpt", data_dir=str(tmp_path), config_path=config)


def test_generate_splits_each_label_among_its_generators(tmp_path, write_config, batches):
    config = write_config(
        "datagen_config.yaml", generation={"batch_size": 2, "target_per_label": 4}
    )
    for model in ("llama", "qwen"):
        generate(model, data_dir=str(tmp_path), config_path=str(config))
    llama = read_jsonl(tmp_path / "raw" / "llama.jsonl")
    qwen = read_jsonl(tmp_path / "raw" / "qwen.jsonl")

    # Llama excludes Disgust, so Qwen writes all 4 of it; the other labels are split 2 + 2.
    shared = {label: 2 for label in LABEL2ID if label != "Disgust"}
    assert Counter(row["label"] for row in llama) == shared
    assert Counter(row["label"] for row in qwen) == shared | {"Disgust": 4}
    assert [row["id"] for row in llama[:2]] == ["llama-Enjoyment-0000", "llama-Enjoyment-0001"]
    assert set(batches) == {2}
    assert llama[0]["text"] == "Nhật ký."
    assert [row["truncated"] for row in llama[:2]] == [False, True]
    assert llama[0]["model_id"] == "meta-llama/Llama-3.1-8B-Instruct"


def test_generate_regenerates_a_lost_row_under_its_own_id(tmp_path, config, batches):
    generate("qwen", per_label=3, data_dir=str(tmp_path), config_path=config)
    output = tmp_path / "raw" / "qwen.jsonl"
    fresh = read_jsonl(output)
    # A batch lost from the Drive-mounted file: rows 0 and 2 of Anger survive, row 1 does not.
    lost = next(row for row in fresh if row["id"] == "qwen-Anger-0001")
    write_jsonl(output, [row for row in fresh if row is not lost])
    batches.clear()

    generate("qwen", per_label=3, data_dir=str(tmp_path), config_path=config)

    rows = read_jsonl(output)
    assert batches == [1]
    assert sorted(row["id"] for row in rows) == sorted(row["id"] for row in fresh)
    axes = ("van_phong", "do_dai", "ngu_canh")
    assert {k: rows[-1][k] for k in ("id", *axes)} == {k: lost[k] for k in ("id", *axes)}


def test_generate_does_nothing_once_every_label_is_done(tmp_path, config, batches, no_client):
    output = tmp_path / "raw" / "llama.jsonl"
    output.parent.mkdir()
    write_jsonl(
        output,
        [
            {"id": f"llama-{label}-{i:04d}", "label": label}
            for label in LABEL2ID
            for i in range(2)
            if label != "Disgust"
        ],
    )
    generate("llama", per_label=2, data_dir=str(tmp_path), config_path=config)
    assert len(read_jsonl(output)) == 12


def test_cli_generates_with_the_named_model(tmp_path, config, monkeypatch):
    class FakeClient:
        def __init__(self, model_id, load_in_4bit):
            pass

        def generate(self, batch_messages, **kwargs):
            return [("Nhật ký.", False)] * len(batch_messages)

    monkeypatch.setattr("src.data.synthetic.llm_client.HFClient", FakeClient)

    run_cli(
        monkeypatch,
        "src.data.synthetic.generate",
        *("--model", "qwen", "--per-label", "1", "--data-dir", str(tmp_path), "--config", config),
    )

    rows = read_jsonl(tmp_path / "raw" / "qwen.jsonl")
    assert sorted(row["label"] for row in rows) == sorted(LABEL2ID)
