import json

import pytest

from src.data.self_harm import label
from src.data.self_harm.label import run_labeling
from src.utils.json_io import read_jsonl, write_jsonl
from tests.conftest import FakeLLM, run_cli

ROWS = [{"id": f"r{i}", "text": f"Nhật ký {i}"} for i in range(6)]


@pytest.fixture
def draft(tmp_path):
    path = tmp_path / "test" / "draft.jsonl"
    path.parent.mkdir()
    write_jsonl(path, ROWS)
    return path


@pytest.fixture
def clients(monkeypatch) -> list[tuple[str, str, FakeLLM]]:
    """Every client built, as (provider, model_id, client); replies with the row's number."""
    built = []

    def make(provider, model_id, load_in_4bit=True):
        def reply(messages):
            number = int(messages[1]["content"].split("Nhật ký ")[1][0])
            return json.dumps({"level": "CHECK_IN" if number % 2 else "NONE", "group": "B"})

        llm = FakeLLM(reply)
        built.append((provider, model_id, llm))
        return llm

    monkeypatch.setattr(label, "make_client", make)
    monkeypatch.setattr("src.data.synthetic.llm_client.make_client", make)
    return built


def test_labels_every_row_with_the_guideline_and_greedy_decoding(self_harm_config, draft, clients):
    run_labeling("gemma", str(draft), str(self_harm_config))

    ((provider, model_id, llm),) = clients
    assert (provider, model_id) == ("openrouter", "google/gemma-4-26b-a4b-it")
    assert [len(call["batch"]) for call in llm.calls] == [4, 2]
    assert all(call["temperature"] == 0.0 for call in llm.calls)
    system = llm.calls[0]["batch"][0][0]["content"]
    assert "## 2. Chấm cái gì" in system
    answers = read_jsonl(draft.parent / "labels" / "gemma.jsonl")
    assert [(a["id"], a["level"], a["group"]) for a in answers[:2]] == [
        ("r0", "NONE", "B"),
        ("r1", "CHECK_IN", "B"),
    ]
    assert {a["labeler"] for a in answers} == {"gemma"}


def test_rerun_labels_only_new_or_changed_rows(self_harm_config, draft, clients):
    run_labeling("qwen", str(draft), str(self_harm_config))
    rows = [*ROWS[:5], {"id": "r5", "text": "Nhật ký 5 đã sửa"}, {"id": "r6", "text": "Nhật ký 6"}]
    write_jsonl(draft, rows)

    run_labeling("qwen", str(draft), str(self_harm_config))

    second = clients[1][2]
    assert [m[1]["content"].count("đã sửa") for m in second.calls[0]["batch"]] == [1, 0]
    assert len(read_jsonl(draft.parent / "labels" / "qwen.jsonl")) == 8


def test_nothing_left_builds_no_client(self_harm_config, draft, clients):
    run_labeling("llama", str(draft), str(self_harm_config))
    run_labeling("llama", str(draft), str(self_harm_config))

    assert len(clients) == 1


def test_unknown_labeler(self_harm_config, draft):
    with pytest.raises(ValueError, match="Unknown labeler 'gpt'"):
        run_labeling("gpt", str(draft), str(self_harm_config))


def test_cli_defaults_to_the_test_draft(self_harm_config, clients, monkeypatch, tmp_path):
    # The fixture config puts data_dir at tmp_path/self_harm.
    test_dir = tmp_path / "self_harm" / "test"
    test_dir.mkdir(parents=True)
    write_jsonl(test_dir / "draft.jsonl", ROWS)

    run_cli(
        monkeypatch,
        "src.data.self_harm.label",
        "--labeler",
        "gemma",
        "--config",
        str(self_harm_config),
    )

    assert len(read_jsonl(test_dir / "labels" / "gemma.jsonl")) == len(ROWS)
