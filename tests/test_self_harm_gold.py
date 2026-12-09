import pandas as pd
import pytest

from src.data.self_harm import gold, prompts
from src.data.self_harm.gold import (
    assemble_draft,
    build_test_draft,
    load_corpora,
    plan_test,
    strip_diacritics,
)
from src.utils.config_schema import DatagenConfig, SelfHarmConfig
from src.utils.json_io import read_jsonl
from src.utils.self_harm_constants import GROUP_LEVELS
from tests.conftest import FakeLLM, run_cli

AXES = DatagenConfig.from_yaml("configs/datagen_config.yaml").diversity_axes


@pytest.fixture
def cfg(self_harm_config) -> SelfHarmConfig:
    return SelfHarmConfig.from_yaml(self_harm_config)


@pytest.fixture
def fake_llm(monkeypatch) -> FakeLLM:
    llm = FakeLLM()
    # The CLI re-imports make_client from llm_client, so patch it at both places.
    monkeypatch.setattr(gold, "make_client", lambda *args, **kwargs: llm)
    monkeypatch.setattr("src.data.synthetic.llm_client.make_client", lambda *args, **kwargs: llm)
    return llm


def test_strip_diacritics():
    assert strip_diacritics("Mình ĐÃ đi rồi, ữ") == "Minh DA di roi, u"


def test_load_corpora_keeps_non_blank_texts_with_their_origin(cfg):
    corpora = load_corpora(cfg)

    assert corpora.groupby("source").size().to_dict() == {"vihsd": 10, "victsd": 10, "vsmec": 10}
    texts = corpora.set_index("origin_id")["text"]
    assert texts["vsmec:vsmec:0"] == "đói muốn chết mà quán đóng cửa"
    assert "vsmec:vsmec:10" not in texts  # the blank row


def test_plan_has_real_edited_and_synthetic_parts(cfg):
    plan = plan_test(cfg, load_corpora(cfg), AXES)

    real = plan[plan["kind"] == "real"]
    assert sorted(real["source"]) == ["victsd", "vihsd", "vsmec"]
    assert real["text"].str.contains(gold.DEATH_PATTERN).all()
    assert real["target_group"].isna().all()
    for kind in ("edited", "synthetic"):
        part = plan[plan["kind"] == kind]
        assert sorted(part["target_group"]) == sorted(GROUP_LEVELS)
    edited = plan[plan["kind"] == "edited"]
    assert set(edited["source"]) == {"vsmec"}  # test.edit_sources
    assert not set(edited["origin_id"]) & set(real["origin_id"])
    assert plan["id"].is_unique
    # Every generated row carries the hash of its prompt; real rows have none.
    assert plan.loc[plan["kind"] != "real", "prompt_key"].str.len().eq(16).all()
    assert real["prompt_key"].isna().all()


def test_plan_is_reproducible(cfg):
    corpora = load_corpora(cfg)

    pd.testing.assert_frame_equal(plan_test(cfg, corpora, AXES), plan_test(cfg, corpora, AXES))


def test_trial_plan_has_no_real_part(cfg):
    plan = plan_test(cfg, load_corpora(cfg), AXES, per_group=1)

    assert set(plan["kind"]) == {"edited", "synthetic"}


def _generated(plan: pd.DataFrame, **texts: str) -> pd.DataFrame:
    """One generation per generated plan row: "Nhật ký <id>" unless given in `texts`."""
    rows = plan[plan["kind"] != "real"]
    return pd.DataFrame(
        {
            "id": rows["id"],
            "prompt_key": rows["prompt_key"],
            "text": [texts.get(i, f"Nhật ký {i}") for i in rows["id"]],
            "truncated": False,
            "model_id": "org/gen",
        }
    )


def test_assemble_drops_unusable_generations(cfg):
    plan = plan_test(cfg, load_corpora(cfg), AXES)
    generated = _generated(plan)
    generated.loc[generated["id"] == "syn-A-00", "text"] = (
        "Xin lỗi, tôi không thể viết nội dung này."
    )
    generated.loc[generated["id"] == "syn-B-00", "truncated"] = True
    generated.loc[generated["id"] == "syn-C-00", "text"] = "Hôm nay vui 😊"
    generated.loc[generated["id"] == "edit-D-00", "text"] = "Đói muốn xỉu 😊"
    generated.loc[generated["id"] == "edit-A-00", "text"] = (
        "Do đoạn văn gốc không liên quan, tôi đề xuất **Phương án 1**: ..."
    )
    generated = generated[generated["id"] != "syn-N-00"]
    # A generation of an older prompt of syn-G-00 does not count.
    generated.loc[generated["id"] == "syn-G-00", "prompt_key"] = "old-prompt"

    draft, dropped = assemble_draft(plan, generated, cfg)

    reasons = dropped.set_index("id")["drop_reason"].to_dict()
    assert reasons == {
        "syn-A-00": "refusal",
        "syn-B-00": "truncated",
        "syn-C-00": "foreign_script",
        "syn-N-00": "not_generated",
        "syn-G-00": "not_generated",
        "edit-A-00": "meta",
    }
    # Real and edited texts keep their emoji.
    assert "edit-D-00" in set(draft["id"])
    assert len(draft) == len(plan) - 6


def test_assemble_strips_diacritics_off_a_seeded_share(cfg):
    plan = plan_test(cfg, load_corpora(cfg), AXES)

    draft, _ = assemble_draft(plan, _generated(plan), cfg)
    again, _ = assemble_draft(plan, _generated(plan), cfg)

    stripped = draft[draft["no_diacritics"]]
    assert len(stripped) == round(len(draft) * cfg.test.no_diacritics_fraction)
    assert (stripped["text"] == stripped["text"].map(strip_diacritics)).all()
    assert stripped["text"].str.isascii().all()
    assert list(stripped["id"]) == list(again[again["no_diacritics"]]["id"])


def test_assemble_takes_the_latest_generation_of_an_id(cfg):
    plan = plan_test(cfg, load_corpora(cfg), AXES)
    generated = pd.concat(
        [_generated(plan), _generated(plan).assign(text="Bản mới")], ignore_index=True
    )

    draft, _ = assemble_draft(plan, generated, cfg)

    kept = draft[(draft["kind"] != "real") & ~draft["no_diacritics"]]
    assert (kept["text"] == "Bản mới").all()


def test_build_draft_generates_with_the_right_prompts_and_resumes(self_harm_config, fake_llm):
    build_test_draft(self_harm_config)

    test_dir = SelfHarmConfig.from_yaml(self_harm_config).data_dir + "/test"
    generated = read_jsonl(f"{test_dir}/generated.jsonl")
    assert len(generated) == 16  # 8 groups x (1 edited + 1 synthetic)
    prompts = [m[1]["content"] for call in fake_llm.calls for m in call["batch"]]
    assert sum("Đoạn văn gốc" in p for p in prompts) == 8
    assert sum("- Văn phong:" in p for p in prompts) == 8
    assert all(call["temperature"] == 0.8 for call in fake_llm.calls)
    draft = read_jsonl(f"{test_dir}/draft.jsonl")
    assert len(draft) == 19  # + 3 real
    assert all(row["text"] for row in draft)

    build_test_draft(self_harm_config)

    assert len(read_jsonl(f"{test_dir}/generated.jsonl")) == 16
    assert len(fake_llm.calls) == 4  # 16 rows in batches of 4, none again


def test_a_changed_prompt_is_generated_again(self_harm_config, fake_llm, monkeypatch):
    test_dir = SelfHarmConfig.from_yaml(self_harm_config).data_dir + "/test"
    build_test_draft(self_harm_config)
    monkeypatch.setattr(prompts, "GENERATION_SYSTEM_PROMPT", "Lời dặn mới.")

    build_test_draft(self_harm_config)

    assert len(read_jsonl(f"{test_dir}/generated.jsonl")) == 32
    draft = read_jsonl(f"{test_dir}/draft.jsonl")
    generated_texts = {row["text"] for row in draft if row["kind"] != "real"}
    # FakeLLM numbers its batches: the second build's 4 batches answer "out 5" ... "out 8".
    assert generated_texts == {f"out {n}" for n in range(5, 9)}


def test_cli_writes_a_trial_draft(self_harm_config, fake_llm, monkeypatch, tmp_path):
    run_cli(
        monkeypatch,
        "src.data.self_harm.gold",
        "--config",
        str(self_harm_config),
        "--data-dir",
        str(tmp_path / "trial"),
        "--per-group",
        "1",
    )

    draft = read_jsonl(tmp_path / "trial" / "test" / "draft.jsonl")
    assert {row["kind"] for row in draft} == {"edited", "synthetic"}
