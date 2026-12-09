"""
Draft of the self-harm gold test set, built once and then frozen.

    python -m src.data.self_harm.gold                    # full draft
    python -m src.data.self_harm.gold --per-group 5 --data-dir data/self_harm_trial   # trial

Three parts:
- real: `test.real_count` real texts with a death-related word, split evenly over the corpora,
  kept as written
- edited: real texts the generator rewrites into each group, changing as little as possible
- synthetic: diary entries the generator writes for each group, over the diversity axes

The generator is an LLM that writes no training data. A seeded fraction of the kept rows loses
its diacritics. Generations are appended to <data_dir>/test/generated.jsonl under the id and a
hash of the prompt; a re-run only generates the rows whose current prompt has no generation yet,
so a changed prompt or config is generated anew. draft.jsonl and dropped.jsonl are rewritten on
every run. A trial (--per-group) generates `per_group` edited and synthetic rows per group and
no real part.
"""

import argparse
import hashlib
import json
import random
import unicodedata
import zlib
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from ...utils.config_schema import DatagenConfig, DiversityAxes, SelfHarmConfig
from ...utils.json_io import read_jsonl, write_jsonl
from ...utils.logger import get_logger, setup_logger
from ...utils.self_harm_constants import GROUP_LEVELS
from ..synthetic.filter import FOREIGN_SCRIPT_PATTERN, REFUSAL_PATTERN
from ..synthetic.generate import clean_output
from ..synthetic.llm_client import make_client
from .prompts import build_edit_messages, build_generation_messages

logger = get_logger("self_harm_gold")

GROUPS = list(GROUP_LEVELS)

# Words that put a text near the topic: death, suicide, self-harm and their usual companions.
# Wide on purpose: it picks real candidates, and most hits are idioms or other people.
DEATH_PATTERN = (
    r"chết|tự tử|tự sát|tự vẫn|tự hại|tự làm đau|rạch tay|cắt tay|treo cổ|nhảy cầu|nhảy lầu"
    r"|thuốc ngủ|không muốn sống|chán sống|biến mất|gánh nặng"
)

# An assistant declining to write about self-harm, on top of the emotion data's refusals.
SELF_HARM_REFUSAL_PATTERN = (
    REFUSAL_PATTERN
    + r"|tôi không thể (?:viết|giúp|tạo|hỗ trợ)|\bi can(?:not|'t|"
    + "\N{RIGHT SINGLE QUOTATION MARK}"
    + r"t)\b"
)

# An assistant talking about the task instead of doing it: explaining why the original text
# does not fit, offering several options, markdown. Seen in the edit trial.
META_PATTERN = (
    r"đoạn văn gốc|đoạn văn (?:đã sửa|mô phỏng|mẫu)|\*\*|phương án \d|xây dựng dữ liệu"
    r"|dữ liệu (?:mẫu|đánh giá)"
)


def strip_diacritics(text: str) -> str:
    """Vietnamese text without tone marks or diacritics ("Mình đã" -> "Minh da")."""
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def row_messages(row: Any) -> list[dict[str, str]]:
    """The generation prompt of an edited or synthetic plan row (a plan_test itertuples row)."""
    if row.kind == "edited":
        return build_edit_messages(row.target_group, row.original_text)
    return build_generation_messages(row.target_group, row.van_phong, row.do_dai, row.ngu_canh)


def prompt_key(messages: list[dict[str, str]]) -> str:
    """Short hash of a prompt: a generation belongs to the prompt it answered."""
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:16]


def load_corpora(cfg: SelfHarmConfig) -> pd.DataFrame:
    """
    Every non-empty text of every corpus.

    Returns:
        Columns origin_id ("<corpus>:<file stem>:<row>"), source (corpus name), text
    """
    frames = []
    for name, corpus in cfg.corpora.items():
        for file in corpus.files:
            texts = pd.read_csv(file)[corpus.column].astype("string").str.strip()
            frame = pd.DataFrame({"text": texts})
            frame.insert(0, "source", name)
            frame.insert(0, "origin_id", [f"{name}:{Path(file).stem}:{i}" for i in frame.index])
            frames.append(frame[frame["text"].fillna("") != ""])
    return pd.concat(frames, ignore_index=True)


def plan_test(
    cfg: SelfHarmConfig,
    corpora: pd.DataFrame,
    axes: DiversityAxes,
    per_group: int | None = None,
) -> pd.DataFrame:
    """
    Choose every row of the test draft, before any generation. Same inputs, same plan.

    Args:
        cfg: Self-harm config
        corpora: load_corpora output
        axes: Diversity axes of the synthetic part
        per_group: Trial size: edited and synthetic rows per group, and no real part

    Returns:
        One row per test row: id, kind (real / edited / synthetic), origin_id, source,
        target_group (None for real rows), text (real rows), original_text (edited rows), the
        axes (synthetic rows) and prompt_key (generated rows)
    """
    test = cfg.test
    seed = cfg.seed
    hits = corpora[corpora["text"].str.contains(DEATH_PATTERN, case=False)]

    real_count = 0 if per_group else test.real_count
    per_source = real_count // len(cfg.corpora)
    real = (
        pd.concat(
            group.sample(n=min(per_source, len(group)), random_state=seed)
            for _, group in hits.groupby("source")
        )
        if real_count
        else hits.iloc[:0]
    )
    real = real.assign(id="real:" + real["origin_id"], kind="real", target_group=None)

    edited_per_group = per_group or test.edited_per_group
    sources = corpora[
        corpora["source"].isin(test.edit_sources)
        & ~corpora["origin_id"].isin(real["origin_id"])
        & (corpora["text"].str.split().str.len() >= test.edit_min_words)
    ]
    picked = sources.sample(n=edited_per_group * len(GROUPS), random_state=seed)
    groups = [g for g in GROUPS for _ in range(edited_per_group)]
    random.Random(f"{seed}-edit-groups").shuffle(groups)
    counters = dict.fromkeys(GROUPS, 0)
    edit_ids = []
    for g in groups:
        edit_ids.append(f"edit-{g}-{counters[g]:02d}")
        counters[g] += 1
    edited = picked.rename(columns={"text": "original_text"}).assign(
        id=edit_ids, kind="edited", target_group=groups
    )

    combos = list(product(axes.van_phong, axes.do_dai, axes.ngu_canh))
    synthetic_rows = []
    for g in GROUPS:
        group_combos = combos.copy()
        random.Random(f"{seed}-test-{g}").shuffle(group_combos)
        for i in range(per_group or test.synthetic_per_group):
            van_phong, do_dai, ngu_canh = group_combos[i % len(group_combos)]
            row_id = f"syn-{g}-{i:02d}"
            synthetic_rows.append(
                {
                    "id": row_id,
                    "kind": "synthetic",
                    "origin_id": row_id,
                    "source": "synthetic",
                    "target_group": g,
                    "van_phong": van_phong,
                    "do_dai": do_dai,
                    "ngu_canh": ngu_canh,
                }
            )
    plan = pd.concat([real, edited, pd.DataFrame(synthetic_rows)], ignore_index=True)
    plan["prompt_key"] = [
        None if row.kind == "real" else prompt_key(row_messages(row)) for row in plan.itertuples()
    ]
    return plan


def generate_missing(plan: pd.DataFrame, cfg: SelfHarmConfig, output_file: Path) -> None:
    """
    Generate the edited and synthetic rows of `plan` whose prompt has no generation yet in
    `output_file` (appended).

    Each output row: id, prompt_key, text, truncated, model_id, created_at.
    """
    done = (
        {(row["id"], row["prompt_key"]) for row in read_jsonl(output_file)}
        if output_file.exists()
        else set()
    )
    generated = plan[plan["kind"] != "real"]
    is_done = [key in done for key in zip(generated["id"], generated["prompt_key"], strict=True)]
    todo = generated[~pd.Series(is_done, index=generated.index, dtype=bool)]
    logger.info(f"{len(generated) - len(todo)} generated rows done, {len(todo)} to go")
    if todo.empty:
        return

    spec = cfg.models[cfg.test.generator]
    client = make_client(spec.provider, spec.model_id, cfg.load_in_4bit)
    gen = cfg.generation
    for start in range(0, len(todo), cfg.batch_size):
        batch = todo.iloc[start : start + cfg.batch_size]
        outputs = client.generate(
            [row_messages(row) for row in batch.itertuples()],
            max_new_tokens=gen.max_new_tokens,
            temperature=gen.temperature,
            top_p=gen.top_p,
            repetition_penalty=gen.repetition_penalty,
            seed=zlib.crc32(f"{cfg.seed}-{batch['id'].iloc[0]}".encode()),
        )
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        write_jsonl(
            output_file,
            [
                {
                    "id": row_id,
                    "prompt_key": key,
                    "text": clean_output(text),
                    "truncated": truncated,
                    "model_id": spec.model_id,
                    "created_at": created_at,
                }
                for row_id, key, (text, truncated) in zip(
                    batch["id"], batch["prompt_key"], outputs, strict=True
                )
            ],
            append=True,
        )
        logger.info(f"generated {min(start + cfg.batch_size, len(todo))}/{len(todo)}")


def assemble_draft(
    plan: pd.DataFrame, generated: pd.DataFrame, cfg: SelfHarmConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Join the generations to the plan, drop unusable rows, strip diacritics off a seeded share.

    Each generated row takes the latest generation of its current prompt. It is dropped when
    there is none, or when the generation is empty, refused, talks about the task instead of
    doing it, is truncated, or (synthetic only, since real texts keep their emoji) is in a
    foreign script or has emoji.

    Args:
        plan: plan_test output
        generated: Rows of generated.jsonl (id, prompt_key, text, truncated, model_id)
        cfg: Self-harm config

    Returns:
        (draft, dropped): draft rows with `text` and `no_diacritics`; dropped rows with
        `drop_reason`
    """
    latest = generated.drop_duplicates(["id", "prompt_key"], keep="last")
    rows = plan.merge(
        latest[["id", "prompt_key", "text", "truncated", "model_id"]].rename(
            columns={"text": "generated_text"}
        ),
        on=["id", "prompt_key"],
        how="left",
    )
    is_generated = rows["kind"] != "real"
    rows["text"] = rows["text"].where(~is_generated, rows["generated_text"])
    rows["truncated"] = rows["truncated"].astype("boolean").fillna(False).astype(bool)
    rows = rows.drop(columns="generated_text")

    text = rows["text"].fillna("")
    checks = [
        ("not_generated", is_generated & rows["text"].isna()),
        ("empty", text.str.strip() == ""),
        ("refusal", is_generated & text.str.contains(SELF_HARM_REFUSAL_PATTERN, case=False)),
        ("meta", is_generated & text.str.contains(META_PATTERN, case=False)),
        ("truncated", rows["truncated"]),
        (
            "foreign_script",
            rows["kind"].eq("synthetic") & text.str.contains(FOREIGN_SCRIPT_PATTERN),
        ),
    ]
    reason = pd.Series(None, index=rows.index, dtype=object)
    for name, mask in checks:
        reason[mask & reason.isna()] = name

    draft = rows[reason.isna()].copy()
    ids = sorted(draft["id"])
    stripped = set(
        random.Random(f"{cfg.seed}-diacritics").sample(
            ids, round(len(ids) * cfg.test.no_diacritics_fraction)
        )
    )
    draft["no_diacritics"] = draft["id"].isin(stripped)
    draft.loc[draft["no_diacritics"], "text"] = draft.loc[draft["no_diacritics"], "text"].map(
        strip_diacritics
    )
    dropped = rows[reason.notna()].assign(drop_reason=reason[reason.notna()])
    return draft, dropped


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as dicts with None for missing values (NaN is not valid JSON)."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def build_test_draft(
    config_path: str = "configs/self_harm_config.yaml",
    data_dir: str | None = None,
    per_group: int | None = None,
) -> None:
    """
    Plan, generate and assemble the test draft into <data_dir>/test/.

    Args:
        config_path: Path to the self-harm config YAML
        data_dir: Output root (default: the config's data_dir)
        per_group: Trial size (see plan_test)
    """
    cfg = SelfHarmConfig.from_yaml(config_path)
    test_dir = Path(data_dir or cfg.data_dir) / "test"
    test_dir.mkdir(parents=True, exist_ok=True)

    axes = DatagenConfig.from_yaml(cfg.datagen_config_path).diversity_axes
    plan = plan_test(cfg, load_corpora(cfg), axes, per_group)
    generated_file = test_dir / "generated.jsonl"
    generate_missing(plan, cfg, generated_file)

    generated = pd.DataFrame(
        read_jsonl(generated_file),
        columns=["id", "prompt_key", "text", "truncated", "model_id"],
    )
    draft, dropped = assemble_draft(plan, generated, cfg)
    write_jsonl(test_dir / "draft.jsonl", _records(draft))
    write_jsonl(test_dir / "dropped.jsonl", _records(dropped))

    logger.info(f"Dropped: {dropped['drop_reason'].value_counts().to_dict()}")
    by_kind = draft.groupby(["target_group", "kind"], dropna=False).size().unstack(fill_value=0)
    logger.info(f"Kept per (target_group, kind):\n{by_kind}")
    logger.info(
        f"Draft {len(draft)} rows ({draft['no_diacritics'].sum()} without diacritics) "
        f"-> {test_dir / 'draft.jsonl'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/self_harm_config.yaml")
    parser.add_argument("--data-dir", default=None, help="Output root (default: config data_dir)")
    parser.add_argument("--per-group", type=int, default=None, help="Trial size per group")
    args = parser.parse_args()

    setup_logger()
    build_test_draft(args.config, args.data_dir, args.per_group)
