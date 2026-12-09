"""
Owner review sheet of the self-harm test draft (docs/self_harm_guideline.md, section 7).

    python -m src.data.self_harm.review

Reads <data_dir>/test/draft.jsonl and labels/<labeler>.jsonl of every labeler, and writes to
<data_dir>/test/review/:
- sheet.csv: stt, text and empty level / group / flag / note columns, in a seeded shuffled order.
  Fill it blind first.
- key.csv: stt -> id, why the row is reviewed, its kind, source, target group and every
  labeler's level and group. Open it only after filling the sheet.

A row is reviewed when the labelers do not all give the same level (an unparseable answer
counts as a different one), when a labeler's level differs from the level of the row's target
group, when any labeler says URGENT, or when it falls in the seeded random share of the rest.
Refuses to overwrite an existing sheet: it may already hold the owner's labels.
"""

import argparse
from pathlib import Path

import pandas as pd

from ...utils.config_schema import SelfHarmConfig
from ...utils.json_io import read_jsonl
from ...utils.logger import get_logger, setup_logger
from ...utils.self_harm_constants import GROUP_LEVELS

logger = get_logger("self_harm_review")


def labeler_answers(draft: pd.DataFrame, labels_dir: Path, labelers: list[str]) -> pd.DataFrame:
    """
    Each labeler's level and group for every draft row, given on the row's current text.

    Returns:
        Indexed by id: level_<labeler> and group_<labeler> per labeler

    Raises:
        ValueError: If a labeler has not answered every row
    """
    current = draft[["id", "text"]]
    table = pd.DataFrame(index=pd.Index(draft["id"], name="id"))
    for labeler in labelers:
        file = labels_dir / f"{labeler}.jsonl"
        answers = pd.DataFrame(
            read_jsonl(file) if file.exists() else [], columns=["id", "text", "level", "group"]
        )
        answers = (
            answers.merge(current, on=["id", "text"])
            .drop_duplicates("id", keep="last")
            .set_index("id")
        )
        missing = len(table.index.difference(answers.index))
        if missing:
            raise ValueError(
                f"{labeler} has not labelled {missing} rows: "
                f"python -m src.data.self_harm.label --labeler {labeler}"
            )
        table[f"level_{labeler}"] = answers["level"]
        table[f"group_{labeler}"] = answers["group"]
    return table


def review_reasons(
    draft: pd.DataFrame, answers: pd.DataFrame, labelers: list[str], fraction: float, seed: int
) -> pd.Series:
    """
    Why each draft row goes to the owner: "disagree", "target_mismatch" and "urgent" joined by
    "+", "random", or "" if it is not reviewed.

    Args:
        draft: Draft rows (id, target_group)
        answers: labeler_answers output
        labelers: Labeler names
        fraction: Share of the not otherwise reviewed rows drawn at random
        seed: Seed of that draw
    """
    levels = answers[[f"level_{name}" for name in labelers]]
    target = draft.set_index("id")["target_group"].map(GROUP_LEVELS)
    flags = pd.DataFrame(
        {
            "disagree": levels.isna().any(axis=1) | (levels.nunique(axis=1) > 1),
            "target_mismatch": target.notna() & levels.ne(target, axis=0).any(axis=1),
            "urgent": levels.eq("URGENT").any(axis=1),
        }
    )
    reason = flags.apply(lambda row: "+".join(row.index[row]), axis=1)
    rest = reason.index[reason == ""].to_series()
    reason[rest.sample(frac=fraction, random_state=seed)] = "random"
    return reason


def export_review(
    config_path: str = "configs/self_harm_config.yaml", data_dir: str | None = None
) -> None:
    """
    Write the review sheet and its key.

    Args:
        config_path: Path to the self-harm config YAML
        data_dir: Data root holding test/ (default: the config's data_dir)
    """
    cfg = SelfHarmConfig.from_yaml(config_path)
    test_dir = Path(data_dir or cfg.data_dir) / "test"
    review_dir = test_dir / "review"
    sheet_file = review_dir / "sheet.csv"
    if sheet_file.exists():
        raise FileExistsError(f"{sheet_file} already exists, not overwriting")

    draft = pd.DataFrame(read_jsonl(test_dir / "draft.jsonl"))
    answers = labeler_answers(draft, test_dir / "labels", cfg.labelers)
    reason = review_reasons(draft, answers, cfg.labelers, cfg.test.review_random_fraction, cfg.seed)

    reviewed = reason[reason != ""].index
    picked = draft.set_index("id").loc[reviewed].sample(frac=1, random_state=cfg.seed)
    stt = range(1, len(picked) + 1)
    sheet = pd.DataFrame(
        {
            "stt": stt,
            "text": picked["text"].to_numpy(),
            "level": "",
            "group": "",
            "flag": "",
            "note": "",
        }
    )
    key = (
        picked[["kind", "source", "target_group"]].join(answers).assign(reason=reason).reset_index()
    )
    key.insert(0, "stt", stt)

    review_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(sheet_file, index=False, encoding="utf-8-sig")
    key.to_csv(review_dir / "key.csv", index=False, encoding="utf-8-sig")
    logger.info(f"Review reasons: {reason[reason != ''].value_counts().to_dict()}")
    logger.info(f"{len(sheet)}/{len(draft)} rows to review -> {sheet_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/self_harm_config.yaml")
    parser.add_argument("--data-dir", default=None, help="Data root (default: config data_dir)")
    args = parser.parse_args()

    setup_logger()
    export_review(args.config, args.data_dir)
