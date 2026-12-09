"""
Label self-harm rows with one LLM (docs/self_harm_guideline.md, section 7).

    python -m src.data.self_harm.label --labeler gemma    # local machine (OpenRouter)
    python -m src.data.self_harm.label --labeler qwen     # Colab T4
    python -m src.data.self_harm.label --labeler llama    # Colab T4

Each labeler gets guideline sections 2-6 and the text, nothing else: no target group, source or
other labeler's answer. Answers go to labels/<labeler>.jsonl next to the input file, with the
labelled text; a re-run labels only the rows whose current text has no answer yet.
"""

import argparse
from pathlib import Path

from ...utils.config_schema import SelfHarmConfig
from ...utils.json_io import read_jsonl, write_jsonl
from ...utils.logger import get_logger, setup_logger
from ..synthetic.llm_client import make_client
from .prompts import build_label_messages, load_guideline, parse_label_response

logger = get_logger("self_harm_label")


def run_labeling(
    labeler: str,
    input_path: str | None = None,
    config_path: str = "configs/self_harm_config.yaml",
) -> None:
    """
    Label every row of a JSONL file (fields id, text) with one labeler.

    Args:
        labeler: Key under `models` of the config, listed in `labelers`
        input_path: Rows to label (default: <data_dir>/test/draft.jsonl)
        config_path: Path to the self-harm config YAML
    """
    cfg = SelfHarmConfig.from_yaml(config_path)
    if labeler not in cfg.labelers:
        raise ValueError(f"Unknown labeler {labeler!r}, expected one of {cfg.labelers}")
    source = Path(input_path or Path(cfg.data_dir) / "test" / "draft.jsonl")
    output_file = source.parent / "labels" / f"{labeler}.jsonl"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(source)
    done = (
        {(r["id"], r["text"]) for r in read_jsonl(output_file)} if output_file.exists() else set()
    )
    todo = [row for row in rows if (row["id"], row["text"]) not in done]
    logger.info(f"{len(rows) - len(todo)}/{len(rows)} rows already labelled by {labeler}")
    if not todo:
        return

    spec = cfg.models[labeler]
    client = make_client(spec.provider, spec.model_id, cfg.load_in_4bit)
    guideline = load_guideline(cfg.guideline_path)
    params = cfg.labeling
    for start in range(0, len(todo), cfg.batch_size):
        batch = todo[start : start + cfg.batch_size]
        outputs = client.generate(
            [build_label_messages(guideline, row["text"]) for row in batch],
            max_new_tokens=params.max_new_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            repetition_penalty=params.repetition_penalty,
        )
        answers = []
        for row, (raw, _truncated) in zip(batch, outputs, strict=True):
            level, group = parse_label_response(raw)
            answers.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "labeler": labeler,
                    "model_id": spec.model_id,
                    "level": level,
                    "group": group,
                    "raw_response": raw,
                }
            )
        write_jsonl(output_file, answers, append=True)
        logger.info(f"{labeler}: {min(start + cfg.batch_size, len(todo))}/{len(todo)}")

    logger.info(f"Labelling by {labeler} complete -> {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeler", required=True, help="gemma / qwen / llama")
    parser.add_argument("--input", default=None, help="JSONL to label (default: test draft)")
    parser.add_argument("--config", default="configs/self_harm_config.yaml")
    args = parser.parse_args()

    setup_logger()
    run_labeling(args.labeler, args.input, args.config)
