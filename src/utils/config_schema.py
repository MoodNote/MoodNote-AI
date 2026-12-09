"""
Pydantic schemas for the YAML files in `configs/`.

Validation catches typos and drift between config and code at load time instead of
halfway through a training run. Schemas mirror the YAML exactly; they are a checking
layer, not a second source of default values.

Emotion labels and sentiment scores deliberately live in `emotion_constants.py` only —
the YAML does not repeat them. `ModelConfig` cross-checks `model.num_labels` against
that constant so the two cannot drift apart.
"""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from .emotion_constants import DEFAULT_EMOTION_LABELS


class _Strict(BaseModel):
    """Base model that rejects unknown keys."""

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a YAML config file and validate it against this schema."""
        with Path(path).open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))


# --------------------------------------------------------------------------- model_config.yaml


class ModelParams(_Strict):
    name: str
    num_labels: int
    max_seq_length: int
    focal_gamma: float


class ModelPreprocessingParams(_Strict):
    segmenter: str
    lowercase: bool


class ModelConfig(_Strict):
    model: ModelParams
    preprocessing: ModelPreprocessingParams

    @model_validator(mode="after")
    def _labels_are_consistent(self) -> Self:
        expected = len(DEFAULT_EMOTION_LABELS)
        if self.model.num_labels != expected:
            raise ValueError(
                f"model.num_labels is {self.model.num_labels} but emotion_constants "
                f"defines {expected} labels"
            )
        return self


# ------------------------------------------------------------------------ training_config.yaml


class TrainingParams(_Strict):
    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    num_epochs: int
    warmup_ratio: float
    weight_decay: float
    fp16: bool
    seed: int
    early_stopping_patience: int
    use_class_weights: bool


class OptimizerParams(_Strict):
    type: str
    betas: list[float]
    eps: float


class SchedulerParams(_Strict):
    type: str


class LoggingParams(_Strict):
    log_steps: int
    save_total_limit: int


class WandbParams(_Strict):
    project: str
    name: str
    enabled: bool


class AblationParams(_Strict):
    scenarios: list[str]
    baseline: str
    metrics: list[str]
    seeds: list[int]
    multi_seed_scenarios: list[str]
    real_dir: str
    synthetic_dir: str
    ablation_dir: str
    test_path: str
    results_dir: str
    min_accuracy: float
    min_f1_macro: float

    @model_validator(mode="after")
    def _scenarios_are_consistent(self) -> Self:
        if self.baseline not in self.scenarios:
            raise ValueError(f"baseline {self.baseline!r} is not one of scenarios {self.scenarios}")
        unknown = set(self.multi_seed_scenarios) - set(self.scenarios)
        if unknown:
            raise ValueError(f"multi_seed_scenarios not in scenarios: {sorted(unknown)}")
        return self


class TrainingConfig(_Strict):
    training: TrainingParams
    optimizer: OptimizerParams
    scheduler: SchedulerParams
    logging: LoggingParams
    wandb: WandbParams
    ablation: AblationParams


# ----------------------------------------------------------------------------- api_config.yaml


class ApiServerParams(_Strict):
    host: str
    port: int
    reload: bool
    workers: int


class ApiModelParams(_Strict):
    path: str
    device: Literal["cuda", "cpu"]
    max_batch_size: int


class APIConfig(_Strict):
    api: ApiServerParams
    model: ApiModelParams


# ------------------------------------------------------------------------- datagen_config.yaml


class LLMModelParams(_Strict):
    hf_model_id: str
    exclude_labels: list[str]


class SplitRatios(_Strict):
    train: float
    validation: float
    test: float


class GenerationParams(_Strict):
    target_per_label: int
    split_ratios: SplitRatios
    load_in_4bit: bool
    batch_size: int
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    log_every_n_samples: int


class DiversityAxes(_Strict):
    van_phong: list[str]
    do_dai: list[str]
    ngu_canh: list[str]


class DedupParams(_Strict):
    near_dup_threshold: float


class LeakageGuardParams(_Strict):
    near_dup_threshold: float
    compare_splits: list[Literal["train", "validation", "test"]]
    partial_match_min_words: int


class DatagenConfig(_Strict):
    seed: int
    models: dict[str, LLMModelParams]
    generation: GenerationParams
    diversity_axes: DiversityAxes
    dedup: DedupParams
    leakage_guard: LeakageGuardParams

    @model_validator(mode="after")
    def _models_are_consistent(self) -> Self:
        # Cross-LLM audit swaps the two generators (Qwen checks Llama and vice versa).
        if len(self.models) != 2:
            raise ValueError(f"models must list exactly 2 LLMs, got {sorted(self.models)}")
        ratios = self.generation.split_ratios
        if abs(ratios.train + ratios.validation + ratios.test - 1.0) > 1e-9:
            raise ValueError(f"split_ratios must sum to 1, got {ratios}")
        labels = set(DEFAULT_EMOTION_LABELS.values())
        for key, model in self.models.items():
            unknown = set(model.exclude_labels) - labels
            if unknown:
                raise ValueError(
                    f"models.{key}.exclude_labels has unknown labels {sorted(unknown)}"
                )
        for label in labels:
            if not self.generators_of(label):
                raise ValueError(f"label {label!r} is excluded by every model")
        return self

    def generators_of(self, label: str) -> list[str]:
        """Model keys that generate `label`; they split target_per_label evenly."""
        return [key for key, model in self.models.items() if label not in model.exclude_labels]


# ------------------------------------------------------------------------------ qa_config.yaml


class ManualAuditParams(_Strict):
    sample_size: int
    seed: int
    raters: list[str]
    min_cohens_kappa: float

    @model_validator(mode="after")
    def _two_raters(self) -> Self:
        if len(self.raters) != 2:
            raise ValueError(f"Cohen's Kappa needs exactly 2 raters, got {self.raters}")
        return self


class CrossLLMAuditParams(_Strict):
    audit_fraction: float
    seed: int
    max_unnatural_rate: float
    min_cohens_kappa: float


class AcceptanceParams(_Strict):
    drop_cross_llm_flagged: bool


class QAConfig(_Strict):
    manual_audit: ManualAuditParams
    cross_llm_audit: CrossLLMAuditParams
    acceptance: AcceptanceParams


# ----------------------------------------------------------------------- self_harm_config.yaml


class CorpusParams(_Strict):
    files: list[str]
    column: str


class LLMSpec(_Strict):
    provider: Literal["openrouter", "hf"]
    model_id: str


class SamplingParams(_Strict):
    max_new_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float


class SelfHarmTestParams(_Strict):
    generator: str
    real_count: int
    edited_per_group: int
    synthetic_per_group: int
    edit_sources: list[str]
    edit_min_words: int
    no_diacritics_fraction: float
    review_random_fraction: float


class SelfHarmConfig(_Strict):
    seed: int
    data_dir: str
    guideline_path: str
    datagen_config_path: str
    batch_size: int
    load_in_4bit: bool
    corpora: dict[str, CorpusParams]
    models: dict[str, LLMSpec]
    labelers: list[str]
    generation: SamplingParams
    labeling: SamplingParams
    test: SelfHarmTestParams

    @model_validator(mode="after")
    def _names_are_consistent(self) -> Self:
        unknown_models = {*self.labelers, self.test.generator} - set(self.models)
        if unknown_models:
            raise ValueError(f"labelers/test.generator not in models: {sorted(unknown_models)}")
        unknown_corpora = set(self.test.edit_sources) - set(self.corpora)
        if unknown_corpora:
            raise ValueError(f"test.edit_sources not in corpora: {sorted(unknown_corpora)}")
        return self


# ------------------------------------------------------------------------------------ loading


def load_validated_configs(
    config_dir: str | Path = "configs",
) -> tuple[ModelConfig, TrainingConfig, APIConfig]:
    """
    Load and validate model/training/api configs.

    Args:
        config_dir: Directory containing the YAML config files

    Returns:
        tuple: (ModelConfig, TrainingConfig, APIConfig)
    """
    config_path = Path(config_dir)
    return (
        ModelConfig.from_yaml(config_path / "model_config.yaml"),
        TrainingConfig.from_yaml(config_path / "training_config.yaml"),
        APIConfig.from_yaml(config_path / "api_config.yaml"),
    )
