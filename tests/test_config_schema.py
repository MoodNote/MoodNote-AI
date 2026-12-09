import pytest
from conftest import CONFIG_DIR, load_config
from pydantic import ValidationError

from src.utils.config_schema import (
    DatagenConfig,
    ModelConfig,
    QAConfig,
    SelfHarmConfig,
    TrainingConfig,
    load_validated_configs,
)


def test_repo_configs_validate():
    load_validated_configs(CONFIG_DIR)
    DatagenConfig.from_yaml(CONFIG_DIR / "datagen_config.yaml")
    QAConfig.from_yaml(CONFIG_DIR / "qa_config.yaml")


def test_unknown_key_is_rejected():
    config = load_config("model_config.yaml")
    config["model"]["dropout"] = 0.1
    with pytest.raises(ValidationError, match="dropout"):
        ModelConfig.model_validate(config)


def test_num_labels_must_match_emotion_constants():
    config = load_config("model_config.yaml")
    config["model"]["num_labels"] = 6
    with pytest.raises(ValidationError, match="num_labels"):
        ModelConfig.model_validate(config)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("baseline", "nope", "baseline"),
        ("multi_seed_scenarios", ["real_only", "nope"], "multi_seed_scenarios"),
    ],
)
def test_ablation_scenarios_must_be_consistent(field, value, error):
    config = load_config("training_config.yaml")
    config["ablation"][field] = value
    with pytest.raises(ValidationError, match=error):
        TrainingConfig.model_validate(config)


def test_datagen_needs_exactly_two_models():
    config = load_config("datagen_config.yaml")
    del config["models"]["llama"]
    with pytest.raises(ValidationError, match="exactly 2"):
        DatagenConfig.model_validate(config)


def test_datagen_split_ratios_must_sum_to_one():
    config = load_config("datagen_config.yaml")
    config["generation"]["split_ratios"]["test"] = 0.2
    with pytest.raises(ValidationError, match="sum to 1"):
        DatagenConfig.model_validate(config)


def test_datagen_rejects_unknown_excluded_label():
    config = load_config("datagen_config.yaml")
    config["models"]["qwen"]["exclude_labels"] = ["Joy"]
    with pytest.raises(ValidationError, match="unknown labels"):
        DatagenConfig.model_validate(config)


def test_datagen_rejects_label_no_model_generates():
    config = load_config("datagen_config.yaml")
    config["models"]["qwen"]["exclude_labels"] = ["Disgust"]
    with pytest.raises(ValidationError, match="excluded by every model"):
        DatagenConfig.model_validate(config)


def test_generators_of_skips_excluding_models():
    config = DatagenConfig.from_yaml(CONFIG_DIR / "datagen_config.yaml")
    assert config.generators_of("Disgust") == ["qwen"]
    assert sorted(config.generators_of("Anger")) == ["llama", "qwen"]


def test_manual_audit_needs_two_raters():
    config = load_config("qa_config.yaml")
    config["manual_audit"]["raters"] = ["rater_a"]
    with pytest.raises(ValidationError, match="2 raters"):
        QAConfig.model_validate(config)


def test_self_harm_config_validates():
    SelfHarmConfig.from_yaml(CONFIG_DIR / "self_harm_config.yaml")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda c: c["labelers"].append("gpt"), "not in models: \\['gpt'\\]"),
        (lambda c: c["test"].update(generator="claude"), "not in models: \\['claude'\\]"),
        (lambda c: c["test"].update(edit_sources=["reddit"]), "not in corpora: \\['reddit'\\]"),
        (lambda c: c["models"]["gemma"].update(provider="azure"), "provider"),
    ],
)
def test_self_harm_names_must_exist(change, error):
    config = load_config("self_harm_config.yaml")
    change(config)
    with pytest.raises(ValidationError, match=error):
        SelfHarmConfig.model_validate(config)
