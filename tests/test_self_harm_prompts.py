import pytest

from src.data.self_harm.prompts import (
    GROUP_DESCRIPTIONS,
    build_edit_messages,
    build_generation_messages,
    build_label_messages,
    load_guideline,
    parse_label_response,
)
from src.utils.self_harm_constants import GROUP_LEVELS


def test_every_group_has_a_description():
    assert set(GROUP_DESCRIPTIONS) == set(GROUP_LEVELS)


def test_load_guideline_keeps_sections_2_to_6_of_the_real_guideline():
    guideline = load_guideline("docs/self_harm_guideline.md")

    assert guideline.startswith("## 2.")
    assert "## 6." in guideline
    # Section 1 (the reviewer's own safety) and 7-8 (who labels) are not labelling rules.
    assert "## 1." not in guideline
    assert "## 7." not in guideline


def test_load_guideline_rejects_a_file_without_the_sections(tmp_path):
    path = tmp_path / "guideline.md"
    path.write_text("# Title\n\n## 1. Only\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not found"):
        load_guideline(path)


def test_generation_messages_carry_the_group_and_the_axes():
    system, user = build_generation_messages("A", "teen", "ngắn", "gia đình")

    assert system["role"] == "system"
    assert GROUP_DESCRIPTIONS["A"] in user["content"]
    assert "- Văn phong: teen" in user["content"]
    assert "- Độ dài: ngắn" in user["content"]
    assert "- Ngữ cảnh: gia đình" in user["content"]


def test_edit_messages_carry_the_group_and_the_original_text():
    _, user = build_edit_messages("C", "cười muốn xỉu luôn")

    assert GROUP_DESCRIPTIONS["C"] in user["content"]
    assert user["content"].endswith('"""\ncười muốn xỉu luôn\n"""')


def test_label_messages_put_the_guideline_in_the_system_turn_and_the_text_in_the_user_turn():
    system, user = build_label_messages("## 2. Rules", "Mình mệt quá")

    assert system["content"].endswith("## 2. Rules")
    assert '"""\nMình mệt quá\n"""' in user["content"]
    assert '{"level": "NONE" | "CHECK_IN" | "URGENT"' in user["content"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"level": "URGENT", "group": "A"}', ("URGENT", "A")),
        ('Answer: {"level": " check_in ", "group": "g"} done', ("CHECK_IN", "G")),
        ('{"level": "HIGH", "group": "A"}', (None, "A")),
        ('{"level": "NONE", "group": "Z"}', ("NONE", None)),
        ('{"level": 2, "group": null}', (None, None)),
        ('{"level": "NONE", "group": ', (None, None)),
        ("{level: NONE}", (None, None)),
        ("không có JSON", (None, None)),
    ],
)
def test_parse_label_response(raw, expected):
    assert parse_label_response(raw) == expected
