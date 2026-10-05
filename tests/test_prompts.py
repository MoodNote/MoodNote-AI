import pytest

from src.data.synthetic.prompts import (
    LABEL_DESCRIPTIONS,
    build_audit_messages,
    build_generation_messages,
    parse_audit_response,
)


def test_generation_messages_fill_label_and_axes():
    system, user = build_generation_messages("Fear", "hài hước", "ngắn", "gia đình")
    assert system["role"] == "system"
    assert user["role"] == "user"
    label_vi, description = LABEL_DESCRIPTIONS["Fear"]
    for part in (label_vi, description, "hài hước", "ngắn", '"gia đình"'):
        assert part in user["content"]
    assert "{" not in user["content"]


def test_generation_messages_reject_unknown_label():
    with pytest.raises(KeyError):
        build_generation_messages("Joy", "a", "b", "c")


def test_audit_messages_list_every_label():
    _, user = build_audit_messages("Hôm nay tôi vui.")
    assert "Hôm nay tôi vui." in user["content"]
    assert all(f"- {name}:" in user["content"] for name in LABEL_DESCRIPTIONS)
    assert '{"label":' in user["content"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"label": "Anger", "natural": true}', ("Anger", True)),
        ('Đáp án: {"label": " sadness ", "natural": false} xong.', ("Sadness", False)),
        ('{"label": "Joy", "natural": true}', (None, True)),
        ('{"label": "Fear", "natural": "yes"}', ("Fear", None)),
        ('{"label": 3}', (None, None)),
        ("không có JSON", (None, None)),
        ('{"label": Anger}', (None, None)),
    ],
)
def test_parse_audit_response(raw, expected):
    assert parse_audit_response(raw) == expected
