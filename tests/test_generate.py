import pytest

from src.data.synthetic.generate import clean_output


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
