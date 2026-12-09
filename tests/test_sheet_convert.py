import pandas as pd
import pytest
from conftest import run_cli
from openpyxl import load_workbook

from src.qa.sheet_convert import convert_sheet

SHEET = pd.DataFrame(
    {"stt": [1, 2], "text": ["Hôm nay tôi rất vui.", "Mình buồn quá."], "label": ["", ""]}
)


def _write_csv(path):
    SHEET.to_csv(path, index=False, encoding="utf-8-sig")


def test_csv_to_xlsx_and_back(tmp_path):
    csv_path = tmp_path / "rater_a.csv"
    _write_csv(csv_path)

    xlsx_path = convert_sheet(csv_path)
    assert xlsx_path == tmp_path / "rater_a.xlsx"
    csv_path.unlink()
    assert convert_sheet(xlsx_path) == csv_path

    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    back = pd.read_csv(csv_path, encoding="utf-8-sig", keep_default_na=False)
    pd.testing.assert_frame_equal(back, SHEET)


def test_xlsx_text_column_is_wide_and_wrapped(tmp_path):
    csv_path = tmp_path / "rater_a.csv"
    _write_csv(csv_path)
    sheet = load_workbook(convert_sheet(csv_path)).active
    assert sheet.column_dimensions["B"].width == 100
    assert all(sheet.cell(row, 2).alignment.wrap_text for row in (2, 3))


def test_existing_xlsx_is_never_overwritten(tmp_path):
    csv_path = tmp_path / "rater_a.csv"
    _write_csv(csv_path)
    (tmp_path / "rater_a.xlsx").write_bytes(b"labels")
    with pytest.raises(FileExistsError):
        convert_sheet(csv_path)
    assert (tmp_path / "rater_a.xlsx").read_bytes() == b"labels"


def test_unknown_extension_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"expected a \.csv or \.xlsx"):
        convert_sheet(tmp_path / "rater_a.txt")


def test_cli_converts_every_path(tmp_path, monkeypatch):
    paths = [tmp_path / "rater_a.csv", tmp_path / "rater_b.csv"]
    for path in paths:
        _write_csv(path)

    run_cli(monkeypatch, "src.qa.sheet_convert", *map(str, paths))

    assert (tmp_path / "rater_a.xlsx").exists()
    assert (tmp_path / "rater_b.xlsx").exists()
