from src.utils.json_io import read_json, read_jsonl, write_json, write_jsonl

ROWS = [{"id": 1, "text": "Hôm nay trời đẹp"}, {"id": 2, "text": "Tôi buồn"}]


def test_jsonl_round_trip_keeps_vietnamese_readable(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, ROWS)
    assert read_jsonl(path) == ROWS
    assert "Hôm nay trời đẹp" in path.read_text(encoding="utf-8")


def test_write_jsonl_appends(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, ROWS[:1])
    write_jsonl(path, ROWS[1:], append=True)
    assert read_jsonl(path) == ROWS


def test_write_jsonl_overwrites_by_default(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, ROWS)
    write_jsonl(path, ROWS[:1])
    assert read_jsonl(path) == ROWS[:1]


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id": 1}\n\n  \n{"id": 2}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"id": 1}, {"id": 2}]


def test_json_round_trip(tmp_path):
    path = tmp_path / "obj.json"
    obj = {"nhãn": "Vui", "values": [1, 2.5, None]}
    write_json(path, obj)
    assert read_json(path) == obj
    assert "nhãn" in path.read_text(encoding="utf-8")
