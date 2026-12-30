import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import hungrezy_ml
from conftest import make_business, make_review, write_jsonl
from hungrezy_ml.data import ingest
from hungrezy_ml.data.ingest import IngestError, check_raw_files, convert_entity, manifest_path
from hungrezy_ml.data.yelp_schema import ENTITIES, get_spec

# ---------- happy path ----------


@pytest.mark.parametrize("entity", list(ENTITIES))
def test_every_entity_converts_with_exact_schema(entity, raw_dir, out_dir):
    stats = convert_entity(entity, raw_dir, out_dir)
    assert stats is not None
    assert stats.rows_written == 25
    assert stats.rejected_rows == 0
    table = pq.read_table(stats.output)
    assert table.schema.equals(get_spec(entity).schema)
    assert table.num_rows == 25


def test_row_count_independent_of_chunk_size(raw_dir, out_dir, tmp_path):
    a = convert_entity("review", raw_dir, out_dir, chunk_size=1000)
    b = convert_entity("review", raw_dir, tmp_path / "other", chunk_size=4)  # forces 7 chunks
    ta, tb = pq.read_table(a.output), pq.read_table(b.output)
    assert ta.equals(tb)
    assert pq.ParquetFile(b.output).metadata.num_row_groups == 7


def test_rows_keep_source_order(raw_dir, out_dir):
    stats = convert_entity("review", raw_dir, out_dir, chunk_size=3)
    ids = pq.read_table(stats.output, columns=["review_id"]).column(0).to_pylist()
    assert ids == [f"r{i}" for i in range(25)]


def test_datetimes_are_parsed(raw_dir, out_dir):
    stats = convert_entity("review", raw_dir, out_dir)
    col = pq.read_table(stats.output).column("date")
    assert col.type == pa.timestamp("ms")
    assert col.null_count == 0
    assert str(col[0].as_py()) == "2019-01-10 12:30:00"


def test_nested_objects_stored_as_json_text(raw_dir, out_dir):
    stats = convert_entity("business", raw_dir, out_dir)
    attrs = pq.read_table(stats.output).column("attributes")[0].as_py()
    assert json.loads(attrs) == make_business(0)["attributes"]


def test_unicode_survives(raw_dir, out_dir):
    stats = convert_entity("review", raw_dir, out_dir)
    assert "café ✓" in pq.read_table(stats.output).column("text")[0].as_py()


def test_postal_code_keeps_leading_zero(raw_dir, out_dir):
    stats = convert_entity("business", raw_dir, out_dir)
    assert pq.read_table(stats.output).column("postal_code")[0].as_py() == "01234"


# ---------- nulls, missing and unknown keys ----------


def test_missing_key_becomes_null(tmp_path, out_dir):
    row = make_business(0)
    del row["hours"]
    row["attributes"] = None
    write_jsonl(tmp_path / "raw" / get_spec("business").filename, [row])
    stats = convert_entity("business", tmp_path / "raw", out_dir)
    t = pq.read_table(stats.output)
    assert t.column("hours")[0].as_py() is None
    assert t.column("attributes")[0].as_py() is None


def test_unknown_keys_are_counted_not_stored(tmp_path, out_dir):
    rows = [make_review(i) | {"surprise": 1} for i in range(3)]
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, rows)
    stats = convert_entity("review", tmp_path / "raw", out_dir)
    assert stats.unknown_keys == {"surprise": 3}
    assert "surprise" not in pq.read_schema(stats.output).names


# ---------- bad data ----------


def test_malformed_and_blank_lines_skipped_and_counted(tmp_path, out_dir):
    write_jsonl(
        tmp_path / "raw" / get_spec("review").filename,
        [make_review(i) for i in range(5)],
        extra_lines=[b"{not json", b"", b"[1, 2]", b"\xff\xfe broken utf8", b"   "],
    )
    stats = convert_entity("review", tmp_path / "raw", out_dir)
    assert stats.rows_written == 5
    assert stats.malformed_lines == 3
    assert stats.blank_lines == 2


def test_wrong_type_drops_only_that_row(tmp_path, out_dir):
    rows = [make_review(i) for i in range(6)]
    rows[2]["useful"] = "lots"  # not an int
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, rows)
    stats = convert_entity("review", tmp_path / "raw", out_dir, chunk_size=100)
    assert stats.type_error_rows == 1
    ids = pq.read_table(stats.output, columns=["review_id"]).column(0).to_pylist()
    assert ids == ["r0", "r1", "r3", "r4", "r5"]


def test_invalid_date_becomes_null_and_is_counted(tmp_path, out_dir):
    rows = [make_review(i) for i in range(3)]
    rows[1]["date"] = "yesterday"
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, rows)
    stats = convert_entity("review", tmp_path / "raw", out_dir)
    assert stats.invalid_datetimes == {"date": 1}
    assert pq.read_table(stats.output).column("date").null_count == 1


def test_strict_mode_fails_on_malformed_line(tmp_path, out_dir):
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, [make_review(0)], [b"{bad"])
    with pytest.raises(IngestError, match="malformed"):
        convert_entity("review", tmp_path / "raw", out_dir, strict=True)


def test_strict_mode_fails_on_bad_date(tmp_path, out_dir):
    row = make_review(0) | {"date": "nope"}
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, [row])
    with pytest.raises(IngestError):
        convert_entity("review", tmp_path / "raw", out_dir, strict=True)


def test_failed_run_leaves_no_output(tmp_path, out_dir):
    write_jsonl(tmp_path / "raw" / get_spec("review").filename, [make_review(0)], [b"{bad"])
    with pytest.raises(IngestError):
        convert_entity("review", tmp_path / "raw", out_dir, strict=True)
    assert list(out_dir.iterdir()) == []


def test_empty_file_gives_empty_table(tmp_path, out_dir):
    write_jsonl(tmp_path / "raw" / get_spec("tip").filename, [])
    stats = convert_entity("tip", tmp_path / "raw", out_dir)
    t = pq.read_table(stats.output)
    assert t.num_rows == 0
    assert t.schema.equals(get_spec("tip").schema)


# ---------- limit, incremental runs, manifest ----------


def test_limit_writes_separate_sample_file(raw_dir, out_dir):
    stats = convert_entity("review", raw_dir, out_dir, limit=10, chunk_size=3)
    assert stats.rows_written == 10
    assert stats.output.endswith("review.sample10.parquet")


def test_second_run_is_skipped_when_source_unchanged(raw_dir, out_dir):
    assert convert_entity("tip", raw_dir, out_dir) is not None
    assert convert_entity("tip", raw_dir, out_dir) is None
    assert convert_entity("tip", raw_dir, out_dir, force=True) is not None


def test_changed_source_triggers_rebuild(raw_dir, out_dir):
    convert_entity("tip", raw_dir, out_dir)
    src = raw_dir / get_spec("tip").filename
    st = src.stat()
    os.utime(src, (st.st_atime, st.st_mtime + 10))
    assert convert_entity("tip", raw_dir, out_dir) is not None


def test_manifest_records_lineage(raw_dir, out_dir):
    stats = convert_entity("business", raw_dir, out_dir)
    m = json.loads(manifest_path(out_dir / "business.parquet").read_text())
    assert m["rows_written"] == 25
    assert m["source_bytes"] == (raw_dir / get_spec("business").filename).stat().st_size
    assert m["package_version"] == hungrezy_ml.__version__
    assert m["created_at"] == stats.created_at


# ---------- errors and guards ----------


def test_missing_source_raises(tmp_path, out_dir):
    with pytest.raises(FileNotFoundError, match="business"):
        convert_entity("business", tmp_path / "nothing", out_dir)


def test_unknown_entity_raises(raw_dir, out_dir):
    with pytest.raises(ValueError, match="Unknown entity"):
        convert_entity("photos", raw_dir, out_dir)


@pytest.mark.parametrize("kwargs", [{"chunk_size": 0}, {"limit": 0}, {"limit": -5}])
def test_invalid_arguments_rejected(raw_dir, out_dir, kwargs):
    with pytest.raises(ValueError):
        convert_entity("tip", raw_dir, out_dir, **kwargs)


def test_low_disk_space_fails_before_writing(raw_dir, out_dir, monkeypatch):
    monkeypatch.setattr(ingest.shutil, "disk_usage", lambda _p: type("U", (), {"free": 0})())
    with pytest.raises(IngestError, match="Not enough free space"):
        convert_entity("review", raw_dir, out_dir)
    assert not any(out_dir.glob("*.parquet"))


def test_check_raw_files(raw_dir):
    (raw_dir / get_spec("tip").filename).unlink()
    found = check_raw_files(raw_dir)
    assert found["tip"] is None
    assert found["review"] > 0


# ---------- CLI ----------


def test_cli_converts_all(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    monkeypatch.setenv("HUNGREZY_DATA_DIR", str(tmp_path))
    assert ingest.main(["--entity", "all"]) == 0
    assert sorted(p.name for p in (tmp_path / "interim").glob("*.parquet")) == sorted(
        f"{e}.parquet" for e in ENTITIES
    )


def test_cli_reports_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    monkeypatch.setenv("HUNGREZY_DATA_DIR", str(tmp_path / "empty"))
    assert ingest.main(["--check"]) == 1
    assert ingest.main(["--entity", "review"]) == 1
