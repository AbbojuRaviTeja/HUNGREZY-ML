"""Keeps docs/data_dictionary.md in step with what the pipeline actually writes."""

import re
from pathlib import Path

import pytest

from conftest import make_business, make_review, make_tip, make_user, write_jsonl
from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.data.app_events import APP_EVENT_COLUMNS
from hungrezy_ml.data.ingest import convert_entity
from hungrezy_ml.data.pipeline import PROCESSED_TABLES, load_processed, run_pipeline
from hungrezy_ml.data.yelp_schema import get_spec

DICTIONARY = Path(__file__).resolve().parents[1] / "docs" / "data_dictionary.md"


def documented_columns() -> dict[str, set[str]]:
    """{table: {column, ...}} from the '## <table>.parquet' sections' first table column."""
    sections: dict[str, set[str]] = {}
    current = None
    for line in DICTIONARY.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^## (\w+)\.parquet$", line)
        if heading:
            current = heading.group(1)
            sections[current] = set()
        elif line.startswith("## "):
            current = None
        elif current:
            cell = re.match(r"^\| `(\w+)` \|", line)
            if cell:
                sections[current].add(cell.group(1))
    return sections


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dict")
    raw = tmp / "raw"
    write_jsonl(raw / get_spec("business").filename, [make_business(i) for i in range(5)])
    write_jsonl(raw / get_spec("review").filename, [make_review(i) for i in range(20)])
    write_jsonl(raw / get_spec("user").filename, [make_user(i) for i in range(7)])
    write_jsonl(raw / get_spec("tip").filename, [make_tip(i) for i in range(5)])
    write_jsonl(
        raw / get_spec("checkin").filename,
        [{"business_id": "b0", "date": "2016-04-26 19:49:16"}],
    )
    paths = ProjectPaths(root=tmp, data_dir=tmp)
    for e in ("business", "review", "user", "tip", "checkin"):
        convert_entity(e, raw, paths.data_interim)
    run_pipeline(paths)
    return paths


def test_every_processed_table_has_a_section():
    assert set(documented_columns()) == set(PROCESSED_TABLES) | {"app_events"}


def test_app_events_section_matches_columns():
    assert documented_columns()["app_events"] == set(APP_EVENT_COLUMNS)


@pytest.mark.parametrize("table", PROCESSED_TABLES)
def test_dictionary_matches_written_columns(processed, table):
    written = set(load_processed(table, paths=processed).columns)
    documented = documented_columns()[table]
    assert written - documented == set(), f"undocumented columns in {table}"
    assert documented - written == set(), f"documented columns {table} no longer has"
