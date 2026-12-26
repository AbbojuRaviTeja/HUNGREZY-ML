import json

import pandas as pd
import pytest

from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.data.app_events import (
    clean_app_events,
    import_export,
    load_app_events,
    merge_app_events,
)
from hungrezy_ml.data.validation import validate

U = "app:6f1c2b1e-0000-4000-8000-000000000001"


def ev(i, **kw):
    row = {
        "export_version": 1,
        "event_id": str(i),
        "user_id": U,
        "business_id": "b1",
        "event_type": "click",
        "event_ts": "2026-12-01T10:30:00.000Z",
        "rank": 3,
        "model_version": "v1",
    }
    return row | kw


def test_clean_accepts_backend_rows_and_counts_every_rejection():
    rows = [
        ev(1),
        ev(2, event_type="save", rank=None, model_version=None),
        {"_malformed": True},
        ev(3, export_version=2),
        ev(4, user_id="yelp_user"),
        ev(5, event_type="review"),
        ev(6, event_ts="not a date"),
        ev(7, event_ts="2099-01-01T00:00:00Z"),
        ev(8, business_id="unknown"),
        ev(1),  # duplicate of the first
        ev(9, event_id="-4"),
        ev(10, user_id=None),
    ]
    out, rep = clean_app_events(rows, {"b1"}, as_of=pd.Timestamp("2026-12-27"))
    assert out["event_id"].tolist() == [1, 2]
    assert rep.rows_in == 12 and rep.rows_out == 2
    assert rep.dropped == {
        "malformed_json": 1,
        "unsupported_version": 1,
        "null_key": 1,
        "user_not_app_namespace": 1,
        "unknown_event_type": 1,
        "bad_event_id": 1,
        "unparseable_timestamp": 1,
        "timestamp_in_future": 1,
        "business_not_in_catalog": 1,
        "duplicate_event_id": 1,
    }
    assert sum(rep.dropped.values()) == rep.rows_in - rep.rows_out
    # "...Z" is converted to naive UTC, like every other timestamp in the project.
    assert out["event_ts"].iloc[0] == pd.Timestamp("2026-12-01 10:30:00")
    assert pd.isna(out["rank"].iloc[1]) and out["model_version"].iloc[1] == ""
    validate("app_events", out)


def test_merge_is_idempotent():
    a, _ = clean_app_events([ev(1), ev(2)], None)
    b, _ = clean_app_events([ev(2), ev(3)], None)
    merged, added = merge_app_events(a, b)
    assert merged["event_id"].tolist() == [1, 2, 3] and added == 1
    again, added2 = merge_app_events(merged, b)
    assert added2 == 0 and len(again) == 3


@pytest.fixture
def paths(tmp_path):
    p = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    p.ensure()
    pd.DataFrame({"business_id": ["b1", "b2"]}).to_parquet(p.data_processed / "restaurants.parquet")
    return p


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_import_appends_across_overlapping_exports(paths, tmp_path):
    assert load_app_events(paths).empty
    first, second = tmp_path / "e1.jsonl", tmp_path / "e2.jsonl"
    _write(first, [ev(1), ev(2, business_id="b2")])
    _write(second, [ev(2, business_id="b2"), ev(3, event_type="dismiss"), ev(4, business_id="zz")])
    r1 = import_export(first, paths)
    r2 = import_export(second, paths)
    assert (r1["added"], r1["total"]) == (2, 2)
    assert (r2["added"], r2["already_present"], r2["total"]) == (1, 1, 3)
    assert r2["cleaning"]["dropped"]["business_not_in_catalog"] == 1
    stored = load_app_events(paths)
    assert stored["event_id"].tolist() == [1, 2, 3]
    assert stored["event_type"].tolist() == ["click", "click", "dismiss"]
    assert not list(paths.data_processed.glob("*.tmp"))
