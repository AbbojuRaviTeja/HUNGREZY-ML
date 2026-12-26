"""Shared fixtures. All records here are synthetic, shaped like Yelp's files; none are real."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hungrezy_ml.data.yelp_schema import ENTITIES


def make_business(i: int) -> dict:
    return {
        "business_id": f"b{i}",
        "name": f"Place {i}",
        "address": f"{i} Main St",
        "city": "Testville",
        "state": "PA",
        "postal_code": "01234",
        "latitude": 39.9 + i * 0.001,
        "longitude": -75.1 - i * 0.001,
        "stars": 3.5,
        "review_count": 10 + i,
        "is_open": 1,
        "attributes": {"WiFi": "u'free'", "BusinessParking": "{'garage': False}"},
        "categories": "Restaurants, Pizza",
        "hours": {"Monday": "11:0-22:0"},
    }


def make_review(i: int) -> dict:
    return {
        "review_id": f"r{i}",
        "user_id": f"u{i % 7}",
        "business_id": f"b{i % 5}",
        "stars": float(1 + i % 5),
        "useful": i % 3,
        "funny": 0,
        "cool": 1,
        "text": f"Synthetic review {i} — café ✓",
        "date": f"2019-0{1 + i % 9}-1{i % 10} 12:3{i % 10}:00",
    }


def make_user(i: int) -> dict:
    row = {
        "user_id": f"u{i}",
        "name": f"User{i}",
        "review_count": i,
        "yelping_since": "2015-03-01 10:00:00",
        "useful": 1,
        "funny": 2,
        "cool": 3,
        "elite": "2017,2018",
        "friends": "u1, u2",
        "fans": 0,
        "average_stars": 4.1,
    }
    row.update(
        {
            f"compliment_{c}": 0
            for c in [
                "hot",
                "more",
                "profile",
                "cute",
                "list",
                "note",
                "plain",
                "cool",
                "funny",
                "writer",
                "photos",
            ]
        }
    )
    return row


def make_checkin(i: int) -> dict:
    return {"business_id": f"b{i}", "date": "2016-04-26 19:49:16, 2016-08-30 18:36:57"}


def make_tip(i: int) -> dict:
    return {
        "user_id": f"u{i}",
        "business_id": f"b{i}",
        "text": "Try the pie",
        "date": "2012-05-18 02:17:21",
        "compliment_count": 0,
    }


FACTORIES = {
    "business": make_business,
    "review": make_review,
    "user": make_user,
    "checkin": make_checkin,
    "tip": make_tip,
}


def write_jsonl(path: Path, rows: list, extra_lines: list[bytes] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False).encode("utf-8") + b"\n")
        for line in extra_lines or []:
            fh.write(line + b"\n")
    return path


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A raw dir holding a small, valid file for every entity."""
    d = tmp_path / "raw"
    for name, spec in ENTITIES.items():
        write_jsonl(d / spec.filename, [FACTORIES[name](i) for i in range(25)])
    return d


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "interim"
