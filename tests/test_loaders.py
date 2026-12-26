import pandas as pd
import pytest

from hungrezy_ml.config import ProjectPaths
from hungrezy_ml.data.ingest import convert_entity
from hungrezy_ml.data.loaders import entity_info, load_entity


@pytest.fixture
def paths(raw_dir, tmp_path):
    p = ProjectPaths(root=tmp_path, data_dir=tmp_path)
    convert_entity("review", raw_dir, p.data_interim)
    convert_entity("review", raw_dir, p.data_interim, limit=5)
    return p


def test_load_all_columns(paths):
    df = load_entity("review", paths=paths)
    assert len(df) == 25
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_column_projection(paths):
    df = load_entity("review", columns=["user_id", "stars"], paths=paths)
    assert list(df.columns) == ["user_id", "stars"]


def test_filter_pushdown(paths):
    df = load_entity("review", columns=["stars"], filters=[("stars", ">=", 4.0)], paths=paths)
    assert len(df) == 10
    assert (df["stars"] >= 4).all()


def test_load_sample(paths):
    assert len(load_entity("review", sample=5, paths=paths)) == 5


def test_unknown_column_rejected(paths):
    with pytest.raises(ValueError, match="Unknown columns"):
        load_entity("review", columns=["nope"], paths=paths)


def test_missing_file_message_tells_how_to_fix(paths):
    with pytest.raises(FileNotFoundError, match=r"hungrezy_ml\.data\.ingest --entity user"):
        load_entity("user", paths=paths)


def test_entity_info_reads_metadata_only(paths):
    info = entity_info("review", paths=paths)
    assert info["rows"] == 25
    assert "text" in info["columns"]
    assert info["manifest"]["rows_written"] == 25
