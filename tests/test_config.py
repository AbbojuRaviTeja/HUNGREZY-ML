from pathlib import Path

import pytest

from hungrezy_ml.config import get_paths


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HUNGREZY_ROOT", raising=False)
    monkeypatch.delenv("HUNGREZY_DATA_DIR", raising=False)


def test_project_root_contains_pyproject():
    assert (get_paths(load_env_file=False).root / "pyproject.toml").is_file()


def test_env_var_overrides_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    assert get_paths(load_env_file=False).root == tmp_path.resolve()


def test_data_dir_defaults_to_root_data(monkeypatch, tmp_path):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    p = get_paths(load_env_file=False)
    assert p.data_raw == tmp_path.resolve() / "data" / "raw"


def test_data_dir_override_moves_only_data(monkeypatch, tmp_path):
    root, data = tmp_path / "code", tmp_path / "bigdisk"
    monkeypatch.setenv("HUNGREZY_ROOT", str(root))
    monkeypatch.setenv("HUNGREZY_DATA_DIR", str(data))
    p = get_paths(load_env_file=False)
    assert p.data_raw == data.resolve() / "raw"
    assert p.data_processed == data.resolve() / "processed"
    assert p.models == root.resolve() / "models"  # artifacts stay with the code


def test_env_file_is_read(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(f"HUNGREZY_DATA_DIR={tmp_path / 'fromfile'}\n")
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    assert get_paths().data_dir == (tmp_path / "fromfile").resolve()


def test_real_env_beats_env_file(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(f"HUNGREZY_DATA_DIR={tmp_path / 'fromfile'}\n")
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    monkeypatch.setenv("HUNGREZY_DATA_DIR", str(tmp_path / "fromenv"))
    assert get_paths().data_dir == (tmp_path / "fromenv").resolve()


def test_ensure_creates_dirs_and_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    p = get_paths(load_env_file=False)
    p.ensure()
    p.ensure()  # second call must not fail
    for d in (p.data_raw, p.data_interim, p.data_processed, p.models, p.figures):
        assert d.is_dir()


def test_paths_are_immutable(monkeypatch, tmp_path):
    monkeypatch.setenv("HUNGREZY_ROOT", str(tmp_path))
    p = get_paths(load_env_file=False)
    with pytest.raises(AttributeError):
        p.root = Path("/elsewhere")  # type: ignore[misc]
