"""Smoke tests: the environment matches what the project requires."""

import importlib
import sys

import pytest

import hungrezy_ml


def test_python_version_is_312():
    assert sys.version_info[:2] == (3, 12)


@pytest.mark.parametrize(
    "module",
    ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn"],
)
def test_core_dependency_imports(module):
    importlib.import_module(module)


def test_package_is_installed_from_src():
    # A src-layout package must be imported from the installed package, not from the repo root.
    assert "src" in hungrezy_ml.__file__.replace("\\", "/").split("/")
    assert hungrezy_ml.__version__ == "1.0.0rc1"


def test_matplotlib_works_headless(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out = tmp_path / "plot.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.stat().st_size > 0
