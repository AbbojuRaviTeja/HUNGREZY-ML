"""Central project paths and settings.

All code finds directories through `get_paths()`. No module hard-codes a path, so the
project runs the same from a notebook, a test, a script, or a Docker container.

Settings, highest priority first:
1. Real environment variables.
2. A `.env` file in the project root (gitignored; see `.env.example`).
3. Defaults.

HUNGREZY_ROOT      project root (default: the folder holding pyproject.toml)
HUNGREZY_DATA_DIR  where raw/interim/processed data lives (default: <root>/data).
                   Lets the large datasets sit on a different drive from the code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_SEED = 42


def _find_project_root() -> Path:
    """Use HUNGREZY_ROOT if set; otherwise walk up to the folder holding pyproject.toml."""
    env_root = os.environ.get("HUNGREZY_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Could not find the project root; set HUNGREZY_ROOT.")


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    root: Path
    data_dir: Path

    @property
    def data_raw(self) -> Path:
        """Untouched source files (Yelp JSON). Read-only by convention."""
        return self.data_dir / "raw"

    @property
    def data_interim(self) -> Path:
        """Intermediate outputs (raw JSON converted to typed Parquet, not yet cleaned)."""
        return self.data_dir / "interim"

    @property
    def data_processed(self) -> Path:
        """Cleaned, validated datasets ready for modelling."""
        return self.data_dir / "processed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    def ensure(self) -> ProjectPaths:
        """Create every output directory if it is missing. Safe to call more than once."""
        for d in (self.data_raw, self.data_interim, self.data_processed, self.models, self.figures):
            d.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(*, load_env_file: bool = True) -> ProjectPaths:
    if load_env_file:
        # override=False: a real environment variable always beats the .env file.
        load_dotenv(_find_project_root() / ".env", override=False)
    root = _find_project_root()
    env_data = os.environ.get("HUNGREZY_DATA_DIR")
    data_dir = Path(env_data).resolve() if env_data else root / "data"
    return ProjectPaths(root=root, data_dir=data_dir)
