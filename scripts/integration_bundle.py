"""Build the synthetic model bundle used by HUNGREZY-B's ml-integration e2e test.

    uv run python scripts/integration_bundle.py <models-dir>

Restaurants b0..b20 (b0-b9 pizza, b10-b20 sushi, b7 closed), the same synthetic world as
tests/test_service.py. Synthetic data only: never use this bundle for real serving.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from hungrezy_ml.service.model_registry.bundle import build_bundle, save_bundle
from test_service import synthetic_data

if __name__ == "__main__":
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "models-integration")
    inter, rest = synthetic_data()
    path = save_bundle(build_bundle(inter, rest, version="vintegration", als_factors=4), out_dir)
    print(path)
