"""Write the service's OpenAPI specification to docs/openapi.json.

    uv run python scripts/export_openapi.py

tests/test_api_integration.py fails if the committed file differs from what the code
generates, so the published spec cannot drift from the implementation.
"""

import json
import sys
from pathlib import Path

from hungrezy_ml.service.app import create_app
from hungrezy_ml.service.core.config import Settings

OUT = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"


def spec() -> str:
    app = create_app(settings=Settings(env="test", warmup=False, log_json=False))
    return json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    OUT.write_text(spec(), encoding="utf-8", newline="\n")
    print(OUT, file=sys.stderr)
