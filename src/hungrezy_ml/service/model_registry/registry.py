"""Model registry: which bundle version serves, and whether it is safe to.

Selection
    * HUNGREZY_MODEL_VERSION pins one version. If it cannot be loaded the service starts
      WITHOUT a model (503 on model routes) rather than silently serving another one:
      a pin is an explicit decision (e.g. a rollback) and must not be overridden.
    * Otherwise versions are tried newest first, and the first one that passes every check
      serves. A broken newest build therefore falls back to the previous good one.

Checks, cheapest first
    1. metadata.json readable, bundle_format supported, package major version not newer
       than this code (an older service cannot know a newer layout)
    2. sha256 of bundle.joblib matches metadata (corruption / partial copy)
    3. unpickles to a ModelBundle
    4. data checks (validation.py): shapes, ids, ranges, finite values
Library versions recorded at build time are compared with the running ones: a different
MAJOR version of numpy / scipy / pandas / scikit-learn / joblib rejects the bundle (pickles
across majors are not guaranteed to load or to behave the same); a minor difference is
reported as a warning in /models/status.

Never retrains: loading only reads artifacts that the training pipeline produced.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hungrezy_ml import __version__
from hungrezy_ml.service.model_registry.bundle import (
    SUPPORTED_FORMATS,
    BundleIntegrityError,
    ModelBundle,
    library_versions,
    load_bundle,
)
from hungrezy_ml.service.model_registry.validation import BundleValidationError, validate_bundle

log = logging.getLogger("hungrezy.service.registry")


def _major(v: str) -> int:
    """Leading integer of a version string ("10.2.1" -> 10, "1.0.0rc1" -> 1). Compared as a
    number: as text, "10" < "9"."""
    m = re.match(r"\s*(\d+)", str(v))
    return int(m.group(1)) if m else -1


@dataclass
class VersionInfo:
    version: str
    created_at: str | None
    bundle_format: int
    compatible: bool
    reason: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class LoadResult:
    bundle: ModelBundle | None
    info: VersionInfo | None
    rejected: list[VersionInfo]
    loaded_at: str | None = None
    load_seconds: float | None = None


def check_metadata(meta: dict[str, Any]) -> tuple[str | None, list[str]]:
    """(reason it cannot serve or None, warnings)."""
    fmt = int(meta.get("bundle_format", 1))
    if fmt not in SUPPORTED_FORMATS:
        return f"bundle_format {fmt} not supported (supported: {sorted(SUPPORTED_FORMATS)})", []
    pkg = meta.get("package_version")
    if pkg and _major(pkg) > _major(__version__):
        return f"built by hungrezy-ml {pkg}, newer than this service ({__version__})", []
    warnings = []
    running = library_versions()
    for lib, built in (meta.get("library_versions") or {}).items():
        now = running.get(lib)
        if now is None or now == built:
            continue
        if _major(now) != _major(built):
            return f"{lib} {built} at build time, {now} now (major version differs)", []
        warnings.append(f"{lib} {built} at build time, {now} now")
    return None, warnings


class ModelRegistry:
    def __init__(self, models_dir: Path, pinned: str | None = None) -> None:
        self.models_dir = Path(models_dir)
        self.pinned = pinned

    def _meta(self, d: Path) -> dict[str, Any]:
        return json.loads((d / "metadata.json").read_text(encoding="utf-8"))

    def versions(self) -> list[VersionInfo]:
        """Every bundle on disk, newest first, with a metadata-level compatibility verdict."""
        if not self.models_dir.is_dir():
            return []
        out = []
        for d in sorted(self.models_dir.iterdir(), reverse=True):
            if not (d / "metadata.json").is_file():
                continue
            try:
                meta = self._meta(d)
            except (OSError, ValueError) as e:
                out.append(VersionInfo(d.name, None, 0, False, f"unreadable metadata: {e}"))
                continue
            reason, warnings = check_metadata(meta)
            out.append(
                VersionInfo(
                    version=d.name,
                    created_at=meta.get("created_at"),
                    bundle_format=int(meta.get("bundle_format", 1)),
                    compatible=reason is None,
                    reason=reason,
                    warnings=warnings,
                )
            )
        return out

    def _try(self, info: VersionInfo) -> ModelBundle:
        if not info.compatible:
            raise BundleIntegrityError(info.reason or "incompatible")
        bundle = load_bundle(self.models_dir / info.version)
        validate_bundle(bundle)
        return bundle

    def load(self) -> LoadResult:
        start = time.perf_counter()
        available = self.versions()
        if self.pinned is not None:
            available = [v for v in available if v.version == self.pinned] or [
                VersionInfo(self.pinned, None, 0, False, "pinned version not found")
            ]
        rejected: list[VersionInfo] = []
        for info in available:
            try:
                bundle = self._try(info)
            except (
                BundleIntegrityError,
                BundleValidationError,
                OSError,
                EOFError,
                ValueError,
                ImportError,
                AttributeError,
            ) as e:
                info.compatible, info.reason = False, info.reason or f"{type(e).__name__}: {e}"
                rejected.append(info)
                log.error(
                    "model version rejected", extra={"version": info.version, "reason": info.reason}
                )
                continue
            return LoadResult(
                bundle=bundle,
                info=info,
                rejected=rejected,
                loaded_at=datetime.now(UTC).isoformat(timespec="seconds"),
                load_seconds=round(time.perf_counter() - start, 3),
            )
        return LoadResult(bundle=None, info=None, rejected=rejected)


def describe(info: VersionInfo | None) -> dict[str, Any] | None:
    return asdict(info) if info is not None else None
