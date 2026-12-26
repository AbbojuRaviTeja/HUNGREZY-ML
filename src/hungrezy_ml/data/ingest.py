"""Stream Yelp JSON Lines files into typed Parquet files.

Design:
- **Bounded memory.** Files are read line by line and written in chunks (one Parquet row
  group per chunk), so the 5 GB review file never has to fit in RAM.
- **Fixed schema.** Every chunk is cast to the same Arrow schema (see yelp_schema.py).
- **Bad data is counted, not hidden.** Malformed JSON, rows with wrong types, unparseable
  dates and unexpected keys are counted in a manifest. `strict=True` fails on the first one.
- **Atomic output.** Writes go to a .tmp file, renamed only on success, so a crash never
  leaves a half-written Parquet file that looks valid.
- **Incremental.** A manifest records the source file's size and mtime. Re-running skips
  entities whose source has not changed (use force=True to rebuild).

Run:  uv run python -m hungrezy_ml.data.ingest --help
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hungrezy_ml import __version__
from hungrezy_ml.config import get_paths
from hungrezy_ml.data.yelp_schema import ENTITIES, YELP_DATETIME_FORMAT, EntitySpec, get_spec

log = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 100_000
# zstd-compressed Parquet is usually 20-40% of the JSON size; require 50% free to be safe.
FREE_SPACE_RATIO = 0.5


class IngestError(RuntimeError):
    pass


@dataclass
class IngestStats:
    entity: str
    source: str
    source_bytes: int
    source_mtime: float
    output: str
    limit: int | None
    rows_written: int = 0
    blank_lines: int = 0
    malformed_lines: int = 0
    type_error_rows: int = 0
    invalid_datetimes: dict[str, int] = field(default_factory=dict)
    unknown_keys: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    created_at: str = ""
    package_version: str = __version__

    @property
    def rejected_rows(self) -> int:
        return self.malformed_lines + self.type_error_rows


def manifest_path(output: Path) -> Path:
    return output.with_suffix(".manifest.json")


def _is_up_to_date(source: Path, output: Path, limit: int | None) -> bool:
    mpath = manifest_path(output)
    if not (output.is_file() and mpath.is_file()):
        return False
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    st = source.stat()
    return (
        m.get("source_bytes") == st.st_size
        and m.get("source_mtime") == st.st_mtime
        and m.get("limit") == limit
    )


def _check_free_space(source: Path, out_dir: Path) -> None:
    need = int(source.stat().st_size * FREE_SPACE_RATIO)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        raise IngestError(
            f"Not enough free space in {out_dir}: {free / 1e9:.1f} GB free, "
            f"about {need / 1e9:.1f} GB needed for {source.name}. "
            "Point HUNGREZY_DATA_DIR at a drive with more space."
        )


def _normalise_row(row: dict[str, Any], spec: EntitySpec) -> dict[str, Any]:
    """Serialise nested objects to JSON text so they fit a string column."""
    for col in spec.json_columns:
        val = row.get(col)
        if val is not None and not isinstance(val, str):
            row[col] = json.dumps(val, ensure_ascii=False, sort_keys=True)
    return row


def _rows_to_table(rows: list[dict[str, Any]], spec: EntitySpec, stats: IngestStats) -> pa.Table:
    staging = spec.staging_schema()
    try:
        table = pa.Table.from_pylist(rows, schema=staging)
    except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
        # Something in this chunk has the wrong type. Convert row by row so only the
        # offending rows are dropped, not the whole chunk.
        good = []
        for r in rows:
            try:
                pa.Table.from_pylist([r], schema=staging)
                good.append(r)
            except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError):
                stats.type_error_rows += 1
        table = pa.Table.from_pylist(good, schema=staging)

    for col in spec.datetime_columns:
        raw = table.column(col)
        parsed = pc.strptime(raw, format=YELP_DATETIME_FORMAT, unit="s", error_is_null=True)
        newly_null = pc.sum(pc.and_(pc.is_valid(raw), pc.is_null(parsed))).as_py() or 0
        if newly_null:
            stats.invalid_datetimes[col] = stats.invalid_datetimes.get(col, 0) + newly_null
        table = table.set_column(table.schema.get_field_index(col), col, parsed)

    return table.cast(spec.schema)


def convert_entity(
    entity: str,
    raw_dir: Path,
    out_dir: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    limit: int | None = None,
    strict: bool = False,
    force: bool = False,
) -> IngestStats | None:
    """Convert one Yelp JSON Lines file to Parquet. Returns None if it was already up to date."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive or None")

    spec = get_spec(entity)
    source = raw_dir / spec.filename
    if not source.is_file():
        raise FileNotFoundError(f"{source} not found. Put the Yelp JSON files in {raw_dir}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".sample{limit}" if limit else ""
    output = out_dir / f"{entity}{suffix}.parquet"

    if not force and _is_up_to_date(source, output, limit):
        log.info("%s: up to date, skipping (use --force to rebuild)", entity)
        return None
    _check_free_space(source, out_dir)

    st = source.stat()
    stats = IngestStats(
        entity=entity,
        source=str(source),
        source_bytes=st.st_size,
        source_mtime=st.st_mtime,
        output=str(output),
        limit=limit,
    )
    known = set(spec.schema.names)
    tmp = output.with_suffix(".parquet.tmp")
    started = time.perf_counter()

    writer = pq.ParquetWriter(tmp, spec.schema, compression="zstd")
    try:
        buf: list[dict[str, Any]] = []
        accepted = 0
        # Binary mode: json.loads decodes UTF-8 itself, and a bad byte sequence fails one
        # line instead of the whole file.
        with source.open("rb") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    stats.blank_lines += 1
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("line is not a JSON object")
                except (ValueError, UnicodeDecodeError) as exc:
                    if strict:
                        msg = f"{source.name}:{lineno}: malformed JSON ({exc})"
                        raise IngestError(msg) from exc
                    stats.malformed_lines += 1
                    continue

                for k in row.keys() - known:
                    stats.unknown_keys[k] = stats.unknown_keys.get(k, 0) + 1
                buf.append(_normalise_row(row, spec))
                accepted += 1

                if len(buf) >= chunk_size:
                    _flush(buf, spec, stats, writer, strict)
                    buf = []
                if limit is not None and accepted >= limit:
                    break
        if buf:
            _flush(buf, spec, stats, writer, strict)
    except BaseException:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()

    os.replace(tmp, output)  # atomic on the same filesystem
    stats.seconds = round(time.perf_counter() - started, 2)
    stats.created_at = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path(output).write_text(
        json.dumps(asdict(stats), indent=2, sort_keys=True), encoding="utf-8"
    )
    log.info(
        "%s: %d rows written, %d rejected, %.1fs -> %s",
        entity,
        stats.rows_written,
        stats.rejected_rows,
        stats.seconds,
        output,
    )
    return stats


def _flush(
    buf: list[dict[str, Any]],
    spec: EntitySpec,
    stats: IngestStats,
    writer: pq.ParquetWriter,
    strict: bool,
) -> None:
    before_type, before_dt = stats.type_error_rows, sum(stats.invalid_datetimes.values())
    table = _rows_to_table(buf, spec, stats)
    if strict and (
        stats.type_error_rows > before_type or sum(stats.invalid_datetimes.values()) > before_dt
    ):
        raise IngestError(f"{spec.name}: rows with invalid types or dates (strict mode)")
    if table.num_rows:
        writer.write_table(table)
        stats.rows_written += table.num_rows


def check_raw_files(raw_dir: Path) -> dict[str, int | None]:
    """Map each entity to its raw file size in bytes, or None if the file is missing."""
    out: dict[str, int | None] = {}
    for name, spec in ENTITIES.items():
        p = raw_dir / spec.filename
        out[name] = p.stat().st_size if p.is_file() else None
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Yelp JSON Lines files to Parquet.")
    parser.add_argument(
        "--entity",
        nargs="+",
        choices=[*ENTITIES, "all"],
        default=["all"],
        help="which files to convert (default: all)",
    )
    parser.add_argument("--limit", type=int, help="only the first N rows (writes a sample file)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--strict", action="store_true", help="fail on the first bad row")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    parser.add_argument("--check", action="store_true", help="only report which raw files exist")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = get_paths().ensure()
    log.info("raw dir: %s", paths.data_raw)

    found = check_raw_files(paths.data_raw)
    for name, size in found.items():
        log.info("  %-8s %s", name, f"{size / 1e9:.2f} GB" if size is not None else "MISSING")
    if args.check:
        return 0 if all(v is not None for v in found.values()) else 1

    entities = list(ENTITIES) if "all" in args.entity else args.entity
    missing = [e for e in entities if found[e] is None]
    if missing:
        log.error("missing raw files for: %s", ", ".join(missing))
        return 1

    for e in entities:
        convert_entity(
            e,
            paths.data_raw,
            paths.data_interim,
            chunk_size=args.chunk_size,
            limit=args.limit,
            strict=args.strict,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
