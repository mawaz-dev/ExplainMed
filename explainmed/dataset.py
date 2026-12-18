"""Generate and validate fictional review-flag records (no medical units)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

from explainmed.validation import strict_json

FEATURES = ("signal_a", "signal_b", "signal_c", "history_index")
HEADER = ("record_id", "cohort", *FEATURES, "review_flag")
COHORTS = ("alpha", "beta")
MAX_ROWS = 20_000
MIN_GENERATED = 80
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Record:
    record_id: str
    cohort: str
    signal_a: float
    signal_b: float
    signal_c: float
    history_index: float
    review_flag: int

    def features(self) -> tuple[float, ...]:
        return tuple(getattr(self, field) for field in FEATURES)


def _probability(logit: float) -> float:
    return 1 / (1 + math.exp(-logit))


def generate(seed: int, rows: int) -> list[Record]:
    """Deterministic artificial statistical relationship, not a disease model."""
    if type(seed) is not int or not -(2**31) <= seed < 2**31:
        raise ValueError("Seed must be a signed 32-bit integer")
    if type(rows) is not int or not MIN_GENERATED <= rows <= MAX_ROWS:
        raise ValueError(f"Rows must be in {MIN_GENERATED}–{MAX_ROWS}")
    rng = random.Random(seed)
    result = []
    for i in range(rows):
        cohort = COHORTS[int(rng.random() >= 0.5)]
        a = round(4 * rng.random() - 2, 6)
        b = round(4 * rng.random() - 2, 6)
        c = round(0.5 * a + 2 * rng.random() - 1, 6)
        h = round(2 * rng.random() - 1, 6)
        # Deliberate stochastic labels and an interaction; no real clinical meaning.
        logit = -0.35 + 1.15*a - 0.9*b + 0.6*c + 0.75*h + 0.5*a*b
        logit += 0.2 if cohort == "beta" else -0.2
        flag = int(rng.random() < _probability(logit))
        result.append(Record(f"SYN-{i+1:06d}", cohort, a, b, c, h, flag))
    return result


def _validate(record: Record) -> None:
    if not re.fullmatch(r"SYN-[0-9]{6}", record.record_id):
        raise ValueError("Invalid synthetic record ID")
    if record.cohort not in COHORTS:
        raise ValueError("Invalid fictional cohort")
    if any(not math.isfinite(x) or not -5 <= x <= 5 for x in record.features()):
        raise ValueError("Signals must be finite and within [-5, 5]")
    if type(record.review_flag) is not int or record.review_flag not in (0, 1):
        raise ValueError("Review flag must be 0 or 1")


def encode(records: list[Record]) -> bytes:
    if not 1 <= len(records) <= MAX_ROWS:
        raise ValueError("Invalid dataset row count")
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(HEADER)
    seen = set()
    for record in records:
        _validate(record)
        if record.record_id in seen:
            raise ValueError("Duplicate synthetic record ID")
        seen.add(record.record_id)
        writer.writerow((record.record_id, record.cohort, *(
            format(x, ".6f") for x in record.features()), record.review_flag))
    return output.getvalue().encode("utf-8")


def read_records(path: str | Path) -> list[Record]:
    source = Path(path)
    if source.stat().st_size > 4_000_000:
        raise ValueError("CSV exceeds size limit")
    records, seen = [], set()
    try:
        with source.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != list(HEADER):
                raise ValueError("Unexpected CSV header")
            for line, row in enumerate(reader, 2):
                if len(records) >= MAX_ROWS or len(row) != len(HEADER):
                    raise ValueError(f"Invalid row shape or count at line {line}")
                if row[-1] not in ("0", "1"):
                    raise ValueError(f"Invalid flag at line {line}")
                try:
                    record = Record(row[0], row[1], *map(float, row[2:6]), int(row[-1]))
                    _validate(record)
                except ValueError as exc:
                    raise ValueError(f"Invalid row at line {line}: {exc}") from exc
                if record.record_id in seen:
                    raise ValueError(f"Duplicate ID at line {line}")
                seen.add(record.record_id)
                records.append(record)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Invalid CSV encoding or syntax") from exc
    if not records:
        raise ValueError("Dataset is empty")
    return records


def summarize(records: list[Record]) -> dict:
    if not records:
        raise ValueError("Dataset is empty")
    cohorts = {}
    for cohort in COHORTS:
        subset = [r for r in records if r.cohort == cohort]
        positives = sum(r.review_flag for r in subset)
        cohorts[cohort] = {"rows": len(subset), "flags": positives,
                           "flag_rate": round(positives / len(subset), 6) if subset else None}
    count = sum(r.review_flag for r in records)
    return {"rows": len(records), "flags": count, "flag_rate": round(count/len(records), 6),
            "cohorts": cohorts}


def manifest(seed: int, records: list[Record], data: bytes) -> dict:
    return {"schema_version": SCHEMA_VERSION, "synthetic_only": True, "seed": seed,
            "sha256": hashlib.sha256(data).hexdigest(), "features": list(FEATURES),
            "target": "review_flag", "summary": summarize(records)}


def export_dataset(destination: str | Path, *, seed: int, rows: int) -> dict:
    records = generate(seed, rows)
    content = encode(records)
    info = manifest(seed, records, content)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=False)
    (output/"records.csv").write_bytes(content)
    (output/"dataset.json").write_text(json.dumps(info, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return info


def verify_dataset(directory: str | Path) -> dict:
    root = Path(directory)
    metadata = root/"dataset.json"
    if metadata.stat().st_size > 16_384:
        raise ValueError("Dataset manifest too large")
    try:
        info = strict_json(metadata.read_text(encoding="utf-8"))
        seed, rows = info["seed"], info["summary"]["rows"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid dataset manifest") from exc
    records = read_records(root/"records.csv")
    generated = generate(seed, rows)
    data = encode(generated)
    expected = manifest(seed, generated, data)
    if records != generated or (root/"records.csv").read_bytes() != data or json.dumps(info, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Dataset or manifest does not match seeded provenance")
    return expected
