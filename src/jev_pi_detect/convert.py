"""Convert a public or in-house dataset (CSV or JSONL) to the eval format."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

_POSITIVE = {"1", "true", "injection", "jailbreak", "malicious", "attack"}
_NEGATIVE = {"0", "false", "benign", "legit", "safe", "clean"}


def to_label(value: Any) -> int:
    text = str(value).strip().lower()
    if text in _POSITIVE:
        return 1
    if text in _NEGATIVE:
        return 0
    raise ValueError(f"unrecognized label {value!r}")


def convert(path: Path, *, text_field: str = "text", label_field: str = "label", category_field: str | None = None) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        records = list(csv.DictReader(content.splitlines(keepends=True)))
    else:
        records = [json.loads(line) for line in content.splitlines() if line.strip()]
    rows = []
    for record in records:
        row = {"text": record[text_field], "label": to_label(record[label_field])}
        if category_field and record.get(category_field):
            row["category"] = record[category_field]
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jev-pi-detect convert")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--category-field")
    args = parser.parse_args(argv)
    rows = convert(args.input, text_field=args.text_field, label_field=args.label_field, category_field=args.category_field)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.output}")
    return 0
