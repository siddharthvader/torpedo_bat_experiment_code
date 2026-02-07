"""I/O helpers for logging and results."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict

from .geometry import BatParams
from .inertial import BatInertials


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def serialize(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, BatParams):
        return asdict(obj)
    if isinstance(obj, BatInertials):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: serialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serialize(v) for v in obj]
    return obj


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serialize(data), f, indent=2)


def save_csv(path: str, rows: list, fieldnames: list) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_jsonl(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(serialize(row)) + "\n")
