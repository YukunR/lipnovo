"""Small shared helpers: config loading and JSONL iteration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Iterator

import orjson
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def iter_jsonl(path: str | Path, limit: int | None = None) -> Iterator[dict]:
    """Yield parsed records from a (possibly huge) JSONL file."""
    n = 0
    with open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield orjson.loads(line)
            n += 1
            if limit is not None and n >= limit:
                return


def count_lines(path: str | Path) -> int:
    n = 0
    with open(path, "rb") as fh:
        for _ in fh:
            n += 1
    return n
