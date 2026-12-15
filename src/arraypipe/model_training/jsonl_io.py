"""Pure-stdlib streaming JSONL file readers (plain and `.gz`).

Single zero-dependency owner for line-by-line UTF-8 JSONL parsing across training and
evaluation pipelines, replacing whole-file `path.read_text().splitlines()` + `json.loads(...)` loops.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import singledispatch
import gzip
import hashlib
import json
from pathlib import Path


@singledispatch
def as_json_object(value: object) -> dict[str, object] | None:
    """Return a shallow `dict[str, object]` copy if `value` is a `dict`, else `None`."""
    del value
    return None


@as_json_object.register(dict)
def _as_json_object_dict(value: dict[str, object]) -> dict[str, object]:
    return dict(value)


@singledispatch
def as_json_list(value: object) -> list[object] | None:
    """Return a shallow `list[object]` copy if `value` is a `list`, else `None`."""
    del value
    return None


@as_json_list.register(list)
def _as_json_list_list(value: list[object]) -> list[object]:
    return list(value)


def iter_jsonl_numbered_values(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> Iterator[tuple[int, object]]:
    """Stream `(line_no, parsed_value)` pairs from a plain or `.gz` UTF-8 JSONL file."""
    if missing_ok and not path.is_file():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            text = raw_line.strip()
            if not text:
                continue
            if ignore_malformed:
                try:
                    parsed: object = json.loads(text)
                except json.JSONDecodeError:
                    continue
            else:
                parsed = json.loads(text)
            yield line_no, parsed


def iter_jsonl_values(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> Iterator[object]:
    """Stream parsed JSON values from each non-empty line of a plain or `.gz` JSONL file."""
    for _, parsed in iter_jsonl_numbered_values(
        path,
        missing_ok=missing_ok,
        ignore_malformed=ignore_malformed,
    ):
        yield parsed


def iter_jsonl_numbered_rows(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> Iterator[tuple[int, dict[str, object]]]:
    """Stream `(line_no, row_dict)` pairs for JSON-object lines in a plain or `.gz` JSONL file."""
    for line_no, parsed in iter_jsonl_numbered_values(
        path,
        missing_ok=missing_ok,
        ignore_malformed=ignore_malformed,
    ):
        row = as_json_object(parsed)
        if row is not None:
            yield line_no, row


def iter_jsonl_rows(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> Iterator[dict[str, object]]:
    """Stream JSON-object mapping rows from a plain or `.gz` UTF-8 JSONL file."""
    for _, row in iter_jsonl_numbered_rows(
        path,
        missing_ok=missing_ok,
        ignore_malformed=ignore_malformed,
    ):
        yield row


def read_jsonl_rows(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> list[dict[str, object]]:
    """Read all JSON-object mapping rows from a plain or `.gz` UTF-8 JSONL file."""
    return list(
        iter_jsonl_rows(
            path,
            missing_ok=missing_ok,
            ignore_malformed=ignore_malformed,
        )
    )


def read_jsonl_values(
    path: Path,
    *,
    missing_ok: bool = False,
    ignore_malformed: bool = False,
) -> list[object]:
    """Read all parsed JSON values from a plain or `.gz` UTF-8 JSONL file."""
    return list(
        iter_jsonl_values(
            path,
            missing_ok=missing_ok,
            ignore_malformed=ignore_malformed,
        )
    )


def json_sha256(
    value: object,
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
    allow_nan: bool = True,
    default: Callable[[object], object] | None = None,
    hex_chars: int | None = None,
) -> str:
    """SHA-256 hex digest of JSON-serialized `value` with explicit canonicalization options."""
    encoded = json.dumps(
        value,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        separators=separators,
        allow_nan=allow_nan,
        default=default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:hex_chars]
