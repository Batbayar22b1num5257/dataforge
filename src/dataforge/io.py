"""Streaming readers and writers for dataset files.

Readers yield one ``Record`` at a time so large files never have to fit in
memory (plain JSON arrays are the exception: the format requires a full parse).
A malformed row becomes a Record with ``error`` set instead of stopping the run.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import hashlib
import json
import lzma
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMATS = ("txt", "jsonl", "json", "csv", "parquet")
# Text formats may be compressed; the file is then decompressed while streaming.
_COMPRESSED = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}


def _base_path(path: Path) -> Path:
    """``mn.txt.xz`` -> ``mn.txt``: the path that names the format and the ids."""
    return path.with_suffix("") if path.suffix.lower() in _COMPRESSED else path


def _open_binary(path: Path):
    opener = _COMPRESSED.get(path.suffix.lower())
    return opener(path, "rb") if opener else open(path, "rb")


@dataclass
class Record:
    id: str
    text: str | None
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def detect_format(path: Path) -> str:
    ext = _base_path(path).suffix.lower().lstrip(".")
    if ext in ("ndjson",):
        return "jsonl"
    if ext in FORMATS:
        return ext
    raise ValueError(f"cannot infer format from extension {path.suffix!r}; pass format= one of {FORMATS}")


def _text_encoding(path: Path) -> str:
    with _open_binary(path) as f:
        head = f.read(4)
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    return "utf-8-sig"


def _open_text(path: Path, newline: str | None = None):
    # errors="replace" keeps the run going; normalization flags U+FFFD later.
    enc = _text_encoding(path)
    opener = _COMPRESSED.get(path.suffix.lower())
    if opener:
        return opener(path, "rt", encoding=enc, errors="replace", newline=newline)
    return open(path, encoding=enc, errors="replace", newline=newline)


def _from_obj(obj: Any, rid: str, text_field: str, id_field: str | None) -> Record:
    if not isinstance(obj, dict):
        return Record(rid, None, error=f"expected an object, got {type(obj).__name__}")
    if id_field and obj.get(id_field) is not None:
        rid = str(obj[id_field])
    if text_field not in obj:
        return Record(rid, None, error=f"missing field {text_field!r}")
    value = obj[text_field]
    meta = {k: v for k, v in obj.items() if k != text_field and k != id_field}
    if value is None:
        return Record(rid, None, meta)
    if not isinstance(value, str):
        return Record(rid, None, meta, error=f"field {text_field!r} is {type(value).__name__}, not text")
    return Record(rid, value, meta)


def iter_records(
    path: str | Path,
    *,
    fmt: str | None = None,
    text_field: str = "text",
    id_field: str | None = None,
    txt_mode: str = "line",
) -> Iterator[Record]:
    path = Path(path)
    fmt = fmt or detect_format(path)
    stem = _base_path(path).stem

    if fmt == "txt":
        if txt_mode not in ("line", "paragraph"):
            raise ValueError(f"txt_mode must be line or paragraph, got {txt_mode!r}")
        with _open_text(path) as f:
            if txt_mode == "line":
                for lineno, line in enumerate(f, 1):
                    line = line.rstrip("\n")
                    if line.strip():
                        yield Record(f"{stem}:L{lineno}", line)
            else:
                buf: list[str] = []
                para = 0
                for line in f:
                    if line.strip():
                        buf.append(line.rstrip("\n"))
                    elif buf:
                        para += 1
                        yield Record(f"{stem}:P{para}", "\n".join(buf))
                        buf = []
                if buf:
                    yield Record(f"{stem}:P{para + 1}", "\n".join(buf))

    elif fmt == "jsonl":
        with _open_text(path) as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rid = f"{stem}:L{lineno}"
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    yield Record(rid, None, error=f"invalid JSON: {e.msg}")
                    continue
                yield _from_obj(obj, rid, text_field, id_field)

    elif fmt == "json":
        with _open_text(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            lists = [v for v in data.values() if isinstance(v, list)]
            if len(lists) != 1:
                raise ValueError("JSON object must contain exactly one list of records")
            data = lists[0]
        if not isinstance(data, list):
            raise ValueError("JSON file must be a list of records")
        for i, obj in enumerate(data):
            yield _from_obj(obj, f"{stem}:{i}", text_field, id_field)

    elif fmt == "csv":
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        with _open_text(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or text_field not in reader.fieldnames:
                raise ValueError(f"CSV has no column {text_field!r}; columns: {reader.fieldnames}")
            for i, row in enumerate(reader, 1):
                yield _from_obj(row, f"{stem}:R{i}", text_field, id_field)

    elif fmt == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise RuntimeError("reading Parquet needs pyarrow: pip install 'dataforge[parquet]'") from e
        pf = pq.ParquetFile(path)
        i = 0
        for batch in pf.iter_batches(batch_size=10_000):
            for obj in batch.to_pylist():
                yield _from_obj(obj, f"{stem}:{i}", text_field, id_field)
                i += 1
    else:
        raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = None
        self.count = 0

    def __enter__(self) -> "JsonlWriter":
        self._f = open(self.path, "x", encoding="utf-8", newline="\n")  # "x": never overwrite
        return self

    def write(self, obj: dict) -> None:
        self._f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.count += 1

    def write_raw(self, line: str) -> None:
        """Write an already-serialized JSON line unchanged."""
        self._f.write(line)
        self.count += 1

    def __exit__(self, *exc) -> None:
        self._f.close()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
