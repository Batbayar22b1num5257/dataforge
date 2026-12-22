"""Export a run's kept records as Hugging Face-ready Parquet shards.

Layout (matches ``card_template.md``)::

    <out>/data/<config>/train-00000-of-00003.parquet

Columns: ``id``, ``text``, ``quality``, ``lang_confidence``, plus ``url`` and
``title`` when the source records carry them (Wikipedia: needed for
attribution under CC BY-SA). Existing shard files are never overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SHARD_ROWS = 100_000


def _rows(kept: Path):
    with open(kept, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def export_run(run_dir: str | Path, out_dir: str | Path, config: str, shard_rows: int = SHARD_ROWS) -> dict[str, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("export needs pyarrow: pip install 'dataforge[parquet]'") from e

    kept = Path(run_dir) / "kept.jsonl"
    if not config.isidentifier():
        raise ValueError(f"config name must be a simple identifier, got {config!r}")
    # one cheap pass to size shards and decide which meta columns exist
    n = 0
    has_url = has_title = False
    for row in _rows(kept):
        n += 1
        meta = row.get("meta") or {}
        has_url |= "url" in meta
        has_title |= "title" in meta
    shards = max(1, -(-n // shard_rows))
    dest = Path(out_dir) / "data" / config
    names = [f"train-{i:05d}-of-{shards:05d}.parquet" for i in range(shards)]
    clash = [m for m in names if (dest / m).exists()] or ([p.name for p in dest.glob("*.parquet")] if dest.exists() else [])
    if clash:
        raise FileExistsError(f"{dest} already has Parquet files ({clash[0]}...); use a new output directory")
    dest.mkdir(parents=True, exist_ok=True)

    fields = [pa.field("id", pa.string()), pa.field("text", pa.string())]
    if has_url:
        fields.append(pa.field("url", pa.string()))
    if has_title:
        fields.append(pa.field("title", pa.string()))
    fields += [pa.field("quality", pa.float32()), pa.field("lang_confidence", pa.float32())]
    schema = pa.schema(fields)

    def table(batch: list[dict]) -> "pa.Table":
        cols: dict[str, list] = {f.name: [] for f in fields}
        for r in batch:
            meta = r.get("meta") or {}
            cols["id"].append(str(r["id"]))
            cols["text"].append(r["text"])
            if has_url:
                cols["url"].append(meta.get("url"))
            if has_title:
                cols["title"].append(meta.get("title"))
            cols["quality"].append(r.get("quality"))
            cols["lang_confidence"].append(r.get("lang_confidence"))
        return pa.table(cols, schema=schema)

    written, batch, shard = 0, [], 0
    for row in _rows(kept):
        batch.append(row)
        if len(batch) == shard_rows:
            pq.write_table(table(batch), dest / names[shard], compression="zstd")
            written += len(batch)
            batch, shard = [], shard + 1
    if batch or shard == 0:
        pq.write_table(table(batch), dest / names[shard], compression="zstd")
        written += len(batch)
    return {"config": config, "rows": written, "shards": shards, "columns": [f.name for f in fields],
            "path": str(dest)}
