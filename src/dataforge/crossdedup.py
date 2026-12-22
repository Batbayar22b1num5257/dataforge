"""Remove duplicates *between* sources that were cleaned in separate runs.

Each run removes exact and near duplicates inside its own source, but the
same page can sit in several sources: FineWeb-2 and CC-100 both come from
Common Crawl, and both hold copies of Mongolian Wikipedia. Shipping them as
separate configs would then double-count that text.

Sources are given in priority order. A record of a later source is removed
when it is a near duplicate (MinHash, same settings as the runs) of a record
of an earlier source, or when its url matches a pattern given for its source
(for example Wikipedia pages in a web crawl, which the Wikipedia config
already covers). Duplicates inside one source are left alone: its run
already dealt with them.

The first source is never changed. For every later source a new run
directory is written in the same layout as a pipeline run, so ``eval sample``,
``export`` and ``card`` work on it unchanged:

* ``kept.jsonl``: the run's kept lines minus the removed ones, byte for byte;
* ``rejected.jsonl``: the run's rejected lines, then the removed records with
  ``reason`` ``cross_duplicate`` (plus ``duplicate_of``, ``duplicate_source``,
  ``similarity``) or ``url_pattern`` (plus ``pattern``);
* ``stats.json`` / ``manifest.json``: the run's, with the kept counts updated
  and a ``cross_dedup`` section saying what was compared and removed.

Clusters are transitive as in the runs: a record is removed when its cluster
holds a record of an earlier source, and ``similarity`` is measured against
that cluster's representative.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from dataforge.neardup import MinHasher, NearDupConfig, find_duplicates, shingles

_BATCH = 512
_W: dict[str, Any] = {}


class CrossDedupError(ValueError):
    pass


def _init_worker(cfg: dict) -> None:
    c = NearDupConfig(**cfg)
    _W["cfg"] = c
    _W["hasher"] = MinHasher(c.num_perm, c.seed)


def _sig_batch(lines: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], list[str | None]]:
    cfg: NearDupConfig = _W["cfg"]
    hasher: MinHasher = _W["hasher"]
    sigs = np.empty((len(lines), cfg.num_perm), dtype=np.uint32)
    valid = np.zeros(len(lines), dtype=bool)
    ids, urls = [], []
    for i, line in enumerate(lines):
        obj = json.loads(line)
        text = obj.get("text")
        sh = shingles(text, cfg.shingle, cfg.ngram) if isinstance(text, str) else set()
        sigs[i] = hasher.signature(sh)
        valid[i] = bool(sh)
        ids.append(str(obj.get("id")))
        meta = obj.get("meta")
        url = meta.get("url") if isinstance(meta, dict) else None  # run output keeps source fields in meta
        urls.append(url if isinstance(url, str) else None)
    return sigs, valid, ids, urls


def _batches(path: Path):
    batch: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                batch.append(line)
                if len(batch) >= _BATCH:
                    yield batch
                    batch = []
    if batch:
        yield batch


def _signatures(path: Path, cfg: NearDupConfig, workers: int, log) -> tuple[np.ndarray, np.ndarray, list[str], list]:
    sigs, valid, ids, urls = [], [], [], []
    n = 0
    if workers > 1:
        from dataforge.pipeline import _bounded_map  # bounded read-ahead

        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(asdict(cfg),)) as pool:
            for s, v, i, u in _bounded_map(pool, _sig_batch, _batches(path), workers * 4):
                sigs.append(s), valid.append(v), ids.extend(i), urls.extend(u)
                n += len(i)
                if n % 100_000 < len(i):
                    log(f"{path.parent.name}: {n:,} signatures")
    else:
        _init_worker(asdict(cfg))
        for b in _batches(path):
            s, v, i, u = _sig_batch(b)
            sigs.append(s), valid.append(v), ids.extend(i), urls.extend(u)
    if not sigs:
        return np.empty((0, cfg.num_perm), dtype=np.uint32), np.empty(0, dtype=bool), [], []
    return np.concatenate(sigs), np.concatenate(valid), ids, urls


def cross_dedup(
    sources: list[tuple[str, str | Path]],
    out_dir: str | Path,
    cfg: NearDupConfig | None = None,
    url_patterns: dict[str, list[str]] | None = None,
    workers: int = 1,
    log=print,
) -> dict[str, Any]:
    """Compare runs in priority order and write cleaned copies of all but the first.

    ``sources`` is ``[(name, run_dir), ...]``, highest priority first.
    ``url_patterns`` maps a source name to regexes; a record whose url
    matches one is removed from that source. Returns a summary per source.
    """
    started = time.perf_counter()
    if len(sources) < 2:
        raise CrossDedupError("give at least two sources")
    names = [n for n, _ in sources]
    if len(set(names)) != len(names):
        raise CrossDedupError(f"source names must be unique: {names}")
    runs = {n: Path(d) for n, d in sources}
    for n, d in runs.items():
        for f in ("kept.jsonl", "rejected.jsonl", "stats.json", "manifest.json"):
            if not (d / f).is_file():
                raise CrossDedupError(f"{n}: {d / f} not found (is it a run directory?)")
    url_patterns = url_patterns or {}
    unknown = set(url_patterns) - set(names)
    if unknown:
        raise CrossDedupError(f"url patterns for unknown sources: {sorted(unknown)}")
    if names[0] in url_patterns:
        raise CrossDedupError(f"{names[0]} is the first source and is never changed; it takes no url patterns")
    compiled = {n: [re.compile(p) for p in ps] for n, ps in url_patterns.items()}

    if cfg is None:  # the settings the runs used, which must agree
        nd = [json.load(open(runs[n] / "manifest.json", encoding="utf-8"))["config"].get("neardup") for n in names]
        if any(x is None for x in nd) or any(x != nd[0] for x in nd):
            raise CrossDedupError("runs used different near-duplicate settings; pass a config explicitly")
        cfg = NearDupConfig(**{k: v for k, v in nd[0].items() if k != "enabled"})

    out_dir = Path(out_dir)
    targets = {n: out_dir / n for n in names[1:]}
    for t in targets.values():
        if t.exists():
            raise CrossDedupError(f"{t} exists; cross-dedup never overwrites")

    # 1. signatures for every kept record, sources concatenated in priority order
    all_sigs, all_valid, src_of, ids, urls = [], [], [], [], []
    for si, n in enumerate(names):
        t0 = time.perf_counter()
        s, v, i, u = _signatures(runs[n] / "kept.jsonl", cfg, workers, log)
        log(f"{n}: {len(i):,} records hashed in {time.perf_counter() - t0:.0f}s")
        all_sigs.append(s), all_valid.append(v), ids.extend(i), urls.extend(u)
        src_of.append(np.full(len(i), si, dtype=np.int16))
    sigs = np.concatenate(all_sigs)
    valid = np.concatenate(all_valid)
    src = np.concatenate(src_of)
    del all_sigs

    # 2. url patterns: removed records also stop taking part in matching
    url_hit: dict[int, str] = {}
    for si, n in enumerate(names):
        for rx in compiled.get(n, []):
            for k in np.flatnonzero(src == si):
                if k not in url_hit and urls[k] and rx.search(urls[k]):
                    url_hit[int(k)] = rx.pattern
    match_valid = valid.copy()
    if url_hit:
        match_valid[list(url_hit)] = False

    # 3. near duplicates; the earliest source wins a cluster
    bands, rows = cfg.lsh_params()
    t0 = time.perf_counter()
    dup_of, sim = find_duplicates(sigs, match_valid, cfg.threshold, bands, rows,
                                  priority=-src.astype(np.float64), seed=cfg.seed)
    log(f"matching: {time.perf_counter() - t0:.0f}s")
    del sigs

    # 4. write a cleaned copy of every later source
    summary: dict[str, Any] = {"first": names[0], "sources": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    offset = int((src == 0).sum())
    for si, n in enumerate(names[1:], start=1):
        count = int((src == si).sum())
        lo = offset
        offset += count
        drop: dict[int, dict] = {}
        for k in range(lo, lo + count):
            if k in url_hit:
                drop[k - lo] = {"reason": "url_pattern", "pattern": url_hit[k]}
            elif dup_of[k] >= 0 and src[dup_of[k]] < si:
                r = int(dup_of[k])
                drop[k - lo] = {"reason": "cross_duplicate", "duplicate_of": ids[r],
                                "duplicate_source": names[src[r]], "similarity": round(float(sim[k]), 4)}
        summary["sources"][n] = _write_source(n, runs[n], targets[n], drop, names[:si], cfg, url_patterns.get(n, []))
        log(f"{n}: removed {summary['sources'][n]['removed']:,} of {count:,}")
    summary["seconds"] = round(time.perf_counter() - started, 1)
    with open(out_dir / "cross_dedup.json", "x", encoding="utf-8") as f:
        json.dump({"runs": {n: str(d) for n, d in runs.items()}, "config": asdict(cfg),
                   "url_patterns": url_patterns, **summary}, f, ensure_ascii=False, indent=2)
    return summary


def _write_source(name: str, run: Path, target: Path, drop: dict[int, dict], against: list[str],
                  cfg: NearDupConfig, patterns: list[str]) -> dict[str, Any]:
    target.mkdir(parents=True)
    by_reason: Counter = Counter()
    by_source: Counter = Counter()
    chars = words = 0
    with open(run / "kept.jsonl", encoding="utf-8") as fin, \
            open(target / "kept.jsonl", "x", encoding="utf-8", newline="\n") as fk, \
            open(target / "removed.tmp", "x", encoding="utf-8", newline="\n") as fr:
        i = 0
        for line in fin:
            if not line.strip():
                continue
            d = drop.get(i)
            if d is None:
                fk.write(line if line.endswith("\n") else line + "\n")
            else:
                obj = json.loads(line)
                chars += len(obj.get("text") or "")
                words += len((obj.get("text") or "").split())
                by_reason[d["reason"]] += 1
                if "duplicate_source" in d:
                    by_source[d["duplicate_source"]] += 1
                obj.update(d)
                fr.write(json.dumps(obj, ensure_ascii=False) + "\n")
            i += 1
    with open(target / "rejected.jsonl", "xb") as out:
        for part in (run / "rejected.jsonl", target / "removed.tmp"):
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
    (target / "removed.tmp").unlink()

    removed = sum(by_reason.values())
    section = {"parent_run": str(run), "against": against, "removed": removed,
               "by_reason": dict(by_reason), "by_source": dict(by_source),
               "removed_words": words, "removed_chars": chars,
               "threshold": cfg.threshold, "num_perm": cfg.num_perm, "ngram": cfg.ngram,
               "url_patterns": patterns}

    stats = json.load(open(run / "stats.json", encoding="utf-8"))
    stats["records_kept"] -= removed
    stats["records_rejected"] += removed
    stats["kept_words"] -= words
    stats["kept_chars"] -= chars
    for r, c in by_reason.items():
        stats["rejected_by_reason"][r] = stats["rejected_by_reason"].get(r, 0) + c
    stats["cross_dedup"] = section
    man = json.load(open(run / "manifest.json", encoding="utf-8"))
    man["cross_dedup"] = section
    for fname, obj in (("stats.json", stats), ("manifest.json", man)):
        with open(target / fname, "x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    if (run / "run.log").is_file():
        shutil.copyfile(run / "run.log", target / "run.log")
    return {"records": i, "removed": removed, "by_reason": dict(by_reason),
            "by_source": dict(by_source), "removed_words": words}
