"""Near-duplicate detection with MinHash and banded LSH.

Two passes over a JSONL file:

1. Compute a MinHash signature for every record and keep all signatures in
   one ``uint32`` array (``num_perm * 4`` bytes per record: 512 B at 128).
2. For each LSH band, hash the band of every signature, sort, and take runs
   of equal keys as candidate groups. A candidate is linked only when its
   estimated Jaccard similarity reaches the threshold, then union-find merges
   links into clusters. Sorting instead of per-band dicts keeps memory at a
   few bytes per record and band.

Each cluster keeps one record (the first, the longest or the highest
quality) and the others are reported with the id they duplicate and their
estimated similarity to it. Linking is transitive: if A~B and B~C, all three
form one cluster even when A and C are below the threshold.

The result depends only on the input and the config (the seed fixes the
permutations), so runs are reproducible.
"""

from __future__ import annotations

import json
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dataforge.dedup import canonical

# LSH false negatives are lost duplicates, while false positives only cost a
# signature comparison (every candidate is verified), so weight misses heavily.
# On a 100k-document benchmark this raised recall at J>=0.85 from ~0.80 to 0.96-0.98
# with no extra false removals (see README).
LSH_FP_WEIGHT = 0.05


@dataclass
class NearDupConfig:
    enabled: bool = True
    threshold: float = 0.8  # estimated Jaccard similarity at or above which records are duplicates
    num_perm: int = 128
    shingle: str = "word"  # word | char
    ngram: int = 5
    seed: int = 42
    keep: str = "first"  # first | longest | quality
    bands: int | None = None  # chosen from threshold and num_perm when unset

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if self.num_perm < 2:
            raise ValueError("num_perm must be at least 2")
        if self.shingle not in ("word", "char"):
            raise ValueError("shingle must be 'word' or 'char'")
        if self.ngram < 1:
            raise ValueError("ngram must be at least 1")
        if self.keep not in ("first", "longest", "quality"):
            raise ValueError("keep must be 'first', 'longest' or 'quality'")
        if self.bands is not None and not 1 <= self.bands <= self.num_perm:
            raise ValueError("bands must be between 1 and num_perm")

    def lsh_params(self) -> tuple[int, int]:
        if self.bands is not None:
            return self.bands, self.num_perm // self.bands
        return optimal_bands(self.threshold, self.num_perm)


def optimal_bands(threshold: float, num_perm: int, fp_weight: float = LSH_FP_WEIGHT) -> tuple[int, int]:
    """(bands, rows) minimizing weighted false-positive + false-negative area.

    The probability that two records with Jaccard s share a band is
    1 - (1 - s**rows) ** bands; this picks the S-curve whose step sits at the
    threshold.
    """
    steps = 200

    def area(lo: float, hi: float, f) -> float:
        if hi <= lo:
            return 0.0
        h = (hi - lo) / steps
        return sum(f(lo + (i + 0.5) * h) for i in range(steps)) * h

    best = (1, num_perm)
    best_err = float("inf")
    for b in range(1, num_perm + 1):
        for r in range(1, num_perm // b + 1):
            fp = area(0.0, threshold, lambda s: 1 - (1 - s**r) ** b)
            fn = area(threshold, 1.0, lambda s: (1 - s**r) ** b)
            err = fp_weight * fp + (1 - fp_weight) * fn
            if err < best_err:
                best, best_err = (b, r), err
    return best


def shingles(text: str, kind: str = "word", n: int = 5) -> set[str]:
    """Shingles of the canonical form (case- and punctuation-insensitive)."""
    c = canonical(text)
    if not c:
        return set()
    if kind == "word":
        words = c.split()
        if len(words) <= n:
            return {" ".join(words)}
        return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    if len(c) <= n:
        return {c}
    return {c[i:i + n] for i in range(len(c) - n + 1)}


class MinHasher:
    """MinHash with multiply-add-shift permutations.

    Each shingle is mapped to 32 bits with CRC32, then permutation i is
    ``(a_i * x + b_i) mod 2**64 >> 32`` with random 64-bit a_i (odd) and b_i:
    Dietzfelbinger's 2-universal family for 32-bit keys, no modulo needed.
    """

    def __init__(self, num_perm: int = 128, seed: int = 42):
        rng = np.random.RandomState(seed)
        self.num_perm = num_perm
        self.a = rng.randint(0, np.iinfo(np.uint64).max, size=num_perm, dtype=np.uint64) | np.uint64(1)
        self.b = rng.randint(0, np.iinfo(np.uint64).max, size=num_perm, dtype=np.uint64)

    def signature(self, shingle_set: set[str]) -> np.ndarray:
        if not shingle_set:
            return np.full(self.num_perm, np.iinfo(np.uint32).max, dtype=np.uint32)
        hv = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in shingle_set), dtype=np.uint64, count=len(shingle_set))
        phv = (np.outer(hv, self.a) + self.b) >> np.uint64(32)  # uint64 wraps on overflow by design
        return phv.min(axis=0).astype(np.uint32)


def jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if rx < ry:
                self.parent[ry] = rx
            else:
                self.parent[rx] = ry


def find_duplicates(
    sigs: np.ndarray,
    valid: np.ndarray,
    threshold: float,
    bands: int,
    rows: int,
    priority: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (dup_of, similarity) per record; dup_of is -1 for kept records.

    ``priority`` decides which record of a cluster survives (highest wins,
    ties go to the earliest record); by default the earliest survives.
    """
    n = len(sigs)
    dup_of = np.full(n, -1, dtype=np.int64)
    similarity = np.zeros(n, dtype=np.float32)
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return dup_of, similarity

    uf = _UnionFind(n)
    mult = np.random.RandomState(seed + 1).randint(1, 1 << 62, size=rows, dtype=np.uint64) | np.uint64(1)
    vsigs = sigs[idx]
    for bi in range(bands):
        band = vsigs[:, bi * rows:(bi + 1) * rows].astype(np.uint64)
        keys = (band * mult).sum(axis=1, dtype=np.uint64)
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        sizes = np.diff(np.r_[starts, len(sk)])
        for s, size in zip(starts[sizes > 1], sizes[sizes > 1]):
            members = order[s:s + size]  # positions in vsigs, ascending (stable sort)
            first = members[0]
            sims = (vsigs[members[1:]] == vsigs[first]).mean(axis=1)
            for m in members[1:][sims >= threshold]:
                uf.union(int(idx[first]), int(idx[m]))

    clusters: dict[int, list[int]] = {}
    for i in idx:
        root = uf.find(int(i))
        clusters.setdefault(root, []).append(int(i))

    for members in clusters.values():
        if len(members) < 2:
            continue
        if priority is None:
            rep = members[0]
        else:
            rep = max(members, key=lambda i: (priority[i], -i))
        for m in members:
            if m != rep:
                dup_of[m] = rep
                similarity[m] = jaccard_estimate(sigs[m], sigs[rep])
    return dup_of, similarity


@dataclass
class NearDupStats:
    records: int = 0
    kept: int = 0
    removed: int = 0
    clusters: int = 0  # clusters with at least one removed record
    skipped_no_text: int = 0
    bands: int = 0
    rows: int = 0
    seconds: float = 0.0


def deduplicate_jsonl(
    path: str | Path,
    cfg: NearDupConfig,
    on_keep: Callable[[str], None],
    on_drop: Callable[[dict[str, Any], str, float], None],
    text_field: str = "text",
    id_field: str = "id",
    progress: Callable[[str], None] | None = None,
    progress_every: int = 100_000,
) -> NearDupStats:
    """Stream a JSONL file twice and route each line to ``on_keep`` or ``on_drop``.

    Kept lines are passed through byte-for-byte. ``on_drop`` receives the parsed
    object, the id of the record it duplicates and the estimated similarity.
    Records without text are kept and never compared. ``progress`` gets a
    short message every ``progress_every`` records and at each phase.
    """
    say = progress or (lambda m: None)
    started = time.perf_counter()
    path = Path(path)
    bands, rows = cfg.lsh_params()
    hasher = MinHasher(cfg.num_perm, cfg.seed)
    stats = NearDupStats(bands=bands, rows=rows)

    sig_list: list[np.ndarray] = []
    valid_list: list[bool] = []
    ids: list[str] = []
    prio: list[float] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e.msg}") from e
            text = obj.get(text_field) if isinstance(obj, dict) else None
            sh = shingles(text, cfg.shingle, cfg.ngram) if isinstance(text, str) else set()
            sig_list.append(hasher.signature(sh))
            valid_list.append(bool(sh))
            ids.append(str(obj.get(id_field, f"{path.stem}:L{lineno}")) if isinstance(obj, dict) else str(lineno))
            if cfg.keep == "longest":
                prio.append(float(len(text)) if isinstance(text, str) else 0.0)
            elif cfg.keep == "quality":
                q = obj.get("quality") if isinstance(obj, dict) else None
                prio.append(float(q) if isinstance(q, (int, float)) else 0.0)
            if len(sig_list) % progress_every == 0:
                say(f"{len(sig_list)} signatures")

    stats.records = len(sig_list)
    stats.skipped_no_text = valid_list.count(False)
    if sig_list:
        say(f"{len(sig_list)} signatures done; matching {bands} bands")
        sigs = np.stack(sig_list)
        del sig_list
        dup_of, sim = find_duplicates(
            sigs,
            np.array(valid_list, dtype=bool),
            cfg.threshold,
            bands,
            rows,
            np.array(prio) if prio else None,
            cfg.seed,
        )
        del sigs
    else:
        dup_of, sim = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    stats.clusters = len(set(dup_of[dup_of >= 0].tolist()))
    say(f"matched {int((dup_of >= 0).sum())} duplicates; writing")
    with open(path, encoding="utf-8") as f:
        i = 0
        for line in f:
            if not line.strip():
                continue
            if dup_of[i] < 0:
                on_keep(line if line.endswith("\n") else line + "\n")
                stats.kept += 1
            else:
                on_drop(json.loads(line), ids[dup_of[i]], round(float(sim[i]), 4))
                stats.removed += 1
            i += 1
    stats.seconds = round(time.perf_counter() - started, 3)
    return stats
