"""Human evaluation of pipeline decisions.

``sample_for_annotation`` draws a stratified random sample from finished runs:
kept records, records rejected for each content reason, and near-duplicate
pairs. Annotators see only opaque item ids and text, never the pipeline's
decision, so their labels are not biased by it. Decisions and sampling
weights go to a separate key file.

``score`` joins labels with the key and reports, with Wilson 95% intervals:

* precision of the kept set (share of kept records humans call good),
* false-reject rate per reason (share of rejected records humans call good),
* estimated recall of good records, weighting each stratum by its size,
* near-duplicate precision (pairs humans confirm as the same content),
* language agreement between humans and the pipeline,
* agreement between annotators when several label files are given.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

# Rejection reasons a human can judge from the text alone. Exact duplicates are
# redundant by construction and are not sampled.
DOC_REASONS = ("language", "low_quality", "too_short", "too_long", "too_few_words", "boilerplate_only")
QUALITY_LABELS = ("good", "bad", "unsure")
LANG_LABELS = ("mn", "other", "mixed")
PAIR_LABELS = ("same", "template", "different")


@dataclass
class SampleSizes:
    kept: int = 100  # per source
    kept_for: dict[str, int] = field(default_factory=dict)  # per-source override of ``kept``
    per_reason: int = 10  # per source and rejection reason
    near_dup_pairs: int = 15  # per source
    max_chars: int = 5000  # longer texts are cut for annotation


class _Reservoir:
    """Uniform sample of k items from a stream (Algorithm R)."""

    def __init__(self, k: int, seed: str):
        self.k = k
        self.rng = random.Random(seed)
        self.items: list[dict] = []
        self.seen = 0

    def add(self, item: dict) -> None:
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen + 1)
            if j < self.k:
                self.items[j] = item
        self.seen += 1


def _iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _cut(text: str | None, max_chars: int) -> tuple[str, bool]:
    text = text or ""
    return (text[:max_chars], True) if len(text) > max_chars else (text, False)


def sample_for_annotation(
    runs: dict[str, str | Path],
    out_dir: str | Path,
    sizes: SampleSizes | None = None,
    seed: int = 13,
    exclude: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Write items.jsonl, key.jsonl, annotate.html and manifest.json to ``out_dir``.

    ``exclude`` holds (source, record_id) pairs that must not be drawn, e.g.
    records labeled in an earlier sample, so a new sample can serve as held-out
    data. They still count toward each stratum's population.
    """
    exclude = exclude or set()
    sizes = sizes or SampleSizes()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty, choose a new one: {out_dir.resolve()}")

    items: list[dict] = []
    key: list[dict] = []
    population: dict[str, dict[str, int]] = {}
    excluded_counts: dict[str, int] = {}

    for source, run_dir in runs.items():
        run_dir = Path(run_dir)
        kept_path, rej_path = run_dir / "kept.jsonl", run_dir / "rejected.jsonl"
        for p in (kept_path, rej_path):
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found; is {run_dir} a finished run?")

        strata: dict[str, _Reservoir] = {"kept": _Reservoir(sizes.kept_for.get(source, sizes.kept), f"{seed}:{source}:kept")}
        for r in DOC_REASONS:
            strata[r] = _Reservoir(sizes.per_reason, f"{seed}:{source}:{r}")
        strata["near_duplicate"] = _Reservoir(sizes.near_dup_pairs, f"{seed}:{source}:near_duplicate")

        pop: Counter = Counter()
        excluded = 0

        def offer(stratum: str, rec: dict) -> None:
            nonlocal excluded
            pop[stratum] += 1
            if (source, rec["id"]) in exclude:
                excluded += 1
            else:
                strata[stratum].add(rec)

        for rec in _iter_jsonl(kept_path):
            offer("kept", rec)
        for rec in _iter_jsonl(rej_path):
            if rec.get("reason") in strata:
                offer(rec["reason"], rec)

        # The record a near-duplicate points to was kept; fetch its text.
        wanted = {r["duplicate_of"] for r in strata["near_duplicate"].items}
        originals = {}
        if wanted:
            for rec in _iter_jsonl(kept_path):
                if rec["id"] in wanted:
                    originals[rec["id"]] = rec["text"]

        population[source] = {name: pop[name] for name in strata}
        excluded_counts[source] = excluded
        for stratum, res in strata.items():
            for rec in res.items:
                text, cut = _cut(rec.get("text"), sizes.max_chars)
                item = {"type": "pair" if stratum == "near_duplicate" else "doc", "text": text, "truncated": cut}
                if stratum == "near_duplicate":
                    other, cut2 = _cut(originals.get(rec["duplicate_of"]), sizes.max_chars)
                    item["other_text"] = other
                    item["truncated"] = cut or cut2
                items.append(item)
                key.append({
                    "source": source,
                    "record_id": rec["id"],
                    "stratum": stratum,
                    "decision": "keep" if stratum == "kept" else "reject",
                    "reason": rec.get("reason"),
                    "lang": rec.get("lang"),
                    "quality": rec.get("quality"),
                    "similarity": rec.get("similarity"),
                    "duplicate_of": rec.get("duplicate_of"),
                    "population": pop[stratum],
                    "sample_size": len(res.items),
                    "weight": pop[stratum] / len(res.items),
                })

    # Shuffle so strata are not grouped together, then assign opaque ids.
    order = list(range(len(items)))
    random.Random(f"{seed}:order").shuffle(order)
    items = [items[i] for i in order]
    key = [key[i] for i in order]
    for n in range(len(items)):
        item_id = f"i{n + 1:04d}"
        items[n] = {"item_id": item_id, **items[n]}
        key[n] = {"item_id": item_id, **key[n]}

    sample_id = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("items.jsonl", items), ("key.jsonl", key)):
        with open(out_dir / name, "x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    template = resources.files("dataforge").joinpath("annotate.html").read_text(encoding="utf-8")
    payload = json.dumps({"sample_id": sample_id, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    with open(out_dir / "annotate.html", "x", encoding="utf-8", newline="\n") as f:
        f.write(template.replace("/*__DATA__*/null", payload))

    manifest = {
        "sample_id": sample_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "sizes": asdict(sizes),
        "runs": {s: str(Path(p).resolve()) for s, p in runs.items()},
        "population": population,
        "excluded_records": excluded_counts,
        "items": len(items),
        "items_by_type": dict(Counter(i["type"] for i in items)),
    }
    with open(out_dir / "manifest.json", "x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


# --- scoring ------------------------------------------------------------------


def wilson(successes: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _prop(successes: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(successes, n)
    return {"value": round(successes / n, 4) if n else None, "n": n, "ci95": [round(lo, 4), round(hi, 4)]}


def _majority(values: list[str]) -> str | None:
    values = [v for v in values if v]
    if not values:
        return None
    (top, c), *rest = Counter(values).most_common()
    if rest and rest[0][1] == c:
        return "unsure"  # tie between annotators
    return top


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def load_key_records(paths: list[str | Path]) -> set[tuple[str, str]]:
    """(source, record_id) pairs from earlier samples' key.jsonl files."""
    return {(k["source"], k["record_id"]) for p in paths for k in _iter_jsonl(Path(p))}


def load_labels(path: str | Path) -> dict[str, dict]:
    labels = {}
    for row in _iter_jsonl(Path(path)):
        if "item_id" not in row:
            raise ValueError(f"{path}: label row without item_id: {row}")
        for field, allowed in (("quality", QUALITY_LABELS), ("lang", LANG_LABELS), ("pair", PAIR_LABELS)):
            if row.get(field) is not None and row[field] not in allowed:
                raise ValueError(f"{path}: item {row['item_id']}: {field}={row[field]!r} not in {allowed}")
        labels[row["item_id"]] = row
    return labels


def _pipeline_lang(lang: str | None) -> str | None:
    if lang is None:
        return None
    return lang if lang in ("mn", "mixed") else "other"


def _wanted(label: dict, stratum: str) -> bool:
    """Would a person keep this record? Good quality, and for records the
    language filter dropped also Mongolian: a good English or mostly foreign
    ("mixed") text there was rightly rejected. A kept article with a few
    foreign words labeled "mixed" still counts as wanted."""
    if label["quality"] != "good":
        return False
    return stratum != "language" or label.get("lang") in ("mn", None)


def score(sample_dir: str | Path, label_paths: list[str | Path]) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    key = {k["item_id"]: k for k in _iter_jsonl(sample_dir / "key.jsonl")}
    annotators = [load_labels(p) for p in label_paths]
    for p, labels in zip(label_paths, annotators):
        unknown = set(labels) - set(key)
        if unknown:
            raise ValueError(f"{p}: {len(unknown)} item ids are not in this sample, e.g. {sorted(unknown)[:3]}")

    merged: dict[str, dict[str, str | None]] = {}
    for item_id in key:
        rows = [a[item_id] for a in annotators if item_id in a]
        if rows:
            merged[item_id] = {f: _majority([r.get(f) for r in rows]) for f in ("quality", "lang", "pair")}

    report: dict[str, Any] = {
        "items": len(key),
        "labeled": len(merged),
        "annotators": len(annotators),
        "sources": {},
    }

    by_source: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for item_id, lab in merged.items():
        by_source[key[item_id]["source"]].append((key[item_id], lab))
    by_source["all"] = [pair for s in list(by_source) for pair in by_source[s]]

    for source, pairs in by_source.items():
        out: dict[str, Any] = {}
        docs = [(k, l) for k, l in pairs if k["stratum"] != "near_duplicate" and l["quality"] in ("good", "bad")]

        kept = [_wanted(l, "kept") for k, l in docs if k["stratum"] == "kept"]
        out["kept_precision"] = _prop(sum(kept), len(kept))

        out["false_reject_rate"] = {}
        for reason in DOC_REASONS:
            goods = [_wanted(l, reason) for k, l in docs if k["stratum"] == reason]
            if goods:
                out["false_reject_rate"][reason] = _prop(sum(goods), len(goods))

        if source != "all":
            # Estimated number of good records kept vs. rejected, scaling each
            # stratum's labeled share by its population.
            strata = defaultdict(list)
            pops = {}
            for k, l in docs:
                strata[k["stratum"]].append(_wanted(l, k["stratum"]))
                pops[k["stratum"]] = k["population"]
            good_kept = pops.get("kept", 0) * (sum(strata["kept"]) / len(strata["kept"])) if strata["kept"] else None
            good_rej = sum(pops[s] * sum(v) / len(v) for s, v in strata.items() if s != "kept")
            if good_kept is not None and good_kept + good_rej > 0:
                out["estimated_recall_of_good"] = round(good_kept / (good_kept + good_rej), 4)
                out["estimated_good_records_lost"] = round(good_rej)

        pairs_lab = [l["pair"] for k, l in pairs if k["stratum"] == "near_duplicate" and l["pair"]]
        if pairs_lab:
            out["near_dup_precision_same"] = _prop(sum(p == "same" for p in pairs_lab), len(pairs_lab))
            out["near_dup_precision_same_or_template"] = _prop(sum(p != "different" for p in pairs_lab), len(pairs_lab))

        lang_pairs = [(l["lang"], _pipeline_lang(k["lang"])) for k, l in pairs
                      if k["stratum"] != "near_duplicate" and l["lang"] and k["lang"]]
        if lang_pairs:
            out["lang_agreement"] = _prop(sum(h == p for h, p in lang_pairs), len(lang_pairs))
            out["lang_confusion_human_vs_pipeline"] = {
                f"{h}->{p}": c for (h, p), c in sorted(Counter(lang_pairs).items())
            }
        out["unsure"] = sum(1 for k, l in pairs if l["quality"] == "unsure")
        report["sources"][source] = out

    if len(annotators) >= 2:
        a, b = annotators[0], annotators[1]
        common = [i for i in a if i in b and a[i].get("quality") and b[i].get("quality")]
        report["inter_annotator"] = {
            "overlap": len(common),
            "quality_agreement": _prop(sum(a[i]["quality"] == b[i]["quality"] for i in common), len(common)),
            "quality_kappa": cohen_kappa([a[i]["quality"] for i in common], [b[i]["quality"] for i in common]),
        }
    return report
