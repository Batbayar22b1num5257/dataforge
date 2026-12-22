"""Hugging Face dataset card generated from run outputs and human scores.

Numbers in a hand-edited card go stale silently. This module fills
``card_template.md`` from each run's ``stats.json`` / ``manifest.json`` and
from ``dataforge eval score`` reports, so the card always matches the data
it ships with.

* Release mode (default) refuses to render if any value is missing, if the
  runs used different settings, or if the git tree has uncommitted changes.
* Draft mode renders missing values as **TBD** and puts a DRAFT banner on top.

An evaluation is reported with the run it actually evaluated. If that is
not the run being released (rules changed since), the card says so.
"""

from __future__ import annotations

import json
import re
import subprocess
from importlib import resources
from pathlib import Path
from typing import Any

CONFIGS = ("wikipedia", "fineweb2", "cc100")
# eval sample source names -> card config names
_EVAL_SOURCE = {"wiki": "wikipedia", "wikipedia": "wikipedia", "cc100": "cc100", "fineweb2": "fineweb2"}
_PLACEHOLDER_RE = re.compile(r"\{\{([\w.]+)\}\}")
_REASONS = ("language", "low_quality", "boilerplate_only", "too_short", "too_long", "too_few_words",
            "empty", "parse_error", "duplicate", "near_duplicate", "cross_duplicate", "url_pattern")
_SHARED_CFG = {  # card key -> (config section, field); must agree across runs
    "min_docs": ("boilerplate", "min_docs"),
    "heading_max_words": ("boilerplate", "heading_max_words"),
    "keep_first_min_words": ("boilerplate", "keep_first_min_words"),
    "min_chars": ("filter", "min_chars"),
    "min_words": ("filter", "min_words"),
    "min_score": ("quality", "min_score"),
    "ngram": ("neardup", "ngram"),
    "nd_threshold": ("neardup", "threshold"),
    "num_perm": ("neardup", "num_perm"),
}


class CardError(ValueError):
    pass


def _load(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _n(x: int) -> str:
    return f"{x:,}"


def _size_category(n: int) -> str:
    for limit, name in ((1_000, "n<1K"), (10_000, "1K<n<10K"), (100_000, "10K<n<100K"),
                        (1_000_000, "100K<n<1M"), (10_000_000, "1M<n<10M")):
        if n < limit:
            return name
    return "10M<n<100M"


def _git_commit(repo: Path) -> tuple[str | None, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, False


def _run_values(name: str, run_dir: Path) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    stats = _load(run_dir / "stats.json")
    man = _load(run_dir / "manifest.json")
    total, kept = stats["records_total"], stats["records_kept"]
    pii = stats.get("pii", {})
    vals = {
        f"{name}.docs_in": _n(total),
        f"{name}.docs_kept": _n(kept),
        f"{name}.kept_pct": f"{kept / total:.1%}" if total else "0%",
        f"{name}.words": _n(stats["kept_words"]),
        f"{name}.chars": _n(stats["kept_chars"]),
        f"{name}.boilerplate_lines": _n(stats.get("boilerplate", {}).get("lines_removed", 0)),
        f"{name}.cross_removed": _n(stats["cross_dedup"]["removed"]) if "cross_dedup" in stats else "–",
        f"{name}.pii": " / ".join(_n(pii.get(k, 0)) for k in ("email", "regnum", "phone")),
        f"{name}.input_name": Path(man["input"]["path"]).name,
        f"{name}.input_sha256_short": man["input"]["sha256"][:16],
        f"{name}.config_sha256_short": man["config_sha256"][:16],
    }
    return vals, stats, man


def _reject_table(stats: dict[str, dict]) -> str:
    names = [c for c in CONFIGS if c in stats]
    if not names:
        return "TBD"
    reasons = [r for r in _REASONS if any(r in s["rejected_by_reason"] for s in stats.values())]
    reasons += sorted({r for s in stats.values() for r in s["rejected_by_reason"]} - set(reasons))
    rows = ["| Reason | " + " | ".join(f"`{c}`" for c in names) + " |", "|---|" + "---|" * len(names)]
    for r in reasons:
        cells = []
        for c in names:
            n, total = stats[c]["rejected_by_reason"].get(r, 0), stats[c]["records_total"]
            share = n / total
            cells.append(f"{_n(n)} ({'<0.1%' if share < 0.0005 else f'{share:.1%}'})" if n else "0")
        rows.append(f"| `{r}` | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _ci(m: dict | None) -> str:
    if not m or m.get("value") is None:
        return "–"
    lo, hi = m["ci95"]
    return f"{m['value']:.2f} [{lo:.2f}–{hi:.2f}] (n={m['n']})"


def _eval_table(score_paths: list[Path], release_runs: dict[str, Path]) -> str:
    if not score_paths:
        return "TBD"
    rows = ["| Sample | Config | Evaluated run | Annotators | Kept precision | Est. recall of good |",
            "|---|---|---|---|---|---|"]
    notes = []
    for path in score_paths:
        rep = _load(path)
        sample = path.parent.name
        sample_runs = _load(path.parent / "manifest.json").get("runs", {})
        for src, res in rep["sources"].items():
            if src == "all":
                continue
            cfg = _EVAL_SOURCE.get(src, src)
            evaluated = Path(sample_runs.get(src, "?")).name
            released = release_runs.get(cfg)
            rec = res.get("estimated_recall_of_good")
            rows.append(f"| {sample} | `{cfg}` | {evaluated} | {rep.get('annotators', '?')} | "
                        f"{_ci(res.get('kept_precision'))} | {'–' if rec is None else f'{rec:.3f}'} |")
            if released is not None and evaluated != released.name:
                notes.append(f"`{sample}` evaluated `{evaluated}`, not the released `{released.name}`: "
                             "filters changed in between, so its numbers describe earlier rules.")
    if notes:
        rows.append("")
        rows.extend(f"- {n}" for n in dict.fromkeys(notes))
    return "\n".join(rows)


def _cross_order(stats: dict[str, dict]) -> str | None:
    """"`a` → `b` → `c`" from the runs' cross_dedup sections, checked against the configs given."""
    against = {n: s["cross_dedup"]["against"] for n, s in stats.items() if "cross_dedup" in s}
    if not against:
        return None
    for n, prev in against.items():
        missing = [p for p in prev if p not in stats]
        if missing:
            raise CardError(f"{n} was deduplicated against {missing}, which are not in this release")
    order = max(against.values(), key=len) + [max(against, key=lambda n: len(against[n]))]
    for n, prev in against.items():
        if n not in order or prev != order[:order.index(n)]:
            raise CardError(f"configs were deduplicated in different orders: {against}")
    extra = [n for n in stats if n not in order]
    if extra:
        raise CardError(f"{extra} took no part in deduplication across configs")
    return " → ".join(f"`{n}`" for n in order)


def build_card(
    runs: dict[str, str | Path],
    scores: list[str | Path] = (),
    hf_repo: str | None = None,
    draft: bool = False,
    repo_dir: str | Path = ".",
    commit: str | None = None,
) -> str:
    """Render the card. ``commit`` overrides the git commit read from ``repo_dir``."""
    unknown = set(runs) - set(CONFIGS)
    if unknown:
        raise CardError(f"unknown configs {sorted(unknown)}; use {CONFIGS}")
    vals: dict[str, str] = {}
    stats: dict[str, dict] = {}
    mans: dict[str, dict] = {}
    for name, run_dir in runs.items():
        v, stats[name], mans[name] = _run_values(name, Path(run_dir))
        vals.update(v)

    # settings described in prose must be the same in every run
    for key, (section, fld) in _SHARED_CFG.items():
        for name, m in mans.items():
            if fld not in m["config"].get(section, {}):
                raise CardError(f"run {name!r} has no setting {section}.{fld}: it was made by an older "
                                "dataforge; rerun it with the current code")
        seen = {m["config"][section][fld] for m in mans.values()}
        if len(seen) > 1:
            raise CardError(f"runs disagree on {section}.{fld}: {sorted(map(str, seen))}")
        if seen:
            vals[f"cfg.{key}"] = str(seen.pop())
    versions = {m["dataforge_version"] for m in mans.values()}
    if len(versions) > 1:
        raise CardError(f"runs were made by different dataforge versions: {sorted(versions)}")
    if versions:
        vals["dataforge_version"] = versions.pop()

    order = _cross_order(stats)
    if order:
        vals["cross_order"] = order

    dirty = False
    if commit is None:
        commit, dirty = _git_commit(Path(repo_dir))
    if commit and dirty and not draft:
        raise CardError("git tree has uncommitted changes; commit before building a release card")
    if commit:
        vals["git_commit"] = commit + ("-dirty" if dirty else "")
    if hf_repo:
        vals["hf_repo"] = hf_repo
    if stats:
        vals["size_category"] = _size_category(sum(s["records_kept"] for s in stats.values()))
    vals["reject_table"] = _reject_table(stats)
    vals["eval_table"] = _eval_table([Path(p) for p in scores], {k: Path(v) for k, v in runs.items()})
    vals["draft_banner"] = ("> **DRAFT.** Values marked TBD are missing. Do not publish this card.\n\n"
                            if draft else "")

    template = resources.files("dataforge").joinpath("card_template.md").read_text(encoding="utf-8")
    missing = sorted({k for k in _PLACEHOLDER_RE.findall(template) if k not in vals}
                     | {k for k, v in vals.items() if v == "TBD"})
    if missing and not draft:
        raise CardError(f"missing values (use draft mode to render anyway): {missing}")

    def fill(m: re.Match) -> str:
        v = vals.get(m.group(1))
        return "**TBD**" if v is None or v == "TBD" else v

    return _PLACEHOLDER_RE.sub(fill, template)
