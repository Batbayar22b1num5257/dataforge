"""Configurable, reproducible cleaning pipeline.

    (first pass) count lines repeated across documents
    raw record
      -> normalize -> language ID -> drop repeated lines (menus, footers) -> (galig -> Cyrillic) -> PII scrub
      -> length filter -> language filter -> quality filter -> exact dedup
      -> (second pass) near-duplicate removal with MinHash LSH
      -> kept.jsonl | rejected.jsonl

A run never touches its input and refuses to write into a non-empty output
directory. Each run directory contains:

    kept.jsonl      records that passed, with language/quality annotations
    rejected.jsonl  every dropped record with its reason
    stats.json      counts per stage, language, reason and quality bucket
    manifest.json   input hash, full resolved config + hash, versions, timing
    run.log         processing log
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import multiprocessing as mp
import platform
import time
import tomllib
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from dataforge import __version__
from dataforge import boilerplate as bp
from dataforge.dedup import ExactDeduplicator
from dataforge.io import JsonlWriter, Record, iter_records, sha256_file
from dataforge.neardup import NearDupConfig, deduplicate_jsonl
from dataforge.quality import QualityConfig, evaluate
from dataforge.text import langid, pii
from dataforge.text.lexicon import Lexicon
from dataforge.text.normalize import NormalizeConfig, normalize
from dataforge.text.translit import transliterate


class ConfigError(ValueError):
    pass


class OutputExistsError(FileExistsError):
    pass


@dataclass
class InputConfig:
    format: str | None = None  # inferred from the file extension when unset
    text_field: str = "text"
    id_field: str | None = None
    txt_mode: str = "line"  # line | paragraph


@dataclass
class TranslitConfig:
    enabled: bool = True  # convert records detected as mn_latn to Cyrillic
    scheme: str = "auto"  # auto | chat | official
    lexicon: str | None = None  # path to a word<TAB>count file


@dataclass
class PIIConfig:
    mode: str = "mask"  # mask | flag | off


@dataclass
class FilterConfig:
    min_chars: int = 20
    max_chars: int = 200_000
    min_words: int = 3
    languages: list[str] = field(default_factory=lambda: ["mn"])  # empty list keeps all


@dataclass
class DedupConfig:
    exact: bool = True
    ignore_case: bool = True
    ignore_punct: bool = True


@dataclass
class PipelineConfig:
    input: InputConfig = field(default_factory=InputConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    boilerplate: bp.BoilerplateConfig = field(default_factory=bp.BoilerplateConfig)
    translit: TranslitConfig = field(default_factory=TranslitConfig)
    pii: PIIConfig = field(default_factory=PIIConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    neardup: NearDupConfig = field(default_factory=NearDupConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineConfig":
        sections = {f.name: f for f in fields(cls)}
        unknown = set(data) - set(sections)
        if unknown:
            raise ConfigError(f"unknown config sections: {sorted(unknown)}")
        kwargs = {}
        for name, f in sections.items():
            section_cls = f.default_factory().__class__
            kwargs[name] = _build_section(section_cls, data.get(name), name)
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "rb") as f:
            return cls.from_dict(tomllib.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def validate(self) -> None:
        if self.input.txt_mode not in ("line", "paragraph"):
            raise ConfigError("input.txt_mode must be 'line' or 'paragraph'")
        if self.translit.scheme not in ("auto", "chat", "official"):
            raise ConfigError("translit.scheme must be 'auto', 'chat' or 'official'")
        if self.pii.mode not in pii.MODES:
            raise ConfigError(f"pii.mode must be one of {pii.MODES}")
        if self.filter.min_chars > self.filter.max_chars:
            raise ConfigError("filter.min_chars is larger than filter.max_chars")
        if not 0.0 <= self.quality.min_score <= 1.0:
            raise ConfigError("quality.min_score must be between 0 and 1")
        if self.boilerplate.min_docs < 2:
            raise ConfigError("boilerplate.min_docs must be at least 2")


def _build_section(section_cls, data, name):
    if data is None:
        return section_cls()
    if not isinstance(data, dict):
        raise ConfigError(f"[{name}] must be a table")
    allowed = {f.name for f in fields(section_cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"[{name}] unknown keys: {sorted(unknown)}; allowed: {sorted(allowed)}")
    try:
        return section_cls(**data)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"[{name}] {e}") from e


@dataclass
class Outcome:
    kept: bool
    reason: str | None
    text: str | None
    annotations: dict[str, Any]


class RecordProcessor:
    """Applies the pipeline to one record at a time. Stateful because of dedup."""

    def __init__(
        self,
        config: PipelineConfig,
        lexicon: Lexicon | None = None,
        boilerplate: dict[int, int] | None = None,
    ):
        self.cfg = config
        self.lexicon = lexicon
        self.boilerplate = boilerplate or {}
        self.dedup = (
            ExactDeduplicator(config.dedup.ignore_case, config.dedup.ignore_punct)
            if config.dedup.exact
            else None
        )

    def process(self, record: Record, ordinal: int | None = None) -> Outcome:
        """Every step, exact dedup included (stateful: order matters)."""
        return self.apply_dedup(self.process_stateless(record, ordinal))

    def apply_dedup(self, out: Outcome) -> Outcome:
        if out.kept and self.dedup is not None and self.dedup.is_duplicate(out.text):
            return Outcome(False, "duplicate", out.text, out.annotations)
        return out

    def process_stateless(self, record: Record, ordinal: int | None = None) -> Outcome:
        """Every step except exact dedup; safe to run in worker processes.
        ``ordinal`` is the record's position in the input (boilerplate pass)."""
        cfg = self.cfg
        ann: dict[str, Any] = {}
        if record.error:
            return Outcome(False, "parse_error", None, {"error": record.error})
        if record.text is None or not record.text.strip():
            return Outcome(False, "empty", record.text, ann)

        norm = normalize(record.text, cfg.normalize)
        text = norm.text
        if norm.changes:
            ann["normalize"] = dict(norm.changes)
        if norm.flags:
            ann["flags"] = norm.flags
        if not text:
            return Outcome(False, "empty", text, ann)

        # Language is detected before boilerplate removal: menus and category
        # tags are written in the site's language, and without them articles
        # whose body is short and full of Latin names or references looked
        # "mixed" (34 Mongolian Wikipedia articles in run-006).
        lang = langid.detect(text)

        if self.boilerplate:
            text, removed = bp.strip(text, self.boilerplate, cfg.boilerplate, ordinal)
            if removed:
                ann["boilerplate_lines"] = removed
            if not text:
                return Outcome(False, "boilerplate_only", text, ann)

        if lang.lang == "mn_latn" and cfg.translit.enabled:
            tr = transliterate(text, scheme=cfg.translit.scheme, lexicon=self.lexicon)
            text = tr.text
            ann["transliterated"] = {
                "scheme": tr.scheme,
                "words": tr.words,
                "ambiguous": tr.ambiguous,
                "resolved_by_lexicon": tr.resolved_by_lexicon,
            }
            lang = langid.detect(text)
        ann["lang"] = lang.lang
        ann["lang_confidence"] = round(lang.confidence, 3)

        text, pii_counts = pii.scrub(text, cfg.pii.mode)
        if pii_counts:
            ann["pii"] = dict(pii_counts)

        f = cfg.filter
        n_words = len(text.split())
        if len(text) < f.min_chars:
            return Outcome(False, "too_short", text, ann)
        if len(text) > f.max_chars:
            return Outcome(False, "too_long", text, ann)
        if n_words < f.min_words:
            return Outcome(False, "too_few_words", text, ann)
        if f.languages and lang.lang not in f.languages:
            return Outcome(False, "language", text, ann)

        q = evaluate(text, cfg.quality)
        ann["quality"] = q.score
        if q.issues:
            ann["quality_issues"] = q.issues
        if q.score < cfg.quality.min_score:
            return Outcome(False, "low_quality", text, ann)

        return Outcome(True, None, text, ann)


# --- parallel execution ----------------------------------------------------------
# Workers run the stateless steps; the parent keeps input order and applies
# exact dedup, so the output is identical for any number of workers.

_BATCH = 256
_PROGRESS_EVERY = 100_000  # log progress of long passes every N records
_W: dict[str, Any] = {}


def _batches(items: Iterable, n: int) -> Iterator[list]:
    it = iter(items)
    while batch := list(itertools.islice(it, n)):
        yield batch


def _bounded_map(pool, func: Callable, batches: Iterable[list], max_pending: int) -> Iterator:
    """Like pool.imap, but never reads more than ``max_pending`` batches ahead
    (imap's feeder thread would read the whole input into memory)."""
    pending: deque = deque()
    for batch in batches:
        pending.append(pool.apply_async(func, (batch,)))
        if len(pending) >= max_pending:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


def _init_keys_worker(norm_cfg: dict) -> None:
    _W["norm"] = NormalizeConfig(**norm_cfg)


def _keys_batch(docs: list[tuple[int, str]]) -> tuple[np.ndarray, np.ndarray, int]:
    cfg = _W["norm"]
    keys, ords = bp.doc_keys([(i, normalize(t, cfg).text) for i, t in docs])
    return keys, ords, len(docs)


def _init_proc_worker(cfg_dict: dict, lexicon_path: str | None, rep_keys: np.ndarray, rep_first: np.ndarray) -> None:
    cfg = PipelineConfig.from_dict(cfg_dict)
    lexicon = Lexicon.load(lexicon_path) if lexicon_path else None
    _W["proc"] = RecordProcessor(cfg, lexicon, dict(zip(rep_keys.tolist(), rep_first.tolist())))


def _proc_batch(batch: list[tuple[int, Record]]) -> list[tuple[str, dict, Outcome]]:
    proc = _W["proc"]
    return [(r.id, r.meta, proc.process_stateless(r, i)) for i, r in batch]


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
    progress_every: int = 50_000,
    workers: int = 1,
) -> dict[str, Any]:
    """Run the pipeline. ``workers`` > 1 uses that many processes; the output
    does not depend on it."""
    cfg = config or PipelineConfig()
    cfg.validate()
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise OutputExistsError(f"output directory is not empty, choose a new one: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger(f"dataforge.run.{output_dir.name}")
    log.setLevel(logging.INFO)
    log.propagate = False
    handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)

    try:
        started = time.perf_counter()
        manifest: dict[str, Any] = {
            "dataforge_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "started_at": _utcnow(),
            "input": {
                "path": str(input_path),
                "bytes": input_path.stat().st_size,
                "sha256": sha256_file(input_path),
            },
            "config": cfg.to_dict(),
            "config_sha256": cfg.fingerprint(),
            "workers": workers,
        }
        log.info("input %s (sha256 %s)", input_path, manifest["input"]["sha256"])
        log.info("config sha256 %s", manifest["config_sha256"])

        lexicon = None
        lex_path_str = None
        if cfg.translit.lexicon:
            lex_path = Path(cfg.translit.lexicon).resolve()
            lexicon = Lexicon.load(lex_path)
            lex_path_str = str(lex_path)
            manifest["lexicon"] = {"path": str(lex_path), "sha256": sha256_file(lex_path), "words": len(lexicon)}
            log.info("lexicon %s: %d words", lex_path, len(lexicon))

        def records():
            return iter_records(
                input_path,
                fmt=cfg.input.format,
                text_field=cfg.input.text_field,
                id_field=cfg.input.id_field,
                txt_mode=cfg.input.txt_mode,
            )

        repeated: dict[int, int] = {}
        bp_stats: dict[str, Any] | None = None
        if cfg.boilerplate.enabled:
            t0 = time.perf_counter()
            counter = bp.LineCounter()
            # ordinals count every record, as in stage 1, so they match there
            docs = ((i, rec.text) for i, rec in enumerate(records()) if rec.text and not rec.error)
            if workers > 1:
                with mp.get_context("spawn").Pool(workers, _init_keys_worker, (asdict(cfg.normalize),)) as pool:
                    for keys, ords, n in _bounded_map(pool, _keys_batch, _batches(docs, _BATCH), workers * 4):
                        before = counter.docs
                        counter.add_keys(keys, ords, n)
                        if counter.docs // _PROGRESS_EVERY > before // _PROGRESS_EVERY:
                            log.info("boilerplate pass: %d documents counted", counter.docs)
            else:
                for i, text in docs:
                    counter.add(normalize(text, cfg.normalize).text, i)
                    if counter.docs % _PROGRESS_EVERY == 0:
                        log.info("boilerplate pass: %d documents counted", counter.docs)
            repeated = counter.repeated(cfg.boilerplate.min_docs)
            bp_stats = {
                "documents": counter.docs,
                "distinct_lines": counter.distinct,
                "repeated_lines": len(repeated),
                "seconds": round(time.perf_counter() - t0, 3),
            }
            del counter
            log.info("boilerplate pass: %d documents, %d distinct lines, %d repeated in >= %d documents",
                     bp_stats["documents"], bp_stats["distinct_lines"], len(repeated), cfg.boilerplate.min_docs)

        proc = RecordProcessor(cfg, lexicon, repeated)

        def outcomes() -> Iterator[tuple[str, dict, Outcome]]:
            if workers <= 1:
                for i, rec in enumerate(records()):
                    yield rec.id, rec.meta, proc.process_stateless(rec, i)
                return
            rep_keys = np.fromiter(repeated.keys(), dtype=np.uint64, count=len(repeated))
            rep_first = np.fromiter(repeated.values(), dtype=np.uint32, count=len(repeated))
            with mp.get_context("spawn").Pool(
                workers, _init_proc_worker, (cfg.to_dict(), lex_path_str, rep_keys, rep_first)
            ) as pool:
                for batch in _bounded_map(pool, _proc_batch, _batches(enumerate(records()), _BATCH), workers * 4):
                    yield from batch

        bp_removed = bp_docs = 0
        reasons: Counter = Counter()
        langs: Counter = Counter()
        normalize_changes: Counter = Counter()
        flags: Counter = Counter()
        pii_counts: Counter = Counter()
        quality_hist = [0] * 10
        total = kept = kept_chars = kept_words = transliterated = 0

        # With near-dup enabled, stage 1 writes to a temporary file that stage 2
        # filters into kept.jsonl; rejected.jsonl stays open for both stages.
        nd = cfg.neardup
        stage1_path = output_dir / ("_stage1_kept.jsonl" if nd.enabled else "kept.jsonl")
        neardup_stats = None
        with JsonlWriter(output_dir / "rejected.jsonl") as rej_w:
            with JsonlWriter(stage1_path) as kept_w:
                for rec_id, rec_meta, out in outcomes():
                    total += 1
                    out = proc.apply_dedup(out)
                    a = out.annotations
                    if "boilerplate_lines" in a:
                        bp_removed += a["boilerplate_lines"]
                        bp_docs += 1
                    if "lang" in a:
                        langs[a["lang"]] += 1
                    normalize_changes.update(a.get("normalize", {}))
                    flags.update(a.get("flags", []))
                    pii_counts.update(a.get("pii", {}))
                    transliterated += "transliterated" in a
                    if "quality" in a:
                        quality_hist[min(int(a["quality"] * 10), 9)] += 1

                    row = {"id": rec_id, "text": out.text, **a}
                    if rec_meta:
                        row["meta"] = rec_meta
                    if out.kept:
                        kept += 1
                        kept_chars += len(out.text)
                        kept_words += len(out.text.split())
                        kept_w.write(row)
                    else:
                        reasons[out.reason] += 1
                        rej_w.write({"reason": out.reason, **row})

                    if progress_every and total % progress_every == 0:
                        log.info("processed %d records, kept %d", total, kept)
            log.info("stage 1 finished: %d records, %d kept", total, kept)

            if nd.enabled:
                with JsonlWriter(output_dir / "kept.jsonl") as final_w:

                    def on_drop(obj: dict, dup_id: str, sim: float) -> None:
                        nonlocal kept, kept_chars, kept_words
                        kept -= 1
                        kept_chars -= len(obj["text"])
                        kept_words -= len(obj["text"].split())
                        reasons["near_duplicate"] += 1
                        rej_w.write({"reason": "near_duplicate", **obj, "duplicate_of": dup_id, "similarity": sim})

                    neardup_stats = deduplicate_jsonl(stage1_path, nd, final_w.write_raw, on_drop,
                                                      progress=lambda m: log.info("near-dup: %s", m))
                stage1_path.unlink()
                log.info(
                    "near-dup: %d removed in %d clusters (bands=%d rows=%d, %.1fs)",
                    neardup_stats.removed, neardup_stats.clusters,
                    neardup_stats.bands, neardup_stats.rows, neardup_stats.seconds,
                )

        elapsed = time.perf_counter() - started
        stats = {
            "records_total": total,
            "records_kept": kept,
            "records_rejected": total - kept,
            "rejected_by_reason": dict(reasons.most_common()),
            "languages": dict(langs.most_common()),
            "transliterated": transliterated,
            "normalize_changes": dict(normalize_changes.most_common()),
            "flags": dict(flags.most_common()),
            "pii": dict(pii_counts.most_common()),
            "kept_chars": kept_chars,
            "kept_words": kept_words,
            "quality_histogram": {f"{i / 10:.1f}-{(i + 1) / 10:.1f}": c for i, c in enumerate(quality_hist)},
            "seconds": round(elapsed, 3),
        }
        if bp_stats is not None:
            stats["boilerplate"] = {**bp_stats, "lines_removed": bp_removed, "documents_changed": bp_docs}
        if neardup_stats is not None:
            stats["neardup"] = asdict(neardup_stats)
        manifest["finished_at"] = _utcnow()
        manifest["outputs"] = ["kept.jsonl", "rejected.jsonl", "stats.json", "manifest.json", "run.log"]

        for name, obj in (("stats.json", stats), ("manifest.json", manifest)):
            with open(output_dir / name, "x", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
        log.info("done: %d records, %d kept, %.1fs", total, kept, elapsed)
        return stats
    except Exception:
        log.exception("run failed")
        raise
    finally:
        log.removeHandler(handler)
        handler.close()
