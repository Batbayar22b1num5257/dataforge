"""English -> Mongolian machine translation: models, output checks, evaluation.

Models run locally through Hugging Face ``transformers`` (``pip install
dataforge[translate]``). Each entry in ``MODELS`` records the licence of the
model weights, because it decides what the translations may be used for:
NLLB is CC-BY-NC (no commercial use of the model), M2M100 is MIT, MADLAD-400
and OPUS-MT are Apache-2.0.

Every translation is checked, since MT fails silently: output in the wrong
language, untranslated copies of the source, repetition loops ("ажил ажил
ажил ...") and truncated or bloated output. Flags are attached to each
output; dataset builders should drop flagged rows rather than trust them.

Evaluation uses FLORES-200 (CC-BY-SA 4.0), human translations of 1,012
English sentences into Khalkha Mongolian (``khk_Cyrl``). Scores are corpus
chrF++ (primary, robust for Mongolian's rich morphology) and BLEU.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataforge.text import langid


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    family: str  # nllb | m2m100 | madlad | marian
    license: str
    params: str
    commercial_use: bool


MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec("nllb-600m", "facebook/nllb-200-distilled-600M", "nllb", "CC-BY-NC-4.0", "600M", False),
        ModelSpec("nllb-1.3b", "facebook/nllb-200-distilled-1.3B", "nllb", "CC-BY-NC-4.0", "1.3B", False),
        ModelSpec("m2m100-418m", "facebook/m2m100_418M", "m2m100", "MIT", "418M", True),
        ModelSpec("madlad-3b", "google/madlad400-3b-mt", "madlad", "Apache-2.0", "3B", True),
    )
}
# Not listed: Helsinki-NLP/opus-mt-en-mul ships only a legacy pickle checkpoint
# that torch loads only with weights_only=False (arbitrary code execution).


# --- translation ---------------------------------------------------------------

# Sentence-level models drop everything after the first sentence of a long
# input (NLLB on FLORES: "too_short" outputs), so inputs are split first.
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "inc", "ltd", "co", "corp",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "no", "fig",
    "gen", "gov", "sen", "rep", "col", "lt", "sgt", "capt", "u.s", "u.k", "e.g", "i.e", "a.m", "p.m",
}
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])[\"”’)]*\s+(?=[\"“‘(]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split English text into sentences; keeps abbreviations like "Dr." and "U.S." intact."""
    parts: list[str] = []
    start = 0
    for m in _SENT_BOUNDARY_RE.finditer(text):
        before = text[start:m.start()].rstrip("\"”’)")
        last = before.split()[-1].rstrip(".!?").casefold() if before.split() else ""
        if before.endswith(".") and (last in _ABBREV or len(last) == 1):
            continue  # "Dr. Ur", "J. Smith"
        parts.append(text[start:m.end()].strip())
        start = m.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


class Translator:
    """Batch translation English -> Mongolian with one local model."""

    def __init__(self, model: str, beams: int = 4, threads: int | None = None, device: str = "cpu"):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover - depends on optional extras
            raise ImportError("translation needs: pip install 'dataforge[translate]'") from e
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; known: {sorted(MODELS)}")
        self.spec = MODELS[model]
        self.beams = beams
        self._torch = torch
        if threads:
            torch.set_num_threads(threads)
        fam = self.spec.family
        tok_kwargs = {"src_lang": "eng_Latn"} if fam == "nllb" else {"src_lang": "en"} if fam == "m2m100" else {}
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec.hf_id, **tok_kwargs)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.spec.hf_id).to(device).eval()
        self.device = device
        self._gen: dict[str, Any] = {}
        if fam == "nllb":
            self._gen["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids("khk_Cyrl")
        elif fam == "m2m100":
            self._gen["forced_bos_token_id"] = self.tokenizer.get_lang_id("mn")

    def _prepare(self, text: str) -> str:
        fam = self.spec.family
        if fam == "madlad":
            return "<2mn> " + text
        if fam == "marian":
            return ">>mon<< " + text
        return text

    def translate(self, texts: list[str], batch_size: int = 8, split: bool = True) -> list[str]:
        """Translate texts; each is split into sentences first unless ``split`` is false.
        Lines are translated separately and joined back with newlines."""
        if not split:
            return self._translate_segments(texts, batch_size)
        segs: list[str] = []
        layout: list[list[list[int]]] = []  # text -> lines -> segment indices
        for text in texts:
            lines = []
            for line in text.split("\n"):
                idx = []
                for sent in split_sentences(line):
                    idx.append(len(segs))
                    segs.append(sent)
                lines.append(idx)
            layout.append(lines)
        out = self._translate_segments(segs, batch_size)
        return ["\n".join(" ".join(out[i] for i in idx) for idx in lines) for lines in layout]

    def _translate_segments(self, texts: list[str], batch_size: int) -> list[str]:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out: list[str] = [""] * len(texts)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = [self._prepare(texts[i]) for i in idx]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            max_new = min(512, int(enc["input_ids"].shape[1] * 2) + 16)
            with self._torch.inference_mode():
                gen = self.model.generate(**enc, num_beams=self.beams, max_new_tokens=max_new, **self._gen)
            for i, hyp in zip(idx, self.tokenizer.batch_decode(gen, skip_special_tokens=True)):
                out[i] = hyp.strip()
        return out


# --- output checks -------------------------------------------------------------

_WORD_RE = re.compile(r"\w+")


@dataclass
class CheckConfig:
    min_length_ratio: float = 0.5  # characters of output / source
    max_length_ratio: float = 2.5
    max_ngram_repeats: int = 3  # a word 3-gram appearing more often than this is a loop
    max_latin_share: float = 0.5  # more Latin letters than this means untranslated


def check_translation(src: str, hyp: str, cfg: CheckConfig | None = None) -> list[str]:
    """Problems with one translation; an empty list means it looks usable."""
    cfg = cfg or CheckConfig()
    if not hyp.strip():
        return ["empty"]
    flags = []
    ratio = len(hyp) / max(len(src), 1)
    if ratio < cfg.min_length_ratio:
        flags.append("too_short")
    elif ratio > cfg.max_length_ratio:
        flags.append("too_long")
    words = [w.casefold() for w in _WORD_RE.findall(hyp)]
    grams = Counter(tuple(words[i:i + 3]) for i in range(len(words) - 2))
    if grams and grams.most_common(1)[0][1] > cfg.max_ngram_repeats:
        flags.append("repetition")
    letters = [c for c in hyp if c.isalpha()]
    latin = sum("a" <= c.lower() <= "z" for c in letters)
    if letters and latin / len(letters) > cfg.max_latin_share:
        flags.append("untranslated")
    elif langid.detect(hyp).lang not in ("mn", "unknown"):
        flags.append("wrong_language")
    return flags


# --- evaluation ----------------------------------------------------------------

FLORES_LANGS = {"en": "eng_Latn", "mn": "khk_Cyrl"}


def load_flores(root: str | Path, split: str = "devtest") -> tuple[list[str], list[str]]:
    root = Path(root)
    base = root / "flores200_dataset" if (root / "flores200_dataset").is_dir() else root
    read = lambda lang: (base / split / f"{FLORES_LANGS[lang]}.{split}").read_text(encoding="utf-8").splitlines()
    src, ref = read("en"), read("mn")
    if len(src) != len(ref):
        raise ValueError(f"FLORES {split}: {len(src)} English vs {len(ref)} Mongolian lines")
    return src, ref


def score(hyps: list[str], refs: list[str]) -> dict[str, float]:
    import sacrebleu

    return {
        "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
    }


@dataclass
class EvalResult:
    model: str
    hf_id: str
    license: str
    commercial_use: bool
    split: str
    sentences: int
    beams: int
    scores: dict[str, float]
    flags: dict[str, int]
    flagged_share: float
    seconds: float
    sentences_per_second: float
    data_sha256: str
    environment: dict[str, str] = field(default_factory=dict)


def evaluate_model(
    model: str,
    flores_root: str | Path,
    out_dir: str | Path,
    split: str = "devtest",
    limit: int | None = None,
    beams: int = 4,
    batch_size: int = 8,
    threads: int | None = None,
) -> EvalResult:
    """Translate FLORES ``split`` (first ``limit`` sentences), score, and write
    hyps.jsonl and report.json to ``out_dir`` (which must not exist yet)."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; refusing to overwrite")
    src, ref = load_flores(flores_root, split)
    if limit:
        src, ref = src[:limit], ref[:limit]
    data_sha = hashlib.sha256(json.dumps([src, ref], ensure_ascii=False).encode()).hexdigest()

    tr = Translator(model, beams=beams, threads=threads)
    t0 = time.perf_counter()
    hyps = tr.translate(src, batch_size=batch_size)
    secs = time.perf_counter() - t0

    rows, flag_counts, flagged = [], Counter(), 0
    for i, (s, r, h) in enumerate(zip(src, ref, hyps)):
        fl = check_translation(s, h)
        flag_counts.update(fl)
        flagged += bool(fl)
        rows.append({"i": i, "src": s, "ref": r, "hyp": h, "flags": fl})

    import torch
    import transformers

    spec = tr.spec
    result = EvalResult(
        model=spec.name, hf_id=spec.hf_id, license=spec.license, commercial_use=spec.commercial_use,
        split=split, sentences=len(src), beams=beams, scores=score(hyps, ref),
        flags=dict(flag_counts), flagged_share=round(flagged / len(src), 4),
        seconds=round(secs, 1), sentences_per_second=round(len(src) / secs, 3), data_sha256=data_sha,
        environment={
            "torch": torch.__version__, "transformers": transformers.__version__,
            "threads": str(torch.get_num_threads()), "cpu": platform.processor(),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "hyps.jsonl", "x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "report.json", "x", encoding="utf-8") as f:
        json.dump(asdict(result), f, ensure_ascii=False, indent=2)
    return result


# --- translating datasets ------------------------------------------------------

def translate_file(
    input_path: str | Path,
    output_path: str | Path,
    model: str,
    text_field: str = "text",
    id_field: str | None = None,
    beams: int = 4,
    batch_size: int = 8,
    chunk: int = 64,
    threads: int | None = None,
    resume: bool = False,
    limit: int | None = None,
    translator: Any = None,
    progress=None,
) -> dict[str, int]:
    """Translate every record of ``input_path`` into ``output_path`` (JSONL).

    Each output row: ``{"id", "src", "mn", "flags", "model"}``. Rows are written
    every ``chunk`` records, so an interrupted run loses little; with ``resume``
    the ids already in the output are skipped and new rows are appended.
    Without ``resume`` an existing output file is never touched.
    """
    from dataforge.io import iter_records

    output_path = Path(output_path)
    done: set[str] = set()
    if output_path.exists():
        if not resume:
            raise FileExistsError(f"{output_path} exists; pass resume=True to continue it")
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # a line cut by an interruption; that record is redone
        with open(output_path, "rb") as fb:
            fb.seek(0, 2)
            if fb.tell() and (fb.seek(-1, 2), fb.read(1))[1] != b"\n":
                with open(output_path, "a", encoding="utf-8") as fa:
                    fa.write("\n")  # isolate a line cut by an interruption
    tr = translator or Translator(model, beams=beams, threads=threads)
    counts = Counter()
    buf: list[tuple[str, str]] = []

    def flush(f) -> None:
        hyps = tr.translate([t for _, t in buf], batch_size=batch_size)
        for (rid, src), hyp in zip(buf, hyps):
            fl = check_translation(src, hyp)
            counts["translated"] += 1
            counts["flagged"] += bool(fl)
            f.write(json.dumps({"id": rid, "src": src, "mn": hyp, "flags": fl, "model": model},
                               ensure_ascii=False) + "\n")
        f.flush()
        buf.clear()
        if progress:
            progress(dict(counts))

    with open(output_path, "a" if resume else "x", encoding="utf-8", newline="\n") as f:
        for rec in iter_records(input_path, text_field=text_field, id_field=id_field):
            if limit is not None and counts["seen"] >= limit:
                break
            counts["seen"] += 1
            if rec.id in done:
                counts["skipped_done"] += 1
                continue
            if rec.error or not rec.text or not rec.text.strip():
                counts["skipped_empty"] += 1
                continue
            buf.append((rec.id, rec.text))
            if len(buf) >= chunk:
                flush(f)
        if buf:
            flush(f)
    return dict(counts)
