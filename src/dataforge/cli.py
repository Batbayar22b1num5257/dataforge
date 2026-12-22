"""Command-line interface: ``dataforge <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from dataforge import __version__


def _text_arg(args) -> str:
    if args.text is not None:
        return args.text
    return sys.stdin.read()


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_normalize(args) -> int:
    from dataforge.text.normalize import normalize

    res = normalize(_text_arg(args))
    if args.json:
        _print_json({"text": res.text, "changes": dict(res.changes), "flags": res.flags})
    else:
        print(res.text)
    return 0


def cmd_translit(args) -> int:
    from dataforge.text.lexicon import Lexicon
    from dataforge.text.translit import transliterate

    lex = Lexicon.load(args.lexicon) if args.lexicon else None
    res = transliterate(_text_arg(args), scheme=args.scheme, lexicon=lex)
    if args.json:
        _print_json(asdict(res))
    else:
        print(res.text)
    return 0


def cmd_langid(args) -> int:
    from dataforge.text.langid import detect

    _print_json(asdict(detect(_text_arg(args))))
    return 0


def cmd_quality(args) -> int:
    from dataforge.quality import evaluate

    _print_json(asdict(evaluate(_text_arg(args))))
    return 0


def cmd_pii(args) -> int:
    from dataforge.text.pii import scrub

    text, counts = scrub(_text_arg(args), args.mode)
    _print_json({"text": text, "found": dict(counts)})
    return 0


def cmd_run(args) -> int:
    from dataforge.pipeline import ConfigError, OutputExistsError, PipelineConfig, run_pipeline

    try:
        cfg = PipelineConfig.load(args.config) if args.config else PipelineConfig()
        stats = run_pipeline(args.input, args.output, cfg, workers=args.workers)
    except (ConfigError, OutputExistsError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_json(stats)
    print(f"\nwrote run to {Path(args.output).resolve()}", file=sys.stderr)
    return 0


def cmd_neardup(args) -> int:
    import platform
    from datetime import datetime, timezone

    from dataforge.io import JsonlWriter, sha256_file
    from dataforge.neardup import NearDupConfig, deduplicate_jsonl

    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        print(f"error: output directory is not empty, choose a new one: {out.resolve()}", file=sys.stderr)
        return 2
    try:
        cfg = NearDupConfig(
            threshold=args.threshold, num_perm=args.num_perm, shingle=args.shingle,
            ngram=args.ngram, seed=args.seed, keep=args.keep, bands=args.bands,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with JsonlWriter(out / "kept.jsonl") as kept_w, JsonlWriter(out / "removed.jsonl") as rem_w:
        try:
            stats = deduplicate_jsonl(
                args.input, cfg, kept_w.write_raw,
                lambda obj, dup, sim: rem_w.write({**obj, "duplicate_of": dup, "similarity": sim}),
                text_field=args.text_field, id_field=args.id_field,
            )
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    manifest = {
        "command": "neardup",
        "python": platform.python_version(),
        "started_at": started,
        "input": {"path": str(Path(args.input).resolve()), "sha256": sha256_file(args.input)},
        "config": asdict(cfg),
    }
    for name, obj in (("stats.json", asdict(stats)), ("manifest.json", manifest)):
        with open(out / name, "x", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    _print_json(asdict(stats))
    return 0


def cmd_eval_sample(args) -> int:
    from dataforge.evaluation import SampleSizes, load_key_records, sample_for_annotation

    runs = {}
    for spec in args.run:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            print(f"error: --run expects name=path, got {spec!r}", file=sys.stderr)
            return 2
        runs[name] = path
    kept_for = {}
    for spec in args.kept_for or []:
        name, sep, n = spec.partition("=")
        if not sep or name not in runs or not n.isdigit():
            print(f"error: --kept-for expects NAME=N for a --run name, got {spec!r}", file=sys.stderr)
            return 2
        kept_for[name] = int(n)
    sizes = SampleSizes(kept=args.kept, kept_for=kept_for, per_reason=args.per_reason, near_dup_pairs=args.pairs,
                        max_chars=args.max_chars)
    try:
        exclude = load_key_records(args.exclude_key) if args.exclude_key else None
        manifest = sample_for_annotation(runs, args.output, sizes, seed=args.seed, exclude=exclude)
    except (FileExistsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_json({k: manifest[k] for k in ("sample_id", "items", "items_by_type", "population")})
    out = Path(args.output).resolve()
    print(f"\nopen {out / 'annotate.html'} in a browser to label; keep key.jsonl away from annotators",
          file=sys.stderr)
    return 0


def cmd_eval_score(args) -> int:
    from dataforge.evaluation import score

    try:
        report = score(args.sample, args.labels)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_json(report)
    return 0


def cmd_lexicon_build(args) -> int:
    from dataforge.io import iter_records
    from dataforge.text.lexicon import Lexicon
    from dataforge.text.normalize import normalize

    out = Path(args.output)
    if out.exists():
        print(f"error: {out} already exists; refusing to overwrite", file=sys.stderr)
        return 2

    def texts():
        for path in args.inputs:
            for rec in iter_records(path, text_field=args.text_field):
                if rec.text:
                    yield normalize(rec.text).text

    lex = Lexicon.build(texts(), min_count=args.min_count)
    lex.save(out)
    print(f"wrote {len(lex)} words to {out}", file=sys.stderr)
    return 0


def cmd_galig_synth(args) -> int:
    from dataforge.io import iter_records
    from dataforge.text.translit_eval import synthesize

    out = Path(args.output)
    if out.exists():
        print(f"error: {out} already exists; refusing to overwrite", file=sys.stderr)
        return 2
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]

    def texts():
        for path in args.inputs:
            for rec in iter_records(path, text_field=args.text_field):
                if rec.text:
                    yield rec.text

    pairs = synthesize(texts(), args.n, styles=styles, seed=args.seed)
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"wrote {len(pairs)} pairs ({len(pairs) // max(len(styles), 1)} sentences x {styles}) to {out}",
          file=sys.stderr)
    return 0


def cmd_galig_sheet(args) -> int:
    from dataforge.io import iter_records
    from dataforge.text.translit_eval import make_sheet

    def texts():
        for path in args.inputs:
            for rec in iter_records(path, text_field=args.text_field):
                if rec.text:
                    yield rec.text

    try:
        m = make_sheet(texts(), args.output, limit=args.limit, seed=args.seed,
                       source=", ".join(str(Path(p).resolve()) for p in args.inputs))
    except (FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {m['items']} of {m['candidate_lines']} Latin-script lines to {args.output} "
          f"(sheet {m['sheet_id']}); open write.html in a browser", file=sys.stderr)
    return 0


def cmd_galig_score(args) -> int:
    from dataforge.text.lexicon import Lexicon
    from dataforge.text.translit_eval import evaluate, load_pairs

    pairs = []
    for path in args.refs:
        pairs.extend(load_pairs(path))
    runs = {"rules": None}
    if args.lexicon:
        runs["lexicon"] = Lexicon.load(args.lexicon)
    report = {name: evaluate(pairs, lex, case_sensitive=args.case_sensitive, top=args.top)
              for name, lex in runs.items()}

    print(f"{'setup':<8} {'group':<16} {'sent':>6} {'CER':>7} {'WER':>7} {'exact':>7}  errors", file=sys.stderr)
    for name, rep in report.items():
        for group, g in rep["groups"].items():
            fmt = lambda x: "-" if x is None else f"{x:.3f}"
            print(f"{name:<8} {group:<16} {g['sentences']:>6} {fmt(g['cer']):>7} {fmt(g['wer']):>7} "
                  f"{fmt(g['sentence_exact']):>7}  {g['word_errors_by_kind']}", file=sys.stderr)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "x", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


def cmd_translate_text(args) -> int:
    from dataforge.translate import Translator, check_translation

    texts = [args.text] if args.text else [ln for ln in sys.stdin.read().splitlines() if ln.strip()]
    tr = Translator(args.model, beams=args.beams, threads=args.threads)
    for src, hyp in zip(texts, tr.translate(texts)):
        flags = check_translation(src, hyp)
        print(hyp + (f"\t# {','.join(flags)}" if flags else ""))
    return 0


def cmd_translate_file(args) -> int:
    from dataforge.translate import translate_file

    def progress(c):
        print(f"\rtranslated {c.get('translated', 0)}, flagged {c.get('flagged', 0)}", end="", file=sys.stderr)

    try:
        counts = translate_file(args.input, args.output, args.model, text_field=args.text_field,
                                id_field=args.id_field, beams=args.beams, batch_size=args.batch_size,
                                threads=args.threads, resume=args.resume, limit=args.limit, progress=progress)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"\n{counts}", file=sys.stderr)
    return 0


def cmd_translate_eval(args) -> int:
    from dataforge.translate import evaluate_model

    for model in args.models:
        out = Path(args.output) / model if len(args.models) > 1 else Path(args.output)
        try:
            r = evaluate_model(model, args.flores, out, split=args.split, limit=args.limit,
                               beams=args.beams, batch_size=args.batch_size, threads=args.threads)
        except FileExistsError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"{r.model:<16} chrF++ {r.scores['chrf++']:6.2f}  BLEU {r.scores['bleu']:6.2f}  "
              f"flagged {r.flagged_share:.1%}  {r.sentences_per_second:.2f} sent/s  "
              f"[{r.license}{'' if r.commercial_use else ', non-commercial'}]", file=sys.stderr)
    return 0


def cmd_card(args) -> int:
    from dataforge.card import CardError, build_card

    runs = {}
    for spec in args.run:
        name, sep, path = spec.partition("=")
        if not sep:
            print(f"error: --run expects NAME=DIR, got {spec!r}", file=sys.stderr)
            return 2
        runs[name] = path
    try:
        text = build_card(runs, args.score or [], hf_repo=args.hf_repo, draft=args.draft)
    except (CardError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w" if args.force else "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {'draft ' if args.draft else ''}card to {out}", file=sys.stderr)
    return 0


def cmd_export(args) -> int:
    from dataforge.export import export_run

    try:
        r = export_run(args.run, args.output, args.config, shard_rows=args.shard_rows)
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"exported {r['rows']:,} rows in {r['shards']} shard(s) to {r['path']} (columns: {', '.join(r['columns'])})",
          file=sys.stderr)
    return 0


def cmd_crossdedup(args) -> int:
    from dataforge.crossdedup import CrossDedupError, cross_dedup

    def pairs(specs, what):
        out = []
        for spec in specs or []:
            name, sep, val = spec.partition("=")
            if not sep or not name or not val:
                raise CrossDedupError(f"{what} expects NAME=VALUE, got {spec!r}")
            out.append((name, val))
        return out

    try:
        sources = pairs(args.run, "--run")
        patterns: dict[str, list[str]] = {}
        for name, rx in pairs(args.drop_url, "--drop-url"):
            patterns.setdefault(name, []).append(rx)
        r = cross_dedup(sources, args.output, url_patterns=patterns, workers=args.workers,
                        log=lambda m: print(m, file=sys.stderr))
    except (CrossDedupError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_json(r)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dataforge", description="DataForge AI data tools for Mongolian text")
    p.add_argument("--version", action="version", version=f"dataforge {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def text_cmd(name, func, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("text", nargs="?", help="text to process (reads stdin when omitted)")
        sp.set_defaults(func=func)
        return sp

    sp = text_cmd("normalize", cmd_normalize, "normalize one text")
    sp.add_argument("--json", action="store_true", help="also show what changed")
    sp = text_cmd("translit", cmd_translit, "convert Latin-script Mongolian to Cyrillic")
    sp.add_argument("--scheme", default="auto", choices=["auto", "chat", "official"])
    sp.add_argument("--lexicon", help="word<TAB>count file for disambiguation")
    sp.add_argument("--json", action="store_true")
    text_cmd("langid", cmd_langid, "identify the language of a text")
    text_cmd("quality", cmd_quality, "score the quality of a text")
    sp = text_cmd("pii", cmd_pii, "find and mask personal data")
    sp.add_argument("--mode", default="mask", choices=["mask", "flag"])

    sp = sub.add_parser("run", help="run the cleaning pipeline on a dataset file")
    sp.add_argument("input", help="txt, jsonl, json, csv or parquet file (txt/jsonl/csv may be .xz/.gz/.bz2)")
    sp.add_argument("-o", "--output", required=True, help="new, empty run directory")
    sp.add_argument("-c", "--config", help="TOML config (defaults are used when omitted)")
    sp.add_argument("-j", "--workers", type=int, default=1,
                    help="worker processes (output is identical for any number)")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("neardup", help="remove near-duplicates from a JSONL file (MinHash LSH)")
    sp.add_argument("input", help="JSONL file, e.g. a run's kept.jsonl")
    sp.add_argument("-o", "--output", required=True, help="new, empty directory")
    sp.add_argument("--threshold", type=float, default=0.8)
    sp.add_argument("--num-perm", type=int, default=128)
    sp.add_argument("--shingle", default="word", choices=["word", "char"])
    sp.add_argument("--ngram", type=int, default=5)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--keep", default="first", choices=["first", "longest", "quality"])
    sp.add_argument("--bands", type=int, default=None)
    sp.add_argument("--text-field", default="text")
    sp.add_argument("--id-field", default="id")
    sp.set_defaults(func=cmd_neardup)

    ep = sub.add_parser("eval", help="human evaluation of pipeline decisions")
    esub = ep.add_subparsers(dest="eval_command", required=True)
    sp = esub.add_parser("sample", help="draw a blind, stratified sample from runs for annotation")
    sp.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR",
                    help="a finished run, e.g. wiki=runs/wiki-004 (repeatable)")
    sp.add_argument("-o", "--output", required=True, help="new, empty directory")
    sp.add_argument("--kept", type=int, default=100, help="kept records per source")
    sp.add_argument("--kept-for", action="append", metavar="NAME=N",
                    help="kept records for one source, overriding --kept (repeatable)")
    sp.add_argument("--per-reason", type=int, default=10, help="rejected records per source and reason")
    sp.add_argument("--pairs", type=int, default=15, help="near-duplicate pairs per source")
    sp.add_argument("--max-chars", type=int, default=5000)
    sp.add_argument("--seed", type=int, default=13)
    sp.add_argument("--exclude-key", action="append", metavar="KEY_JSONL",
                    help="key.jsonl of an earlier sample; its records are not drawn again (repeatable)")
    sp.set_defaults(func=cmd_eval_sample)
    sp = esub.add_parser("score", help="compare labels with pipeline decisions")
    sp.add_argument("sample", help="sample directory (with key.jsonl)")
    sp.add_argument("labels", nargs="+", help="labels-*.jsonl files exported from annotate.html")
    sp.set_defaults(func=cmd_eval_score)

    gp = sub.add_parser("galig", help="measure galig -> Cyrillic transliteration")
    gsub = gp.add_subparsers(dest="galig_command", required=True)
    sp = gsub.add_parser("synth", help="make synthetic galig/Cyrillic pairs from Cyrillic text")
    sp.add_argument("inputs", nargs="+", help="Cyrillic text files (jsonl, txt, parquet, ...)")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("-n", type=int, default=1000, help="sentences to sample")
    sp.add_argument("--styles", default="chat,official", help="comma-separated: chat, official")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--text-field", default="text")
    sp.set_defaults(func=cmd_galig_synth)
    sp = gsub.add_parser("sheet", help="make a page for writing Cyrillic references by hand")
    sp.add_argument("inputs", nargs="+", help="galig text: .txt (one sentence per line), .jsonl, ...")
    sp.add_argument("-o", "--output", required=True, help="output directory")
    sp.add_argument("--limit", type=int, help="keep at most this many lines")
    sp.add_argument("--seed", type=int, help="shuffle lines with this seed before --limit")
    sp.add_argument("--text-field", default="text")
    sp.set_defaults(func=cmd_galig_sheet)
    sp = gsub.add_parser("score", help="score transliteration against reference pairs")
    sp.add_argument("refs", nargs="+", help="JSONL files with 'latin' and 'cyrillic' fields")
    sp.add_argument("--lexicon", help="also score with this lexicon TSV")
    sp.add_argument("--case-sensitive", action="store_true")
    sp.add_argument("--top", type=int, default=25, help="rows in the error lists")
    sp.add_argument("-o", "--output", help="write the JSON report here (default stdout)")
    sp.set_defaults(func=cmd_galig_score)

    tp = sub.add_parser("translate", help="English -> Mongolian machine translation")
    tsub = tp.add_subparsers(dest="translate_command", required=True)
    from dataforge.translate import MODELS

    sp = tsub.add_parser("text", help="translate one sentence (or stdin lines)")
    sp.add_argument("text", nargs="?")
    sp.add_argument("--model", default="nllb-600m", choices=sorted(MODELS))
    sp.add_argument("--beams", type=int, default=4)
    sp.add_argument("--threads", type=int)
    sp.set_defaults(func=cmd_translate_text)
    sp = tsub.add_parser("file", help="translate a dataset (jsonl, txt, csv, parquet) to JSONL")
    sp.add_argument("input")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--model", default="nllb-600m", choices=sorted(MODELS))
    sp.add_argument("--text-field", default="text")
    sp.add_argument("--id-field")
    sp.add_argument("--beams", type=int, default=4)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--threads", type=int)
    sp.add_argument("--limit", type=int, help="only the first N records")
    sp.add_argument("--resume", action="store_true", help="continue an interrupted output file")
    sp.set_defaults(func=cmd_translate_file)
    sp = tsub.add_parser("eval", help="score models on FLORES-200 (en -> khk_Cyrl)")
    sp.add_argument("models", nargs="+", choices=sorted(MODELS))
    sp.add_argument("--flores", required=True, help="directory with flores200_dataset/")
    sp.add_argument("-o", "--output", required=True, help="output directory (one subdirectory per model)")
    sp.add_argument("--split", default="devtest", choices=["dev", "devtest"])
    sp.add_argument("--limit", type=int, help="only the first N sentences")
    sp.add_argument("--beams", type=int, default=4)
    sp.add_argument("--batch-size", type=int, default=8)
    sp.add_argument("--threads", type=int)
    sp.set_defaults(func=cmd_translate_eval)

    sp = sub.add_parser("export", help="write a run's kept records as Hugging Face Parquet shards")
    sp.add_argument("run", help="run directory (with kept.jsonl)")
    sp.add_argument("-o", "--output", required=True, help="dataset repo directory; writes data/<config>/")
    sp.add_argument("--config", required=True, help="config name, e.g. wikipedia or cc100")
    sp.add_argument("--shard-rows", type=int, default=100_000)
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("crossdedup", help="remove duplicates between sources cleaned in separate runs")
    sp.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                    help="run directories in priority order (repeat; the first is never changed)")
    sp.add_argument("-o", "--output", required=True, help="writes OUTPUT/<name>/ for every later source")
    sp.add_argument("--drop-url", action="append", metavar="NAME=REGEX",
                    help="remove records of source NAME whose url matches REGEX (repeatable)")
    sp.add_argument("-j", "--workers", type=int, default=1)
    sp.set_defaults(func=cmd_crossdedup)

    sp = sub.add_parser("card", help="build the Hugging Face dataset card from runs and eval scores")
    sp.add_argument("--run", action="append", required=True, metavar="CONFIG=DIR",
                    help="wikipedia=DIR and/or cc100=DIR (released runs)")
    sp.add_argument("--score", action="append", metavar="SCORE_JSON",
                    help="output of 'dataforge eval score' (repeatable); its sample dir must hold manifest.json")
    sp.add_argument("--hf-repo", help="Hugging Face dataset id, e.g. user/mongolian-clean")
    sp.add_argument("--draft", action="store_true", help="render missing values as TBD")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--force", action="store_true", help="overwrite the output file")
    sp.set_defaults(func=cmd_card)

    lp = sub.add_parser("lexicon", help="word-frequency lexicon tools")
    lsub = lp.add_subparsers(dest="lexicon_command", required=True)
    sp = lsub.add_parser("build", help="build a lexicon from Cyrillic text files")
    sp.add_argument("inputs", nargs="+")
    sp.add_argument("-o", "--output", required=True)
    sp.add_argument("--min-count", type=int, default=2)
    sp.add_argument("--text-field", default="text")
    sp.set_defaults(func=cmd_lexicon_build)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
