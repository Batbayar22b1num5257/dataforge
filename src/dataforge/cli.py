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
        stats = run_pipeline(args.input, args.output, cfg)
    except (ConfigError, OutputExistsError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _print_json(stats)
    print(f"\nwrote run to {Path(args.output).resolve()}", file=sys.stderr)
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
    sp.add_argument("input", help="txt, jsonl, json, csv or parquet file")
    sp.add_argument("-o", "--output", required=True, help="new, empty run directory")
    sp.add_argument("-c", "--config", help="TOML config (defaults are used when omitted)")
    sp.set_defaults(func=cmd_run)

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
