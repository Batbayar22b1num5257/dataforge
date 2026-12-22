import csv
import json

import pytest

from dataforge.cli import main
from dataforge.io import iter_records
from dataforge.pipeline import ConfigError, OutputExistsError, PipelineConfig, run_pipeline

ROWS = [
    {"id": "a", "text": "<p>Монгол Улс нь Зүүн Хойд Азид оршдог, далайд гарцгүй улс юм.</p>", "src": "wiki"},
    {"id": "b", "text": "монгол улс нь зүүн хойд азид оршдог далайд гарцгүй улс юм", "src": "copy"},
    {"id": "c", "text": "Это предложение написано на русском языке и должно быть отброшено.", "src": "ru"},
    {"id": "d", "text": "", "src": "empty"},
    {"id": "e", "text": "Сайн уу", "src": "short"},
    {"id": "f", "text": "ХЯМДРАЛ!!! ҮНЭГҮЙ ХҮРГЭЛТТЭЙ!!! ЗАЛГААРАЙ 99112233 $$$ ★★★★★★★★★★★★★★ inbox", "src": "ad"},
    {"id": "g", "text": "Bi margaash Ulaanbaatar hotod ochij ajliin uulzalt hiine", "src": "chat"},
    {"id": "h", "text": "Миний утас 99112233, имэйл bat@mail.mn, регистр УБ99112233 гэдгийг мэдээрэй.", "src": "pii"},
]


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write("{not valid json\n")


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def dataset(tmp_path):
    p = tmp_path / "raw.jsonl"
    _write_jsonl(p, ROWS)
    return p


def test_full_run(dataset, tmp_path):
    original_bytes = dataset.read_bytes()
    # Fixture texts are single short sentences; the prose rule is tested separately.
    cfg = PipelineConfig.from_dict({"input": {"id_field": "id"}, "quality": {"min_prose_chars": 0}})
    out = tmp_path / "run1"
    stats = run_pipeline(dataset, out, cfg)

    assert dataset.read_bytes() == original_bytes  # raw data untouched
    assert stats["records_total"] == 9
    kept = {r["id"]: r for r in _read_jsonl(out / "kept.jsonl")}
    rejected = {r["id"]: r["reason"] for r in _read_jsonl(out / "rejected.jsonl")}

    assert set(kept) == {"a", "g", "h"}
    assert kept["a"]["text"] == "Монгол Улс нь Зүүн Хойд Азид оршдог, далайд гарцгүй улс юм."
    assert kept["a"]["meta"] == {"src": "wiki"}
    assert kept["g"]["text"].startswith("Би маргааш Улаанбаатар хотод очиж")
    assert kept["g"]["transliterated"]["scheme"] == "chat"
    assert "<PHONE>" in kept["h"]["text"] and "<EMAIL>" in kept["h"]["text"] and "<REGNUM>" in kept["h"]["text"]

    assert rejected == {
        "b": "duplicate",
        "c": "language",
        "d": "empty",
        "e": "too_short",
        "f": "low_quality",
        "raw:L9": "parse_error",
    }
    assert stats["rejected_by_reason"]["duplicate"] == 1
    assert stats["transliterated"] == 1

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config_sha256"] == cfg.fingerprint()
    assert len(manifest["input"]["sha256"]) == 64
    assert (out / "run.log").read_text(encoding="utf-8").count("done:") == 1


def test_run_is_reproducible(dataset, tmp_path):
    run_pipeline(dataset, tmp_path / "r1")
    run_pipeline(dataset, tmp_path / "r2")
    for name in ("kept.jsonl", "rejected.jsonl"):
        assert (tmp_path / "r1" / name).read_bytes() == (tmp_path / "r2" / name).read_bytes()


def test_refuses_to_overwrite(dataset, tmp_path):
    out = tmp_path / "run"
    run_pipeline(dataset, out)
    with pytest.raises(OutputExistsError):
        run_pipeline(dataset, out)


def test_config_validation(tmp_path):
    with pytest.raises(ConfigError, match="unknown keys"):
        PipelineConfig.from_dict({"filter": {"min_char": 5}})
    with pytest.raises(ConfigError, match="unknown config sections"):
        PipelineConfig.from_dict({"filtr": {}})
    with pytest.raises(ConfigError):
        PipelineConfig.from_dict({"pii": {"mode": "delete"}})


def test_default_config_file_loads():
    from pathlib import Path

    cfg = PipelineConfig.load(Path(__file__).parent.parent / "configs" / "default.toml")
    assert cfg.to_dict() == PipelineConfig().to_dict()


def test_readers(tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("нэг мөр\n\nхоёр\nгурав\n", encoding="utf-8")
    assert [r.text for r in iter_records(txt)] == ["нэг мөр", "хоёр", "гурав"]
    assert [r.text for r in iter_records(txt, txt_mode="paragraph")] == ["нэг мөр", "хоёр\nгурав"]

    c = tmp_path / "a.csv"
    with open(c, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["text", "label"])
        w.writeheader()
        w.writerow({"text": "Сайн, байна уу", "label": "x"})
    recs = list(iter_records(c))
    assert recs[0].text == "Сайн, байна уу" and recs[0].meta == {"label": "x"}

    j = tmp_path / "a.json"
    j.write_text(json.dumps({"data": [{"text": "a"}, {"body": "b"}, {"text": 5}]}), encoding="utf-8")
    recs = list(iter_records(j))
    assert recs[0].text == "a" and recs[1].error and recs[2].error

    u16 = tmp_path / "w.txt"
    u16.write_text("Өглөө\n", encoding="utf-16")
    assert [r.text for r in iter_records(u16)] == ["Өглөө"]


def test_parquet_reader(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    p = tmp_path / "a.parquet"
    pq.write_table(pa.table({"text": ["Сайн байна уу", None], "n": [1, 2]}), p)
    recs = list(iter_records(p))
    assert recs[0].text == "Сайн байна уу" and recs[0].meta == {"n": 1}
    assert recs[1].text is None


def test_cli_run_and_lexicon(dataset, tmp_path, capsys):
    assert main(["run", str(dataset), "-o", str(tmp_path / "cli_run")]) == 0
    assert json.loads(capsys.readouterr().out)["records_total"] == 9
    assert main(["run", str(dataset), "-o", str(tmp_path / "cli_run")]) == 2  # refuses overwrite

    lex = tmp_path / "lex.tsv"
    assert main(["lexicon", "build", str(dataset), "-o", str(lex), "--min-count", "1"]) == 0
    assert "монгол\t" in lex.read_text(encoding="utf-8")
    assert main(["lexicon", "build", str(dataset), "-o", str(lex)]) == 2


@pytest.mark.parametrize("ext", [".xz", ".gz", ".bz2"])
def test_compressed_text_is_streamed(tmp_path, ext):
    import bz2, gzip, lzma
    opener = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}[ext]
    path = tmp_path / f"mn.txt{ext}"
    with opener(path, "wt", encoding="utf-8") as f:
        f.write("Нэгдүгээр догол мөр.\nҮргэлжлэл.\n\nХоёрдугаар догол мөр.\n")
    recs = list(iter_records(path, txt_mode="paragraph"))
    assert [r.id for r in recs] == ["mn:P1", "mn:P2"]
    assert recs[0].text == "Нэгдүгээр догол мөр.\nҮргэлжлэл."
    gz = tmp_path / "d.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"text": "сайн байна уу"}, ensure_ascii=False) + "\n")
    assert [r.text for r in iter_records(gz)] == ["сайн байна уу"]


def test_workers_give_identical_output(dataset, tmp_path):
    """Parallel runs must write byte-identical kept/rejected files."""
    cfg = PipelineConfig.from_dict({"boilerplate": {"min_docs": 2}})
    run_pipeline(dataset, tmp_path / "one", cfg)
    run_pipeline(dataset, tmp_path / "three", cfg, workers=3)
    for name in ("kept.jsonl", "rejected.jsonl"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "three" / name).read_bytes()
    a = json.loads((tmp_path / "one" / "stats.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "three" / "stats.json").read_text(encoding="utf-8"))
    for s in (a, b):
        s.pop("seconds"), s["boilerplate"].pop("seconds"), s.get("neardup", {}).pop("seconds", None)
    assert a == b
