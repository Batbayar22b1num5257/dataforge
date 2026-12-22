import json

import pytest

from dataforge.cli import main
from dataforge.evaluation import SampleSizes, cohen_kappa, sample_for_annotation, score, wilson


def _write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    kept = [{"id": f"k{i}", "text": f"Сайн текст {i}. </script> тэмдэгт", "lang": "mn", "quality": 1.0} for i in range(40)]
    rejected = (
        [{"id": f"l{i}", "reason": "language", "text": f"Русский текст {i}", "lang": "ru"} for i in range(20)]
        + [{"id": f"q{i}", "reason": "low_quality", "text": f"ХЯМДРАЛ {i}", "lang": "mn", "quality": 0.1} for i in range(5)]
        + [{"id": f"d{i}", "reason": "duplicate", "text": "давхар"} for i in range(7)]
        + [{"id": f"n{i}", "reason": "near_duplicate", "text": f"Сайн текст {i}!", "duplicate_of": f"k{i}",
            "similarity": 0.9, "lang": "mn"} for i in range(6)]
    )
    _write(d / "kept.jsonl", kept)
    _write(d / "rejected.jsonl", rejected)
    return d


SIZES = SampleSizes(kept=10, per_reason=4, near_dup_pairs=3, max_chars=12)


def test_sample_is_stratified_blind_and_weighted(run_dir, tmp_path):
    out = tmp_path / "sample"
    m = sample_for_annotation({"web": run_dir}, out, SIZES)
    items = [json.loads(l) for l in open(out / "items.jsonl", encoding="utf-8")]
    key = [json.loads(l) for l in open(out / "key.jsonl", encoding="utf-8")]

    # 10 kept + 4 language + 4 low_quality + 3 pairs; exact duplicates are not sampled
    assert m["items"] == len(items) == len(key) == 21
    assert m["population"]["web"]["kept"] == 40 and m["population"]["web"]["language"] == 20
    assert {k["stratum"] for k in key} == {"kept", "language", "low_quality", "near_duplicate"}

    # annotators see no pipeline decision
    assert all(set(i) <= {"item_id", "type", "text", "other_text", "truncated"} for i in items)
    assert [i["item_id"] for i in items] == [k["item_id"] for k in key]

    w = {k["stratum"]: k["weight"] for k in key}
    assert w["kept"] == 4.0 and w["language"] == 5.0 and w["low_quality"] == 1.25

    pair = next(i for i in items if i["type"] == "pair")
    assert pair["other_text"].startswith("Сайн текст")
    assert any(i["truncated"] for i in items)  # max_chars=12 cuts the texts

    html = (out / "annotate.html").read_text(encoding="utf-8")
    assert "/*__DATA__*/" not in html and m["sample_id"] in html


def test_script_tag_in_text_cannot_break_the_page(run_dir, tmp_path):
    sample_for_annotation({"web": run_dir}, tmp_path / "s", SampleSizes(kept=40, max_chars=5000))
    html = (tmp_path / "s" / "annotate.html").read_text(encoding="utf-8")
    assert "<\\/script> тэмдэгт" in html
    assert html.count("</script>") == 1  # only the page's own closing tag


def test_sample_is_reproducible(run_dir, tmp_path):
    sample_for_annotation({"web": run_dir}, tmp_path / "a", SIZES)
    sample_for_annotation({"web": run_dir}, tmp_path / "b", SIZES)
    assert (tmp_path / "a" / "key.jsonl").read_bytes() == (tmp_path / "b" / "key.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        sample_for_annotation({"web": run_dir}, tmp_path / "a", SIZES)


def _label(sample, path, fn, annotator="bat"):
    key = [json.loads(l) for l in open(sample / "key.jsonl", encoding="utf-8")]
    rows = []
    for k in key:
        row = {"item_id": k["item_id"], "annotator": annotator, **fn(k)}
        rows.append(row)
    _write(path, rows)


def test_score(run_dir, tmp_path):
    sample = tmp_path / "s"
    sample_for_annotation({"web": run_dir}, sample, SIZES)

    def labels(k):
        if k["stratum"] == "near_duplicate":
            return {"pair": "same"}
        # humans: kept are good, language rejects are bad, low_quality: half good
        good = k["stratum"] == "kept" or (k["stratum"] == "low_quality" and k["record_id"] in ("q0", "q1"))
        return {"quality": "good" if good else "bad", "lang": "mn" if k["lang"] == "mn" else "other"}

    lp = tmp_path / "labels.jsonl"
    _label(sample, lp, labels)
    r = score(sample, [lp])["sources"]["web"]

    assert r["kept_precision"]["value"] == 1.0 and r["kept_precision"]["n"] == 10
    assert r["false_reject_rate"]["language"]["value"] == 0.0
    assert r["near_dup_precision_same"]["value"] == 1.0
    assert r["lang_agreement"]["value"] == 1.0

    low = [json.loads(l) for l in open(sample / "key.jsonl", encoding="utf-8")]
    lq_good = sum(1 for k in low if k["stratum"] == "low_quality" and k["record_id"] in ("q0", "q1"))
    # estimated good records lost = low_quality population * labeled good share
    assert r["estimated_good_records_lost"] == round(5 * lq_good / 4)
    assert r["estimated_recall_of_good"] == round(40 / (40 + 5 * lq_good / 4), 4)


def test_good_foreign_text_is_a_correct_language_reject(run_dir, tmp_path):
    sample = tmp_path / "s"
    sample_for_annotation({"web": run_dir}, sample, SIZES)

    def labels(k):
        if k["stratum"] == "near_duplicate":
            return {"pair": "same"}
        if k["stratum"] == "language":  # well written, but Russian or mixed
            return {"quality": "good", "lang": "other" if k["record_id"] < "l5" else "mixed"}
        return {"quality": "good", "lang": "mixed"}  # kept: Mongolian with foreign words

    lp = tmp_path / "labels.jsonl"
    _label(sample, lp, labels)
    r = score(sample, [lp])["sources"]["web"]
    assert r["false_reject_rate"]["language"]["value"] == 0.0
    assert r["kept_precision"]["value"] == 1.0


def test_two_annotators_agreement(run_dir, tmp_path):
    sample = tmp_path / "s"
    sample_for_annotation({"web": run_dir}, sample, SIZES)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _label(sample, a, lambda k: {"quality": "good", "lang": "mn"} if k["stratum"] != "near_duplicate" else {"pair": "same"})
    _label(sample, b, lambda k: {"quality": "good" if k["stratum"] == "kept" else "bad", "lang": "mn"}
           if k["stratum"] != "near_duplicate" else {"pair": "same"}, annotator="dorj")
    rep = score(sample, [a, b])
    assert rep["annotators"] == 2
    assert rep["inter_annotator"]["overlap"] == 18
    assert rep["inter_annotator"]["quality_agreement"]["value"] == round(10 / 18, 4)
    # disagreements become "unsure" in the merged labels and are left out of rates
    assert rep["sources"]["web"]["unsure"] == 8


def test_bad_labels_rejected(run_dir, tmp_path):
    sample = tmp_path / "s"
    sample_for_annotation({"web": run_dir}, sample, SIZES)
    bad = tmp_path / "bad.jsonl"
    _write(bad, [{"item_id": "i0001", "quality": "great"}])
    with pytest.raises(ValueError, match="quality"):
        score(sample, [bad])
    _write(bad, [{"item_id": "zzz", "quality": "good"}])
    with pytest.raises(ValueError, match="not in this sample"):
        score(sample, [bad])


def test_stats_helpers():
    lo, hi = wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95
    assert wilson(0, 0) == (0.0, 1.0)
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0


def test_cli_eval(run_dir, tmp_path, capsys):
    out = tmp_path / "cli"
    assert main(["eval", "sample", "--run", f"web={run_dir}", "-o", str(out), "--kept", "5"]) == 0
    # kept 5 + language 10 (of 20) + low_quality 5 (all) + near-dup pairs 6 (all)
    assert json.loads(capsys.readouterr().out)["items"] == 5 + 10 + 5 + 6
    assert main(["eval", "sample", "--run", "nonsense", "-o", str(tmp_path / "x")]) == 2


def test_exclude_previous_sample(run_dir, tmp_path):
    from dataforge.evaluation import load_key_records

    first = tmp_path / "v1"
    sample_for_annotation({"web": run_dir}, first, SIZES)
    seen = load_key_records([first / "key.jsonl"])
    second = tmp_path / "v2"
    m = sample_for_annotation({"web": run_dir}, second, SIZES, seed=29, exclude=seen)
    key2 = [json.loads(l) for l in open(second / "key.jsonl", encoding="utf-8")]
    assert not {("web", k["record_id"]) for k in key2} & seen
    # 30 kept left after excluding 10, so the kept stratum is still full
    assert sum(k["stratum"] == "kept" for k in key2) == 10
    # population still counts every record, so weights stay comparable
    assert m["population"]["web"]["kept"] == 40 and m["excluded_records"]["web"] == len(seen)
    # low_quality had 5 records, 4 were taken in v1: only 1 is left
    assert sum(k["stratum"] == "low_quality" for k in key2) == 1


def test_kept_sample_size_per_source(run_dir, tmp_path):
    sizes = SampleSizes(kept=10, kept_for={"b": 3}, per_reason=1, near_dup_pairs=1, max_chars=50)
    sample_for_annotation({"a": run_dir, "b": run_dir}, tmp_path / "s", sizes)
    key = [json.loads(l) for l in open(tmp_path / "s" / "key.jsonl", encoding="utf-8")]
    kept = {s: sum(1 for k in key if k["source"] == s and k["stratum"] == "kept") for s in ("a", "b")}
    assert kept == {"a": 10, "b": 3}
    assert json.loads((tmp_path / "s" / "manifest.json").read_text(encoding="utf-8"))["sizes"]["kept_for"] == {"b": 3}
