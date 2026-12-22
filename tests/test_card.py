import json
import shutil

import pytest

from dataforge.card import CardError, build_card
from dataforge.pipeline import PipelineConfig, run_pipeline


@pytest.fixture
def runs(tmp_path):
    texts = [f"Монгол улсын {i} дүгээр сургуульд шинэ анги нээгдэж, сурагчид суралцаж эхэллээ." for i in range(6)]
    texts += ["ok", "Привет, как дела? Это очень хороший день."]
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")
    cfg = PipelineConfig.from_dict({"quality": {"min_prose_chars": 0}})
    out = {}
    for name in ("wikipedia", "fineweb2", "cc100"):
        run_pipeline(src, tmp_path / name, cfg)
        out[name] = tmp_path / name
    _set_cross(out["fineweb2"], ["wikipedia"], 2)
    _set_cross(out["cc100"], ["wikipedia", "fineweb2"], 3)
    return out


def _set_cross(run_dir, against, removed):
    p = run_dir / "stats.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["cross_dedup"] = {"against": against, "removed": removed}
    p.write_text(json.dumps(s), encoding="utf-8")


def _score(tmp_path, run_dir, value=0.9):
    sample = tmp_path / "eval" / "v9"
    sample.mkdir(parents=True)
    (sample / "manifest.json").write_text(json.dumps({"runs": {"cc100": str(run_dir)}}), encoding="utf-8")
    score = sample / "score.json"
    score.write_text(json.dumps({"annotators": 2, "sources": {"cc100": {
        "kept_precision": {"value": value, "n": 50, "ci95": [0.8, 0.95]},
        "estimated_recall_of_good": 0.98}}}), encoding="utf-8")
    return score


def test_release_card_has_no_placeholders(runs, tmp_path):
    text = build_card(runs, [_score(tmp_path, runs["cc100"])], hf_repo="me/mn", commit="abc1234")
    assert "{{" not in text and "TBD" not in text and "DRAFT" not in text
    assert 'load_dataset("me/mn", "cc100"' in text
    assert "| v9 | `cc100` | cc100 | 2 | 0.90 [0.80–0.95] (n=50) | 0.980 |" in text
    assert "not the released" not in text
    assert "Lines in 10 or more documents" in text  # prose follows the run's config


def test_cross_dedup_order_and_counts(runs, tmp_path):
    text = build_card(runs, hf_repo="me/mn", draft=True, commit="abc1234")
    assert "order `wikipedia` → `fineweb2` → `cc100`" in text
    assert "| Removed as copies of earlier configs | – | 2 | 3 |" in text
    _set_cross(runs["cc100"], ["fineweb2"], 3)
    with pytest.raises(CardError, match="different orders"):
        build_card(runs, hf_repo="me/mn", draft=True, commit="abc1234")
    with pytest.raises(CardError, match="not in this release"):
        build_card({"cc100": runs["cc100"]}, draft=True, commit="abc1234")


def test_release_refuses_missing_values(runs, tmp_path):
    with pytest.raises(CardError, match="missing values"):
        build_card({"wikipedia": runs["wikipedia"]}, commit="abc1234")
    text = build_card({"wikipedia": runs["wikipedia"]}, draft=True, commit="abc1234")
    assert text.count("**TBD**") >= 5 and "DRAFT" in text


def test_eval_of_other_run_is_flagged(runs, tmp_path):
    old = tmp_path / "cc100-old"
    shutil.copytree(runs["cc100"], old)
    text = build_card(runs, [_score(tmp_path, old)], hf_repo="me/mn", commit="abc1234")
    assert "`v9` evaluated `cc100-old`, not the released `cc100`" in text


def test_runs_must_share_settings(runs, tmp_path):
    man = runs["cc100"] / "manifest.json"
    m = json.loads(man.read_text(encoding="utf-8"))
    m["config"]["boilerplate"]["min_docs"] = 99
    man.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(CardError, match="disagree on boilerplate.min_docs"):
        build_card(runs, hf_repo="me/mn", commit="abc1234")
    m["config"]["boilerplate"]["min_docs"] = 10
    del m["config"]["boilerplate"]["keep_first_min_words"]
    man.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(CardError, match="older dataforge"):
        build_card(runs, hf_repo="me/mn", commit="abc1234")


def test_export_shards_and_attribution(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from dataforge.export import export_run
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"id": str(i), "text": f"текст {i}", "quality": 0.9, "lang_confidence": 1.0,
             "meta": {"url": f"https://mn.wikipedia.org/wiki/{i}", "title": f"T{i}"}} for i in range(5)]
    (run / "kept.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    r = export_run(run, tmp_path / "repo", "wikipedia", shard_rows=2)
    assert r["rows"] == 5 and r["shards"] == 3
    files = sorted((tmp_path / "repo" / "data" / "wikipedia").glob("*.parquet"))
    assert [f.name for f in files][-1] == "train-00002-of-00003.parquet"
    t = pq.read_table(files[0])
    assert t.column_names == ["id", "text", "url", "title", "quality", "lang_confidence"]
    assert t.column("url").to_pylist()[0] == "https://mn.wikipedia.org/wiki/0"
    with pytest.raises(FileExistsError):
        export_run(run, tmp_path / "repo", "wikipedia")
    # web text without meta has no url/title columns
    (run / "kept.jsonl").write_text(json.dumps({"id": "mn:P1", "text": "сайн"}, ensure_ascii=False) + "\n", encoding="utf-8")
    export_run(run, tmp_path / "repo", "cc100")
    t = pq.read_table(next((tmp_path / "repo" / "data" / "cc100").glob("*.parquet")))
    assert t.column_names == ["id", "text", "quality", "lang_confidence"]
