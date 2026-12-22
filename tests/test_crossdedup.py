import json

import pytest

from dataforge.cli import main
from dataforge.crossdedup import CrossDedupError, cross_dedup

ND = {"enabled": True, "threshold": 0.8, "num_perm": 128, "shingle": "word", "ngram": 5,
      "seed": 42, "keep": "first", "bands": None}

ARTICLE = ("Монгол хэл нь Монгол улсын албан ёсны хэл бөгөөд дэлхийд таван сая орчим хүн ярьдаг. "
           "Кирилл үсгийг 1940-өөд оноос хэрэглэж эхэлсэн бөгөөд уламжлалт монгол бичиг мөн хэрэглэгддэг.")
NEWS = ("Улаанбаатар хотод өнөөдөр цас орж, замын хөдөлгөөн удааширсан байна. "
        "Цагдаагийн газраас жолооч нарыг болгоомжтой явахыг анхааруулав.")
OTHER = ("Говийн бүсэд энэ жил ган гачиг болж, малчид өвс тэжээлийн нөөцөө нэмэгдүүлж байна. "
         "Аймгийн засаг даргын тамгын газраас тусламж үзүүлэхээр болжээ.")


def _run(d, kept, rejected=(), nd=ND):
    d.mkdir(parents=True)
    with open(d / "kept.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(d / "rejected.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = sum(len(r["text"].split()) for r in kept)
    chars = sum(len(r["text"]) for r in kept)
    stats = {"records_total": len(kept) + len(rejected), "records_kept": len(kept),
             "records_rejected": len(rejected), "rejected_by_reason": {"low_quality": len(rejected)} if rejected else {},
             "kept_words": words, "kept_chars": chars}
    (d / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps({"config": {"neardup": nd}, "input": {"path": str(d)}}),
                                     encoding="utf-8")
    return d


@pytest.fixture
def runs(tmp_path):
    wiki = _run(tmp_path / "wiki", [{"id": "w1", "text": ARTICLE, "meta": {"url": "https://mn.wikipedia.org/wiki/x"}}])
    web = _run(tmp_path / "web", [
        {"id": "c1", "text": ARTICLE + " Эх сурвалж: Википедиа"},  # near copy of the wiki article
        {"id": "c2", "text": NEWS},
        {"id": "c3", "text": NEWS + " "},  # duplicate inside this source: left alone
    ], rejected=[{"id": "c0", "text": "хог", "reason": "low_quality"}])
    crawl = _run(tmp_path / "crawl", [
        {"id": "f1", "text": NEWS, "meta": {"url": "https://news.mn/1"}},  # copy of web's news
        {"id": "f2", "text": OTHER, "meta": {"url": "https://news.mn/2"}},
        {"id": "f3", "text": "Шинэ нийтлэл " + OTHER[:40] + " өөр агуулга бүхий бичвэр энд байна гэж үзье.",
         "meta": {"url": "http://mn.wikipedia.org/wiki/Говь"}},
    ])
    return wiki, web, crawl


def _lines(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def test_later_sources_lose_copies_of_earlier_ones(runs, tmp_path):
    wiki, web, crawl = runs
    out = tmp_path / "out"
    r = cross_dedup([("wiki", wiki), ("web", web), ("crawl", crawl)], out,
                    url_patterns={"crawl": [r"://mn\.(m\.)?wikipedia\.org/"]}, log=lambda m: None)

    assert not (out / "wiki").exists()  # the first source is never rewritten
    assert [x["id"] for x in _lines(out / "web" / "kept.jsonl")] == ["c2", "c3"]
    assert [x["id"] for x in _lines(out / "crawl" / "kept.jsonl")] == ["f2"]

    web_rej = _lines(out / "web" / "rejected.jsonl")
    assert web_rej[0]["id"] == "c0"  # the run's own rejects come first
    assert web_rej[1]["reason"] == "cross_duplicate"
    assert web_rej[1]["duplicate_of"] == "w1" and web_rej[1]["duplicate_source"] == "wiki"
    assert web_rej[1]["similarity"] >= 0.8

    crawl_rej = {x["id"]: x for x in _lines(out / "crawl" / "rejected.jsonl")}
    assert crawl_rej["f1"]["duplicate_source"] == "web" and crawl_rej["f1"]["duplicate_of"] == "c2"
    assert crawl_rej["f3"]["reason"] == "url_pattern"

    s = json.loads((out / "web" / "stats.json").read_text(encoding="utf-8"))
    assert s["records_kept"] == 2 and s["records_rejected"] == 2
    assert s["rejected_by_reason"] == {"low_quality": 1, "cross_duplicate": 1}
    assert s["kept_words"] == 2 * len(NEWS.split())
    assert s["cross_dedup"]["against"] == ["wiki"]
    m = json.loads((out / "crawl" / "manifest.json").read_text(encoding="utf-8"))
    assert m["cross_dedup"]["by_reason"] == {"cross_duplicate": 1, "url_pattern": 1}
    assert r["sources"]["crawl"]["removed"] == 2
    assert (out / "cross_dedup.json").is_file()


def test_kept_lines_are_copied_byte_for_byte(runs, tmp_path):
    wiki, web, _ = runs
    cross_dedup([("wiki", wiki), ("web", web)], tmp_path / "out", log=lambda m: None)
    src = (web / "kept.jsonl").read_bytes().splitlines(keepends=True)
    assert (tmp_path / "out" / "web" / "kept.jsonl").read_bytes() == b"".join(src[1:])


def test_workers_give_the_same_result(runs, tmp_path):
    wiki, web, crawl = runs
    srcs = [("wiki", wiki), ("web", web), ("crawl", crawl)]
    cross_dedup(srcs, tmp_path / "a", log=lambda m: None)
    cross_dedup(srcs, tmp_path / "b", workers=2, log=lambda m: None)
    for n in ("web", "crawl"):
        for f in ("kept.jsonl", "rejected.jsonl"):
            assert (tmp_path / "a" / n / f).read_bytes() == (tmp_path / "b" / n / f).read_bytes()


def test_refuses_bad_input(runs, tmp_path):
    wiki, web, crawl = runs
    with pytest.raises(CrossDedupError, match="at least two"):
        cross_dedup([("wiki", wiki)], tmp_path / "o")
    with pytest.raises(CrossDedupError, match="never changed"):
        cross_dedup([("wiki", wiki), ("web", web)], tmp_path / "o", url_patterns={"wiki": ["x"]})
    other = _run(tmp_path / "other", [{"id": "o", "text": NEWS}], nd=ND | {"threshold": 0.7})
    with pytest.raises(CrossDedupError, match="different near-duplicate settings"):
        cross_dedup([("wiki", wiki), ("other", other)], tmp_path / "o")
    cross_dedup([("wiki", wiki), ("web", web)], tmp_path / "o2", log=lambda m: None)
    with pytest.raises(CrossDedupError, match="never overwrites"):
        cross_dedup([("wiki", wiki), ("web", web)], tmp_path / "o2", log=lambda m: None)


def test_cli(runs, tmp_path, capsys):
    wiki, web, crawl = runs
    code = main(["crossdedup", "--run", f"wiki={wiki}", "--run", f"crawl={crawl}", "-o", str(tmp_path / "o"),
                 "--drop-url", r"crawl=://mn\.wikipedia\.org/"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sources"]["crawl"]["by_reason"] == {"url_pattern": 1}
    assert main(["crossdedup", "--run", f"wiki={wiki}", "--run", "bad", "-o", str(tmp_path / "x")]) == 2
