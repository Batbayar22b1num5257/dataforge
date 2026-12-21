import json

import numpy as np
import pytest

from dataforge.cli import main
from dataforge.neardup import (
    MinHasher,
    NearDupConfig,
    deduplicate_jsonl,
    find_duplicates,
    jaccard_estimate,
    optimal_bands,
    shingles,
)
from dataforge.pipeline import PipelineConfig, run_pipeline

BASE = (
    "Монгол Улс нь Зүүн Хойд Азид оршдог, далайд гарцгүй улс юм. Хойд талаараа Оросын "
    "Холбооны Улс, урд талаараа Бүгд Найрамдах Хятад Ард Улстай хиллэдэг. Нийслэл нь "
    "Улаанбаатар хот бөгөөд улсын хүн амын бараг тал нь тэнд амьдардаг. Монгол орны "
    "нутаг дэвсгэрийн ихэнх хэсгийг тал хээр, уул нуруу, говь цөл эзэлдэг. Эрт дээр "
    "үеэс нүүдлийн мал аж ахуй эрхэлж ирсэн уламжлалтай бөгөөд өнөөдөр ч гэсэн олон "
    "өрх малчин хэвээр байна. Эдийн засагт уул уурхайн салбар томоохон байр суурь эзэлдэг."
)
# one word changed near the end, and one extra sentence appended
NEAR_1 = BASE.replace("томоохон", "чухал")
NEAR_2 = BASE + " Жил бүр наадам болдог."
OTHER = (
    "Хиймэл оюун ухааны загваруудыг сургахад их хэмжээний цэвэр, чанартай өгөгдөл "
    "шаардлагатай. Монгол хэлний хувьд нээлттэй өгөгдлийн сан цөөн байгаа тул корпус "
    "цуглуулах, цэвэрлэх, үнэлэх ажил нэн чухал юм. Өгөгдлийн чанар нь загварын чанарыг "
    "шууд тодорхойлдог гэдгийг судлаачид удаа дараа нотолсон байдаг."
)


def _sig(text, cfg=NearDupConfig()):
    return MinHasher(cfg.num_perm, cfg.seed).signature(shingles(text, cfg.shingle, cfg.ngram))


def _true_jaccard(a, b):
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb)


def test_shingles():
    assert shingles("Сайн, байна уу!", "word", 2) == {"сайн байна", "байна уу"}
    assert shingles("Нэг хоёр", "word", 5) == {"нэг хоёр"}
    assert shingles("абвг", "char", 3) == {"абв", "бвг"}
    assert shingles("  !! ") == set()


def test_minhash_estimates_jaccard():
    for other in (NEAR_1, NEAR_2, OTHER):
        est = jaccard_estimate(_sig(BASE), _sig(other))
        assert abs(est - _true_jaccard(BASE, other)) < 0.15
    assert jaccard_estimate(_sig(BASE), _sig(BASE.upper())) == 1.0


def test_signature_is_deterministic():
    assert np.array_equal(_sig(BASE), _sig(BASE))
    other_seed = MinHasher(128, seed=7).signature(shingles(BASE))
    assert not np.array_equal(_sig(BASE), other_seed)


def test_optimal_bands_fit_num_perm():
    for t in (0.5, 0.7, 0.8, 0.9):
        b, r = optimal_bands(t, 128)
        assert b * r <= 128
    # a higher threshold needs more rows per band (a stricter band match)
    assert optimal_bands(0.9, 128)[1] > optimal_bands(0.5, 128)[1]


def _run(texts, **cfg_kwargs):
    cfg = NearDupConfig(**cfg_kwargs)
    hasher = MinHasher(cfg.num_perm, cfg.seed)
    sigs = np.stack([hasher.signature(shingles(t)) for t in texts])
    valid = np.array([bool(shingles(t)) for t in texts])
    b, r = cfg.lsh_params()
    return find_duplicates(sigs, valid, cfg.threshold, b, r)


def test_find_duplicates_clusters_near_copies():
    dup_of, sim = _run([BASE, OTHER, NEAR_1, NEAR_2, "", ""])
    assert dup_of.tolist() == [-1, -1, 0, 0, -1, -1]  # empty texts are never compared
    assert sim[2] >= 0.8 and sim[3] >= 0.8


def test_threshold_controls_strictness():
    dup_of, _ = _run([BASE, NEAR_1], threshold=0.99)
    assert dup_of.tolist() == [-1, -1]


def test_keep_policy(tmp_path):
    p = tmp_path / "in.jsonl"
    rows = [
        {"id": "short", "text": BASE, "quality": 0.6},
        {"id": "long", "text": NEAR_2, "quality": 0.9},
        {"id": "other", "text": OTHER, "quality": 0.7},
    ]
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    def kept_ids(keep):
        kept, dropped = [], []
        deduplicate_jsonl(p, NearDupConfig(keep=keep), lambda line: kept.append(json.loads(line)["id"]),
                          lambda obj, dup, sim: dropped.append((obj["id"], dup)))
        return kept, dropped

    assert kept_ids("first") == (["short", "other"], [("long", "short")])
    assert kept_ids("longest") == (["long", "other"], [("short", "long")])
    assert kept_ids("quality") == (["long", "other"], [("short", "long")])


def test_kept_lines_pass_through_unchanged(tmp_path):
    p = tmp_path / "in.jsonl"
    line = json.dumps({"id": "x", "text": OTHER, "extra": [1, 2]}, ensure_ascii=False) + "\n"
    p.write_text(line, encoding="utf-8")
    kept = []
    stats = deduplicate_jsonl(p, NearDupConfig(), kept.append, lambda *a: None)
    assert kept == [line] and stats.kept == 1 and stats.removed == 0


def test_invalid_json_is_an_error(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"text": "a"}\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        deduplicate_jsonl(p, NearDupConfig(), lambda l: None, lambda *a: None)


def test_config_validation():
    with pytest.raises(ValueError):
        NearDupConfig(threshold=0)
    with pytest.raises(ValueError):
        NearDupConfig(shingle="sentence")
    with pytest.raises(ValueError):
        NearDupConfig(keep="random")


@pytest.fixture
def dataset(tmp_path):
    p = tmp_path / "raw.jsonl"
    rows = [{"id": "base", "text": BASE}, {"id": "near1", "text": NEAR_1},
            {"id": "other", "text": OTHER}, {"id": "near2", "text": NEAR_2}]
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def test_pipeline_removes_near_duplicates(dataset, tmp_path):
    out = tmp_path / "run"
    stats = run_pipeline(dataset, out, PipelineConfig.from_dict({"input": {"id_field": "id"}}))
    kept = [json.loads(l)["id"] for l in open(out / "kept.jsonl", encoding="utf-8")]
    rejected = [json.loads(l) for l in open(out / "rejected.jsonl", encoding="utf-8")]
    assert kept == ["base", "other"]
    assert [(r["id"], r["reason"], r["duplicate_of"]) for r in rejected] == [
        ("near1", "near_duplicate", "base"),
        ("near2", "near_duplicate", "base"),
    ]
    assert stats["records_kept"] == 2
    assert stats["rejected_by_reason"] == {"near_duplicate": 2}
    assert stats["kept_chars"] == len(BASE) + len(OTHER)
    assert stats["neardup"]["removed"] == 2
    assert not (out / "_stage1_kept.jsonl").exists()


def test_pipeline_neardup_can_be_disabled(dataset, tmp_path):
    cfg = PipelineConfig.from_dict({"neardup": {"enabled": False}})
    stats = run_pipeline(dataset, tmp_path / "run", cfg)
    assert stats["records_kept"] == 4 and "neardup" not in stats


def test_cli_neardup(dataset, tmp_path, capsys):
    out = tmp_path / "nd"
    assert main(["neardup", str(dataset), "-o", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["removed"] == 2
    removed = [json.loads(l) for l in open(out / "removed.jsonl", encoding="utf-8")]
    assert {r["id"] for r in removed} == {"near1", "near2"}
    assert {"kept.jsonl", "removed.jsonl", "stats.json", "manifest.json"} <= {p.name for p in out.iterdir()}
    assert main(["neardup", str(dataset), "-o", str(out)]) == 2  # refuses a non-empty directory
