import json
import random

import pytest

from dataforge.cli import main
from dataforge.text.lexicon import Lexicon
from dataforge.text.translit import candidates
from dataforge.text.translit_eval import (
    evaluate,
    extract_sentences,
    levenshtein,
    load_pairs,
    romanize,
    synthesize,
)


def test_levenshtein():
    assert levenshtein("", "abc") == 3
    assert levenshtein("сайн", "сайн") == 0
    assert levenshtein("үгүй", "угуй") == 2
    assert levenshtein(["a", "b"], ["a", "c", "b"]) == 1


@pytest.mark.parametrize("cyr, expected", [
    ("Сайн байна уу", "Sain baina uu"),
    ("өглөө", "öglöö"),
    ("Монгол Улсын", "Mongol Ulsyn"),
    ("хүний цэц", "khünii tsets"),
    ("ШИНЭ", "SHINE"),
    ("Шинэ", "Shine"),
])
def test_romanize_official(cyr, expected):
    assert romanize(cyr, "official") == expected


def test_romanize_chat_is_consistent_within_a_sentence():
    for seed in range(20):
        out = romanize("өглөө өндөр", "chat", random.Random(seed))
        assert out in ("ogloo ondor", "ugluu undur")
    assert romanize("сайн уу", "chat", random.Random(1)).isascii()


def test_official_round_trip_is_exact():
    sent = "Монгол улсын нийслэл Улаанбаатар хотод өглөө цас орсон."
    pair = {"id": "x", "latin": romanize(sent, "official"), "cyrillic": sent, "style": "official"}
    g = evaluate([pair])["groups"]["all"]
    assert g["cer"] == 0 and g["sentence_exact"] == 1.0


def test_extract_sentences_filters():
    text = "Энэ бол сайн өгүүлбэр байна. Богино. Latin үгтэй өгүүлбэр энд байна.\nДараагийн мөр энд бас байна!"
    assert list(extract_sentences([text])) == ["Энэ бол сайн өгүүлбэр байна.", "Дараагийн мөр энд бас байна!"]


def test_synthesize_is_reproducible():
    texts = [f"Энэ бол {i} дугаар өгүүлбэр байна." for i in range(50)]
    a, b = synthesize(texts, 5, seed=3), synthesize(texts, 5, seed=3)
    assert a == b and len(a) == 10
    assert {p["style"] for p in a} == {"chat", "official"}


def test_error_kinds_and_lexicon_fix():
    pairs = [{"id": "1", "latin": "ugluu ireh", "cyrillic": "өглөө ирэх", "style": "real"}]
    rules = evaluate(pairs)["groups"]["all"]
    assert rules["word_errors_by_kind"] == {"ranking": 1}
    assert rules["top_wrong_words"][0] == {"latin": "ugluu", "ref": "өглөө", "hyp": "углуу", "count": 1}
    fixed = evaluate(pairs, Lexicon({"өглөө": 50}))["groups"]["all"]
    assert fixed["wer"] == 0

    # a dropped vowel cannot be produced by any rule
    assert "хэрэгтэй" not in candidates("hergtei")
    rep = evaluate([{"id": "2", "latin": "hergtei", "cyrillic": "хэрэгтэй"}])
    assert rep["groups"]["all"]["word_errors_by_kind"] == {"rules": 1}
    assert "style:real" in rep["groups"]


def test_load_pairs_validates(tmp_path):
    p = tmp_path / "refs.jsonl"
    p.write_text('{"latin": "bi", "cyrillic": "би"}\n\n', encoding="utf-8")
    assert load_pairs(p) == [{"latin": "bi", "cyrillic": "би", "id": "1", "style": "real"}]
    p.write_text('{"latin": "bi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cyrillic"):
        load_pairs(p)


def test_cli_synth_and_score(tmp_path, capsys):
    src = tmp_path / "in.jsonl"
    src.write_text("".join(
        json.dumps({"text": f"Өнөөдөр {i} хүүхэд сургуульдаа явсан байна."}, ensure_ascii=False) + "\n"
        for i in range(30)), encoding="utf-8")
    refs, lex, rep = tmp_path / "refs.jsonl", tmp_path / "lex.tsv", tmp_path / "rep.json"
    assert main(["galig", "synth", str(src), "-o", str(refs), "-n", "10"]) == 0
    assert len(load_pairs(refs)) == 20
    assert main(["galig", "synth", str(src), "-o", str(refs)]) == 2  # never overwrite
    Lexicon({"өнөөдөр": 9, "хүүхэд": 9, "сургуульдаа": 9}).save(lex)
    assert main(["galig", "score", str(refs), "--lexicon", str(lex), "-o", str(rep)]) == 0
    report = json.loads(rep.read_text(encoding="utf-8"))
    assert set(report) == {"rules", "lexicon"}
    assert report["lexicon"]["groups"]["all"]["wer"] <= report["rules"]["groups"]["all"]["wer"]
    assert "CER" in capsys.readouterr().err


@pytest.mark.parametrize("latin, expected", [
    ("ni", "нь"),            # particle
    ("n", "нь"),             # chat shorthand of the particle
    ("bi chi", "би чи"),     # final "i" stays "и" without a lexicon
    ("N. Bat n irsen", "Н. Бат нь ирсэн"),  # capital N is an initial
])
def test_rule_defaults(latin, expected):
    from dataforge.text.translit import transliterate
    assert transliterate(latin).text == expected


def test_lexicon_reaches_soft_sign_y_and_ts():
    from dataforge.text.translit import transliterate
    lex = Lexicon({"хууль": 30, "амьдрал": 30, "улсын": 99, "өртсөн": 5, "даргын": 9, "ын": 40, "сарын": 20})
    out = transliterate("khuuli amidral ulsin saryn dargiin 2020-iin", lexicon=lex).text
    assert out == "хууль амьдрал улсын сарын даргын 2020-ын"
    assert transliterate("örtsön", lexicon=lex).text == "өртсөн"  # ö makes it the official scheme


def test_acronyms_need_lexicon_support():
    from dataforge.text.translit import transliterate
    lex = Lexicon({"ман": 500})
    assert transliterate("MAN UB hurlaa").text.split()[:2] == ["MAN", "UB"]
    assert transliterate("MAN UB hurlaa", lexicon=lex).text.split()[:2] == ["МАН", "UB"]


def test_romanize_caps_words():
    assert romanize("ХҮН УИХ Шинэ", "official") == "KHÜN UIKH Shine"


def test_galig_lines_filters_and_dedups():
    from dataforge.text.translit_eval import galig_lines
    text = "sain baina uu\nСайн байна уу\nSain  baina uu\nok\nmargaash uulzii </script>\n"
    assert list(galig_lines([text])) == ["sain baina uu", "margaash uulzii </script>"]


def test_make_sheet_and_round_trip(tmp_path):
    from dataforge.text.translit_eval import make_sheet
    out = tmp_path / "sheet"
    m = make_sheet(["sain baina uu\nmargaash uulzii </script>\nhello world"], out, seed=1)
    assert m["items"] == 3
    html = (out / "write.html").read_text(encoding="utf-8")
    assert "</script>\"" not in html and "<\\/script>" in html
    assert "/*__DATA__*/" not in html
    with pytest.raises(FileExistsError):
        make_sheet(["sain uu"], out)

    # what write.html exports is what galig score reads
    refs = tmp_path / "refs.jsonl"
    refs.write_text(
        '{"id": "g0001", "latin": "sain baina uu", "cyrillic": "сайн байна уу", "style": "real", "writer": "a"}\n'
        '{"id": "g0002", "latin": "hello world", "skip": true, "skip_reason": "not_mongolian", "writer": "a"}\n',
        encoding="utf-8")
    pairs = load_pairs(refs)
    assert [p["id"] for p in pairs] == ["g0001"]
    assert evaluate(pairs)["groups"]["style:real"]["wer"] == 0


def test_cli_sheet(tmp_path):
    src = tmp_path / "galig.txt"
    src.write_text("bi margaash irne\nchi hezee ireh ve\n", encoding="utf-8")
    assert main(["galig", "sheet", str(src), "-o", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "write.html").exists()
    assert main(["galig", "sheet", str(src), "-o", str(tmp_path / "s")]) == 2
