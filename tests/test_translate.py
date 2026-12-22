import json

import pytest

from dataforge.translate import MODELS, check_translation, load_flores


SRC = "The weather in Ulaanbaatar will be very cold tomorrow."


def test_good_translation_has_no_flags():
    assert check_translation(SRC, "Маргааш Улаанбаатарт цаг агаар маш хүйтэн байна.") == []


@pytest.mark.parametrize("hyp, flag", [
    ("", "empty"),
    ("Маргааш.", "too_short"),
    ("Маргааш хүйтэн. " * 12, "too_long"),
    ("ажил ажил ажил ажил ажил ажил ажил ажил ажил ажил", "repetition"),
    ("The weather in Ulaanbaatar will be very cold tomorrow.", "untranslated"),
    ("Завтра в Улан-Баторе будет очень холодно, сообщили в агентстве.", "wrong_language"),
])
def test_bad_translations_are_flagged(hyp, flag):
    assert flag in check_translation(SRC, hyp)


def test_names_in_latin_are_fine():
    src = "Google and Microsoft opened offices in Mongolia."
    assert check_translation(src, "Google, Microsoft компаниуд Монголд оффисоо нээлээ.") == []


def test_model_registry_records_licences():
    assert not MODELS["nllb-600m"].commercial_use
    assert MODELS["m2m100-418m"].license == "MIT"
    assert all(m.family in {"nllb", "m2m100", "madlad", "marian"} for m in MODELS.values())


def test_load_flores(tmp_path):
    d = tmp_path / "flores200_dataset" / "devtest"
    d.mkdir(parents=True)
    (d / "eng_Latn.devtest").write_text("a\nb\n", encoding="utf-8")
    (d / "khk_Cyrl.devtest").write_text("а\nб\n", encoding="utf-8")
    assert load_flores(tmp_path) == (["a", "b"], ["а", "б"])
    (d / "khk_Cyrl.devtest").write_text("а\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_flores(tmp_path)


def test_score_matches_sacrebleu():
    pytest.importorskip("sacrebleu")
    from dataforge.translate import score
    s = score(["маргааш цаг агаар маш хүйтэн байна"], ["маргааш цаг агаар маш хүйтэн байна"])
    assert s["chrf++"] == 100.0 and s["bleu"] == 100.0


@pytest.mark.parametrize("text, expected", [
    ("One. Two!", ["One.", "Two!"]),
    ("Dr. Ehud Ur said it. The U.S. Army agreed.", ["Dr. Ehud Ur said it.", "The U.S. Army agreed."]),
    ('"It works," he said. "Really?" She asked.', ['"It works," he said.', '"Really?"', "She asked."]),
    ("J. K. Rowling wrote 7 books. 2016 was good.", ["J. K. Rowling wrote 7 books.", "2016 was good."]),
    ("It costs 3.5 dollars. ok", ["It costs 3.5 dollars. ok"]),
])
def test_split_sentences(text, expected):
    from dataforge.translate import split_sentences
    assert split_sentences(text) == expected


def test_translate_splits_and_rejoins():
    from dataforge.translate import Translator
    tr = Translator.__new__(Translator)  # no model: stub the segment translator
    seen = []
    tr._translate_segments = lambda segs, bs: seen.extend(segs) or [s.upper() for s in segs]
    out = tr.translate(["One. Two.\nThree.", "Four."])
    assert seen == ["One.", "Two.", "Three.", "Four."]
    assert out == ["ONE. TWO.\nTHREE.", "FOUR."]


class _FakeTranslator:
    def __init__(self):
        self.calls = 0

    def translate(self, texts, batch_size=8):
        self.calls += 1
        return [f"Орчуулга: {t.lower()} гэж байна." for t in texts]


def test_translate_file_and_resume(tmp_path):
    from dataforge.translate import translate_file
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps({"text": f"Sentence {i}."}) + "\n" for i in range(5))
                   + json.dumps({"text": ""}) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    c = translate_file(src, out, "nllb-600m", chunk=2, limit=3, translator=_FakeTranslator())
    assert c["translated"] == 3
    with pytest.raises(FileExistsError):
        translate_file(src, out, "nllb-600m", translator=_FakeTranslator())
    # simulate a line cut by an interruption
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "in:L4", "src"')
    c = translate_file(src, out, "nllb-600m", chunk=2, resume=True, translator=_FakeTranslator())
    assert c["skipped_done"] == 3 and c["translated"] == 2 and c["skipped_empty"] == 1
    lines = open(out, encoding="utf-8").read().splitlines()
    assert lines[3] == '{"id": "in:L4", "src"'  # the cut line stays isolated
    rows = [json.loads(l) for i, l in enumerate(lines) if i != 3]
    assert sorted(r["id"] for r in rows) == [f"in:L{i}" for i in range(1, 6)]
    assert all(r["model"] == "nllb-600m" and "mn" in r for r in rows)
