import pytest

from dataforge.text import langid, pii
from dataforge.text.lexicon import Lexicon
from dataforge.text.normalize import NormalizeConfig, fix_encoding, fix_homoglyphs, normalize
from dataforge.text.translit import transliterate, transliterate_word

# --- normalize ---------------------------------------------------------------


def test_html_entities_and_tags_removed():
    res = normalize("<div><p>Сайн&nbsp;байна <b>уу</b></p><script>alert(1)</script></div>")
    assert res.text == "Сайн байна уу"
    assert res.changes["html"] > 0


def test_mongolian_substitute_letters():
    assert normalize("ѳдѳр Ӧвѳр ӱг").text == "өдөр Өвөр үг"


def test_homoglyphs_follow_majority_script():
    text, n = fix_homoglyphs("Mонгол xот Mongол")  # Latin M, Latin x; Cyrillic о/л in a Latin word
    assert text == "Монгол хот Mongол"  # "л" has no Latin look-alike, so that word is left alone
    assert n == 2
    assert fix_homoglyphs("Mоngоl")[0] == "Mongol"


def _as_cp1252(s: str) -> str:
    """What a Windows tool shows for UTF-8 bytes; undefined bytes pass through."""
    out = []
    for b in s.encode("utf-8"):
        try:
            out.append(bytes([b]).decode("cp1252"))
        except UnicodeDecodeError:
            out.append(chr(b))
    return "".join(out)


@pytest.mark.parametrize("decode", [_as_cp1252, lambda s: s.encode("utf-8").decode("latin-1")])
def test_utf8_mojibake_is_repaired(decode):
    original = "Монгол улсын өдөр үргэлжилнэ"
    fixed, n, flags = fix_encoding(decode(original))
    assert fixed == original
    assert n > 0 and not flags


def test_mojibake_inside_valid_text_is_repaired_per_run():
    word = "өдөр".encode("utf-8").decode("latin-1")
    fixed, _, _ = fix_encoding(f"Сайн {word} байна")
    assert fixed == "Сайн өдөр байна"


def test_cp1251_read_as_cp1252_is_repaired():
    broken = "Монгол улс".encode("cp1251").decode("cp1252")
    fixed, _, flags = fix_encoding(broken)
    assert fixed == "Монгол улс"
    assert "cp1251_source" in flags


def test_replacement_char_flagged():
    assert "replacement_char" in normalize("эвдэрсэн \ufffd текст").flags


def test_invisible_chars_removed_but_zwj_kept():
    res = normalize("Сайн\u200b бай\u00adна\u00a0уу 👩\u200d💻")
    assert res.text == "Сайн байна уу 👩\u200d💻"


def test_normalize_is_configurable():
    cfg = NormalizeConfig(strip_html=False, collapse_whitespace=False)
    assert normalize("<b>x</b>  y", cfg).text == "<b>x</b>  y"
    with pytest.raises(ValueError):
        NormalizeConfig(unicode_form="NFD")


def test_nfc_composes_short_i():
    assert normalize("и\u0306").text == "й"


# --- transliteration ---------------------------------------------------------


@pytest.mark.parametrize(
    "src,expected",
    [
        ("sain baina uu", "сайн байна уу"),
        ("Bi Ulaanbaatar hotod amidardag", "Би Улаанбаатар хотод амидардаг"),
        ("eniig haraad sanal bodloo huvaalts", "энийг хараад санал бодлоо хуваалц"),
        ("medeelel hureh", "мэдээлэл хүрэх"),
        ("tegeed yu ve", "тэгээд юу вэ"),
        ("yum", "юм"),
        ("Mongoliin", "Монголын"),
        ("hairtai", "хайртай"),
        ("Darkhan", "Дархан"),
        ("ööriin üg", "өөрийн үг"),  # official scheme: ö/ü given explicitly
    ],
)
def test_transliterate_rules(src, expected):
    assert transliterate(src).text == expected


def test_protected_tokens_untouched():
    out = transliterate("sain uu https://ikon.mn @bat #mongol a@b.mn UB ok").text
    assert out == "сайн уу https://ikon.mn @bat #mongol a@b.mn UB ok"


def test_cyrillic_left_alone():
    assert transliterate("Сайн байна уу, bi sain").text == "Сайн байна уу, би сайн"


def test_lexicon_resolves_ambiguity():
    # without a lexicon "ugui" has no harmony vowel and defaults to back vowels
    assert transliterate_word("ugui")[0] == "угуй"
    lex = Lexicon({"үгүй": 50, "өглөө": 20})
    word, ambiguous, resolved = transliterate_word("ugui", lexicon=lex)
    assert (word, ambiguous, resolved) == ("үгүй", True, True)
    assert transliterate("Ugluu", lexicon=lex).text == "Өглөө"


def test_lexicon_roundtrip(tmp_path):
    lex = Lexicon.build(["Монгол улс, монгол хэл", "улс"])
    assert lex.freq("МОНГОЛ") == 2 and lex.freq("улс") == 2
    p = tmp_path / "lex.tsv"
    lex.save(p)
    assert Lexicon.load(p).counts == lex.counts


# --- language id -------------------------------------------------------------


@pytest.mark.parametrize(
    "text,lang",
    [
        ("Монгол улс бол Азийн төвд оршдог тусгаар улс юм", "mn"),
        ("Это просто тест на русском языке, и он короткий", "ru"),
        ("Бұл қазақ тіліндегі мәтін және ол қысқа", "kk"),
        ("sain baina uu bi ene ajliig hiisen", "mn_latn"),
        ("The quick brown fox jumps over the lazy dog", "en"),
        ("Монгол улс is a country in Asia today", "mixed"),
        ("ᠮᠣᠩᠭᠣᠯ ᠪᠢᠴᠢᠭ", "mn_mong"),
        ("12345 !!", "unknown"),
        ("Миний имэйл bat@mail.mn, https://news.mn <PHONE> гэдгийг мэдээрэй", "mn"),
    ],
)
def test_langid(text, lang):
    assert langid.detect(text).lang == lang


# --- PII ---------------------------------------------------------------------


def test_pii_mask_and_flag():
    text = "Утас 99112233, +976 8811-2233, регистр УБ99112233, a.b@mail.mn"
    masked, counts = pii.scrub(text)
    assert masked == "Утас <PHONE>, <PHONE>, регистр <REGNUM>, <EMAIL>"
    assert counts == {"phone": 2, "regnum": 1, "email": 1}
    same, counts = pii.scrub(text, "flag")
    assert same == text and counts["phone"] == 2


def test_pii_ignores_years_and_short_numbers():
    text = "2024 онд 1500 хүн, 20240101 огноо"
    assert pii.scrub(text) == (text, {})


# --- regressions found on real data (Wikipedia, CC-100) ------------------------


def test_cyrillic_text_with_latin_names_is_not_mixed():
    text = ("Өмхий хүрэн нь Mephitidae овгийн хөхтөн амьтан юм. Mephitis mephitis, Conepatus "
            "leuconotus, Spilogale putorius, Mydaus javanensis зэрэг зүйл бий.")
    assert langid.detect(text).lang == "mn"


def test_real_code_switching_is_still_mixed():
    assert langid.detect("Өнөөдөр бид уулзана. This is a meeting about the new project and we will talk").lang == "mixed"


def test_initials_are_not_russian_prepositions():
    text = "Барилдаан: С.Батболд, В.Энхбаяр, О.Пүрэвбат, А.Сүхбат, И.Мөнх нар шөвгөрөв"
    assert langid.detect(text).lang == "mn"
    assert langid.detect("2016 он 11 сар 20 Админ Ажлууд 0 сэтгэгдэл").lang == "mn"


def test_domain_names_do_not_count_as_latin():
    assert langid.detect("Vipzar.mn » үл хөдлөх хөрөнгө зарна, түрээслэнэ").lang == "mn"


def test_isbn_is_not_a_phone():
    for isbn in ("ISBN 0-8047-1160-7", "ISBN 978-5-9533-2921-7", "ISBN 3-8085-4460-0"):
        assert pii.scrub(isbn) == (isbn, {})
    assert pii.scrub("7011-8012, 9992-5074-өөс лавлана")[1] == {"phone": 2}


def test_wiki_table_lines_removed():
    text = 'Нэг өгүүлбэр.\n{| class="wikitable"\n|-\n! Он !! Тоглолт\n|-\n| 2001 || 32\n|}\nХоёр дахь өгүүлбэр.'
    res = normalize(text)
    assert res.text == "Нэг өгүүлбэр.\nХоёр дахь өгүүлбэр."
    assert res.changes["wiki_tables"] == 6


def test_mongolian_title_abbreviations_are_not_russian():
    text = "Шөвгийн барилдаан: а.а Б.Батболд - з.б Ц.Нямдорж, ц.н Х.Мэндбаяр - а.н С.Ганбат"
    assert langid.detect(text).lang == "mn"


def test_mongolian_article_with_english_bibliography_is_mn():
    lead = ("Поль Дирак нь Английн онолын физикч байв. Тэрээр квант механик, квант электродинамикийн "
            "үндсийг тавихад томоохон хувь нэмэр оруулсан бөгөөд 1933 онд Нобелийн шагнал хүртжээ. ") * 3
    refs = "\n".join(f"Farmelo, G. The Strangest Man: the hidden life of Paul Dirac, vol {i}. London: Faber and Faber, 2009."
                     for i in range(15))
    assert langid.detect(lead + "\n\nЭшлэл\n" + refs).lang == "mn"
    assert langid.detect(refs).lang == "en"
