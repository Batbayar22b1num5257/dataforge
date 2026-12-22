import json
from dataforge.dedup import ExactDeduplicator, canonical
from dataforge.quality import evaluate

GOOD = (
    "Монгол Улс нь Зүүн Хойд Азид оршдог, далайд гарцгүй улс юм. "
    "Нийслэл нь Улаанбаатар хот бөгөөд хүн амын тал орчим нь тэнд амьдардаг."
)


def test_clean_text_scores_high():
    r = evaluate(GOOD)
    assert r.score == 1.0 and r.issues == []


def test_spam_is_penalized():
    spam = "ХЯМДРАЛ!!! ҮНЭГҮЙ ХҮРГЭЛТТЭЙ!!! ЗАЛГААРАЙ $$$ ★★★★★★★★★★★★★★★★★★ inbox"
    r = evaluate(spam)
    assert {"spam_terms", "shouting", "char_run", "high_symbol_ratio"} <= set(r.issues)
    assert r.score < 0.5


def test_repetition_is_penalized():
    r = evaluate(" ".join(["сайн"] * 40))
    assert "word_repetition" in r.issues
    r = evaluate("мөр нэг\nмөр нэг\nмөр нэг\nмөр хоёр")
    assert "dup_lines" in r.issues


def test_canonical_form():
    assert canonical("  Сайн, БАЙНА уу!! ") == "сайн байна уу"


def test_exact_dedup():
    d = ExactDeduplicator()
    assert not d.is_duplicate("Сайн байна уу?")
    assert d.is_duplicate("сайн   байна уу")
    assert not d.is_duplicate("Сайн байна уу, найз")
    strict = ExactDeduplicator(ignore_case=False, ignore_punct=False)
    assert not strict.is_duplicate("Сайн")
    assert not strict.is_duplicate("сайн")
    assert len(d) == 2


def test_navigation_menu_is_flagged():
    menu = "Нүүр\nМэдээ\nЭдийн засаг\nХөдөө аж ахуй\nБанк, санхүү\nХолбоо барих\nБидний тухай\nНэвтрэх"
    assert "menu_like" in evaluate(menu).issues


def test_headings_between_paragraphs_are_not_a_menu():
    stub = ("Тунис бол Тунис улсын нийслэл, нэг сая орчим хүн амтай хот юм.\n\nГазар зүй\n\n"
            "Цаг агаар\n\nЗураг\n\nЦахим холбоос\n\nХүн ам")
    assert "menu_like" not in evaluate(stub).issues


def test_headlines_and_stubs_have_little_prose():
    assert "little_prose" in evaluate("Агаарын шүүр ханган нийлүүлэх тухай").issues
    stub = ("Пүрэвийн Бат нь Төв аймгийн Эрдэнэ сумын харьяат, аймгийн арслан цолтой бөх.\n\n"
            "Амжилт\n\nУлсын наадмын дэвжээнд\n\nАймгийн наадмын дэвжээнд\n\nАймгийн арслан")
    r = evaluate(stub)
    assert "little_prose" in r.issues and r.score < 0.5
    assert "little_prose" not in evaluate(GOOD).issues


def test_scraped_paragraph_without_final_stop_is_prose():
    # news text often loses its last full stop; sentences inside the line count
    para = ("Удахгүй болох Шинэ жилийн баяр нь амралтын өдрүүдээр таарч байгаа. Иймээс энэ "
            "өдрүүдэд байгууллага бүр хариуцлагатай ажиллах шаардлагатай гэж мэргэжилтнүүд "
            "анхааруулж байна. Цаашид хяналт шалгалтыг тогтмол хийнэ")
    assert "little_prose" not in evaluate(para).issues
    # an abbreviation inside a headline is not a sentence
    assert "little_prose" in evaluate("С. Батболд: Зургийн хичээл ба Ж. Дорж нарын бүтээл").issues


def test_list_heavy_article_with_prose_is_kept():
    article = (GOOD + "\n\nТөрлүүд\nАман ярианы маркетинг\nНейромаркетинг\nИнтра маркетинг\n"
               "Дижитал маркетинг\nВирус маркетинг\nКонтент маркетинг\nИмэйл маркетинг\nБрэнд маркетинг\nШууд маркетинг")
    r = evaluate(article)
    assert "menu_like" in r.issues and r.score >= 0.5


# --- boilerplate lines -----------------------------------------------------------

from dataforge import boilerplate as bp


def _repeated(*texts, min_docs=2):
    c = bp.LineCounter()
    for t in texts:
        c.add(t)
    return c.repeated(min_docs)


def test_line_key_ignores_case_digits_and_spacing():
    assert bp.line_key("3 өдрийн  өмнө") == bp.line_key("12 Өдрийн өмнө")
    assert bp.line_key("   ") is None


def test_counts_documents_not_occurrences():
    rep = _repeated("Нүүр хуудас\nНүүр хуудас\nНэг мэдээ", "Өөр мэдээ")
    assert bp.line_key("Нүүр хуудас") not in rep


def test_strip_menus_keeps_headings_before_prose():
    cfg = bp.BoilerplateConfig()
    a = "Нүүр хуудас\nЭдийн засаг\nУлс төр\n\nНамтар\nТэрээр 1950 онд Улаанбаатар хотод төрж, сургуулиа төгссөн.\nХолбоо барих"
    b = "Нүүр хуудас\nЭдийн засаг\nУлс төр\n\nНамтар\nЭнэ хүн 1962 онд Дархан хотод төрсөн бөгөөд багш болжээ.\nХолбоо барих"
    rep = _repeated(a, b)
    text, removed = bp.strip(a, rep, cfg)
    assert text == "Намтар\nТэрээр 1950 онд Улаанбаатар хотод төрж, сургуулиа төгссөн."
    assert removed == 4
    text, _ = bp.strip(a, rep, bp.BoilerplateConfig(keep_headings=False))
    assert not text.startswith("Намтар")


def test_pipeline_drops_repeated_lines(tmp_path):
    from dataforge.pipeline import PipelineConfig, run_pipeline
    body = [
        "Монгол улсын эдийн засаг энэ онд өссөн гэж мэргэжилтнүүд үзэж байна.",
        "Улаанбаатар хотод шинэ сургууль барих ажил энэ сард эхэлжээ.",
        "Говь-Алтай аймагт малчид өвөлжилтөө амжилттай давж байна.",
    ]
    docs = [f"Нүүр хуудас\nХолбоо барих\n{t} {t}" for t in body] + ["Нүүр хуудас\nХолбоо барих"]
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps({"text": d}, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    cfg = PipelineConfig.from_dict({
        "boilerplate": {"min_docs": 3}, "quality": {"min_prose_chars": 0}, "neardup": {"enabled": False},
    })
    stats = run_pipeline(src, tmp_path / "run", cfg)
    kept = [json.loads(l) for l in open(tmp_path / "run" / "kept.jsonl", encoding="utf-8")]
    assert len(kept) == 3 and all("Нүүр хуудас" not in r["text"] for r in kept)
    assert stats["rejected_by_reason"] == {"boilerplate_only": 1}
    assert stats["boilerplate"]["lines_removed"] == 8 and stats["boilerplate"]["documents_changed"] == 4


def test_reposted_article_keeps_first_copy():
    article = ("Улаанбаатар хотод өнөөдөр шинэ цэцэрлэгт хүрээлэн албан ёсоор нээгдэж, олон хүн цугларлаа.\n"
               "Хотын захиргааны мэдээлснээр уг хүрээлэнд мянга гаруй мод тарьсан байна.")
    docs = [f"Нүүр хуудас\nЭдийн засаг\n{article}" for _ in range(3)]
    c = bp.LineCounter()
    for i, d in enumerate(docs):
        c.add(d, i)
    rep = c.repeated(3)
    cfg = bp.BoilerplateConfig()
    first, _ = bp.strip(docs[0], rep, cfg, ordinal=0)
    later, _ = bp.strip(docs[1], rep, cfg, ordinal=1)
    assert first == article          # menu dropped, article kept in the first copy
    assert later == ""               # later copies lose the repeated article
    old, _ = bp.strip(docs[0], rep, bp.BoilerplateConfig(keep_first_min_words=0), ordinal=0)
    assert old == ""                 # without the rule every copy vanished


def test_counter_first_ordinal_with_worker_keys():
    c = bp.LineCounter()
    keys, ords = bp.doc_keys([(5, "a b\nc"), (9, "a b")])
    c.add_keys(keys, ords, 2)
    rep = c.repeated(2)
    assert rep == {bp.line_key("a b"): 5} and c.distinct == 2


def test_neardup_reports_progress(tmp_path):
    import json as _json

    from dataforge.neardup import NearDupConfig, deduplicate_jsonl

    p = tmp_path / "in.jsonl"
    p.write_text("".join(_json.dumps({"id": str(i), "text": f"бичвэр {i} энд байна гэж үзье"}) + "\n"
                         for i in range(5)), encoding="utf-8")
    msgs = []
    deduplicate_jsonl(p, NearDupConfig(), lambda line: None, lambda *a: None, progress=msgs.append, progress_every=2)
    assert msgs[:2] == ["2 signatures", "4 signatures"]
    assert msgs[2].startswith("5 signatures done") and msgs[-1].startswith("matched 0 duplicates")
