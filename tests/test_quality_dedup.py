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


def test_list_heavy_article_with_prose_is_kept():
    article = (GOOD + "\n\nТөрлүүд\nАман ярианы маркетинг\nНейромаркетинг\nИнтра маркетинг\n"
               "Дижитал маркетинг\nВирус маркетинг\nКонтент маркетинг\nИмэйл маркетинг\nБрэнд маркетинг\nШууд маркетинг")
    r = evaluate(article)
    assert "menu_like" in r.issues and r.score >= 0.5
