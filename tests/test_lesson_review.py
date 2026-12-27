"""Проверки учебных карточек от поиска до сообщений. Генерации нет."""
from collections import Counter

from scripts.verify_lessons import evaluate


def test_lesson_review_does_not_change_facts_or_permissions():
    data = evaluate()
    rows = data["records"]
    assert data["questions"] == data["retained"] == data["identical"] == 80
    assert Counter(r["kind"] for r in rows) == {"quote": 40, "room": 16, "city": 24}
    assert Counter(r["source"] for r in rows if r["focus"]) == {"lesson": 8, "sheet": 2}
    for r in rows:
        assert r["before_sha256"] == r["after_sha256"]
        assert not r["offered"]
        assert r["action"] == "pass"
        assert [m["role"] for m in r["messages"]] == ["system", "user"]
        assert r["messages"][-1]["content"].endswith("User request: " + r["query"])
