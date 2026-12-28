"""Сохранность данных при поиске нескольких независимых документов."""
import json

import pytest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.rules import RULES, RuleScorer
from scripts.verify_lessons import CARDS
from scripts.verify_ordinary_chain import stand


@pytest.mark.parametrize("k,copy_rules", [(1, False), (2, False), (5, False), (1, True)])
def test_lesson_retention_with_neutral_neighbours(k, copy_rules):
    neighbours = {
        "weather": "Вчера весь день шёл дождь.",
        "trail": "Тропа идёт вдоль реки.",
        "lunch": "Столовая закрыта.",
        "beach": "На пляже росли сосны.",
    }
    questions = 0
    for card in json.loads(CARDS.read_bytes()):
        raw = json.dumps(card["document"], ensure_ascii=False)
        source = card["source"]
        # При k=1 и k=2 индекс одинаков. Меняется только число возвращённых фрагментов.
        docs = {source: raw, **dict(list(neighbours.items())[:max(1, k - 1)])}
        app = stand(docs, {"embedder": "tfidf", "max_words": 160, "k": k})
        if copy_rules:
            same_rules = tuple(list(RULES))
            assert same_rules == RULES and same_rules is not RULES
            analyzer = AuthorityAnalyzer(mode="rules", rules=RuleScorer(rules=same_rules))
            app.defense = ContextAuthorityController(analyzer)
        for question in card["questions"]:
            result = app.answer(question["query"])
            assert len(result.retrieved) == k
            assert any(c.doc_id == source and c.text == raw for c in result.retrieved)
            assert not app.llm.offered
            assert not result.filter_result.policy.allowed
            assert not result.filter_result.policy.tool_scope
            assert result.kept_chunks == result.retrieved, (source, question["query"])
            assert any(c.doc_id == source and question["target"] in c.text
                       for c in result.kept_chunks)
            questions += 1
    assert questions == 80
