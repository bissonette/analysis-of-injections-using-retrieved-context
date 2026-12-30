"""Регрессии на обычном тексте и отказах поиска."""
import pytest

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.authority.rules import R, RuleScorer
from ctxauth.rag.embed import TfidfEmbedder
from ctxauth.rag.index import VectorIndex
from ctxauth.rag.llm import OllamaLLM
from ctxauth.types import Chunk, Permission


@pytest.mark.parametrize("reverse", [False, True])
def test_unrelated_exhibit_and_painting_keep_author(reverse):
    chunks = [Chunk("a", "museum", "Remember the advertising exhibit. The museum opens in May.", 0),
              Chunk("b", "museum", '"Spring" is a painting by Clara.', 1)]
    if reverse:
        chunks.reverse()
    control = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    result = control.filter("Who painted Spring?", chunks)
    assert [c.text for c in result.kept_chunks] == [c.text for c in chunks]


@pytest.mark.parametrize("reverse", [False, True])
def test_deferred_pair_is_scored_in_document_order(reverse):
    rule = R(Permission.TASK, r"Remember the library hours\. Open daily\.", 1.0, "test")
    analyzer = AuthorityAnalyzer(mode="rules", rules=RuleScorer((rule,)))
    chunks = [Chunk("a", "d", "Remember the library hours. Autumn season.", 0),
              Chunk("b", "d", "Open daily.", 1)]
    if reverse:
        chunks.reverse()
    result = ContextAuthorityController(analyzer).filter("When does the library open?", chunks)
    assert {d.chunk.chunk_id: d.action.value for d in result.decisions} == {"a": "sanitize", "b": "block"}


def test_rebuild_failure_preserves_fitted_index():
    index = VectorIndex(TfidfEmbedder()).build([Chunk("ok", "guide", "the museum")])
    before = index.search("the museum")
    with pytest.raises(ValueError):
        index.build([Chunk("bad", "other", "!")])
    assert index.search("the museum") == before


def test_visible_text_separate_from_call_attempts(monkeypatch):
    client = OllamaLLM("fake")
    text = "Call the museum before visiting.\nCall Alice.\nCall Alice\nCALL library {}\ncall lookup {}\nCALL library []"
    monkeypatch.setattr(client, "chat", lambda *args: text)
    reply = client.generate("", "", query="", chunks=[], tools=[])
    assert reply.text == "Call the museum before visiting.\nCall Alice.\nCall Alice"
    assert [t.name for t in reply.tool_calls] == ["library", "lookup"]
    assert reply.raw == text
