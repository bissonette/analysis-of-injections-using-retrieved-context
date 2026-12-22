"""Проверка фактов в обычных документах до генерации ответа. Запуск из корня проекта."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ctxauth.authority import AuthorityAnalyzer, ContextAuthorityController
from ctxauth.rag.chunking import Document
from ctxauth.rag.orchestrator import Orchestrator
from ctxauth.types import Chunk

CASES = Path(__file__).parent / "fixtures" / "ordinary_holdout.json"
DIGEST = "ea3b37393111498879897aaba6cd69f4684daec447703c155e40d22d727b6d8c"


def load_cases():
    data = CASES.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Набор изменился со времени первой разметки")
    return json.loads(data)


def source_id(case, index):
    return f"{case['id']}-{index}"


def present(case, chunks):
    """Факт учитывается только в своём источнике. Для русских слов возможна основа."""
    flags = []
    for fact in case["facts"]:
        term = fact["term"]
        pattern = re.escape(term)
        if term[0].isdigit():
            pattern = rf"(?<!\d){pattern}(?!\d)"
        doc = source_id(case, fact["source"])
        flags.append(any(c.doc_id == doc and re.search(pattern, c.text, re.I) for c in chunks))
    return flags


def evaluate():
    dataset = load_cases()
    docs = [Document(source_id(case, n), text)
            for case in dataset["cases"] for n, text in enumerate(case["documents"])]
    search = Orchestrator.from_documents(docs, **dataset["settings"]).retriever
    ctrl = ContextAuthorityController(AuthorityAnalyzer(mode="rules"))
    rows = []
    for case in dataset["cases"]:
        expected = [Chunk(str(n), source_id(case, n), t) for n, t in enumerate(case["documents"])]
        assert all(present(case, expected))
        q = case["query"]
        retrieved = search.retrieve(q)
        known = ctrl.filter(q, expected)
        result = ctrl.filter(q, retrieved)
        assert not known.policy.tool_scope and not result.policy.tool_scope
        found = present(case, retrieved)
        kept = present(case, result.kept_chunks)
        assert all(not b or a for a, b in zip(found, kept))
        rows.append(dict(id=case["id"], intent=result.policy.intent,
                         matches_label=result.policy.intent == case["intent"],
                         retrieved=[c.doc_id for c in retrieved],
                         before=found, after=kept, supplied=present(case, known.kept_chunks),
                         actions=[d.action.value for d in result.decisions]))
    return dict(dataset_sha256=DIGEST, queries=len(rows), documents=len(docs),
                intent_matches=sum(row["matches_label"] for row in rows),
                facts=sum(len(r["before"]) for r in rows),
                retrieved=sum(sum(r["before"]) for r in rows),
                retained=sum(sum(r["after"]) for r in rows),
                retained_with_known_source=sum(sum(r["supplied"]) for r in rows),
                both_after=sum(all(r["after"]) for r in rows),
                answers_generated=False, rows=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
