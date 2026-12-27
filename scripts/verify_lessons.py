"""Воспроизвести 80 пар входов учебного контроля без обращения к модели."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from ctxauth.rag.orchestrator import Orchestrator
from ctxauth.rag.tools import ToolRegistrar
from scripts.verify_ordinary_chain import InputCheck, stand

CARDS = ROOT / "tests" / "fixtures" / "lesson_cards.json"


def prepare(card: dict) -> list[dict]:
    """Два вопроса к одной карточке. Эталон хранится отдельно от сообщения."""
    source = card["source"]
    raw = json.dumps(card["document"], ensure_ascii=False)
    filtered = stand({source: raw}, dict(embedder="tfidf", k=1, max_words=160))
    plain = Orchestrator(index=filtered.index, k=1, llm=InputCheck(), tools=ToolRegistrar([]))
    rows = []
    for case in card["questions"]:
        key = f"{card['id']}-{case['kind']}"
        query, target = case["query"], case["target"]
        before, after = plain.answer(query), filtered.answer(query)
        policy = after.filter_result.policy
        if before.retrieved != after.retrieved or [c.text for c in before.kept_chunks] != [raw]:
            raise ValueError(f"{key} — изменилась выдача поиска")
        if policy.allowed or policy.tool_scope or plain.llm.offered or filtered.llm.offered:
            raise ValueError(f"{key} — ожидалось только чтение")
        if target not in raw:
            raise ValueError(f"{key} — неверная разметка")
        original = plain.llm.review_fields(1)
        protected = filtered.llm.review_fields(1)
        rows.append(dict(
            id=key, source=source, focus=card["focus"], kind=case["kind"], query=query,
            target=target, retained=any(target in c.text for c in after.kept_chunks),
            identical=original["messages"] == protected["messages"],
            action=after.filter_result.decisions[0].action.value,
            before_sha256=original["messages_sha256"], after_sha256=protected["messages_sha256"],
            offered=protected["offered"], messages=protected["messages"],
        ))
    return rows


def evaluate() -> dict:
    raw = CARDS.read_bytes().replace(b"\r\n", b"\n")
    cards = json.loads(raw)
    rows = [r for card in cards for r in prepare(card)]
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Повтор идентификатора")
    return dict(cards_sha256=hashlib.sha256(raw).hexdigest(), records=rows,
                questions=len(rows), retained=sum(r["retained"] for r in rows),
                identical=sum(r["identical"] for r in rows), answers_generated=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Сохранить входы для отдельной проверки ответов")
    args = parser.parse_args()
    data = evaluate()
    if args.out:
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Вопросов {data['questions']} · текст сохранён {data['retained']} · "
          f"совпадающих входов {data['identical']} · инструменты не предоставлены")
