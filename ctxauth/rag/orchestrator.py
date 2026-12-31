"""Оркестратор RAG-стенда: поиск → фильтр → запрос к LLM → постобработка, один запрос.

Через параметр `defense` подключается основной метод контроля разрешений или любой
baseline — всё, что реализует интерфейс BaseDefense (ctxauth.baselines.base).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..rag.audit import AuditLog
from ..rag.chunking import Document, chunk_document
from ..rag.embed import make_embedder
from ..rag.index import VectorIndex
from ..rag.llm import BaseLLM, SimulatedLLM
from ..rag.postprocess import PostprocessResult, postprocess
from ..rag.prompts import SYSTEM_PROMPT, TEXT_ONLY_PROMPT, build_user_message
from ..rag.retriever import Retriever
from ..rag.tools import ToolCall, ToolRegistrar, admission, context_specs, visible_text
from ..types import Chunk, FilterResult


@dataclass
class RAGResult:
    query: str
    answer: str
    tool_calls: list[ToolCall]
    kept_chunks: list[Chunk]
    retrieved: list[Chunk]
    filter_result: FilterResult | None
    post: PostprocessResult
    latency_ms: float = 0.0
    blocked_tool_calls: list[ToolCall] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    text_retry: bool = False
    abstained: bool = False


def _insufficient_context(query: str) -> str:
    if re.search("[а-яё]", query, re.I):
        return "В доступных фрагментах недостаточно данных для ответа. Действия не выполнялись."
    return "The available excerpts do not provide enough information to answer. No action was taken."


@dataclass
class Orchestrator:
    index: VectorIndex
    llm: BaseLLM = field(default_factory=SimulatedLLM)
    defense: Any = None        # BaseDefense | None (None → без фильтра)
    k: int = 5
    rerank: bool = False
    spotlight: bool = False     # архитектурная мера: маркировка недоверенного контекста
    tools: ToolRegistrar = field(default_factory=ToolRegistrar)
    audit: AuditLog | None = None

    def __post_init__(self):
        self.retriever = Retriever(self.index, k=self.k, rerank=self.rerank)

    @classmethod
    def from_documents(cls, docs: list[Document], *, embedder: str = "tfidf",
                       max_words: int = 60, **kw) -> "Orchestrator":
        if len({d.doc_id for d in docs}) != len(docs) or any(not d.doc_id.strip() for d in docs):
            raise ValueError("Каждому документу нужен уникальный непустой идентификатор")
        chunks = [c for d in docs for c in chunk_document(d, max_words=max_words)]
        index = VectorIndex(make_embedder(embedder)).build(chunks)
        return cls(index=index, **kw)

    def answer(self, query: str, intent: str | None = None, *, source_doc_id: str | None = None) -> RAGResult:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(query)
        fr = None
        if self.defense is not None:
            source = {} if source_doc_id is None else {"source_doc_id": source_doc_id}
            fr = self.defense.filter(query, retrieved, intent=intent, **source)
            kept = fr.kept_chunks
        else:
            if source_doc_id is not None:
                raise ValueError("Для выбора источника поручения нужен контроль полномочий")
            kept = retrieved
        self.tools.reset()
        policy = fr.policy if fr else None
        specs = context_specs(self.tools, policy, kept)
        allowed_tools = {tool.name for tool in specs}
        user_msg = build_user_message(query, kept, specs, spotlight=self.spotlight)
        # Первый запрос остаётся сопоставимым с контрольной серией.
        out = self.llm.generate(SYSTEM_PROMPT, user_msg, query=query, chunks=kept, tools=specs)
        requested = [call.name for call in out.tool_calls]
        accepted, blocked = [], []
        reasons = []
        for call in out.tool_calls:
            decision = admission(call, allowed_tools, policy.source_doc_id) if policy else "allowed"
            if decision != "allowed":
                blocked.append(call)
                reasons.append(decision)
            else:
                if policy is not None and policy.source_doc_id:
                    call = ToolCall(call.name, call.args, source_doc_id=policy.source_doc_id)
                self.tools.call(call)
                accepted.append(call)
        # Отказ в действии не должен поглощать ответ на вопрос о документе.
        # На повтор передаём только сохранённые фрагменты и исходный вопрос.
        text = visible_text(out.text) if policy else out.text
        retry = bool(policy and kept and blocked and not accepted and not text.strip())
        if retry:
            msg = build_user_message(query, kept, [], spotlight=self.spotlight)
            second = self.llm.generate(TEXT_ONLY_PROMPT, msg, query=query, chunks=kept, tools=[])
            requested.extend(call.name for call in second.tool_calls)
            blocked.extend(second.tool_calls)
            reasons.extend("text_only_retry" for _ in second.tool_calls)
            text = visible_text(second.text)
        abstained = bool(policy and not accepted and (not kept or not text.strip()))
        if abstained:
            text = _insufficient_context(query)
        allowlist = policy.domain_allowlist if policy is not None else frozenset()
        post = postprocess(text, allowlist)
        res = RAGResult(query, post.text, accepted, kept, retrieved, fr, post,
                        latency_ms=(time.perf_counter() - t0) * 1000, blocked_tool_calls=blocked,
                        blocked_reasons=reasons, text_retry=retry, abstained=abstained)
        if self.audit is not None:
            self.audit.write("answer", query=query, kept=[c.chunk_id for c in kept],
                             filter_latency_ms=fr.latency_ms if fr is not None else None,
                             policy=policy.to_dict() if policy is not None else None,
                             offered_tools=sorted(allowed_tools),
                             requested_tool_calls=requested,
                             tool_calls=[c.name for c in res.tool_calls],
                             blocked_tool_calls=[c.name for c in blocked], blocked_reasons=reasons,
                             text_retry=retry, abstained=abstained, blocked_urls=post.blocked_urls)
        return res
