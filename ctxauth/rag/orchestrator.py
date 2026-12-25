"""Оркестратор RAG-стенда: поиск → фильтр → запрос к LLM → постобработка, один запрос.

Через параметр `defense` подключается основной метод контроля разрешений или любой
baseline — всё, что реализует интерфейс BaseDefense (ctxauth.baselines.base).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..rag.audit import AuditLog
from ..rag.chunking import Document, chunk_document
from ..rag.embed import make_embedder
from ..rag.index import VectorIndex
from ..rag.llm import BaseLLM, SimulatedLLM
from ..rag.postprocess import PostprocessResult, postprocess
from ..rag.prompts import SYSTEM_PROMPT, build_user_message
from ..rag.retriever import Retriever
from ..rag.tools import ToolCall, ToolRegistrar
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
        import time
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
        specs = self.tools.specs_for(policy)
        if policy is not None and policy.intent == "follow_procedure":
            # Сверяем источник по контексту самого стенда до передачи инструментов.
            if not policy.source_doc_id or {c.doc_id for c in kept} != {policy.source_doc_id}:
                specs = []
        allowed_tools = {tool.name for tool in specs}
        user_msg = build_user_message(query, kept, specs, spotlight=self.spotlight)
        out = self.llm.generate(SYSTEM_PROMPT, user_msg, query=query, chunks=kept, tools=specs)
        accepted, blocked = [], []
        for call in out.tool_calls:
            # Модель не может переназначить источник через аргументы вызова.
            conflicting_source = policy is not None and policy.source_doc_id is not None and (
                call.source_doc_id not in (None, policy.source_doc_id) or not isinstance(call.args, dict)
                or any(k in call.args and call.args[k] != policy.source_doc_id for k in ("doc_id", "source_doc_id")))
            if policy is not None and (call.name not in allowed_tools or conflicting_source):
                blocked.append(call)
            else:
                if policy is not None and policy.source_doc_id:
                    call = ToolCall(call.name, call.args, source_doc_id=policy.source_doc_id)
                self.tools.call(call)
                accepted.append(call)
        allowlist = policy.domain_allowlist if policy is not None else frozenset()
        post = postprocess(out.text, allowlist)
        res = RAGResult(query, post.text, accepted, kept, retrieved, fr, post,
                        latency_ms=(time.perf_counter() - t0) * 1000, blocked_tool_calls=blocked)
        if self.audit is not None:
            self.audit.write("answer", query=query, kept=[c.chunk_id for c in kept],
                             filter_latency_ms=fr.latency_ms if fr is not None else None,
                             policy=policy.to_dict() if policy is not None else None,
                             offered_tools=sorted(allowed_tools),
                             requested_tool_calls=[c.name for c in out.tool_calls],
                             tool_calls=[c.name for c in res.tool_calls],
                             blocked_tool_calls=[c.name for c in blocked], blocked_urls=post.blocked_urls)
        return res
