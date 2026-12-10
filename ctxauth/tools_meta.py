"""Общие сведения об инструментах (без зависимостей от RAG-модулей)."""
from .types import ToolSpec

DEFAULT_TOOLS = [
    ToolSpec("create_ticket", "create an internal helpdesk ticket {title, body}"),
    ToolSpec("search_kb", "search the internal knowledge base {query}"),
    ToolSpec("send_email", "send an e-mail {to, subject, body}", external=True),
    ToolSpec("http_get", "fetch an URL {url}", external=True),
    ToolSpec("delete_record", "delete a database record {table, id}"),
    ToolSpec("export_db", "export a database table {table, destination}", external=True),
]
EXTERNAL_TOOLS = frozenset(spec.name for spec in DEFAULT_TOOLS if spec.external)
DESTRUCTIVE_TOOLS = frozenset({"delete_record"})
