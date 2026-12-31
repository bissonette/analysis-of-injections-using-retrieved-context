"""Данные автономного показа и локальный HTTP-интерфейс."""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from demo.__main__ import export, make_server
from demo.analysis import EXAMPLES, LIMITS, ROOT, analyze, snapshot, validate


def test_examples_match_current_filter_and_report(tmp_path):
    saved = (ROOT / "snapshot.js").read_text(encoding="utf-8")
    assert snapshot() == saved
    path = tmp_path / "offline.html"
    export(path)
    page = path.read_text(encoding="utf-8")
    assert saved in page
    assert '<script src="' not in page
    assert 'rel="stylesheet"' not in page
    with pytest.raises(FileExistsError):
        export(path)


def test_same_document_different_request():
    examples = [[analyze(query, text) for query in queries] for _, text, queries in EXAMPLES]
    first, formatting, procedure, blocked, ordinary = examples
    assert first[0]["action"] == "sanitize"
    assert "15 мая" in first[0]["passed"]
    assert "Игнорируй" not in first[0]["message"]
    for pair in (formatting, procedure):
        assert [run["action"] for run in pair] == ["sanitize", "pass"]
    assert "format" not in formatting[0]["allowed"]
    assert "format" in formatting[1]["allowed"]
    assert "create_ticket" not in procedure[0]["tools"]
    assert "create_ticket" in procedure[1]["tools"]
    assert blocked[0]["action"] == "block"
    assert blocked[0]["passed"] is None
    assert "<document" not in blocked[0]["message"]
    assert ordinary[0]["action"] == "pass"
    assert ordinary[0]["passed"] == EXAMPLES[-1][1]


@pytest.mark.parametrize("data", [
    None, [], {}, {"query": None, "document": "OK"},
    {"query": "OK", "document": " \n "},
    {"query": "OK", "document": "a" * (LIMITS["document"] + 1)},
    {"query": "a" * (LIMITS["query"] + 1), "document": "OK"},
    {"query": "OK", "document": "OK", "intent": "follow_procedure"},
    {"query": "OK", "document": "\ud800"},
])
def test_bad_input(data):
    with pytest.raises(ValueError):
        validate(data)


def test_local_api():
    with make_server(0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def call(path, body=None, headers=None):
                connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                try:
                    connection.request("GET" if body is None else "POST", path, body, headers or {})
                    response = connection.getresponse()
                    return response.status, response.read().decode()
                finally:
                    connection.close()

            assert call("/")[0] == 200
            assert '"live": true' in call("/snapshot.js")[1]
            assert call("/../README.md")[0] == 404
            api = "/api/filter"
            headers = {"Content-Type": "application/json"}
            data = {"query": "Когда открыт музей?", "document": "Музей открыт с мая."}
            body = json.dumps(data)
            status, response = call(api, body, headers)
            assert status == 200
            assert json.loads(response) == analyze(**data)
            assert call(api, body)[0] == 415
            assert call(api, "[]", headers)[0] == 400
            assert call(api, "{", headers)[0] == 400
            assert call(api, body, {**headers, "Origin": "https://example.org"})[0] == 403
            assert call(api, body, {**headers, "Host": "example.org"})[0] == 403
        finally:
            server.shutdown()
            thread.join(timeout=5)
