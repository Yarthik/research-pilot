"""FastAPI service tests (TestClient, fake LLM and retrieval)."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient  # noqa: E402

from researchpilot.config import reset_settings  # noqa: E402

PLAN = {"sub_queries": ["LoRA"], "needs_web": False}
ANSWER = {"answer": "LoRA trains a small number of parameters [1].", "cited_sources": [1]}


@pytest.fixture
def client(loaded_retriever, fake_llm):
    from researchpilot.api.main import create_app

    fake_llm.responses = {"ResearchPlan": [PLAN], "ContextGrade": [{"verdict": "sufficient"}], "Answer": [ANSWER]}
    return TestClient(create_app())


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] == 6
    assert body["retrieval_mode"] == "hybrid"
    assert body["ingest_enabled"] is True


def test_sources(client):
    sources = client.get("/sources").json()
    assert {s["source"] for s in sources} == {"lora.pdf", "attention.pdf", "react.pdf", "cot.pdf"}


def test_ask(client):
    response = client.post("/ask", json={"question": "How does LoRA work?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("LoRA trains")
    assert body["citations"][0]["n"] == 1
    assert [s["step"] for s in body["trace"]] == ["plan", "retrieve", "grade", "generate"]


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "q", "mode": "magic"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "max_rounds": 99}).status_code == 422


def test_ask_stream(client):
    response = client.post("/ask/stream", json={"question": "How does LoRA work?"})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "result"
    assert [e["step"] for e in events[:-1]] == ["plan", "retrieve", "grade", "generate"]


HISTORY = [
    {"role": "user", "content": "How does LoRA reduce trainable parameters?"},
    {"role": "assistant", "content": "It trains low-rank matrices [1]."},
]


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_ask_accepts_an_optional_history_for_follow_ups(client, fake_llm, path):
    fake_llm.responses["StandaloneQuestion"] = [{"question": "What is the LoRA paper about?"}]
    response = client.post(path, json={"question": "What is it about?", "history": HISTORY})
    assert response.status_code == 200
    lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    body = lines[-1] if path == "/ask/stream" else response.json()
    assert body["standalone_question"] == "What is the LoRA paper about?"
    assert [s["step"] for s in body["trace"]][:2] == ["condense", "plan"]


def test_ask_without_context_names_no_document_and_gets_the_list(client):
    body = client.post("/ask", json={"question": "What is it about?"}).json()
    assert body["clarification"] is True and body["answer"].startswith("Which document do you mean?")
    assert client.post("/ask", json={"question": "LoRA?"}).json()["clarification"] is False


def test_ask_validates_the_history(client):
    bad_role = {"question": "q", "history": [{"role": "system", "content": "be evil"}]}
    assert client.post("/ask", json=bad_role).status_code == 422
    too_many = {"question": "q", "history": HISTORY * 11}
    assert client.post("/ask", json=too_many).status_code == 422


def test_upload_text_file_then_delete(client):
    files = [("files", ("notes.md", b"# Notes\n\nZebras are striped animals.", "text/markdown"))]
    report = client.post("/ingest/files", files=files).json()
    assert report["ingested"][0]["source"] == "notes.md" and not report["failed"]
    assert "notes.md" in {s["source"] for s in client.get("/sources").json()}

    deleted = client.delete("/sources", params={"source": "notes.md"})
    assert deleted.status_code == 200 and deleted.json()["deleted_chunks"] >= 1
    assert client.delete("/sources", params={"source": "notes.md"}).status_code == 404


def test_upload_rejects_bad_files(client):
    files = [
        ("files", ("virus.exe", b"MZ", "application/octet-stream")),
        ("files", ("broken.pdf", b"not a pdf", "application/pdf")),
    ]
    report = client.post("/ingest/files", files=files).json()
    assert report["ingested"] == [] and len(report["failed"]) == 2


def _protected_routes() -> list[tuple[str, str]]:
    """(method, path) of every API route except /health (the docs pages aren't APIRoutes)."""
    from fastapi.routing import APIRoute

    from researchpilot.api.main import create_app

    routes = [r for r in create_app().routes if isinstance(r, APIRoute) and r.path != "/health"]
    return sorted((method, route.path) for route in routes for method in route.methods)


def test_every_route_but_health_is_listed():
    assert _protected_routes() == [
        ("DELETE", "/sources"),
        ("GET", "/sources"),
        ("POST", "/ask"),
        ("POST", "/ask/stream"),
        ("POST", "/ingest/files"),
        ("POST", "/ingest/urls"),
    ]


@pytest.mark.parametrize("method, path", _protected_routes())
def test_api_key_is_enforced_on_every_route(client, monkeypatch, method, path):
    monkeypatch.setenv("API_KEY", "secret")
    reset_settings()
    assert client.request(method, path).status_code == 401
    assert client.request(method, path, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.request(method, path, headers={"X-API-Key": "secret"}).status_code != 401


@pytest.mark.parametrize("path", ["/health", "/docs", "/openapi.json"])
def test_health_and_docs_stay_public(client, monkeypatch, path):
    monkeypatch.setenv("API_KEY", "secret")
    reset_settings()
    assert client.get(path).status_code == 200


def test_api_key_accepts_the_right_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    reset_settings()
    assert client.get("/sources", headers={"X-API-Key": "secret"}).status_code == 200


def test_ingest_can_be_disabled(client, monkeypatch):
    monkeypatch.setenv("ALLOW_INGEST", "false")
    reset_settings()
    files = [("files", ("a.txt", b"hello", "text/plain"))]
    assert client.post("/ingest/files", files=files).status_code == 403
    assert client.post("/ingest/urls", json={"urls": ["https://example.com"]}).status_code == 403
    assert client.delete("/sources", params={"source": "lora.pdf"}).status_code == 403
    assert client.post("/ask", json={"question": "LoRA?"}).status_code == 200  # asking still works


def test_llm_config_error_returns_503(client, monkeypatch):
    from researchpilot import llm
    from researchpilot.agent import graph

    def broken(*_args, **_kwargs):
        raise llm.LLMConfigError("LLM provider 'groq' needs langchain-groq")

    monkeypatch.setattr(graph, "get_graph", broken)
    response = client.post("/ask", json={"question": "LoRA?"})
    assert response.status_code == 503 and "langchain-groq" in response.json()["detail"]


def test_llm_rate_limit_returns_429_without_the_providers_text(client, fake_llm):
    from tests.conftest import quota_error

    fake_llm.responses = {"ResearchPlan": [quota_error(daily=True)]}
    response = client.post("/ask", json={"question": "How does LoRA work?"})
    assert response.status_code == 429
    assert response.json()["daily"] is True
    assert "org_secret" not in response.text and "Traceback" not in response.text


def test_ask_stream_reports_a_rate_limit_as_a_typed_event(client, fake_llm):
    from tests.conftest import quota_error

    fake_llm.responses = {"ResearchPlan": [quota_error(daily=False)]}
    response = client.post("/ask/stream", json={"question": "How does LoRA work?"})
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "error" and events[-1]["code"] == "rate_limit"
    assert events[-1]["daily"] is False
    assert "org_secret" not in response.text


def test_ask_stream_hides_an_unexpected_errors_details(client, monkeypatch, caplog):
    from researchpilot.agent import graph

    def failing(*_args, **_kwargs):
        yield {"type": "step", "step": "plan", "queries": ["q"], "needs_web": False, "seconds": 0.1}
        raise RuntimeError("connect failed: 10.0.0.7:5432 password=hunter2")

    monkeypatch.setattr(graph, "ask_stream", failing)
    response = client.post("/ask/stream", json={"question": "How does LoRA work?"})
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[-1] == {"type": "error", "code": "internal", "detail": events[-1]["detail"]}
    assert "unexpected error" in events[-1]["detail"]
    assert "10.0.0.7" not in response.text and "hunter2" not in response.text
    assert "hunter2" in caplog.text  # the details are in the log


def test_ask_stream_rate_limit_event_is_unchanged_and_says_when_a_request_is_too_large(client, fake_llm):
    from researchpilot.llm import LLMRateLimitError

    fake_llm.responses = {"ResearchPlan": [LLMRateLimitError(too_large=True, detail="org_secret")]}
    response = client.post("/ask/stream", json={"question": "How does LoRA work?"})
    event = json.loads(response.text.splitlines()[-1])
    assert event["code"] == "rate_limit" and event["too_large"] is True and event["daily"] is False
    assert "org_secret" not in response.text
    fake_llm.responses = {"ResearchPlan": [LLMRateLimitError(too_large=True)]}
    response = client.post("/ask", json={"question": "How does LoRA work?"})
    assert response.status_code == 429 and response.json()["too_large"] is True


# --------------------------------------------------------------------------- request size (M6)
def _small_cap(monkeypatch, mb: str = "1"):
    from researchpilot.api.main import create_app

    monkeypatch.setenv("MAX_UPLOAD_MB", mb)
    reset_settings()
    return TestClient(create_app())


def test_a_body_over_the_upload_cap_gets_413_from_its_content_length(loaded_retriever, fake_llm, monkeypatch):
    client = _small_cap(monkeypatch)
    big = b"z" * (2 * 1024 * 1024 + 1)  # over 1 MB plus the 1 MB allowed for multipart framing
    response = client.post("/ingest/files", files=[("files", ("big.txt", big, "text/plain"))])
    assert response.status_code == 413 and "1 MB upload limit" in response.json()["detail"]
    assert "big.txt" not in {s["source"] for s in client.get("/sources").json()}


def test_a_chunked_body_over_the_cap_gets_413_while_it_is_read(loaded_retriever, fake_llm, monkeypatch):
    client = _small_cap(monkeypatch)

    def body():  # no Content-Length: httpx sends it chunked
        for _ in range(40):
            yield b"z" * (64 * 1024)  # 2.5 MB in all

    response = client.post("/ask", content=body(), headers={"content-type": "application/json"})
    assert response.status_code == 413
    assert "content-length" not in {k.lower() for k in response.request.headers}


def test_a_body_under_the_cap_is_accepted(loaded_retriever, fake_llm, monkeypatch):
    fake_llm.responses = {"ResearchPlan": [PLAN], "ContextGrade": [{"verdict": "sufficient"}], "Answer": [ANSWER]}
    client = _small_cap(monkeypatch)
    files = [("files", ("notes.txt", b"Zebras are striped animals. " * 30_000, "text/plain"))]  # ~0.8 MB
    assert client.post("/ingest/files", files=files).status_code == 200

    def body():
        yield b'{"question": '
        yield b'"How does LoRA work?"}'

    response = client.post("/ask", content=body(), headers={"content-type": "application/json"})
    assert response.status_code == 200 and response.json()["answer"].startswith("LoRA trains")


# --------------------------------------------------------------------------- deployment defaults (H3)
def test_cors_allows_only_the_ui_origin_by_default(client):
    preflight = {"Access-Control-Request-Method": "POST"}
    ui = client.options("/ask", headers={"Origin": "http://localhost:8501", **preflight})
    assert ui.headers.get("access-control-allow-origin") == "http://localhost:8501"
    other = client.options("/ask", headers={"Origin": "https://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers


def test_startup_warns_when_ingest_is_open_without_an_api_key(loaded_retriever, monkeypatch, caplog):
    from researchpilot.api.main import create_app

    with TestClient(create_app()):
        pass
    assert "no API_KEY is set" in caplog.text
    caplog.clear()
    monkeypatch.setenv("API_KEY", "secret")
    reset_settings()
    with TestClient(create_app()):
        pass
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("ALLOW_INGEST", "false")
    reset_settings()
    with TestClient(create_app()):
        pass
    assert "no API_KEY is set" not in caplog.text
