"""End-to-end checks of the flows that must never break.

Kept on purpose, as an agreed exception to the "no permanent test files" rule.
The app, the sandbox and OpenSCAD are real; only the LLM provider is a local
stub, so the tests need no network, no API key and no money.

Run: .venv/bin/python -m pytest
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import pytest

from agent.build_cache import KEEP_ARCHIVED, KEEP_PLAIN, open_build, prune_builds
from agent.conversation import ConversationStore
from agent.settings import Settings
from app import create_app

PROVIDERS = ["openrouter", "openai", "mimo", "ollama", "gemini"]
BOX = "cube([20, 10, {z}]);\n"
P = "/api/projects/demo"

needs_cad = pytest.mark.skipif(
    not (shutil.which("openscad") and shutil.which("bwrap")), reason="needs openscad and bwrap"
)


class StubLLM(ThreadingHTTPServer):
    """Plays back ``script`` one step per request, in the dialect the client asked for.

    Steps: ``("text", str)``, ``("tool", name, args)``, ``("http", status)``,
    ``("cut",)`` closes without an answer, ``("hang",)`` starts one and then stays silent.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _StubHandler)
        self.script: list[tuple] = []
        self.requests: list[dict] = []
        self.client_left = threading.Event()
        self.url = f"http://127.0.0.1:{self.server_port}"

    def handle_error(self, *_args) -> None:
        """A client that hangs up is expected here."""


class _StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self.send_error(404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        step = self.server.script.pop(0)
        if step[0] == "http":
            self.send_error(step[1])
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if step[0] == "hang":
            self._send({"choices": [{"delta": {"content": "Partial answer"}}]})
            self.connection.recv(1)  # returns when the client hangs up
            self.server.client_left.set()
        elif step[0] != "cut":
            (self._gemini if "interactions" in self.path else self._chat_completions)(step)

    def _send(self, data: dict, event: str = "") -> None:
        name = f"event: {event}\n" if event else ""
        self.wfile.write(f"{name}data: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()

    def _chat_completions(self, step: tuple) -> None:
        delta, reason = {"content": step[1]}, "stop"
        if step[0] == "tool":
            function = {"name": step[1], "arguments": json.dumps(step[2])}
            call = {"index": 0, "id": f"c{len(self.server.requests)}", "type": "function", "function": function}
            delta, reason = {"tool_calls": [call]}, "tool_calls"
        self._send({"choices": [{"delta": delta, "finish_reason": reason}]})
        self._send({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        self.wfile.write(b"data: [DONE]\n\n")

    def _gemini(self, step: tuple) -> None:
        if step[0] == "tool":
            call = {"type": "function_call", "id": f"c{len(self.server.requests)}", "name": step[1], "arguments": step[2]}
            self._send({"index": 0, "step": call}, "step.start")
        else:
            self._send({"index": 0, "step": {"type": "model_output"}}, "step.start")
            self._send({"index": 0, "delta": {"type": "text", "text": step[1]}}, "step.delta")
        done = {"status": "completed", "usage": {"total_input_tokens": 10, "total_output_tokens": 5}}
        self._send({"interaction": done}, "interaction.completed")


@pytest.fixture
def llm(monkeypatch):
    server = StubLLM()
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    for name in ("OPENROUTER", "OPENAI", "MIMO", "GEMINI"):
        monkeypatch.setenv(f"{name}_API_KEY", "test")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def make_client(llm, tmp_path):
    def make(provider: str = "openrouter", **overrides):
        settings = Settings(
            workspace_root=tmp_path,
            llm_provider=provider,
            openrouter_model="test/model",
            openai_model="test-model",
            openrouter_base_url=f"{llm.url}/v1",
            openai_base_url=f"{llm.url}/v1",
            mimo_base_url=f"{llm.url}/v1",
            ollama_base_url=f"{llm.url}/v1",
            gemini_base_url=llm.url,
            **overrides,
        )
        client = create_app(settings).test_client()
        assert client.post("/api/projects/new", json={"name": "demo"}).status_code < 300
        return client

    return make


def wait_idle(client, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while client.get(f"{P}/state").json["status"] != "idle":
        assert time.monotonic() < deadline, "the run did not end"
        time.sleep(0.05)


def chat(client, message: str, **extra) -> None:
    response = client.post("/api/chat", json={"project": "demo", "message": message, **extra})
    assert response.status_code == 202, response.json
    wait_idle(client)


def save_and_build(client, source: str):
    assert client.put(f"{P}/code", json={"code": source}).status_code == 200
    return client.post(f"{P}/build")


def messages(tmp_path) -> list[dict]:
    """Stored conversation; every tool call in it must have an answer."""
    history = [e for e in ConversationStore.read_raw_events(tmp_path / "demo") if e.get("role")]
    calls = {c["id"] for m in history for c in m.get("tool_calls") or []}
    assert calls == {m["tool_call_id"] for m in history if m["role"] == "tool"}
    return history


@needs_cad
@pytest.mark.parametrize("provider", PROVIDERS)
def test_chat_writes_and_builds_a_model(provider, make_client, llm, tmp_path):
    client = make_client(provider)
    llm.script = [
        ("tool", "write_file", {"content": BOX.format(z=5)}),
        ("tool", "cad_build", {}),
        ("text", "The box is ready."),
    ]
    chat(client, "Make a box")

    meta = client.get(f"{P}/preview/meta").json
    assert meta["metrics"]["dimensions_mm"] == {"x": 20.0, "y": 10.0, "z": 5.0}
    assert messages(tmp_path)[-1]["content"] == "The box is ready."
    assert not llm.script


@needs_cad
def test_edit_restore_and_export(make_client, llm):
    client = make_client()
    assert save_and_build(client, BOX.format(z=5)).json["metrics"]["dimensions_mm"]["z"] == 5
    first = client.get(f"{P}/revisions").json["revisions"][0]["id"]
    assert save_and_build(client, BOX.format(z=8)).json["metrics"]["dimensions_mm"]["z"] == 8
    assert save_and_build(client, "cube([1, 2").status_code == 422

    restored = client.post(f"{P}/revisions/{first}/restore").json
    assert restored["cached"] and restored["metrics"]["dimensions_mm"]["z"] == 5
    assert client.get(f"{P}/code").json["code"] == BOX.format(z=5)

    stl = client.get(f"{P}/export?format=stl").data
    assert len(stl) == 84 + 50 * 12  # a box has 12 triangles

    assert client.get(f"{P}/export?format=3mf").status_code == 409  # no print profile yet
    llm.script = [("text", '```json\n{"material": "PETG", "layer_height_mm": 0.2, "wall_loops": 3}\n```')]
    chat(client, "/3mf")
    package = zipfile.ZipFile(BytesIO(client.get(f"{P}/export?format=3mf").data))
    assert package.testzip() is None
    assert package.read("3D/3dmodel.model").count(b"<triangle ") == 12
    assert b"PETG" in package.read("Metadata/project_settings.config")


def test_stop_keeps_the_partial_answer_and_the_chat_usable(make_client, llm, tmp_path):
    client = make_client()
    llm.script = [("hang",), ("text", "Next answer.")]
    client.post("/api/chat", json={"project": "demo", "message": "Write a lot"})
    time.sleep(0.5)
    client.post("/api/stop", json={"project": "demo"})
    wait_idle(client, timeout=5)
    assert llm.client_left.wait(5), "the provider connection stayed open"
    assert "Partial answer" in json.dumps(messages(tmp_path))

    chat(client, "Go on")
    assert messages(tmp_path)[-1]["content"] == "Next answer."


@pytest.mark.parametrize("failure", [("cut",), ("http", 503)])
def test_transient_failure_is_retried(failure, make_client, llm, tmp_path):
    client = make_client()
    llm.script = [failure, ("text", "ok")]
    chat(client, "Hello")
    assert [m["role"] for m in messages(tmp_path)] == ["user", "assistant"]
    assert messages(tmp_path)[-1]["content"] == "ok"


def test_rejected_key_uses_the_fallback_provider(make_client, llm, tmp_path):
    client = make_client("openai", llm_fallback_provider="openrouter")
    llm.script = [("http", 401), ("text", "ok")]
    chat(client, "Hello")
    assert [r["model"] for r in llm.requests] == ["test-model", "test/model"]
    assert messages(tmp_path)[-1]["content"] == "ok"


def test_resent_message_runs_once(make_client, llm, tmp_path):
    client = make_client()
    llm.script = [("text", "ok")]
    for _ in range(2):
        chat(client, "Hello", message_id="same-message-id")
    assert len(llm.requests) == 1
    assert len(messages(tmp_path)) == 2


def test_damaged_history_costs_one_line_only(make_client, tmp_path):
    make_client()
    project = tmp_path / "demo"
    ConversationStore.append(project, {"role": "user", "content": "line\u2028separator"})
    with (project / "conversation.jsonl").open("ab") as log:
        log.write(b'{"role": "user", "content": "\xff\xfe broken\n')
    ConversationStore.append(project, {"role": "assistant", "content": "after"})
    ConversationStore.invalidate(project)
    assert [m["content"] for m in ConversationStore.load(project)] == ["line\u2028separator", "after"]


def test_pruning_builds_keeps_recent_and_protected_ones(tmp_path):
    digests = [f"{i:064x}" for i in range(30)]  # 0 is the oldest
    cache = tmp_path / ".cad-agent" / "cache"
    for age, digest in enumerate(digests):
        (cache / digest).mkdir(parents=True)
        (cache / digest / "preview.stl").write_text(digest)
        os.utime(cache / digest, (1000 + age, 1000 + age))
    prune_builds(tmp_path, protected={digests[0]}, referenced=set(digests))

    plain = {path.name for path in cache.iterdir()}
    zipped = {path.stem for path in (tmp_path / ".cad-agent" / "archive").iterdir()}
    assert len(plain) == KEEP_PLAIN and len(zipped) == KEEP_ARCHIVED
    assert {digests[0], digests[-1]} <= plain
    archived = max(zipped)
    open_build(tmp_path, archived)
    assert (cache / archived / "preview.stl").read_text() == archived


def test_foreign_hosts_and_origins_are_rejected(make_client):
    client = make_client()
    assert client.get("/api/projects", headers={"Host": "evil.example"}).status_code == 403
    new = {"json": {"name": "other"}}
    assert client.post("/api/projects/new", headers={"Origin": "http://evil.example"}, **new).status_code == 403
    assert client.post("/api/projects/new", headers={"Origin": "http://localhost"}, **new).status_code < 300
