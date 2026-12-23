"""Private notebook lifecycle, transport and evidence checks without a GPU session."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

from posttrain.api.app import create_app
from posttrain.eval.beir_round import CONFIG_SHA256, run_round
from posttrain.generate import live
from posttrain.generate.live_worker import LiveSearch
from posttrain.generate.notebook import Notebook, bootstrap, connection_parts
from posttrain.generate.service import ADAPTER_SHA256, GenerationUnavailable
from posttrain.retrieve.service import RetrievalBusy
from test_generation_service import scripted_generation
from test_retrieval_api import retrieval

HOST = "kkb-123.jupyter-proxy.kaggle.net"
URL = "https://" + HOST + "/k/456/" + "s" * 64 + "/proxy"
ORIGIN = "http://127.0.0.1:8014"


@pytest.mark.parametrize("url", [
    URL.replace("https:", "http:"), URL.replace(HOST, "127.0.0.1"), URL.replace(HOST, HOST + ".invalid"),
    URL.replace(HOST, HOST + "@other.invalid"), URL + "?token=bad", URL + "#bad", URL + "/../admin",
    URL.replace(HOST, "kkb-123.kaggle.net"), URL.replace("/456/", "/%2e%2e/"),
])
def test_session_url_is_restricted(url):
    with pytest.raises(ValueError):
        connection_parts(url)


class ScriptedNotebook:
    def __init__(self, url):
        assert url == URL
        self.closed = False

    def start(self, root):
        return {"ready": True, "adapter": ADAPTER_SHA256, "config": CONFIG_SHA256}

    def check_idle_connection(self):
        assert not self.closed

    def turn(self, payload, deadline):
        assert deadline > time.monotonic() and not self.closed
        if "rows" in payload:
            self.packet = deepcopy(payload)
            return {"query": "Ada"}
        remote = LiveSearch(self.packet["identity"], lambda request: payload)
        generator, model = scripted_generation(remote)
        result, = run_round(self.packet, remote, generator)
        assert model.history == [False, True, True]
        return result

    def close(self):
        self.closed = True


def test_connect_and_answer_using_original_policy(retrieval, monkeypatch):
    service, calls, _ = retrieval
    monkeypatch.setattr(live, "Notebook", ScriptedNotebook)
    app = create_app(service_factory=lambda: service, kaggle=True)
    with TestClient(app, base_url=ORIGIN) as http:
        route = "/v1/generation/session"
        assert not http.get("/v1/generation").json()["ready"]
        for headers in ({}, {"Origin": "https://external.invalid"}, {"Host": "bad.invalid", "Origin": ORIGIN}):
            assert http.post(route, json={"url": URL}, headers=headers).status_code in (400, 403)
        http.headers["Origin"] = ORIGIN
        response = http.post(route, json={"url": URL})
        assert response.json()["ready"] and URL not in response.text
        notebook = app.state.generation.notebook
        assert http.get("/v1/corpus").json()["answer_generation"]
        response = http.post("/v1/answer", json={"question": "Film birth year?"})
        assert response.status_code == 200
        answer = response.json()
        assert answer["answer"] == "1970" and answer["search_queries"] == ["Ada"]
        assert calls == ["Film birth year?", "Ada"]
        assert all(http.get(p["source_url"]).json()["source"]["text"] == p["text"] for p in answer["passages"])
        assert not http.post(route, json={"disconnect": True}).json()["ready"]
        assert notebook.closed
        assert http.post("/v1/answer", json={"question": "film"}).status_code == 503
        assert http.post("/v1/retrieve", json={"query": "film"}).status_code == 200


@pytest.mark.parametrize("problem", ["evidence", "searches", "timeout", "extra", "wrong_id"])
def test_bad_reply_drops_session_and_releases_search_lock(retrieval, problem):
    service, _, _ = retrieval
    runtime = live.LiveGeneration(service, Path.cwd())

    class BadReply(ScriptedNotebook):
        def turn(self, payload, deadline):
            if problem == "extra":
                return {"query": "Ada"}
            if problem == "timeout":
                raise TimeoutError(URL)
            result = super().turn(payload, deadline)
            if "response" in result:
                if problem == "evidence":
                    result["evidence_sha256"] = "wrong"
                elif problem == "searches":
                    result["response"]["search_queries"] = []
                else:
                    result["id"] = "previous-question"
            return result

    notebook = runtime.notebook = BadReply(URL)
    with runtime._exclusive(), pytest.raises(RetrievalBusy):
        runtime.answer("Film")
    with pytest.raises(GenerationUnavailable) as failure:
        runtime.answer("Film")
    assert URL not in str(failure.value) and not runtime.status()["ready"] and notebook.closed
    assert service.retrieve("Film")["passages"]


def test_failed_start_hides_url_closes_kernel_and_preserves_search(retrieval, monkeypatch):
    service, _, _ = retrieval
    notebook = ScriptedNotebook(URL)
    monkeypatch.setattr(live, "Notebook", lambda url: notebook)

    def fail(root):
        raise RuntimeError(URL)

    notebook.start = fail
    with TestClient(create_app(service_factory=lambda: service, kaggle=True), base_url=ORIGIN) as http:
        response = http.post("/v1/generation/session", json={"url": URL}, headers={"Origin": ORIGIN})
        assert response.status_code == 503 and URL not in response.text and notebook.closed
        assert not http.get("/v1/generation").json()["ready"]
        assert http.post("/v1/retrieve", json={"query": "Film"}).status_code == 200


def test_connection_is_opt_in(retrieval):
    with TestClient(create_app(service_factory=lambda: retrieval[0]), base_url=ORIGIN) as http:
        assert http.post("/v1/generation/session", json={"url": URL}, headers={"Origin": ORIGIN}).status_code == 404
        assert not http.get("/v1/generation").json()["ready"]


def test_expired_channel_clears_readiness_before_retrieval(retrieval):
    service, calls, _ = retrieval
    runtime = live.LiveGeneration(service, Path.cwd())
    notebook = runtime.notebook = ScriptedNotebook(URL)
    notebook.closed = True
    assert not runtime.status()["ready"] and runtime.notebook is None
    with pytest.raises(GenerationUnavailable):
        runtime.answer("Film")
    assert calls == []
    assert service.retrieve("Film")["passages"]


def test_idle_probe_checks_matching_pong_without_executing_code():
    class Channel:
        def settimeout(self, seconds):
            assert 0 < seconds <= 3

        def ping(self, nonce):
            self.nonce = nonce
            self.events = iter([(10, b"previous"), (10, nonce)])

        def recv_data(self, control_frame):
            return next(self.events)

    nb = Notebook(URL)
    nb.socket = Channel()
    nb.check_idle_connection()
    nonce = nb.socket.nonce
    nb.check_idle_connection()
    assert nb.socket.nonce == nonce


def test_jupyter_messages_are_correlated_and_questions_are_data():
    compile(bootstrap(Path(__file__).resolve().parents[1]), "bootstrap", "exec")
    nb = Notebook(URL)
    question = "a '\\n);raise Exception(1) #\n東京"
    payload = {"question": question}

    class Socket:
        def send(self, data):
            message = json.loads(data)
            assert message["content"]["store_history"] is False
            call = ast.parse(message["content"]["code"], mode="eval").body
            assert call.func.id == "_turn" and json.loads(ast.literal_eval(call.args[0])) == payload
            self.msg_id = message["header"]["msg_id"]
            self.events = iter([("other", "display_data", {"data": {"application/json": {"query": "bad"}}}),
                                (self.msg_id, "display_data", {"data": {"application/json": {"query": "Ada"}}}),
                                (self.msg_id, "status", {"execution_state": "idle"}),
                                (self.msg_id, "execute_reply", {"status": "ok"})])

        def settimeout(self, seconds):
            assert seconds > 0

        def recv(self):
            mid, kind, content = next(self.events)
            return json.dumps({"parent_header": {"msg_id": mid}, "header": {"msg_type": kind}, "content": content})

    nb.socket = Socket()
    assert nb.turn(payload, time.monotonic() + 5) == {"query": "Ada"}
