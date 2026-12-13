"""The plugin's server against a stand-in Splash (fake_splash.py): starting on the first request, what reaches
Splash, swapping models, stopping, failures, taking over after a restart, and setup's fetch."""
import json
import os
import time

import psutil
import pytest
from fastapi.testclient import TestClient


GIB = 1024 ** 3


def gone(pid):
    for _ in range(20):
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.1)
    return False


def client(plugin):
    return TestClient(plugin.app, client=("127.0.0.1", 50000))


def test_catalog_without_starting_splash(plugin):
    with client(plugin) as c:
        rows = c.get("/v1/models").json()["data"]
        assert [r["id"] for r in rows] == ["splash-a", "splash-b"]
        assert rows[0]["aliases"] == ["a"] and rows[0]["vision"] is True and rows[0]["kind"] == "chat"
        assert c.get("/plugin/status").json()["state"] == "stopped"
    assert plugin.SPLASH_SERVER.pid is None


def test_a_chat_starts_splash_and_reaches_it_as_splash_wants_it(plugin):
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "a", "messages": [{"role": "user", "content": "hi"}],
                                                 "keep_alive": 300, "ctx_size": 8192, "temperature": 0.2})
        assert r.status_code == 200, r.text
        echo = r.json()
        st = c.get("/plugin/status").json()
    assert echo["served"] == "org/A-GGUF:Q4" and echo["path"] == "/v1/chat/completions"
    body = echo["body"]
    assert body["model"] == "org/A-GGUF:Q4" and body["temperature"] == 0.2
    assert "keep_alive" not in body and "ctx_size" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}          # thinking off unless asked
    assert echo["argv"][echo["argv"].index("--host") + 1] == "127.0.0.1"
    assert echo["env_key"] is None                                              # Splash runs without a key
    assert st["state"] == "ready" and st["workers"][0]["id"] == "splash-a" and st["busy"] is False


@pytest.mark.parametrize("extra,want", [
    ({"thinking": True}, {"enable_thinking": True}),
    ({"chat_template_kwargs": {"enable_thinking": True}}, {"enable_thinking": True}),
    ({"reasoning_effort": "high"}, None),
])
def test_thinking_when_asked(plugin, extra, want):
    with client(plugin) as c:
        body = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": [], **extra}).json()["body"]
    assert body.get("chat_template_kwargs") == want and "thinking" not in body


def test_streaming_passes_through(plugin):
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": [], "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.count("data: ") == 3 and r.text.rstrip().endswith("data: [DONE]")


def test_another_model_swaps_the_server(plugin):
    with client(plugin) as c:
        c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
        first = plugin.SPLASH_SERVER.pid
        echo = c.post("/v1/messages", json={"model": "splash-b", "max_tokens": 5, "messages": []}).json()
        second = plugin.SPLASH_SERVER.pid
    assert echo["served"] == "org/B-4bit" and "--language-only" in echo["argv"]
    assert echo["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert first != second and gone(first)


def test_unknown_model_and_bad_body(plugin):
    with client(plugin) as c:
        assert c.post("/v1/chat/completions", json={"model": "gpt-9", "messages": []}).status_code == 404
        assert c.post("/v1/chat/completions", content=b"[1]").status_code == 400
        assert c.post("/plugin/load", json={"model": "nope"}).status_code == 404
    assert plugin.SPLASH_SERVER.pid is None


def test_load_release_and_busy(plugin):
    with client(plugin) as c:
        assert c.post("/plugin/load", json={"model": "splash-b"}).json() == {"status": "loaded", "model": "splash-b"}
        pid = plugin.SPLASH_SERVER.pid
        assert c.post("/plugin/release", json={"worker": "splash-a"}).json() == {"released": []}
        plugin.SPLASH_SERVER.inflight = 1
        assert c.post("/plugin/release", json={}).status_code == 409
        plugin.SPLASH_SERVER.inflight = 0
        assert c.post("/plugin/release", json={"worker": "splash-b"}).json() == {"released": ["splash-b"]}
        assert c.get("/plugin/status").json()["state"] == "stopped"
    assert gone(pid)
    assert not plugin.PIDFILE.exists()


def test_a_splash_that_cant_start(plugin, monkeypatch):
    monkeypatch.setenv("FAKE_SPLASH_FAIL", "1")
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
        st = c.get("/plugin/status").json()
        logs = c.get("/plugin/logs?tail=5").json()["logs"]
    assert r.status_code == 503 and "no such model org/A-GGUF:Q4" in r.json()["detail"]
    assert "\n" not in r.json()["detail"]          # one line for the client; the whole output is in /plugin/logs
    assert st["state"] == "stopped" and any(f["label"] == "Last error" for f in st["facts"])
    assert "no such model" in logs


def test_short_memory_is_named_and_tried_again(plugin, monkeypatch, tmp_path):
    """Splash refuses to start while other programs hold the memory; a later start often works (test Mac 2026-12-13).
    The plugin tries again only once more memory is free, answers 507 (no room: the gateway doesn't retry at once)
    and says plainly what it is -- without Splash's memory plan in the client's error text."""
    left = tmp_path / "left"
    free = {"now": 30 * GIB}
    monkeypatch.setattr(plugin, "free_memory", lambda: free["now"])
    monkeypatch.setattr(plugin, "MEMORY_RETRY_PAUSE_S", 0.5)
    monkeypatch.setenv("FAKE_SPLASH_MEMORY_FILE", str(left))

    real_wait = plugin.wait_for_memory

    async def frees_up(need, seconds):              # another program lets go while the plugin waits
        free["now"] += GIB
        return await real_wait(need, seconds)
    monkeypatch.setattr(plugin, "wait_for_memory", frees_up)
    left.write_text("2")
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
        assert r.status_code == 200, r.text
        assert left.read_text() == "0"
        c.post("/plugin/release", json={"force": True})
        monkeypatch.setattr(plugin, "wait_for_memory", real_wait)      # now nothing gets free
        left.write_text("9")
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
        st = c.get("/plugin/status").json()
    detail = r.json()["detail"]
    assert r.status_code == 507 and "not enough free memory" in detail and "close" in detail
    assert "memory plan" not in detail and "\n" not in detail
    assert left.read_text() == "8"                 # one start, no retry: nothing more got free
    assert any(f["label"] == "Last error" and "not enough free memory" in f["value"] for f in st["facts"])


def test_a_clear_shortage_is_told_before_loading(plugin, monkeypatch):
    """With a need known (learned from an earlier start, or memory_gb), too little free memory is told at once --
    Splash itself finds out only after loading the model (35-50 s on the test Mac)."""
    free = {"now": 30 * GIB}
    monkeypatch.setattr(plugin, "free_memory", lambda: free["now"])
    monkeypatch.setattr(plugin, "MEMORY_WAIT_S", 0.1)
    plugin.note_need({"id": "splash-a"}, 16 * GIB)
    free["now"] = 10 * GIB
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
    assert r.status_code == 507 and "16.0 GB" in r.json()["detail"] and "10.0 GB" in r.json()["detail"]
    assert plugin.SPLASH_SERVER.pid is None                            # never started


def test_what_a_start_took_is_learned(plugin, monkeypatch):
    # 30 GB free before Splash runs, 14 GB once it does
    monkeypatch.setattr(plugin, "free_memory", lambda: 14 * GIB if plugin.SPLASH_SERVER.pid else 30 * GIB)
    with client(plugin) as c:
        assert c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []}).status_code == 200
    assert plugin.load_needs() == {"splash-a": [16 * GIB]}


def test_no_splash_cli_and_no_models(plugin, monkeypatch, tmp_path):
    monkeypatch.setenv("SPLASH_BIN", str(tmp_path / "missing"))
    with client(plugin) as c:
        r = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []})
        assert r.status_code == 503 and "./setup.sh" in r.json()["detail"]
        os.remove(plugin.models_path_for_test)
        assert c.get("/v1/models").json()["data"] == []
        facts = c.get("/plugin/status").json()["facts"]
    assert any(f["label"] == "Setup" for f in facts)


def test_a_broken_models_json(plugin):
    plugin.models_path_for_test.write_text(json.dumps({"models": [{"id": "x", "model": "m", "args": ["--host=0"]}]}))
    with client(plugin) as c:
        r = c.get("/v1/models")
        st = c.get("/plugin/status")
    assert r.status_code == 500 and "--host" in r.json()["detail"]
    assert st.status_code == 200 and any(f["label"] == "models.json" for f in st.json()["facts"])


def test_taken_over_after_the_plugin_restarted(plugin, monkeypatch):
    with client(plugin) as c:
        c.post("/plugin/load", json={"model": "splash-a"})
    pid = plugin.SPLASH_SERVER.pid
    monkeypatch.setattr(plugin, "SPLASH_SERVER", plugin.Splash())          # the plugin restarted
    with client(plugin) as c:
        assert plugin.SPLASH_SERVER.pid == pid and plugin.SPLASH_SERVER.current["id"] == "splash-a"
        echo = c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []}).json()
        assert plugin.SPLASH_SERVER.pid == pid and echo["served"] == "org/A-GGUF:Q4"   # no new start


def test_setup_fetch_starts_and_stops_splash_once(plugin, fake_bin, tmp_path, monkeypatch):
    from splash_plugin import setup_tool
    monkeypatch.setenv("FAKE_SPLASH_DELAY", "1")
    code = setup_tool.fetch(plugin.models_path_for_test, "splash-a", str(fake_bin), plugin.INTERNAL_PORT,
                            timeout_s=20, log_path=tmp_path / "fetch.log")
    assert code == 0
    assert setup_tool.fetch(plugin.models_path_for_test, "nope", str(fake_bin), plugin.INTERNAL_PORT) == 2


def test_a_proxy_setting_doesnt_reach_the_local_calls(plugin, monkeypatch):
    # a Mac set to a proxy (a company network): calls to Splash on 127.0.0.1 must not go through it
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(k, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    with client(plugin) as c:
        assert c.post("/v1/chat/completions", json={"model": "splash-a", "messages": []}).status_code == 200
