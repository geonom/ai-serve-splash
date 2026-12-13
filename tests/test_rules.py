"""rules.py and setup_tool.py's pure parts: the model list, the catalog, which model a request means, the command
line and the request on its way to Splash."""
import json

import pytest

from splash_plugin import rules
from splash_plugin import setup_tool as T

A = {"id": "splash-a", "model": "org/A-GGUF:Q4"}


def test_suggestions_by_the_macs_memory():
    s24 = {e["id"]: e["model"] for e in rules.suggest(24)}
    assert s24 == {"splash-qwen4-35b-a3b": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                   "splash-qwen3.6-35b-a3b": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL",
                   "splash-qwen3.8-27b": "unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS"}
    s36 = {e["id"]: e["model"] for e in rules.suggest(36)}
    assert s36["splash-qwen3.6-35b-a3b"].endswith(":UD-Q4_K_M") and s36["splash-qwen3.8-27b"].endswith(":UD-Q4_K_M")
    assert "splash-flint" not in s36 and rules.suggest(48)[-1]["vision"] is False
    assert rules.suggest(16) == []
    assert rules.suggest(None) == rules.suggest(24)
    rules.parse_models({"models": rules.suggest(128)})                       # what setup writes is accepted


def test_setup_writes_models_only_once(tmp_path):
    f = tmp_path / "models.json"
    assert T.write_models(f, 24) and [m["id"] for m in json.loads(f.read_text())["models"]][0] == "splash-qwen4-35b-a3b"
    f.write_text('{"models": []}')
    assert not T.write_models(f, 64) and f.read_text() == '{"models": []}'


@pytest.mark.parametrize("brand,ok", [("Apple M3 Pro", True), ("Apple M5", True), ("Apple M2 Max", False),
                                      ("Apple M1", False), ("Intel(R) Core(TM) i7", None), ("", None)])
def test_chip(brand, ok):
    assert T.chip_ok(brand) is ok


@pytest.mark.parametrize("entry,why", [
    ({"id": "org/x", "model": "m"}, "id"),
    ({"id": "x", "model": ""}, "model"),
    ({"id": "x", "model": "--port"}, "model"),
    ({"id": "x", "model": "m", "args": ["--host", "0.0.0.0"]}, "--host"),
    ({"id": "x", "model": "m", "args": ["--port=9"]}, "--port"),
    ({"id": "x", "model": "m", "args": ["--api-key", "k"]}, "--api-key"),
    ({"id": "x", "model": "m", "args": "--language-only"}, "args"),
    ({"id": "x", "model": "m", "aliases": ["a/b"]}, "aliases"),
])
def test_bad_entries(entry, why):
    with pytest.raises(rules.BadModels, match=why.replace("-", r"\-")):
        rules.parse_models({"models": [entry]})


def test_names_are_unique():
    with pytest.raises(rules.BadModels, match="taken"):
        rules.parse_models({"models": [{"id": "x", "model": "m"}, {"id": "y", "model": "n", "aliases": ["X"]}]})
    with pytest.raises(rules.BadModels):
        rules.parse_models([1])
    with pytest.raises(rules.BadModels):
        rules.parse_models({"models": {}})


def test_catalog_and_pick():
    ms = rules.parse_models({"models": [A, {"id": "splash-b", "model": "org/B", "aliases": ["bee"],
                                            "context_length": 8192, "thinking": True}]})
    cat = rules.catalog(ms)["data"]
    assert cat[1] == {"id": "splash-b", "object": "model", "owned_by": "splash", "kind": "chat", "label": "splash-b",
                      "context_length": 8192, "thinking": True, "aliases": ["bee"]}
    assert rules.pick(ms, "BEE")["id"] == "splash-b" and rules.pick(ms, "org/A-GGUF:Q4")["id"] == "splash-a"
    assert rules.pick(ms, None)["id"] == "splash-a" and rules.pick(ms, None, current="splash-b")["id"] == "splash-b"
    assert rules.pick(ms, "other") is None and rules.pick([], "x") is None


def test_command_and_same():
    [m] = rules.parse_models({"models": [{**A, "args": ["--max-context", "100K"]}]})
    assert rules.command("/b/splash", m, 8096) == ["/b/splash", "serve", "--model", "org/A-GGUF:Q4", "--host",
                                                   "127.0.0.1", "--port", "8096", "--max-context", "100K"]
    assert rules.same(m, dict(m)) and not rules.same(m, {**m, "args": []}) and not rules.same(None, m)


def test_memory_gb_caps_splash_too():
    """What the plugin asks ai-serve for is what Splash may take (`--max-memory`, docs/server.md "Memory and context");
    an own --max-memory in args wins."""
    [m] = rules.parse_models({"models": [{**A, "memory_gb": 18.7}]})
    assert rules.command("/b/splash", m, 8096)[-2:] == ["--max-memory", "18G"]
    [m] = rules.parse_models({"models": [{**A, "memory_gb": 18, "args": ["--max-memory", "16G"]}]})
    assert rules.command("/b/splash", m, 8096).count("--max-memory") == 1
    [m] = rules.parse_models({"models": [{**A, "memory_gb": 18, "args": ["--max-memory=16G"]}]})
    assert "--max-memory" not in rules.command("/b/splash", m, 8096)
    assert not rules.same(m, {**m, "memory_gb": 12})


@pytest.mark.parametrize("path,body,want", [
    ("chat/completions", {}, {"enable_thinking": False}),
    ("chat/completions", {"thinking": False}, {"enable_thinking": False}),
    ("chat/completions", {"thinking": True, "chat_template_kwargs": {"x": 1}}, {"x": 1, "enable_thinking": True}),
    ("chat/completions", {"enable_thinking": True}, None),
    ("responses", {"reasoning": {"effort": "low"}}, None),
    ("responses", {}, {"enable_thinking": False}),
    ("messages", {"thinking": {"type": "enabled", "budget_tokens": 100}}, None),
    ("messages", {}, {"enable_thinking": False}),
    ("completions", {}, None),
])
def test_payload_thinking(path, body, want):
    [m] = rules.parse_models({"models": [A]})
    out = rules.upstream_payload(path, {"model": "splash-a", "keep_alive": 1, "gpu_id": 0, **body}, m)
    assert out["model"] == "org/A-GGUF:Q4" and "keep_alive" not in out and "gpu_id" not in out
    assert out.get("chat_template_kwargs") == want
    if path != "messages":
        assert "thinking" not in out or isinstance(out["thinking"], dict)


def test_start_failure_is_one_line():
    plan = "\n".join(f"memory plan line {i}" for i in range(12))
    d, short = rules.start_failure(f"=== 2026 splash serve\n{plan}\nerror: not enough free memory to start (x)", 1)
    assert short and "close some" in d and "\n" not in d and "plan" not in d
    d, short = rules.start_failure(f"{plan}\nerror: no such model X\n  at load\n", 7)
    assert not short and d == "Splash stopped while starting (code 7): error: no such model X; its output: /plugin/logs"
    assert rules.start_failure("", None)[0] == "Splash stopped while starting (code None); its output: /plugin/logs"
    assert len(rules.start_failure("error " + "x" * 900, 1)[0]) < 300


GIB = 1024 ** 3


def test_a_clear_shortage_is_refused_before_loading():
    """Splash finds out it is short of memory only after loading the model (35-50 s, test Mac 2026-12-13). With a
    need known -- learned from an earlier start, or memory_gb -- a clear shortage is told at once."""
    assert rules.memory_short(available=20 * GIB, need=15 * GIB) is None
    assert rules.memory_short(available=10 * GIB, need=None) is None              # nothing known: Splash decides
    msg = rules.memory_short(available=12 * GIB, need=15 * GIB)
    assert "15.0 GB" in msg and "12.0 GB" in msg and "close" in msg and "\n" not in msg


def test_the_need_is_learned_from_starts():
    assert rules.learn_need([], 15 * GIB) == [15 * GIB]
    got = rules.learn_need([14 * GIB, 15 * GIB, 16 * GIB], 15 * GIB)
    assert got == [15 * GIB, 16 * GIB, 15 * GIB]                                   # the last three
    assert rules.need_of(got) == 16 * GIB and rules.need_of([]) is None
    assert rules.learn_need([15 * GIB], 200 * 1024 ** 2) == [15 * GIB]           # too small to be a start: ignored


def test_splash_capping_memory_gb_is_noticed():
    log = "planning ...\nwarning: --max-memory 18G would exceed the most it can set on this Mac; using 16.8G\nready"
    assert "capped" in rules.memory_cap_note(log) and "16.8G" in rules.memory_cap_note(log)
    assert rules.memory_cap_note("all fine") is None


def test_short_memory_streams_experts_instead_of_giving_up():
    """Test Mac 2026-12-13: --expert-memory 8G started with 1.7 GB less (6 % slower answers), 6G 3.4 GB less (15 %),
    4G 5.9 GB less (30 %); every refused start lacked 0.3-0.7 GB. Splash also wants 2 GB left for macOS."""
    moe = {"model": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL", "args": []}
    # 13 GB free, a full start took 14 GB, about 30 % of it outside the experts: 13 - 2 - 4.2 -> 6 GB for experts
    assert rules.expert_budget(moe, available=13 * GIB, need=14 * GIB, base=None) == 6
    assert rules.expert_budget(moe, available=13 * GIB, need=14 * GIB, base=6 * GIB) == 5      # learned base
    assert rules.expert_budget(moe, available=13 * GIB, need=14 * GIB, base=int(1.5 * GIB)) == 6   # never under 30 %
    assert rules.expert_budget(moe, available=17 * GIB, need=14 * GIB, base=None) is None      # enough: no squeeze
    assert rules.expert_budget(moe, available=9 * GIB, need=14 * GIB, base=None) is None       # under 4 GB: too slow
    assert rules.expert_budget(moe, available=13 * GIB, need=None, base=None) is None          # nothing known
    dense = {"model": "unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS", "args": []}
    assert rules.expert_budget(dense, available=13 * GIB, need=14 * GIB, base=None) is None    # no routed experts
    own = {**moe, "args": ["--expert-memory", "5G"]}
    assert rules.expert_budget(own, available=13 * GIB, need=14 * GIB, base=None) is None      # the owner's own wins


def test_splash_s_minimum_comes_from_the_last_start_only():
    plan = "minimum dynamic runtime: 1 bytes (0.00 MiB)\nminimum required: 15289017344 bytes (14580.75 MiB)\ndeficit: x"
    assert rules.required_of(f"=== a\n{plan}\nerror: not enough free memory") == 15289017344
    assert rules.required_of(f"=== a\n{plan}\n=== b\nerror: no such model") is None
    assert rules.required_of("minimum required: 12 bytes (0.00 MiB)") is None      # not a model's start


def test_the_base_is_never_under_its_share_of_the_need():
    G = rules.GIB
    assert rules.base_estimate(14 * G, int(1.5 * G)) == int(14 * G * 0.3)        # measured under memory pressure
    assert rules.base_estimate(14 * G, int(4.6 * G)) == int(4.6 * G)
    assert rules.base_estimate(None, None) is None


def test_the_least_need_with_streamed_experts():
    G = rules.GIB
    moe, dense = {"model": "org/X-35B-A3B"}, {"model": "org/Dense-12B"}
    assert rules.least_need(moe, 12 * G, int(3.8 * G)) == int(3.8 * G) + 6 * G      # base + 4 GB + 2 GB reserve
    assert rules.least_need(moe, 15 * G, int(3.8 * G)) == int(15 * G * 0.3) + 6 * G  # 30 % of 15 is more
    assert rules.least_need(dense, 15 * G, None) == 15 * G
    assert rules.least_need(dict(moe, args=["--expert-memory", "6G"]), 15 * G, None) == 15 * G
