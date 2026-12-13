"""This plugin's answers against ai-serve's own rules for plugin answers (ai-serve docs/contracts/plugins.md): the
gateway's checks (backend/plugins/contracts.py) must read every catalog entry, the status and the install list
completely -- so a change here can't silently break the gateway, released or not.

The rules come from a checkout of ai-serve: AI_SERVE_CORE (the CI checks it out), else ../ai-serve-ui or ../ai-serve
next to this plugin, or the repository this plugin is bundled in. Without one the test is skipped."""
import importlib.util
import json
import os
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

HERE = pathlib.Path(__file__).resolve().parent.parent


def _core():
    for c in (os.environ.get("AI_SERVE_CORE"), HERE.parent / "ai-serve-ui", HERE.parent / "ai-serve", HERE.parent.parent):
        if c and (pathlib.Path(c) / "backend" / "plugins" / "contracts.py").is_file():
            return pathlib.Path(c)
    return None


CORE = _core()
pytestmark = pytest.mark.skipif(CORE is None, reason="no ai-serve checkout (AI_SERVE_CORE) to take the rules from")


def _contracts():
    spec = importlib.util.spec_from_file_location("ai_serve_plugin_contracts", CORE / "backend" / "plugins" / "contracts.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod             # dataclasses look their module up while it loads
    spec.loader.exec_module(mod)
    return mod


MANIFEST = json.loads((HERE / "llama-serve.service.json").read_text())


def test_manifest_is_accepted():
    C = _contracts()
    provides = C.parse_provides(MANIFEST["provides"])
    assert provides["llm"].endpoints["openai"] == "/v1" and provides["llm"].gpu == "shared"
    assert len(MANIFEST["description"]) <= 300


@pytest.mark.parametrize("loaded", [False, True])
def test_catalog_and_status_are_read_completely(plugin, loaded):
    C = _contracts()
    with TestClient(plugin.app, client=("127.0.0.1", 50000)) as client:
        if loaded:
            client.post("/plugin/load", json={"model": "splash-a"})
        raw = client.get(MANIFEST["provides"]["llm"]["openai"] + "/models").json()
        status = client.get(MANIFEST["provides"]["llm"]["status"]).json()
    entries, errors = C.normalize_catalog("llm", MANIFEST["id"], raw)
    assert not errors, errors
    assert [e["id"] for e in entries] == ["splash-a", "splash-b"]
    assert entries[0]["kind"] == "chat" and entries[0].get("vision") is True and "a" in entries[0].get("aliases", [])
    st = C.normalize_status(status)
    assert st["busy"] is False
    assert [w["id"] for w in st["workers"]] == (["splash-a"] if loaded else [])


def test_suggested_models_are_read_completely(tmp_path):
    from splash_plugin import rules
    C = _contracts()
    entries, errors = C.normalize_catalog("llm", MANIFEST["id"], rules.catalog(rules.parse_models(
        {"models": rules.suggest(128)})))
    assert not errors and len(entries) == 5
