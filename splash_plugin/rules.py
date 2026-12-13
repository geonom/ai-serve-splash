"""Rules without I/O for the Splash plugin: the model list (models.json), the catalog ai-serve reads, which model a
request means, the command line `splash serve` gets, and what a request looks like on its way to Splash. Tests:
tests/test_rules.py.

Splash (github.com/incoai/splash, Apache-2.0) serves one model per server process; this plugin keeps at most one and
swaps it when another model is asked for (app.py)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# Fields only ai-serve's gateway reads; Splash never sees them.
GATEWAY_FIELDS = ("keep_alive", "ctx_size", "gpu_id", "parallel", "mtp", "device", "lora")

# Options the plugin sets itself, or that would open the server beyond this computer: never from models.json.
FORBIDDEN_ARGS = ("--host", "--port", "--api-key")

ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
MAX_MODELS = 50
MAX_ARGS = 40

# The models Splash itself suggests, best first: install/suggested-models.tsv in github.com/incoai/splash, release
# 1.8.1 (2026-12-12). (model id for `splash serve --model`, name, the smallest Mac memory in GB the variant is meant
# for, its download in GB with vision projector and draft, a few words.) Splash's app offers per name the variant with
# the most memory the Mac has; suggest() does the same.
SUGGESTED: Tuple[Tuple[str, str, int, int, str], ...] = (
    ("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M", "Qwen4-35B-A3B", 24, 37, "Newest, 1M-token context"),
    ("mlx-community/Qwen4-35B-A3B-4bit", "Qwen4-35B-A3B", 24, 33, "Newest, 1M-token context"),
    ("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M", "Qwen3.6-35B-A3B", 36, 24, "Fast all-rounder"),
    ("mlx-community/Qwen3.6-35B-A3B-4bit", "Qwen3.6-35B-A3B", 36, 21, "Fast all-rounder"),
    ("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL", "Qwen3.6-35B-A3B", 24, 14, "Fast all-rounder"),
    ("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "Qwen3.8-27B", 36, 21, "Strongest at this size, slower"),
    ("mlx-community/Qwen3.8-27B-4bit", "Qwen3.8-27B", 36, 20, "Strongest at this size, slower"),
    ("unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS", "Qwen3.8-27B", 24, 16, "Strongest at this size, slower"),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S", "Qwen3.8-Flash-Next", 96, 86, "Most capable"),
    ("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0", "Qwen3.8-Flash-Next", 64, 69, "Most capable"),
    ("mlx-community/Qwen3.8-Flash-Next-4bit", "Qwen3.8-Flash-Next", 96, 113, "Most capable"),
    ("unsloth/flint-GGUF:UD-Q4_K_XL", "Flint", 48, 26, "Text only"),
)


class BadModels(ValueError):
    """models.json can't be used (the message says why)."""


def _quant(model: str) -> str:
    """'unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M' -> 'UD-Q4_K_M'; 'mlx-community/Qwen4-35B-A3B-4bit' -> 'mlx-4bit'."""
    if ":" in model:
        return model.rsplit(":", 1)[1]
    tail = model.rsplit("/", 1)[-1]
    return "mlx-" + tail.rsplit("-", 1)[-1] if model.startswith("mlx-community/") else tail


def suggest(ram_gb: Optional[float]) -> List[Dict[str, Any]]:
    """models.json's entries for a Mac with this much memory: per name the variant meant for the most memory the Mac
    has, GGUF before MLX at the same memory (Splash's own order). Unknown memory: the 24 GB variants."""
    ram = ram_gb if isinstance(ram_gb, (int, float)) and ram_gb > 0 else 24
    best: Dict[str, Tuple[str, str, int, int, str]] = {}
    for row in SUGGESTED:
        model, name, mem, _size, _about = row
        if mem > ram:
            continue
        have = best.get(name)
        if have is None or mem > have[2]:
            best[name] = row
    out = []
    for model, name, mem, size, about in SUGGESTED:          # keep Splash's order (best first)
        if best.get(name, (None,))[0] != model:
            continue
        out.append({"id": f"splash-{name.lower()}", "model": model,
                    "label": f"{name} {_quant(model)} (Splash)", "about": about, "download_gb": size,
                    "vision": name != "Flint"})
    return out


def parse_models(raw: Any) -> List[Dict[str, Any]]:
    """models.json -> its entries, checked. Raises BadModels naming the first problem (the whole list is refused:
    a half-read list would make models vanish silently)."""
    entries = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise BadModels("models.json: {\"models\": [ ... ]} expected")
    if len(entries) > MAX_MODELS:
        raise BadModels(f"models.json: at most {MAX_MODELS} models")
    out: List[Dict[str, Any]] = []
    names: Dict[str, str] = {}
    for i, e in enumerate(entries):
        where = f"models.json, entry {i + 1}"
        if not isinstance(e, dict):
            raise BadModels(f"{where}: an object expected")
        mid = e.get("id")
        if not isinstance(mid, str) or not ID_RE.match(mid):
            raise BadModels(f"{where}: id: letters, digits, '.', '_', '-' (no '/'), at most 80")
        model = e.get("model")
        if not isinstance(model, str) or not model.strip() or len(model) > 300 or model.startswith("-"):
            raise BadModels(f"{where}: model: what `splash serve --model` takes, e.g. "
                            "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M")
        aliases = e.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) and ID_RE.match(a) for a in aliases):
            raise BadModels(f"{where}: aliases: a list of names like the id")
        args = e.get("args") or []
        if not isinstance(args, list) or len(args) > MAX_ARGS or not all(isinstance(a, str) for a in args):
            raise BadModels(f"{where}: args: a list of strings for `splash serve`")
        for a in args:
            if a.split("=", 1)[0] in FORBIDDEN_ARGS:
                raise BadModels(f"{where}: args: {a.split('=', 1)[0]} is set by the plugin (Splash stays on "
                                "127.0.0.1 behind it)")
        for n in [mid] + aliases:
            if n.lower() in names:
                raise BadModels(f"{where}: the name {n!r} is taken by {names[n.lower()]!r}")
            names[n.lower()] = mid
        ctx = e.get("context_length")
        mem = e.get("memory_gb")
        out.append({
            "id": mid, "model": model.strip(), "label": str(e.get("label") or mid)[:120], "aliases": aliases,
            "context_length": ctx if type(ctx) is int and ctx > 0 else None,
            "thinking": e.get("thinking") if isinstance(e.get("thinking"), bool) else None,
            "vision": e.get("vision") if isinstance(e.get("vision"), bool) else None,
            "args": list(args),
            "memory_gb": mem if isinstance(mem, (int, float)) and not isinstance(mem, bool) and 0 < mem <= 1024
            else None,
        })
    return out


def catalog(models: List[Dict[str, Any]]) -> Dict[str, Any]:
    """GET /v1/models, ai-serve's catalog -- without starting Splash."""
    rows = []
    for m in models:
        row = {"id": m["id"], "object": "model", "owned_by": "splash", "kind": "chat", "label": m["label"]}
        for k in ("context_length", "thinking", "vision"):
            if m[k] is not None:
                row[k] = m[k]
        if m["aliases"]:
            row["aliases"] = m["aliases"]
        rows.append(row)
    return {"object": "list", "data": rows}


def pick(models: List[Dict[str, Any]], name: Optional[str], current: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The model a request means: by id, alias or Splash's own model id (case-insensitive). No name: the one running,
    else the first. None = not one of ours."""
    if not models:
        return None
    if not name:
        return next((m for m in models if m["id"] == current), models[0])
    want = name.strip().lower()
    for m in models:
        if want in [n.lower() for n in [m["id"], m["model"]] + m["aliases"]]:
            return m
    return None


def same(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]]) -> bool:
    """Does a server started for `a` serve `b` as it is configured now (a changed model or args = restart)?"""
    return bool(a and b and a["id"] == b["id"] and a["model"] == b["model"] and a["args"] == b["args"]
                and a.get("memory_gb") == b.get("memory_gb"))


def command(exe: str, m: Dict[str, Any], port: int) -> List[str]:
    """`splash serve` for one model on loopback, never with a key (the plugin is the only client). With memory_gb,
    Splash's Metal budget is capped to it (`--max-memory`; without it Splash takes up to 9/10 of the Mac's memory),
    unless args name their own."""
    args = list(m["args"])
    if m.get("memory_gb") and not any(a.split("=", 1)[0] == "--max-memory" for a in args):
        args += ["--max-memory", f"{max(1, int(m['memory_gb']))}G"]
    return [exe, "serve", "--model", m["model"], "--host", "127.0.0.1", "--port", str(port)] + args


def _thinking_said(path: str, body: Dict[str, Any]) -> bool:
    kw = body.get("chat_template_kwargs")
    if isinstance(kw, dict) and "enable_thinking" in kw:
        return True
    if "enable_thinking" in body or body.get("reasoning_effort") is not None:
        return True
    if path.endswith("responses") and isinstance(body.get("reasoning"), dict) \
            and body["reasoning"].get("effort") is not None:
        return True
    if path.endswith("messages") and isinstance(body.get("thinking"), dict):
        return True
    return False


def upstream_payload(path: str, body: Dict[str, Any], m: Dict[str, Any]) -> Dict[str, Any]:
    """A request on its way to Splash: Splash's own model id, the gateway's fields out, and thinking off unless the
    caller asked for it (ai-serve's rule for every model it serves: the gateway sends nothing about thinking to
    plugin models, and Qwen's templates think by default). `thinking: true|false` (ai-serve's own switch) becomes
    chat_template_kwargs.enable_thinking, which Splash reads on Chat, Responses and Messages."""
    out = {k: v for k, v in body.items() if k not in GATEWAY_FIELDS}
    out["model"] = m["model"]
    if path in ("chat/completions", "responses", "messages"):
        flag = out.pop("thinking") if isinstance(out.get("thinking"), bool) else None
        if not _thinking_said(path, out):
            kw = dict(out.get("chat_template_kwargs") or {}) if isinstance(out.get("chat_template_kwargs"), dict) \
                else {}
            kw["enable_thinking"] = bool(flag)
            out["chat_template_kwargs"] = kw
    return out


SHORT_MEMORY = "not enough free memory"


def start_failure(tail: str, code: Optional[int]) -> Tuple[str, bool]:
    """Splash ended while starting: (one line for the client, was it short of memory?). Splash's output (its memory
    plan alone runs to a dozen lines) stays in /plugin/logs: a client shows this text, and a gateway that retries may
    hand it to the model."""
    lines = [ln.strip() for ln in (tail or "").splitlines() if ln.strip() and not ln.startswith("=== ")]
    if any(SHORT_MEMORY in ln for ln in lines):
        return ("Splash couldn't start: not enough free memory -- other programs hold it; close some (Activity "
                "Monitor, sorted by memory) and try again", True)
    last = next((ln for ln in reversed(lines) if "error" in ln.lower()), lines[-1] if lines else "")
    last = (last[:200] + "...") if len(last) > 200 else last
    return (f"Splash stopped while starting (code {code})" + (f": {last}" if last else "")
            + "; its output: /plugin/logs", False)


GIB = 1024 ** 3
MIN_LEARNED = GIB            # a drop smaller than this isn't a model's start (something else freed memory meanwhile)
LEARN_KEEP = 3


def _gb(b: float) -> str:
    return f"{b / GIB:.1f} GB"


def memory_short(available: int, need: Optional[int]) -> Optional[str]:
    """One line when the Mac clearly hasn't the memory a model needs (`need`: the least it can start with -- see
    least_need), else None. Close calls are left to Splash, which plans its own memory."""
    if not need or available >= need:
        return None
    return (f"Splash couldn't start: it needs about {_gb(need)} free, {_gb(available)} are -- other programs hold the "
            "rest; close some (Activity Monitor, sorted by memory) and try again")


def learn_need(seen: List[int], measured: int) -> List[int]:
    """The memory a start took (free before minus free once ready), the last LEARN_KEEP kept."""
    if measured < MIN_LEARNED:
        return list(seen)
    return (list(seen) + [int(measured)])[-LEARN_KEEP:]


def need_of(seen: List[int]) -> Optional[int]:
    return max(seen) if seen else None


RESERVE = 2 * GIB             # what Splash wants left for macOS when it starts
EXPERT_FLOOR_GB = 4           # less memory for streamed experts made answers 30 %+ slower on the test Mac
BASE_SHARE = 0.3              # of a full start, the part outside the routed experts (test Mac: 4.1-4.7 of 14 GB)
_MOE = re.compile(r"-A\d+(?:\.\d+)?B\b", re.IGNORECASE)   # Qwen3.6-35B-A3B: 3B active of 35B -- routed experts


_REQUIRED = re.compile(r"^minimum required:\s*(\d+)\s*bytes", re.MULTILINE)


def required_of(log: str) -> Optional[int]:
    """Splash's own figure for a start, from the memory plan it prints when a start fails ("minimum required:
    15289017344 bytes (14580.75 MiB)", runtime/engine/MemoryPlan.cpp); only from the last start in the log (its
    lines follow the plugin's "=== " line), or None."""
    last = (log or "").rsplit("\n=== ", 1)[-1]
    found = _REQUIRED.findall(last)
    n = int(found[-1]) if found else 0
    return n if n >= MIN_LEARNED else None


def is_moe(model: str) -> bool:
    return bool(_MOE.search(model or ""))


def base_estimate(need: Optional[int], learned: Optional[int]) -> Optional[int]:
    """The part of a start outside the routed experts: what was learned, but never under BASE_SHARE of the need --
    a start while macOS compressed other programs' memory measured too little (test Mac: 1.5 GiB beside 3.9 and
    4.2)."""
    share = int(need * BASE_SHARE) if need else 0
    return max(learned or 0, share) or None


def streams(m: Dict[str, Any]) -> bool:
    """Can the plugin start this model with streamed experts? (routed experts, and the owner set no value)"""
    return is_moe(m.get("model", "")) and "--expert-memory" not in [a.split("=", 1)[0] for a in m.get("args", [])]


def least_need(m: Dict[str, Any], need: Optional[int], base: Optional[int]) -> Optional[int]:
    """The least free memory this model starts with: with streamed experts the part besides them, 4 GB for them and
    Splash's reserve (test Mac: 3.8 + 4 + 2 = 9.8 GB, where a full start needs 15); otherwise the whole need."""
    if not need or not streams(m):
        return need
    return min(need, (base_estimate(need, base) or 0) + EXPERT_FLOOR_GB * GIB + RESERVE)


def expert_budget(m: Dict[str, Any], available: int, need: Optional[int], base: Optional[int]) -> Optional[int]:
    """GB for `--expert-memory` when a full start likely won't fit (less free than it took plus Splash's reserve):
    Splash then streams the routed experts from their files instead of holding them all -- a bit slower, but it
    starts (test Mac 2026-12-13: 8G -1.7 GB at -6 % answer speed, 6G -3.4 GB at -15 %, 4G -5.9 GB at -30 %).
    None: it fits, nothing is known, the model has no routed experts, the owner set it, or it would be under 4 GB."""
    if not need or not streams(m):
        return None
    if available >= need + RESERVE:
        return None
    rest = base_estimate(need, base) or 0
    gb = int((available - RESERVE - rest) // GIB)
    return gb if gb >= EXPERT_FLOOR_GB else None


_CAPPED = re.compile(r"exceed the most it can set[^\n]*", re.IGNORECASE)


def memory_cap_note(log: str) -> Optional[str]:
    """Splash's line when it lowered --max-memory (memory_gb) to the most this Mac allows."""
    m = _CAPPED.search(log or "")
    return f"Splash capped memory_gb: {m.group(0)[:160]}" if m else None


def state_of(alive: bool, ready: bool, starting: bool) -> str:
    if starting:
        return "loading"
    if alive and ready:
        return "ready"
    return "loading" if alive else "stopped"
