"""Splash as an ai-serve `llm` plugin (ai-serve docs/plugins.md): this small server is what ai-serve starts and talks
to. It starts `splash serve` (github.com/incoai/splash, Apple Silicon) only when a request needs a model, keeps at most
one Splash server (Splash serves one model per server) and swaps it when another model is asked for -- after the
requests in flight have ended. It forwards the OpenAI and Anthropic APIs Splash speaks, and stops Splash on `release`
or after SPLASH_KEEP_ALIVE idle seconds, so the Mac's memory is free again.

Splash listens on 127.0.0.1:SPLASH_INTERNAL_PORT without a key; only this plugin talks to it. The models: models.json
(re-read for every request; setup.sh writes it). Rules without I/O: rules.py."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import psutil
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from splash_plugin import rules

HERE = Path(__file__).resolve().parent.parent
logger = logging.getLogger("splash-plugin")


def _num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


INTERNAL_PORT = int(_num("SPLASH_INTERNAL_PORT", 8096))
START_TIMEOUT_S = _num("SPLASH_START_TIMEOUT", 3600)       # the first start of a model downloads it
SWITCH_TIMEOUT_S = _num("SPLASH_SWITCH_TIMEOUT", 600)      # how long a swap waits for the requests in flight
MEMORY_RETRIES = int(_num("SPLASH_MEMORY_RETRIES", 2))      # more starts when Splash is short of memory
MEMORY_RETRY_PAUSE_S = _num("SPLASH_MEMORY_RETRY_PAUSE", 30)   # the longest a retry waits for memory to free
MEMORY_RISE = 512 * 1024 ** 2          # a retry only once this much more is free than when Splash gave up
MEMORY_WAIT_S = _num("SPLASH_MEMORY_WAIT", 20)                   # before a start: how long a shortage may clear
KEEP_ALIVE_S = _num("SPLASH_KEEP_ALIVE", 600)              # 0 = never stop for idleness
ASK_GATEWAY = os.environ.get("SPLASH_ASK_GATEWAY", "1") != "0"
GATEWAY = os.environ.get("AI_SERVE_URL", "http://127.0.0.1:8030").rstrip("/")
LOG = HERE / "logs" / "splash.log"
PIDFILE = HERE / "logs" / "splash.pid"
NEEDS = HERE / "logs" / "memory.json"      # what each model's starts took, learned (rules.learn_need)
MAX_LOG = 5 * 1024 * 1024
SPLASH = f"http://127.0.0.1:{INTERNAL_PORT}"
# Every call of this plugin goes to this computer (Splash, ai-serve): never through a proxy the Mac is set to
# (httpx otherwise reads macOS's system proxy settings, as urllib does)


def models_file() -> Path:
    return Path(os.environ.get("SPLASH_PLUGIN_MODELS") or HERE / "models.json")


def load_models() -> List[Dict[str, Any]]:
    f = models_file()
    try:
        raw = json.loads(f.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        raise HTTPException(status_code=500, detail=f"models.json can't be read: {e}")
    try:
        return rules.parse_models(raw)
    except rules.BadModels as e:
        raise HTTPException(status_code=500, detail=str(e))


def find_splash() -> Optional[str]:
    own = os.environ.get("SPLASH_BIN")
    if own:
        return own if os.path.isfile(own) and os.access(own, os.X_OK) else None
    path = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    return shutil.which("splash", path=path)


class StartFailed(HTTPException):
    """Splash ended while starting; short_memory = it said it hadn't enough free memory. That one answers 507 (no
    room, ai-serve's own code for it): the gateway doesn't try again at once -- a retry repeats a long start."""
    def __init__(self, detail: str, short_memory: bool, required: Optional[int] = None):
        super().__init__(status_code=507 if short_memory else 503, detail=detail)
        self.short_memory = short_memory
        self.required = required       # Splash's "minimum required" from its memory plan, when it printed one


def free_memory() -> int:
    return int(psutil.virtual_memory().available)


def load_needs() -> Dict[str, List[int]]:
    try:
        raw = json.loads(NEEDS.read_text(encoding="utf-8"))
        return {k: [int(x) for x in v] for k, v in raw.items() if isinstance(v, list)}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def need_for(m: Dict[str, Any]) -> Optional[int]:
    """What a full start of this model needs free: what its full starts took, else what Splash said a refused full
    start needed at least, else unknown. Not memory_gb: that is the most Splash may take (--max-memory) -- as the
    need it made every start on a 24 GB Mac stream the experts, so the real need was never learned."""
    needs = load_needs()
    return rules.need_of(needs.get(m["id"], [])) or rules.need_of(needs.get(m["id"] + "#required", []))


def base_for(m: Dict[str, Any]) -> Optional[int]:
    """What a start with streamed experts took besides them (learned), or None."""
    return rules.need_of(load_needs().get(m["id"] + "#base", []))


def note_need(m: Dict[str, Any], measured: int, experts_gb: Optional[int] = None, required: bool = False) -> None:
    """A start took `measured`: a full one teaches the need, one with --expert-memory the part besides the experts;
    `required`: Splash's own minimum for a full start it refused."""
    needs = load_needs()
    if required:
        needs[m["id"] + "#required"] = rules.learn_need([], measured)
    elif experts_gb:
        key = m["id"] + "#base"
        needs[key] = rules.learn_need(needs.get(key, []), measured - experts_gb * 1024 ** 3)
    else:
        needs[m["id"]] = rules.learn_need(needs.get(m["id"], []), measured)
    try:
        NEEDS.parent.mkdir(exist_ok=True)
        NEEDS.write_text(json.dumps(needs), encoding="utf-8")
    except OSError as e:
        logger.warning(f"memory needs not saved: {e}")


async def wait_for_memory(need: Optional[int], seconds: float) -> Optional[str]:
    """None once enough is free (at once when the need isn't known), else the one line saying it isn't."""
    deadline = time.monotonic() + seconds
    while True:
        short = rules.memory_short(free_memory(), need)
        if short is None or time.monotonic() >= deadline:
            return short
        await asyncio.sleep(2.0)


class Splash:
    """The one Splash server: started here (or, after this plugin restarted, the one it started before -- by the pid
    it noted, never by name), swapped, stopped."""

    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.pid: Optional[int] = None
        self.current: Optional[Dict[str, Any]] = None     # the model it serves (as configured when it started)
        self.pending: Optional[Dict[str, Any]] = None     # the model being started
        self.changing = False
        self.inflight = 0
        self.last_used = time.time()
        self.error: Optional[str] = None
        self.cond = asyncio.Condition()
        self.idle_task: Optional[asyncio.Task] = None
        self.experts: Optional[int] = None      # GB for streamed experts the running Splash was started with

    # ---- the process
    def alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        if not self.pid:
            return False
        try:
            return psutil.Process(self.pid).status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False

    @staticmethod
    async def ready_now() -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0, trust_env=False) as c:
                return (await c.get(f"{SPLASH}/ready")).status_code == 200
        except httpx.HTTPError:
            return False

    def adopt(self, models: List[Dict[str, Any]]) -> None:
        """A Splash this plugin started before it restarted: the pid file names it and the model; it is taken over
        only while that process still runs `serve` on our port."""
        try:
            rec = json.loads(PIDFILE.read_text(encoding="utf-8"))
            p = psutil.Process(int(rec["pid"]))
            cmd = p.cmdline()
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            return
        if "serve" not in cmd or str(INTERNAL_PORT) not in cmd or rec.get("model") not in cmd:
            return
        started = {"id": str(rec.get("id") or "splash"), "model": rec.get("model"), "args": rec.get("args") or [],
                   "label": str(rec.get("id") or "splash"), "aliases": [], "memory_gb": rec.get("memory_gb")}
        listed = next((x for x in models if x["id"] == started["id"]), None)
        self.pid = p.pid
        # as listed now if the list still says the same; else as started (a request for the listed one swaps it)
        self.current = listed if rules.same(listed, started) else started
        logger.info(f"took over Splash (pid {self.pid}) serving {rec.get('model')}")

    def _spawn(self, m: Dict[str, Any], extra: Optional[List[str]] = None) -> None:
        exe = find_splash()
        if not exe:
            raise HTTPException(status_code=503, detail="The Splash CLI isn't installed: run ./setup.sh (it installs "
                                                        "it with Homebrew), or set SPLASH_BIN")
        env = {k: v for k, v in os.environ.items() if k not in ("SPLASH_API_KEY", "SPLASH_PORT", "PORT")}
        LOG.parent.mkdir(exist_ok=True)
        try:
            if LOG.stat().st_size > MAX_LOG:
                LOG.replace(LOG.with_suffix(".log.1"))
        except OSError:
            pass
        cmd = rules.command(exe, {**m, "args": list(m["args"]) + list(extra or [])}, INTERNAL_PORT)
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
            log.flush()
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             env=env, cwd=str(HERE), start_new_session=True)
            except OSError as e:
                raise HTTPException(status_code=503, detail=f"Splash didn't start: {e}")
        self.pid = self.proc.pid
        PIDFILE.write_text(json.dumps({"pid": self.pid, "id": m["id"], "model": m["model"], "args": m["args"],
                                       "memory_gb": m.get("memory_gb"), "extra": list(extra or [])}),
                           encoding="utf-8")
        logger.info(f"started Splash (pid {self.pid}) for {m['model']} on 127.0.0.1:{INTERNAL_PORT}")

    async def _wait_ready(self) -> None:
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if not self.alive():
                code = self.proc.returncode if self.proc is not None else None
                tail = log_tail(40)
                logger.warning(f"Splash stopped while starting (code {code}); its last lines:\n{tail}")
                detail, short = rules.start_failure(tail, code)
                raise StartFailed(detail, short, rules.required_of(log_tail(120)) if short else None)
            if await self.ready_now():
                return
            await asyncio.sleep(1.0)
        logger.warning(f"Splash wasn't ready after {int(START_TIMEOUT_S)} s; its last lines:\n{log_tail(40)}")
        raise HTTPException(status_code=504, detail=f"Splash wasn't ready after {int(START_TIMEOUT_S)} s (the first "
                                                    "start of a model downloads it); its output: /plugin/logs")

    async def _kill(self) -> None:
        """Ends the Splash server and what it started (its own session: started with start_new_session)."""
        pid, proc = self.pid, self.proc
        self.pid = self.proc = None
        self.experts = None
        if not pid:
            return
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 5)):
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, sig)
                else:
                    os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                if proc is not None:
                    await asyncio.to_thread(proc.wait, wait)
                else:
                    await asyncio.to_thread(psutil.Process(pid).wait, wait)
                break
            except (subprocess.TimeoutExpired, psutil.TimeoutExpired):
                logger.warning(f"Splash (pid {pid}) still runs after {wait} s")
            except psutil.NoSuchProcess:
                break
        try:
            PIDFILE.unlink()
        except OSError:
            pass
        logger.info(f"stopped Splash (pid {pid})")

    # ---- ai-serve's GPU manager (only for a model whose models.json entry names memory_gb)
    async def _reserve(self, m: Dict[str, Any]) -> Optional[str]:
        if not ASK_GATEWAY or not m.get("memory_gb"):
            return None
        try:
            async with httpx.AsyncClient(timeout=120.0, trust_env=False) as c:
                r = await c.post(f"{GATEWAY}/api/coordination/gpu-preflight", json={
                    "purpose": f"splash {m['id']}"[:80], "gpu": 0, "need_mb": int(m["memory_gb"] * 1024),
                    "plugin": "splash"})
                d = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise HTTPException(status_code=503, detail=f"ai-serve (which hands out the memory) isn't reachable at "
                                                        f"{GATEWAY}: {e}")
        if r.status_code != 200 or not d.get("granted"):
            raise HTTPException(status_code=409, detail=f"Not enough free memory for {m['id']} now: "
                                                        f"{d.get('detail') or d.get('reason') or d}")
        return d.get("reservation_id")

    @staticmethod
    async def _settle(rid: Optional[str], pid: Optional[int]) -> None:
        if not rid:
            return
        try:
            async with httpx.AsyncClient(timeout=10.0, trust_env=False) as c:
                if pid:
                    await c.post(f"{GATEWAY}/api/coordination/reservations/{rid}/confirm", json={"pid": pid})
                else:
                    await c.delete(f"{GATEWAY}/api/coordination/reservations/{rid}")
        except httpx.HTTPError:
            pass

    # ---- requests
    async def acquire(self, m: Dict[str, Any]) -> None:
        """`m` loaded and counted as in use by one more request (call done() after). A swap waits for the requests
        in flight up to SWITCH_TIMEOUT_S, then answers 503."""
        deadline = time.monotonic() + SWITCH_TIMEOUT_S
        async with self.cond:
            while True:
                if self.changing:
                    await self._wait(1.0)
                elif self.alive() and rules.same(self.current, m):
                    self._begin()
                    return
                elif self.inflight > 0:
                    if time.monotonic() > deadline:
                        raise HTTPException(status_code=503, detail=(
                            f"Splash is busy with {self.current['id'] if self.current else 'a model'}; switching to "
                            f"{m['id']} gave up after {int(SWITCH_TIMEOUT_S)} s"))
                    await self._wait(1.0)
                else:
                    break
            self.changing, self.pending = True, m
        ok = False
        try:
            if self.alive():
                await self._kill()
            self.current = None
            need = need_for(m)
            # a full start likely won't fit: Splash streams the routed experts instead (rules.expert_budget)
            experts = rules.expert_budget(m, free_memory(), need, base_for(m))
            if experts is None:
                short = await wait_for_memory(rules.least_need(m, need, base_for(m)), MEMORY_WAIT_S)
                if short:                # clearly too little: say so now, not after loading the model for 40 s
                    raise StartFailed(short, True)
                experts = rules.expert_budget(m, free_memory(), need, base_for(m))   # memory may have freed
            for attempt in range(MEMORY_RETRIES + 1):
                free_before = free_memory()
                rid = await self._reserve(m)
                extra = ["--expert-memory", f"{experts}G"] if experts else []
                if experts:
                    logger.info(f"memory is short: starting {m['id']} with --expert-memory {experts}G")
                try:
                    self._spawn(m, extra)
                except HTTPException:
                    await self._settle(rid, None)
                    raise
                await self._settle(rid, self.pid)
                try:
                    await self._wait_ready()
                    note_need(m, free_before - free_memory(), experts)
                    self.experts = experts
                    break
                except StartFailed as e:
                    # short of memory: tried again only once more is free than when it gave up (a test Mac's later
                    # starts mostly worked once another program had let go) -- never after a fixed pause alone
                    if not e.short_memory or attempt == MEMORY_RETRIES:
                        raise
                    self.pid = self.proc = None
                    if experts is None and e.required and not need_for(m):
                        # nothing known before: Splash's own minimum for the full start it refused is the need now
                        note_need(m, e.required, required=True)
                        need = need_for(m)
                        logger.info(f"Splash said {m['id']} needs at least {e.required / 1024 ** 3:.1f} GiB")
                        short = rules.memory_short(free_memory(), rules.least_need(m, need, base_for(m)))
                        if short:
                            raise StartFailed(short, True)
                    smaller = rules.expert_budget(m, free_memory(), need, base_for(m))
                    if smaller is not None and (experts is None or smaller < experts):
                        experts = smaller          # less for the experts: tried again at once
                        continue
                    at_failure = free_memory()
                    if await wait_for_memory(at_failure + MEMORY_RISE, MEMORY_RETRY_PAUSE_S):
                        logger.info("Splash was short of memory and no more got free -- not trying again")
                        raise
                    logger.info(f"Splash was short of memory; more is free now, trying again "
                                f"({attempt + 1} of {MEMORY_RETRIES})")
            ok = True
        except HTTPException as e:
            self.error = str(e.detail)[:500]
            raise
        finally:
            if not ok and self.alive():
                await self._kill()
            async with self.cond:
                self.changing, self.pending = False, None
                if ok:
                    self.current, self.error = m, None
                    self._begin()
                self.cond.notify_all()

    async def _wait(self, s: float) -> None:
        try:
            await asyncio.wait_for(self.cond.wait(), s)
        except asyncio.TimeoutError:
            pass

    def _begin(self) -> None:
        self.inflight += 1
        self.last_used = time.time()

    async def done(self) -> None:
        async with self.cond:
            self.inflight = max(0, self.inflight - 1)
            self.last_used = time.time()
            self.cond.notify_all()

    async def release(self, worker: Optional[str] = None, force: bool = False) -> List[str]:
        async with self.cond:
            if not self.alive() and not self.changing:
                return []
            wid = (self.current or self.pending or {}).get("id") or "splash"
            if worker and worker.lower() != wid.lower():
                return []
            if (self.inflight > 0 or self.changing) and not force:
                raise HTTPException(status_code=409, detail="Splash is working; try again later or force")
            starting = self.changing
            if not starting:
                self.changing = True
        try:
            await self._kill()          # a start in progress then fails and cleans up after itself
        finally:
            if not starting:
                async with self.cond:
                    self.changing, self.current = False, None
                    self.cond.notify_all()
        return [wid]

    async def idle_loop(self) -> None:
        while True:
            await asyncio.sleep(15)
            if KEEP_ALIVE_S > 0 and self.alive() and not self.changing and self.inflight == 0 \
                    and time.time() - self.last_used > KEEP_ALIVE_S:
                logger.info(f"Splash idle for {int(KEEP_ALIVE_S)} s; stopping it")
                try:
                    await self.release()
                except HTTPException:
                    pass

    async def status(self, models: List[Dict[str, Any]]) -> Dict[str, Any]:
        alive = self.alive()
        ready = alive and not self.changing and await self.ready_now()
        state = rules.state_of(alive, ready, self.changing)
        busy = self.inflight > 0 or self.changing
        m = self.current or self.pending
        workers = [{"id": m["id"], "label": m.get("label") or m["id"], "pid": self.pid, "loaded": state == "ready",
                    "busy": busy, "gpu": 0}] if m and ((alive and self.pid) or self.changing) else []
        # while starting (also between the plugin's own retries, when no Splash runs): listed, not loaded
        facts = [{"label": "Splash", "value": {"stopped": "off", "loading": "loading", "ready": "ready"}[state]}]
        if m and state != "stopped":
            facts.append({"label": "Model", "value": m.get("label") or m["id"]})
        if state == "ready":
            facts.append({"label": "Requests", "value": str(self.inflight)})
        if self.experts and state == "ready":
            facts.append({"label": "Memory", "value": f"experts streamed from disk ({self.experts} GB for them): "
                                                      "memory was short, answers are somewhat slower"})
        if self.error and state == "stopped":
            facts.append({"label": "Last error", "value": self.error[:300]})
        capped = rules.memory_cap_note(log_tail(200)) if m and m.get("memory_gb") else None
        if capped:
            facts.append({"label": "Memory", "value": capped})
        if not find_splash():
            facts.append({"label": "Setup", "value": "Splash isn't installed yet: ./setup.sh"})
        elif not models:
            facts.append({"label": "Setup", "value": "no models listed yet: ./setup.sh writes models.json"})
        return {"busy": busy, "ready": state == "ready", "state": state, "workers": workers, "facts": facts}


def log_tail(n: int) -> str:
    try:
        with open(LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 256 * 1024))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-n:])


SPLASH_SERVER = Splash()


async def _lifespan(app):
    try:
        SPLASH_SERVER.adopt(load_models())
    except HTTPException:
        pass
    task = asyncio.create_task(SPLASH_SERVER.idle_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Splash plugin for ai-serve", lifespan=asynccontextmanager(_lifespan))


def _pick(name: Any) -> Dict[str, Any]:
    models = load_models()
    if not models:
        raise HTTPException(status_code=503, detail="No models listed: run ./setup.sh (it writes models.json)")
    current = SPLASH_SERVER.current["id"] if SPLASH_SERVER.current and SPLASH_SERVER.alive() else None
    m = rules.pick(models, name if isinstance(name, str) else None, current)
    if m is None:
        raise HTTPException(status_code=404, detail=f"No model {name!r} in this plugin's models.json")
    return m


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/v1/models")
async def models():
    """The catalog, from models.json -- Splash isn't started for it."""
    return rules.catalog(load_models())


@app.get("/plugin/status")
async def status():
    try:
        listed = load_models()
    except HTTPException as e:
        st = await SPLASH_SERVER.status([])
        st["facts"].append({"label": "models.json", "value": str(e.detail)[:300]})
        return st
    return await SPLASH_SERVER.status(listed)


@app.post("/plugin/load")
async def load(body: Any = Body(default={})):
    m = _pick(body.get("model") if isinstance(body, dict) else None)
    await SPLASH_SERVER.acquire(m)
    await SPLASH_SERVER.done()
    return {"status": "loaded", "model": m["id"]}


@app.post("/plugin/release")
async def release(body: Any = Body(default={})):
    body = body if isinstance(body, dict) else {}
    worker = body.get("worker") if isinstance(body.get("worker"), str) else None
    return {"released": await SPLASH_SERVER.release(worker, body.get("force") is True)}


@app.get("/plugin/logs")
async def logs(tail: int = 200):
    return {"logs": log_tail(max(1, min(tail, 5000)))}


_FORWARD_HEADERS = ("content-type", "accept", "anthropic-version", "anthropic-beta")
_BACK_HEADERS = ("content-type", "cache-control", "retry-after")


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "DELETE"])
async def forward(path: str, request: Request):
    """POSTs start (or swap to) the model they name -- the first one waits for the load; GET/DELETE (a stored
    response) only reach a running Splash."""
    body = await request.body()
    if request.method == "POST":
        try:
            data = json.loads(body) if body else {}
        except ValueError:
            raise HTTPException(status_code=400, detail="the body isn't JSON")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="the body must be a JSON object")
        m = _pick(data.get("model"))
        body = json.dumps(rules.upstream_payload(path, data, m)).encode()
        await SPLASH_SERVER.acquire(m)
    else:
        if not SPLASH_SERVER.alive() or SPLASH_SERVER.changing:
            return JSONResponse({"detail": "Splash isn't running"}, status_code=503)
        async with SPLASH_SERVER.cond:
            SPLASH_SERVER._begin()
    headers = {k: v for k, v in request.headers.items() if k.lower() in _FORWARD_HEADERS}
    client = httpx.AsyncClient(timeout=httpx.Timeout(START_TIMEOUT_S, connect=10.0), trust_env=False)
    try:
        req = client.build_request(request.method, f"{SPLASH}/v1/{path}", params=request.query_params,
                                   headers=headers, content=body if request.method == "POST" else None)
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        await client.aclose()
        await SPLASH_SERVER.done()
        raise HTTPException(status_code=502, detail=f"Splash didn't answer: {type(e).__name__}")
    back = {k: v for k, v in resp.headers.items() if k.lower() in _BACK_HEADERS}

    async def chunks():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()
            await SPLASH_SERVER.done()

    if "text/event-stream" in resp.headers.get("content-type", ""):
        return StreamingResponse(chunks(), status_code=resp.status_code, headers=back)
    try:
        content = await resp.aread()
    finally:
        await resp.aclose()
        await client.aclose()
        await SPLASH_SERVER.done()
    return Response(content=content, status_code=resp.status_code, headers=back)


def main() -> None:
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8076))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
