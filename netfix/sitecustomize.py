"""ai-serve netfix: a dead network route can't hang a plugin's downloads.

Python loads this file at the start of every process that has its folder on PYTHONPATH (a plugin's run.sh puts it
there, so its workers, ComfyUI and training jobs get it too, whatever their environment). It replaces
`socket.create_connection` -- what urllib, http.client and httpx/httpcore use -- and urllib3's own
`create_connection` (requests, older huggingface_hub, faster-whisper's model check) with one that

- gives each address CONNECT_S seconds (or the caller's shorter timeout) instead of the whole timeout,
- lets the address families take turns in the resolver's order (IPv6, IPv4, IPv6, ...), so one dead IPv6 address is
  followed by an IPv4 one rather than by every other IPv6 address,
- remembers a family that timed out and tries it last afterwards, until it answers again -- for REMEMBER_S (10 min)
  also in this user's other processes (~/.cache/ai-serve/netfix-slow.json, or AI_SERVE_NETFIX_STATE), so a new
  worker doesn't wait again; the same order is given to anything calling `socket.getaddrinfo` itself (asyncio).

Why (2026-12-09): this machine's IPv6 address got no traffic through. urllib waited on IPv6 for over an hour during
a 25 GB download, and stt-serve hung while WhisperX asked Hugging Face, blocking its whole server, while IPv4
answered in 28 ms.

Nothing else changes: a working IPv6 is used as before; the caller's read timeout is kept once connected.
Set AI_SERVE_NETFIX=0 to switch it off. Then Python's next sitecustomize (a distribution's own, e.g. Ubuntu's) is
still loaded, as it would be without this one.

The same file is in every plugin (netfix/sitecustomize.py); the source and its tests are in ai-serve's
sdk/netfix/ and tests/unit/test_netfix.py.
"""
from __future__ import annotations

import os
import socket
import sys

CONNECT_S = 10.0
_SLOW_FAMILIES: set = set()
_ORIGINAL_GETADDRINFO = socket.getaddrinfo
_ORIGINAL_CREATE_CONNECTION = socket.create_connection
_UNREACHABLE = {51, 65} if sys.platform == "darwin" else {101, 113}     # ENETUNREACH, EHOSTUNREACH
# shared between this user's processes, so a new worker doesn't lose CONNECT_S again: family -> when it timed out
STATE_FILE = os.environ.get("AI_SERVE_NETFIX_STATE") or os.path.join(os.path.expanduser("~"), ".cache", "ai-serve",
                                                                     "netfix-slow.json")
REMEMBER_S = 600.0


def _read_state() -> dict:
    import json
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return {int(k): float(v) for k, v in d.items()} if isinstance(d, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _write_state(d: dict) -> None:
    import json
    try:
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        tmp = f"{STATE_FILE}.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in d.items()}, f)
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass                    # a read-only home only costs the next process one short try


def load_state() -> None:
    """Families another process found dead within REMEMBER_S count as slow here too."""
    import time
    now = time.time()
    _SLOW_FAMILIES.update(fam for fam, t in _read_state().items() if 0 <= now - t < REMEMBER_S)


def _mark(family: int, slow: bool) -> None:
    import time
    if slow == (family in _SLOW_FAMILIES):
        return
    (_SLOW_FAMILIES.add if slow else _SLOW_FAMILIES.discard)(family)
    d = _read_state()
    if slow:
        d[family] = time.time()
    else:
        d.pop(family, None)
    _write_state(d)


def order(infos):
    """Families that timed out last (stable otherwise), then the families taking turns."""
    infos = sorted(infos, key=lambda i: i[0] in _SLOW_FAMILIES)
    if not infos:
        return []
    first = [i for i in infos if i[0] == infos[0][0]]
    other = [i for i in infos if i[0] != infos[0][0]]
    return [i for pair in zip(first, other) for i in pair] + first[len(other):] + other[len(first):]


def _open_socket(info, connect_timeout, source_address, socket_options=None):
    family, kind, proto, _, addr = info
    sock = socket.socket(family, kind, proto)
    try:
        for opt in socket_options or ():
            sock.setsockopt(*opt)
        if connect_timeout is not None:
            sock.settimeout(connect_timeout)
        if source_address:
            sock.bind(source_address)
        sock.connect(addr)
        return sock
    except BaseException:
        sock.close()
        raise


def connect(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None, *, all_errors=False,
            resolve=None, open_socket=None):
    """socket.create_connection with a bounded try per address (see the module's docstring)."""
    host, port = address[0], address[1]
    resolve = resolve or _ORIGINAL_GETADDRINFO
    attempt = open_socket or _open_socket
    given = timeout if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else None
    # "the default": the socket module's sentinel, or one of a library's own (urllib3's _TYPE_DEFAULT.token)
    default = timeout is socket._GLOBAL_DEFAULT_TIMEOUT or (timeout is not None and given is None)
    per_try = min(CONNECT_S, given) if given is not None else CONNECT_S
    errors = []
    for info in order(resolve(host, port, 0, socket.SOCK_STREAM)):
        try:
            sock = attempt(info, per_try, source_address)
        except OSError as e:
            errors.append(e)
            if isinstance(e, (TimeoutError, socket.timeout)) or getattr(e, "errno", None) in _UNREACHABLE:
                _mark(info[0], True)
            continue
        _mark(info[0], False)
        if hasattr(sock, "settimeout"):
            sock.settimeout(socket.getdefaulttimeout() if default else given)
        return sock
    if not errors:
        raise OSError(f"getaddrinfo returned no address for {host}")
    if all_errors and len(errors) > 1 and sys.version_info >= (3, 11):
        raise ExceptionGroup("create_connection failed", errors)  # noqa: F821 -- Python 3.11+
    raise errors[-1]


def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    return order(_ORIGINAL_GETADDRINFO(host, port, family, type, proto, flags))


def urllib3_create_connection(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None,
                              socket_options=None):
    """urllib3.util.connection.create_connection's signature (1.26 and 2.x), connecting like connect()."""
    host, port = address
    if host.startswith("["):
        host = host.strip("[]")
    return connect((host, port), timeout, source_address,
                   open_socket=lambda info, t, src: _open_socket(info, t, src, socket_options))


URLLIB3 = "urllib3.util.connection"


def _patch_urllib3(module) -> None:
    if getattr(module, "create_connection", None) is not urllib3_create_connection:
        module.create_connection = urllib3_create_connection


class _Urllib3Hook:
    """urllib3 connects with its own create_connection (not socket's): patched as soon as it is imported."""

    def find_spec(self, name, path=None, target=None):
        if name != URLLIB3:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                loader = spec.loader
                original = loader.exec_module

                def exec_module(module, _original=original):
                    _original(module)
                    _patch_urllib3(module)
                loader.exec_module = exec_module
                return spec
        return None


def install() -> bool:
    if os.environ.get("AI_SERVE_NETFIX", "1") == "0":
        return False
    load_state()
    socket.create_connection = connect
    socket.getaddrinfo = getaddrinfo
    if URLLIB3 in sys.modules:
        _patch_urllib3(sys.modules[URLLIB3])
    elif not any(isinstance(f, _Urllib3Hook) for f in sys.meta_path):
        sys.meta_path.insert(0, _Urllib3Hook())
    return True


def _load_next_sitecustomize() -> None:
    """Python imports only the first sitecustomize on sys.path; a distribution's own (Ubuntu's apport hook) comes after
    this one, so it is loaded here as it would have been."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == here:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("_next_sitecustomize", candidate)
            if spec and spec.loader:
                try:
                    spec.loader.exec_module(importlib.util.module_from_spec(spec))
                except Exception:
                    pass          # as Python itself does: a broken sitecustomize doesn't stop the process
            return


if __name__ == "sitecustomize":
    install()
    _load_next_sitecustomize()
