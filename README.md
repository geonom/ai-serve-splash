# ai-serve-splash

[![tests](https://github.com/geonom/ai-serve-splash/actions/workflows/tests.yml/badge.svg)](https://github.com/geonom/ai-serve-splash/actions/workflows/tests.yml)

A plugin for [ai-serve](https://github.com/geonom/ai-serve) that serves language models on a Mac through
[Splash](https://github.com/incoai/splash), an inference engine for Apple Silicon. Splash needs an **M3 or newer**
with **macOS 26.4 or later**, so this plugin runs only there.

ai-serve lists the plugin's models next to its own. A request for one of them starts Splash, and Splash stops again
after ten minutes without a request.

**State:** alpha. The tests run against a stand-in script that plays Splash. The plugin has not yet been run with the
real Splash on a Mac.

## What it does

- Lists the models in `models.json` as ai-serve's catalog, without starting Splash.
- Starts `splash serve` when a request names one of them, and forwards `/v1/chat/completions`, `/v1/completions`,
  `/v1/responses` and `/v1/messages` (streamed or not).
- Splash serves one model per server. When another model is asked for, the plugin waits for the running requests (up
  to 10 minutes), stops Splash and starts it with the other model.
- Thinking is off unless the request asks for it (`thinking: true`, `reasoning_effort`, or
  `chat_template_kwargs.enable_thinking`), as for every model ai-serve serves.
- Splash listens on `127.0.0.1` only, without a key, and only the plugin talks to it. `--host`, `--port` and
  `--api-key` are refused in `models.json`.

## Install

In ai-serve's dashboard under *Apps & Services → Plugins*, or:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-splash
```

Its `setup.sh` checks the Mac, makes the plugin's Python environment, installs the Splash CLI with Homebrew
(`brew install incoai/tap/splash`) if it is missing, and writes `models.json`. It downloads no model.

Splash downloads a model on its first start: 14 to 37 GB for the models below. The first request for a model waits
for that download, and ai-serve gives up on a request after 30 minutes -- a slower download ends that request with an
error (the download goes on). So download the model you want first:

```bash
./setup.sh --fetch splash-qwen4-35b-a3b
```

## Models

`setup.sh` writes the models Splash itself suggests for the Mac's memory (its `install/suggested-models.tsv`). For each
model it picks the variant meant for the most memory the Mac has. On a Mac with 24 GB:

| id in ai-serve | Splash model | Download |
|---|---|---|
| `splash-qwen4-35b-a3b` | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 37 GB |
| `splash-qwen3.6-35b-a3b` | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 14 GB |
| `splash-qwen3.8-27b` | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` | 16 GB |

Splash's list starts at 24 GB, so on a Mac with less memory `models.json` stays empty; add a model by hand there.

Measured on a MacBook Pro M5 Pro with 24 GB, `splash-qwen3.6-35b-a3b` (UD-Q2_K_XL), through ai-serve, prompts not
in Splash's prompt cache, at most 150 tokens of answer:

| Prompt | Reading it | Reading speed | Answer speed |
|---|---|---|---|
| 2,453 tokens | 0.7 s | 3,471 tokens/s | 114 tokens/s |
| 9,200 tokens | 2.6 s | 3,535 tokens/s | 107 tokens/s |
| 34,132 tokens | 12.3 s | 2,787 tokens/s | 102 tokens/s |

A free-text answer of 686 tokens came at 124 tokens/s (Splash's draft guessed 25 % of the tokens); a short answer
whose tokens the draft guessed almost all ran at 344 tokens/s. The start of the downloaded model took about 26 s.

For comparison, the same GGUF file in ai-serve's own llama.cpp (b13075, Metal, flash attention, 40K context, no draft
model, no vision) on the same Mac:

| | llama.cpp | Splash |
|---|---|---|
| Reading a prompt of 2,450 / 9,200 / 34,132 tokens | 911 / 1,144 / 1,019 tokens/s | 3,471 / 3,535 / 2,787 tokens/s |
| Answering after a long prompt | 51-61 tokens/s | 102-114 tokens/s |
| Answering in free text (about 650 tokens) | 71 tokens/s | 124 tokens/s |
| Start | 5-9 s | 26 s (6-14 s once memory was settled) |

Splash read prompts about three times as fast and answered almost twice as fast (its draft model helps there; llama.cpp
had none). llama.cpp started under the very conditions in which Splash refused three times: it maps the model file and
keeps no 2 GB reserve for macOS.

`models.json` is read again for every request and can be edited at any time:

```json
{"models": [
  {"id": "splash-qwen3.8-27b", "model": "unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS", "label": "Qwen3.8 27B",
   "aliases": ["qwen-mac"], "vision": true, "args": ["--language-only"]}
]}
```

| Field | Meaning |
|---|---|
| `id` | The model's name in ai-serve: letters, digits, `.`, `_`, `-`, no `/`. Must not clash with another plugin's. |
| `model` | What `splash serve --model` takes. |
| `label`, `aliases` | Shown name; further names a request may use. |
| `context_length`, `thinking`, `vision` | For ai-serve's catalog. |
| `args` | More options for `splash serve`, e.g. `["--max-context", "100K"]` or `["--language-only"]`. |
| `memory_gb` | Optional: the memory to ask ai-serve's GPU manager for before starting, and the most Splash may take (`--max-memory <N>G`, unless `args` name their own). Without it the plugin doesn't ask, and Splash takes up to 9/10 of the Mac's memory. See *Memory*. |

## Settings

Environment variables (e.g. in the manifest's `env`):

| Variable | Default | Meaning |
|---|---|---|
| `SPLASH_KEEP_ALIVE` | `600` | Seconds without a request until Splash is stopped; `0` = never. |
| `SPLASH_START_TIMEOUT` | `3600` | Seconds a start may take (the first one downloads the model). |
| `SPLASH_SWITCH_TIMEOUT` | `600` | Seconds a model swap waits for running requests. |
| `SPLASH_MEMORY_RETRIES` | `2` | More starts when Splash was short of memory (each only once more is free). |
| `SPLASH_MEMORY_RETRY_PAUSE` | `30` | Seconds such a retry waits at most for memory to get free. |
| `SPLASH_MEMORY_WAIT` | `20` | Seconds a start waits for a clear shortage to clear before it answers 507. |
| `SPLASH_INTERNAL_PORT` | `8096` | The port Splash listens on behind the plugin. |
| `SPLASH_BIN` | from `PATH` | The Splash CLI, if it isn't on `PATH` or in Homebrew's folder. |
| `SPLASH_PLUGIN_MODELS` | `models.json` | Another path for the model list. |

## Endpoints

| Path | Purpose |
|---|---|
| `GET /health` | The plugin answers |
| `GET /v1/models` | The catalog |
| `POST /v1/...` | Forwarded to Splash (started or swapped first) |
| `POST /plugin/load` | `{"model"}`: answers once Splash serves it |
| `GET /plugin/status` | `busy`, `ready`, `state`, `workers`, `facts` |
| `POST /plugin/release` | Stops Splash; 409 while requests run, unless `force` |
| `GET /plugin/logs?tail=N` | Splash's output (`logs/splash.log`; once it passes 5 MB -- a download's progress lines can -- the next start moves it to `logs/splash.log.1`) |

## Memory

Splash plans its memory when it starts and refuses to start when too little is free ("not enough free memory to
start") -- but only after loading the model, which took 35 to 50 s each time on the test Mac. So the plugin:

- **learns** what each model's start took (free memory before the start minus once it is ready; `logs/memory.json`).
  Before the first full start, a start Splash refused teaches it too: Splash's memory plan then names its "minimum
  required", and the plugin tries again at once with that figure. `memory_gb` is not taken as the need -- it is only
  the most Splash may take;
- when a full start likely won't fit (less free than it took plus the 2 GB Splash keeps for macOS), starts a model
  with routed experts (names like `-35B-A3B`) with **`--expert-memory`**: Splash then streams the experts from their
  files instead of holding all of them -- a bit slower, but it starts. The plugin's status says so. A model without
  routed experts, or a value in its `args`, is left as it is;
- when even that wouldn't leave 4 GB for the experts, waits up to 20 s for memory and otherwise answers at once, in
  one line, how much is needed and how much is free -- without starting Splash. The figure named is the least a start
  needs: for a model with routed experts the part besides them (learned, but at least 30 % of a full start: one
  measured while macOS compressed other programs' memory came out at 1.5 instead of about 4 GB), 4 GB for the experts
  and the 2 GB reserve;
- after a start Splash refused for memory, tries again at once with less for the experts, or else only once more
  memory is free (512 MB more within 30 s), at most twice;
- answers a shortage with **507** (no room, ai-serve's own code for it): ai-serve's gateway doesn't try such a request
  again at once (ai-serve v0.4.1 and newer; v0.4.0 and older retried, so one request could mean up to 12 starts);
- lists the model as loading (`loaded: false`) while it starts, also between its own tries.

Splash's own output is in `logs/splash.log`.

What we measured on a MacBook Pro M5 Pro with 24 GB and `splash-qwen3.6-35b-a3b` (macOS 26.7.3, Splash 1.8.1; memory
from ai-serve's `/api/gpu/status` before and after a start, one run each):

| Start with | Memory at start | Saved | Reading a prompt | Answering |
|---|---:|---:|---:|---:|
| nothing (262K context, vision, all experts) | about 14,000 MB | -- | 3,443 tokens/s | 125 tokens/s |
| `--max-context` 64K down to 16K | 13,582-14,192 MB | none (noise of 300 MB) | | |
| `--language-only` (at 16K) | 13,043 MB | 0.9 GB (the vision part) | | |
| `--expert-memory 8G` | 12,329 MB | 1.7 GB | 3,348 (-3 %) | 118 (-6 %) |
| `--expert-memory 6G` | 10,666 MB | 3.4 GB | 3,317 (-4 %) | 106 (-15 %) |
| `--expert-memory 4G` | 8,134 MB | 5.9 GB | 3,198 (-7 %) | 88 (-30 %) |

The context is only an upper bound that long prompts fill later; at the start it costs nothing. Every limited start
began at the first try in 6-7 s; a start with nothing needed two tries (105 s) in the same round. Every refused start
had lacked only 300 to 700 MB, so 8G would have prevented all of them. Not tested yet: how streamed experts behave over
a long time with changing topics.

- Its most on this Mac is 16.8 GiB (the Mac's recommended GPU working set less 1 GiB): a larger `memory_gb` is capped
  there by Splash (`--max-memory`, the plugin's status says so), so `"memory_gb": 18` worked like none. `"memory_gb":
  15` was kept, but didn't prevent refused starts while other programs held the memory.
- `memory_gb` makes ai-serve free room first: for 18 GB it unloaded ComfyUI. It doesn't help against programs outside
  ai-serve.
- Programs that held the memory: a Docker VM (8.2 GB), Firefox (about 4 GB), a game (3 GB), a speech recognition
  server (two workers of 1.8 GB), and a macOS service, `PerfPowerServicesSignpostReader`, that leaked to 22 GB (swap
  15.4 of 16 GB). With that service ended and Docker quit, starts worked at the first try in 6 to 14 s; only the very
  first start right after quitting Docker failed once more, before macOS had let go of the memory.

When Splash is short of memory: open Activity Monitor, sort by memory and close what you don't need -- a Docker VM, a
browser with many tabs, a game. If `PerfPowerServicesSignpostReader` is near the top (seen on macOS 26.7.3),
`sudo killall PerfPowerServicesSignpostReader` or a restart ends it.

## Limits

- No embeddings or rerank: Splash's documentation names no endpoints for them.
- After the plugin restarts, it takes over the Splash it started before (by the process id it noted). A Splash
  started by hand on another port is left alone.

## Tests

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

They run on Linux too. `tests/test_ai_serve_contract.py` checks the plugin's answers with ai-serve's own rules; it
needs a checkout of ai-serve (`AI_SERVE_CORE`, or `../ai-serve` next to this folder).

## License

AGPL-3.0. Splash itself is Apache-2.0; each model has its own licence.
