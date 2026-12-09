# Kiwibro — Architecture & Build Contract

Kiwibro is a local-first AI agent for Linux: a **Python Flask** backend serving a
**browser GUI** designed to feel like a native Ubuntu/GNOME application. The models run on
the same machine through **llama.cpp** (`llama-server`, one process per loaded model), or
through a llama.cpp-compatible server that the user points Kiwibro at. No cloud, no
accounts, no external CDNs, no bundled JS frameworks.

Version 3.0.0 · MIT · Python 3.10+ · Flask 3

---

## 1. Product principles

1. **Local.** Everything runs on the machine, the models included. UI assets are local.
   Web access only through the explicit web tools.
2. **Low text.** The interface is quiet: icons, short labels, no explanatory walls,
   no setup wizard. One composer, one place to talk.
3. **Never lose context.** Automatic token budgeting + rolling conversation
   summaries + hard fallbacks mean the user never sees a "context length exceeded"
   error. Long chats keep working; old detail becomes summary.
4. **Memory without chaos.** Durable facts are extracted, deduplicated, categorised,
   searchable, editable and capped. Switching models or starting a new chat never
   changes what is remembered or rewrites past transcripts.
5. **Safe autonomy.** Every tool call is graded (safe → critical) and the
   `autonomy` setting decides what runs without a human: *smart* (default) runs
   safe and undoable work and asks before risky steps, *supervised* follows the
   per-tool permission list, *autonomous* never waits and refuses risky steps with
   a reason the model can act on. Critical actions are always refused. Commands
   and code run confined (bubblewrap + a systemd scope): read-only system,
   writable workspace, credentials hidden, memory/process caps.
6. **Native feel.** A GNOME-style window: header bar, model pill, sidebar, sheets,
   subtle motion, Ubuntu typography, dark theme, a hand-drawn kiwi mark. Installed
   with an app icon and `.desktop` launcher that opens a Chrome app window
   (browser GUI, no Electron).

---

## 2. Repository layout

```
kiwibro/
├── app.py                    # entry point: starts the Flask server (python3 app.py)
├── kiwibro/                  # Python package (backend), grouped by concern
│   ├── __init__.py           # Kiwibro application factory and service wiring
│   ├── api.py                # HTTP API and SSE endpoints, implementing docs/API.md
│   ├── api_models.py         # routes for the model manager: library, downloads, builds
│   ├── config.py             # paths, constants, settings defaults and validation
│   ├── db.py                 # SQLite persistence: schema, forward migrations, CRUD helpers
│   ├── selfupdate.py         # keeps a running Kiwibro on the newest code
│   │   # engine & models
│   ├── engine.py             # the engine: one llama-server child per loaded model
│   ├── runtime.py            # Kiwibro's own llama.cpp build, from the GitHub releases
│   ├── hub.py                # Hugging Face search, resumable downloads, disk cleanup
│   ├── gguf.py               # reads the metadata header of a GGUF file
│   ├── llm.py                # model client: discovery, streaming chat, JSON helpers
│   ├── inference.py          # prompt layout for the KV cache, thinking control, telemetry
│   ├── readiness.py          # loads the selected model and prefills its prompt ahead of time
│   ├── routing.py            # temporary helper models, leased for one job at a time
│   ├── capabilities.py       # model capability inference, smallest-capable pick
│   ├── adapters.py           # task adapters: LoRA files switched per request by task
│   ├── media.py              # image, audio and video handling, no-model fallbacks
│   ├── delegate.py           # agent-facing delegation to other installed local models
│   │   # Kiwi Mind
│   ├── mind/                 # Kiwi Mind: Kiwibro's own model and what runs it
│   │   ├── service.py        # Kiwi Mind as the app sees it: usable or not, state, lifecycle, engine
│   │   ├── pack.py           # the model pack: manifest, checksums, resumable download
│   │   ├── llama.py          # 3.x: the llama-server process (LlamaHost) and its requests (LlamaClient)
│   │   ├── little.py         # 3.x: the little helper, a Qwen3 0.6B on the CPU for memory notes
│   │   ├── conductor3.py     # 3.x: writes the route, then the reply (Conductor3)
│   │   ├── render3.py        # 3.x: how a conversation is rendered for the model, and the route
│   │   ├── host.py           # starts and stops the engine's process; before 3.0, the Node host
│   │   ├── client.py         # HTTP client of the host: warm, control, generate
│   │   ├── conductor.py      # picks the skill, hands heavy answers to the helper model
│   │   ├── render.py         # the chat template the model was trained with, and its parser
│   │   ├── engine/           # before 3.0: kiwimind.c, the inference engine, and build.sh
│   │   ├── wasm/             # before 3.0: the engine compiled to WebAssembly (three committed builds)
│   │   └── host/             # before 3.0: host.mjs, the engine behind a local HTTP port, in Node
│   │   # Kiwi Sense & steering
│   ├── sense/                # Kiwi Sense: a small reading model that watches the model
│   │   ├── __init__.py       # the Sense front door: embed, similarity, probe, repeat, heads
│   │   ├── helpers.py        # the five helper heads: language, message, words, shift, relate
│   │   ├── blob.py           # the data file: named sections behind a table of contents
│   │   ├── pyengine.py       # the Sense core in plain Python (twin of core.c)
│   │   ├── wasmengine.py     # the Sense core run as WebAssembly on the server (wasmtime)
│   │   ├── core.c            # the Sense core, compiled to WebAssembly
│   │   └── build.sh          # compiles core.c to static/sense/sense.wasm
│   ├── steer.py              # steering: finds a wrong reply and writes the correction
│   ├── readings.py           # the helpers' readings put to work: English only, search, memory, dates
│   │   # context & memory
│   ├── context.py            # token estimation, budgets, compaction, recall of earlier messages
│   ├── memory.py             # durable memory: extraction, dedupe, retrieval, user CRUD
│   ├── notes.py              # notes: longer pages (title, markdown body, tags)
│   ├── terms.py              # key terms: what a message is about, for matching
│   ├── sessions.py           # continuity across chats: what other conversations covered
│   ├── directives.py         # standing-instruction ledger and end-of-turn self-check
│   ├── ledger.py             # session ledger: every step of a chat indexed, read again by number
│   ├── autofacts.py          # deterministic facts about the user from one message
│   ├── guidance.py           # situational guidance for this turn, chosen by code
│   ├── prompts.py            # prompt templates
│   │   # agent & tools
│   ├── agent.py              # agent loop: one worker per turn, SSE queue, approvals, abort
│   ├── tools.py              # tool catalog, argument validation, permissions, dispatch
│   ├── extensions.py         # plug-in surface for tool modules outside tools.py
│   ├── toolcall.py           # tool-call rescue for small local models
│   ├── plan.py               # turn plan: splits a multi-step request, verifies the finish
│   ├── codebase.py           # glob, outlines, atomic multi-edits, file management, git
│   ├── research.py           # parallel web research: multi-search, batch fetch, evidence
│   ├── search.py             # web search providers and SSRF-guarded page fetching
│   ├── connectivity.py       # whether the internet is reachable right now
│   ├── browser.py            # headless browser and page inspection
│   ├── desktop.py            # system info, open, clipboard, notify, screenshot
│   ├── library.py            # on-disk document library (FTS5), output paging
│   ├── convert.py            # document conversion with the converters on this computer
│   ├── compute.py            # exact math, units, dates, table analysis
│   ├── tasks.py              # task board for long-running workflows
│   ├── remote.py             # SSH remote hosts: run, upload, download
│   ├── workspaces.py         # per-conversation working folders
│   ├── components.py         # the component library: search, show, use
│   ├── components/library/   # 78 kits and recipes, one folder each (plain data)
│   ├── knowledge.py          # the knowledge base: a read-only reference, searched by code
│   ├── knowledge/base/       # 24 topic files of short entries (plain Markdown)
│   │   # safety
│   ├── safety.py             # risk grading, auto/ask/deny policy, confinement
│   ├── sandbox.py            # workspace paths, file tools, process runner, terminals
│   ├── safecopy.py           # safe copy: a git-tracked copy of a folder, proof, apply, undo
│   ├── safemode.py           # what a conversation may do while it works in a safe copy
│   ├── preview.py            # files a chat made, served to sealed previews; the folder badge
│   ├── guard.py              # content safety: secrets, injections, bad writes
│   └── checkpoints.py        # automatic file checkpoints and undo
├── templates/index.html      # single page shell
├── static/
│   ├── css/                  # app.css and one stylesheet per panel or feature
│   │   ├── app.css           # base layout, tokens, header, sidebar, composer
│   │   ├── attachments.css   # composer attachments
│   │   ├── how.css           # How it works panel
│   │   ├── inference.css     # thinking and speed line, context ring
│   │   ├── markdown.css      # rendered replies, code, tables, maths
│   │   ├── models.css        # Models panel
│   │   ├── notes.css         # Notes panel
│   │   └── shell.css         # sheets, popovers, toasts, responsive shell
│   ├── js/                   # ES modules, no build step
│   │   ├── api.js            # API client (real server, or the mock in ?mock=1)
│   │   ├── app.js            # controller: bootstrap, conversations, stream, sidebar, shortcuts
│   │   ├── attachments.js    # composer attachments: pick, paste, drop, upload
│   │   ├── chat.js           # transcript: messages, streaming, tool activity, approvals
│   │   ├── export.js         # chat export as Markdown (pure functions)
│   │   ├── folderpick.js     # the folder picker: a popover from the badge under the chat
│   │   ├── how.js            # How it works: fifteen small animated figures
│   │   ├── inference.js      # thinking control, reply speed, context window size
│   │   ├── markdown.js       # escape-first Markdown renderer for chat replies
│   │   ├── mathml.js         # LaTeX maths to MathML, without dependencies
│   │   ├── mock.js           # development fake backend (?mock=1)
│   │   ├── mock_models.js    # fake model library and downloads for ?mock=1
│   │   ├── mock_notes.js     # fake notes for ?mock=1
│   │   ├── models.js         # Models panel: installed models, engine, Hugging Face downloads
│   │   ├── notes.js          # Notes panel: list and editor, autosave
│   │   ├── richblocks.js     # live previews of model-written HTML and SVG
│   │   ├── sense.js          # Kiwi Sense in the browser (WebAssembly core)
│   │   ├── sheets.js         # Memory and Settings sheets
│   │   ├── showfiles.js      # files a turn made, shown in the chat; folder badge; open and copy
│   │   └── ui.js             # DOM helpers, icons, popovers, sheets, toasts
│   └── img/                  # kiwi logo SVG, favicon and PNG icons
│   └── sense/                # sense.bin (data file) and sense.wasm (committed build)
├── scripts/                  # run.sh, kiwibro.sh, install.sh, python.sh, desktop entry
│   ├── sense/                # builds the Kiwi Sense data file and the behaviour probe
│   └── mind/                 # trains Kiwi Mind 3 (train3.py) and packs before 3.0 (train.py), file formats, reference, benchmark
├── tests/                    # pytest unit and API tests, fake-server e2e suite (tests/e2e)
├── docs/                     # ARCHITECTURE.md, API.md, MEMORY.md, QA.md, screenshots/
├── requirements.txt          # Flask, requests, beautifulsoup4
├── CHANGELOG.md              # release notes
├── COLLAB.md                 # notes for people working on the tree together
├── LICENSE                   # MIT
├── .github/                  # CI workflows
└── README.md
```

Data lives **outside** the repo, in `~/.local/share/kiwibro` (override `KIWIBRO_DATA_DIR`):

- `kiwibro.db`: the SQLite database.
- `models/`: models Kiwibro downloads (`models/author/name/file.gguf`).
- `runtime/`: llama.cpp builds Kiwibro installs.
- `engine/`: pid files and one log per model server (`<model>.log`).
- `adapters/`: task adapters Kiwibro keeps, and `adapter_health.json`.
- `checkpoints/`: file snapshots for undo. `library.db`: the document library.

A new chat works in its own temporary folder, `<system temp>/kiwibro-<login>/chat-<8 characters of
its id>` (setting `workspace_mode`: `temp`, the default, or `folder`). The Settings workspace,
`~/Kiwibro` unless changed, is for chats made before that and for `folder` mode. Logs:
`kiwibro.log` in the data folder.

---

## 3. Runtime

- `python3 app.py` starts Flask on `127.0.0.1:8777` (override `KIWIBRO_HOST`,
  `KIWIBRO_PORT`). Threaded server, no debug/reloader by default.
- Single process. In-memory state: active turns, pending approvals, abort flags,
  search cache, the running llama.cpp servers. Everything durable is in SQLite (WAL mode).
- One turn per conversation at a time (`409` if already running).
- Bind loopback only. Local app, no login. Every request whose `Host` header is not
  `localhost`, `127.0.0.1` or `::1` gets `403 forbidden_host`, which keeps pages on other
  hosts (DNS rebinding) away from the API.
- `/health` reports `started_at` (Unix seconds) and `code_version`. The desktop launcher
  (`scripts/kiwibro.sh`) compares the running `code_version` with the repository's and, when
  they differ, restarts the server unless a reply is running (then it notifies and waits).
- Self-update (`kiwibro/selfupdate.py`, `KIWIBRO_AUTO_UPDATE`, on unless set to `0`): a running
  server re-executes itself on changed code once that code has been unchanged for 20 s and
  imports cleanly, and no reply is running. Open windows reload when `code_version` changes.

### Prompt identity

Every chat request builds a system prompt (`kiwibro/prompts.py` +
`Agent._system_prompt`) that tells the model exactly what it is and what it can do:

- identity: Kiwibro, a local AI agent on the user's Linux machine, running its language
  model on this computer (never a cloud service);
- an engine block: the id of the model in use and that it runs on this computer;
- a workspace block: the workspace folder and how paths are resolved;
- the tools of the current profile (and their auto/ask permission split) plus one line
  naming the rest of the catalog, or an explicit "no tools" notice when agent mode is
  off or the model lacks tool support;
- the rolling conversation summary added by the context engine.

Everything in that system prompt is **stable across turns** (see §4.1): the local time,
retrieved memories, recalled episodes, notes and the directive ledger change per turn, so
they travel in a context note on the newest user message instead
(`Agent._turn_context` → `ContextEngine.prepare(turn_context=…)`).

Utility prompts (titles, rolling summaries, memory extraction) also identify
themselves as Kiwibro's, so even background calls stay on-brand.

---

## 4. Engine

Every chat runs on Kiwi Mind, Kiwibro's own model (§4b). This section is about the other
models, the helpers: any GGUF model the user adds.

Kiwibro runs those models with llama.cpp. Every model request goes through one client,
`llm.LLMClient`, which speaks the OpenAI-compatible routes of llama.cpp's server
(`/v1/models`, `/v1/chat/completions`, `/v1/embeddings`, `/props`). The client does not
know which server answers; it asks `engine_mode()`, which is one of two modes:

- **local** (the default): Kiwibro finds a llama.cpp build, starts one `llama-server` for
  each model it needs, and stops it again. The servers listen on `127.0.0.1` on a free port
  with a random API key. Settings: `direct_runtime`, `direct_models_dir`, `direct_threads`,
  `direct_gpu`.
- **attached**: `KIWIBRO_SERVER_URL` names a llama.cpp-compatible server that is already
  running (on this machine or another one), and `KIWIBRO_SERVER_KEY` is its bearer key if it
  needs one. Kiwibro does not start, stop or load anything; the model list is the server's
  `/v1/models`. Model management (library, downloads, builds, context changes) is not
  available in this mode and answers `409 attached`.

Failures are reported to the UI as a state, never as a traceback: when no build is
installed, the Models panel says that Kiwibro's engine is not installed yet and offers
*Install engine*; when an attached server does not answer, the header shows it offline.

### 4.1 Models

Model files are GGUF files on disk. `engine.model_sources()` lists the folders to scan, in
priority order (the first folder wins when two hold the same id):

| source | folder | deletable from Kiwibro |
|---|---|---|
| `folder` | the folder in Settings (`direct_models_dir`) or `KIWIBRO_MODELS_DIR` | no |
| `kiwibro` | Kiwibro's own `<data>/models` (where downloads go) | yes |
| `lmstudio` | LM Studio's downloads and `models/` folders (`~/.lmstudio`, and the Flatpak install's), read-only | no |
| `shared` | `~/.cache/lm-studio/models` and `~/.cache/llama.cpp` (`-hf` downloads), read-only | no |

`KIWIBRO_OWN_MODELS_ONLY` leaves out the last two sources. A model's `deletable` flag is
true only for `kiwibro`. Other folders are read, never written.

- **Ids** follow the publisher and repository: `publisher/repo` lower-cased, without `-GGUF`,
  with `@quant` appended when one folder holds several quantisations. Split files
  (`-00001-of-00003`) are listed once; an `mmproj` file in a folder makes its model a vision
  model; embedding models are marked and kept out of the chat model list.
- **Reading a file** (`gguf.py`) takes only the header's key/values and skips the tokenizer
  arrays by seeking: architecture, trained context length, size label, file type (which gives
  the quantisation) and the chat template. A template that mentions tools declares tool use;
  one with a `<think>` block thinks, and one with `enable_thinking` or `reasoning_effort`
  can switch thinking off.
- **Records.** `DirectEngine.raw_entries()` and `native_entries()` describe each file in the
  shape `llm.normalize_model` and `llm.merge_native_metadata` read, so the model list has
  one normaliser for both modes (see §4.1 for the fields).
- **Runtime discovery** (`engine.find_runtimes`), best first:
  1. a custom build: Settings `direct_runtime`, or `KIWIBRO_LLAMA_SERVER`;
  2. Kiwibro's own installs under `<data>/runtime`, the one `current.json` names first;
  3. `llama-server` on `PATH`;
  4. builds another app keeps on this computer: LM Studio's bundled llama.cpp backends
     (`extensions/backends/llama.cpp-*`), found by the file layout and not used when
     `KIWIBRO_OWN_RUNTIME_ONLY` is set.

  Among the candidates, the GPU order follows `direct_gpu`. With `auto` (the default) builds
  whose `llama-server --list-devices` shows a hardware GPU come first (Vulkan, ROCm, Metal;
  CUDA only with an NVIDIA device present; software renderers such as llvmpipe are ignored).
  With `off`, CPU builds come first. Each build is started with its own folder on
  `LD_LIBRARY_PATH`, and its `--help` is read once so flags an older build lacks are left
  out. A runtime that exits while loading is retried without speculative decoding, then the
  next runtime is tried (four at most).

- **Catalog.** The list is rescanned at most every 30 s, or on `?refresh=1`
  (`GET /api/models`).

### 4.2 Engine builds (`runtime.py`)

Kiwibro installs its own build when asked (`POST /api/runtime/install`, or *Install engine*
in Models). `kind` is `vulkan`, `cpu` or `auto`; `auto` takes the Vulkan build when a Vulkan
loader and a render node are present (`runtime.wants_vulkan`), otherwise the CPU build.

- The release comes from `ggml-org/llama.cpp` on GitHub (`KIWIBRO_RUNTIME_API` overrides the
  API address). An asset is used only when GitHub publishes a `sha256` digest for it.
- The archive is downloaded to a new folder and checked against that digest. Its members are
  vetted before anything is unpacked (no links out of the folder, no unexpected paths), the
  unpacked size is capped at 4 GiB, and free disk space must be four times the archive size.
- The result is `<data>/runtime/<tag>-<kind>/`, and `current.json` names the build in use.
  `POST /api/runtime/use` switches the build, `DELETE /api/runtime/<name>` deletes one unless a
  model runs on it.
- The installer states are `idle`, `checking`, `downloading`, `verifying`, `unpacking`,
  `done`, `error` and `cancelled`. A download restarts when it is interrupted; only model
  downloads resume (§4.3). `POST /api/runtime/cancel` stops an install at its next chunk.
- Unsupported machines (the architecture has no build) get the `unsupported` error.

### 4.3 Downloads (`hub.py`)

- **Search** (`GET /api/hub/search`) asks Hugging Face for GGUF repositories tagged
  `conversational`, most downloaded first, and leaves out private and gated ones.
  `KIWIBRO_HF_URL` overrides the address.
- **Files** (`GET /api/hub/files`) come with each file's size and sha256 from the repository
  tree; the client never supplies them. Each file gets a `fit` value (below).
- **Download.** A job writes `<name>.part` in the model's folder
  (`models/author/name/file.gguf`), continues an interrupted file with an HTTP `Range`
  request, and checks the size and sha256 before renaming the file into place. A partial file
  is never listed as a model. Cancelled jobs keep their partial bytes.
- **Disk.** A download needs its size plus 512 MiB (`DISK_RESERVE`) free; `disk_usage` reports
  the models, the partial files and the free space.
- **Fit.** `hub.fit(size, ram)` answers `good` when the file plus overhead (1.25 × size + 1 GiB)
  fits in 60 % of RAM, `tight` up to 85 %, and `too_big` otherwise.

### 4.4 Model servers (`engine.py`)

- **Lifecycle.** A request acquires its model's server, starting it on first use, and
  releases it when done. Eviction and unloading stop only servers with no request in
  flight. At most `MAX_RESIDENT` (2) servers run: the chat model and one helper; a third
  stops the least recently used idle one, or one that no longer fits in free memory.
  A start waits up to `START_TIMEOUT_S` (300 s) for the server to answer.
- **Process ownership.** Children are spawned from one long-lived thread with
  `PR_SET_PDEATHSIG`, so they die with Kiwibro even through its self-update `execv`. Pid files
  in `<data>/engine/` let the next start stop any left behind. Logs: `<data>/engine/<model>.log`.
- **Idle sleep.** A server frees its memory after `IDLE_SLEEP_S` (1800 s) without a request
  (`--sleep-idle-seconds`); `KIWIBRO_IDLE_SLEEP_S` changes it, `0` keeps servers resident.
  `POST /api/engine/stop` stops them all at once.
- **Launch.** `server_args()` builds the command line:
  - `--ctx-size` (32K by default, capped by the trained context), `--parallel 4 --kv-unified`
    (one KV pool for the chat slot and background slots);
  - `--threads` = `--threads-batch` = the physical cores (`direct_threads` overrides);
    measured: 12 batch threads on this 6-core SMT CPU prefilled at 27 tok/s vs 37 with 6;
  - `--flash-attn auto`, `--jinja`, `--reasoning-format deepseek`, `--cache-reuse 256`,
    `--cache-ram` (a sixth of free memory, 1–4 GiB), `--spec-type ngram-mod` (no draft model;
    measured 4.7 → 6.8 tok/s on a reply that copies its input, unchanged on free text),
    `--no-webui`, `--metrics`, `--api-key`, `127.0.0.1` on a free port;
  - `--ctx-checkpoints 8`: sliding-window and hybrid models (spark-x2.6, qwen3.8, lfm2) rewind
    only to saved checkpoints; llama.cpp's default 32 per slot grew host memory ~110 MB per turn
    up to ~1.7 GB per slot (54 MB per checkpoint for spark-x2.6); with 4 a turn after six tool
    rounds re-read 445 more tokens (~5 s on the iGPU) and memory stayed flat;
  - `--no-cache-idle-slots` (more than one slot): by default llama.cpp copies idle slots out to
    the RAM prompt cache and clears them on every new request, so a memory or title call between
    two chat turns moved the chat's state out and back (with a small cache it was lost: a full
    3.5k-token re-read). Kept in place, when the KV pool is full llama.cpp purges the least
    recently used idle slot, which was the background one in testing.
  - Task adapters (§4.5) load at startup. Native Kiwi Mind registers a checksummed
    adapter for its exact trunk and uses `--lora-scaled <file>:0` to set the server default.
- **GPU offload.** On a GPU build with acceleration on, `--gpu-layers auto` puts every layer that
  fits on the GPU (`999` on builds without `--fit`). With acceleration off (`direct_gpu: off`),
  a GPU build gets `--device none`.
- **Measurements on the Ryzen 5 7530U with its Radeon iGPU** (Vulkan, spark-x2.6-4b IQ2_M):
  prompt processing ~100 tok/s vs 54 on six CPU cores, decode ~10 vs 7.4 tok/s, 0.04 vs
  0.81 CPU-seconds per generated token; qwen3.8-2b 249 vs 112 tok/s prefill. KV quantisation
  (q8_0) and MTP drafting were measured and left off (slower on this GPU / no gain).

### 4.5 Task adapters (`adapters.py`)

A LoRA adapter is a small GGUF (`general.type = adapter`) trained on top of one base model.
The engine loads the adapters that fit a model when it starts its server (same architecture and
base, at most `MAX_ADAPTERS` = 6, held at scale 0). Each request then names the scale of every
adapter (llama-server's per-request `lora` field), so the server switches the task on and off
without reloading.

- **Which task.** The task comes from the message: `code`, `math`, `writing`, `summarize`,
  `translate` or `research` (`adapters.task_of`). A follow-up without a signal of its own keeps
  the task of the message before it, so the adapter, and with it the server's KV cache, only
  changes when the task really does.
- **What an adapter is for.** A sidecar `<file>.json` (`{"tasks": ["code"], "scale": 0.8}`;
  `"*"` means always on) or, without one, words in its file name and `general.name`. An adapter
  whose purpose is unknown is loaded but never switched on.
- **Where adapters are found** (`adapter_dirs`): `KIWIBRO_ADAPTERS_DIR`, Kiwibro's own
  `<data>/adapters`, then the model folders.
- **Self-adjustment.** When a reply goes wrong with an adapter on and comes out right with it
  off, that counts against the adapter (`adapter_health.json`). After `TROUBLE_HALF` (2) such
  replies it runs at half its scale, after `TROUBLE_OFF` (4) it stays off, and the count ages
  out after `TROUBLE_DAYS` (30). The turn's `done.inference.adapters_turned_down` lists the
  adapters judged this way. In the Models panel an adapter can be reset to full strength or
  deleted from Kiwibro's own folder (`/api/library/adapters`).

### 4.6 Requests and thinking

- **Payload** (`engine.adapt_payload`): `cache_prompt` is set; the keys llama.cpp has no use
  for (`ttl`, `draft_model`) are dropped; `reasoning_effort: "none"` turns thinking off
  (`enable_thinking: false`) and any other effort word turns it on (`enable_thinking: true`),
  because templates disagree on effort vocabulary (spark-x2.6 raises on "medium");
  `parallel_tool_calls: true` is set when tools are sent (llama.cpp otherwise allows one call
  per reply, and switches this off itself for templates that cannot express several).
- **Thinking budgets** (direct engine, thinking model): the agent keeps the template in thinking
  mode on every turn (`chat_template_kwargs.enable_thinking: true`, `TEMPLATE_THINKING`) and
  expresses each decision as `thinking_budget_tokens`: 0 for no thinking, 1000 for rounds that
  must act, 2500 for a turn's first round. A `reasoning_budget_message` (a short sentence in the
  model's voice, written into the thought before llama.cpp closes it) goes with a non-zero
  budget only, because with 0 it leaked a stray `</think>`. Flipping the template switch re-reads
  the whole prompt (measured: 466 of 466 tokens re-read, against 1 with a budget of 0), so
  thinking decisions never change the prompt and `"auto"` may switch per turn. If a runtime
  ignores budgets, a thought longer than 8 characters per budget token (250-token minimum) is cut
  off and retried once with thinking off in the template. Without budgets (an attached server
  that does not take them), an acting round is cut off at a flat 4,000 characters instead.
- **Telemetry**: llama.cpp's per-request `timings` (`cache_n`, `prompt_n`, `prompt_ms`,
  `predicted_n`, `predicted_per_second`) are kept on `ChatResult.timings`; with them the reply's
  reuse percentage, prefill speed and decode speed are exact instead of estimated
  (`inference.server_reuse`).

### 4.7 Local inference (`inference.py`, `routing.py`, `media.py`, `readiness.py`)

On a CPU-only laptop, prompt prefill dominates latency. Measured through the model server
(measured through LM Studio 0.4.26, which runs the same llama.cpp; read the figures as orders of magnitude) on a Ryzen 5 7530U with a 4,052-token prompt
(`spark-x2.6-4b`): **124 s cold, 1.3 s** when the server reuses its KV cache for the prefix, and
135 s again when one changing line (the clock) moved to the front. The server keeps one cache per
parallel slot (4 by default); a background request in between did not evict a chat's warm prefix.

- **Prefix-stable prompts.** Message 0 (identity, profile tool set, summary) is byte-identical
  across turns *and* conversations; per-turn text rides on the newest user message. Tool results
  decay by user-turn age so old messages never re-render. Measured through the model server: a
  new chat's first token came after 2.4 s instead of 17.3 s.
- **Stable tool list.** Chat templates render the tool schemas ahead of all messages, so `auto`
  is one fixed set (`tools.AUTO_TOOLS`, 22 tools sized for 1–4B models), never re-selected per
  message. Other catalog tools run when called by exact name.
- **Reasoning control** (setting `reasoning`: `auto`/`on`/`off`). For a model whose template has
  a thinking switch, `reasoning_effort: "none"` turns thinking off (§4.6). Templates render the
  switch near the top, so a turn keeps one decision for all its rounds and `auto` only changes it
  between turns while the prompt is ≤ 1,500 tokens. Non-streaming utility calls (summaries,
  memory, titles, helpers) never think.
- **One slot, one prompt top** (native Kiwi Mind). The native server runs one slot, and with the
  vision part loaded llama.cpp keeps no RAM prompt cache, so the slot holds exactly one prompt.
  The template renders the tool block and the thinking switch at its top: a request that changes
  either reads the whole prompt again (measured on the laptop CPU with a 3.2k-token top: 96 s and
  112 s before the first word). `PrefixTracker.hold` records the top the slot holds (tool block,
  switch, server pid) after a warm-up and after each finished reply; it is forgotten when a
  request starts, when a utility call uses the model, after 25 minutes or when the server is
  another process. Whatever finished last holds the slot. While the slot holds a turn's top:
  - `auto` counts the tool block in what a switch would read again, against 1,500 tokens or ten
    seconds of the machine's measured reading speed (`SpeedBook.switch_limit`). On a slow CPU a
    warm model keeps its switch; a turn that offers tools may still turn unasked thinking off,
    because that thinking is paid in every round. `on` and `off` stay absolute.
  - a turn that offers no tools (small talk) sends the held catalog with `tool_choice: "none"`
    and takes no call from the reply, so the next working turn finds its tool block in place.
- **Telemetry.** `done.inference` reports `ttft_ms`, `tokens_per_s`, the reused prompt tokens
  (`PrefixTracker`, an estimate; the exact figures come from llama.cpp's timings where present)
  and whether the turn thought; the UI shows it as one quiet line under the reply. Time to first
  token includes waiting for a free slot.
- **Model metadata.** Every model record can carry `key`, `display_name`, `arch`, `params`,
  `size_bytes`, `quant_bits`, the reasoning options and the loaded instance's `loaded_config`
  (`context_length`, `parallel`, `flash_attention`) (`llm.merge_native_metadata`).
  `inference.model_profile()` turns any record into a size/tier/capability profile.
- **Capability routing** (`routing.py`). `routing.run_helper(llm, need, messages, current_model=…)`
  keeps the main model when it can do the job, else leases the smallest capable installed model.
  A lease checks free RAM against the model's size (never evicts the main model), loads it with
  an 8K window (`HELPER_CONTEXT`), shares it between concurrent calls by reference count, and
  unloads it after the last one. Images are downscaled to ≤1024 px first (`media.image_data_url`);
  videos become keyframes (`media.video_frames`); with no capable model, `media.media_facts` gives
  deterministic code-derived facts. Measured through the model server: `spark-x2.6-4b` (no
  vision) → `qwen3.8-27b` loaded, answered, unloaded in 33 s.
- **Model readiness** (`readiness.py`). Opening Kiwibro, picking a model, opening a chat or
  changing a prompt-shaping setting queues one background job. **Load:** the selected model is
  loaded explicitly with a 32K window and 4 parallel slots; when the server's memory check refuses
  it, 16K and then 8K are tried, and a loaded model below 16K is reloaded larger while no reply
  runs. **Warm:** `AgentManager.warm_prefix` renders exactly the next request's leading messages
  and tools (a chat's history as if a new message followed it, tool results already compact) and
  `LLMClient.prefill` sends them with `max_tokens: 1`. Measured through the model server
  (`lfm2.5-1.2b`, 4.7k-token prefix): first request 47 s cold vs 6 s warm; through Kiwibro a new
  chat's first token came after 7.3 s with 97 % prefix reuse. A turn that starts mid-job waits
  for it when the prefix is its own (status *Getting the model ready*) and cancels it otherwise:
  `prefill` shuts the socket down, because the server sends nothing until the first token. A
  chat's history is warmed ahead of time only while that takes at most 180 s at the model's
  measured prefill speed (`readiness.warm_limit`: between 6,000 and 24,000 tokens), because
  warming an opened chat is wasted when the chat is only read. **Switching models** unloads the
  model Kiwibro loaded for the previous selection before loading the new one (two resident 4B
  models made this laptop swap); models loaded outside Kiwibro and helper leases are never
  touched. The header's model dot pulses amber while a job runs (`GET /api/models/ready`).
- **Bigger windows for long chats.** `POST /api/models/context {id, context_length}` reloads a
  loaded model with a larger window (`/api/models` lists `context_choices`); if the load is
  refused for lack of memory, the previous window is restored.
- **Attachments.** Files the user attaches (button, paste, drop) are stored under
  `<workspace>/attachments/<day>/` so every tool reaches them by path. Before the main model
  runs, `Agent._see_attachments` → `delegate.see_attachment` describes images and video keyframes
  with the main model if it can see, else with the smallest vision model (leased as above); audio
  and SVG get code-measured facts, and so do images when no vision model is installed. The result
  is stored in the user message's meta and rendered as one fixed note *before* the user's words
  (`context.to_llm_message`), so it is KV-stable and the user's question is what a small model
  reads last. Measured: a test image sent to `spark-x2.6-4b` was described by `qwen3.8-27b`
  ("green triangle … ORDER 7781") and answered correctly.
- **Stop during prefill.** The server may send nothing until the first token. With an abort
  flag, `stream_chat` (and `prefill`, and `complete(abort=…)`, which streams) starts a watcher
  that shuts the socket down when the flag is set: Kiwibro returns at once and the server drops
  the request at its next batch. Measured through the model server: a 75 s prefill stopped ~25 s
  after the abort.
- **Leaked reasoning.** With thinking off some small models think anyway and close a `</think>`
  that was never opened. `LLMClient` moves that text into the reasoning channel mid-stream and the
  agent sends an SSE `rewrite` so the UI replaces it.
- **Models that cannot stop thinking.** Some vision models reason on every request whatever
  `reasoning_effort` or a `/no_think` prompt says, so helper calls budget tokens for reasoning
  plus the answer.

---

## 4a. Kiwi Sense and steering

Kiwi Sense is a small reading model that runs beside the language model. It never asks that model
anything, so it works the same for every model. It is used in three places: to read each user
message before the model sees it (the helpers, below), to judge the replies (steering) and to
match meaning when no word matches (memory and message recall, search ranking, notes).

### The Sense core (`kiwibro/sense/`)

- **Questions it answers**: how close in meaning two texts are (static word-piece embeddings);
  which behaviour class a sentence falls in (a small trained probe, `probe`); whether a text is
  going round in circles (the share of repeated four-word runs, `repeat`); whether two texts share
  wording (byte trigrams, any language, `lexical`).
- **Methods** of `kiwibro.sense.Sense`: `embed`, `coverage`, `similarity`, `lexical`, `closeness`,
  `nearest(query, texts, limit, floor)`, `rank`, `probe`, `repeat`. Texts are cut at 4,000
  characters; a small cache keeps 1,024 embeddings.
- **One core, two engines.** The core is written in freestanding C (`core.c`) and compiled to
  WebAssembly (`build.sh` → `static/sense/sense.wasm`, committed so that nobody needs a compiler).
  The data (vocabulary, embeddings and the probe) is `static/sense/sense.bin`, built by
  `scripts/sense/` (`build_blob.py` from a model2vec model, `train.py` for the probe). On the
  server, `KIWIBRO_SENSE_ENGINE` (`auto`, `wasm` or `python`) picks the WebAssembly core when the
  `wasmtime` package is installed and otherwise `pyengine.py`, a Python twin that gives the same
  results. `pyengine.py` calls the native core rather than the twin's loops when it is loaded.
  The browser always runs the WebAssembly file (`static/js/sense.js`).
- **Meaning matches.** `memory` (`MEANING_MATCH` 0.41) and `context` recall (§6) use Sense to
  find the one memory or earlier message that answers the question in other words. Search ranking
  adds Sense closeness to the word overlap (§7).
- **Native core (optional).** The dependency-free Rust crate in `native/` accelerates the Python
  Sense engine's helper forward pass, embedding sums and hashed-feature sums. `kiwibro/native.py`
  searches `KIWIBRO_NATIVE_LIB`, then the package directory, then `native/target/release/`;
  missing or unloadable libraries fall back to Python, and `KIWIBRO_NATIVE=0` disables the core.
  `scripts/install.sh` builds it offline when cargo is installed. The Python twin remains the
  reference; CI tests both modes.

### Helpers (`sense/helpers.py`, `readings.py`)

Five tiny trained deciders ride in `sense.bin` as extra sections (tags starting with `H`) and
run in the same core, on the server and in the browser. They never write text and never call
the language model, so they read every message the same way whatever model is loaded, in a few
milliseconds on the CPU. Each is a hashed feature table (int8) feeding one small hidden layer.

| helper | reads | decides |
|---|---|---|
| `Hlng` | one text (word and character pieces, accents kept) | which of 55 languages it is in |
| `Hmsg` | the message | intent (10 kinds), web need (`none`, `own`, `asked`, `live`, `lookup`), time (`none`, `clock`, `now`, `recent`, `past`, `future`), topic (18), and whether it says something about the user worth keeping (`fact`, `preference`, `passing`, `unsure`) |
| `Htag` | each word of the message | time phrases, demands on the answer (format, length, audience, tools) and the words that name its subject |
| `Hshf` | the exchange before and the message | `followup`, `same` topic or `new` topic |
| `Hrel` | a saved memory or note and the message | whether the item bears on the message |

`readings.py` turns their readings into decisions made in code:

- **English only.** `Helpers.language` judges only what the user wrote: code, links, paths,
  file names and quotations are taken out, short messages in the Latin script ("ok", "ciao")
  pass, and English around foreign words is English. A message that is not English gets one
  fixed reply asking for English (`readings.ENGLISH_ONLY`, naming the language when the helper is
  sure), written by code before any model is asked; the reply's meta carries
  `english_only` and the language code. The `english_only` setting (on by default) turns it off.
- **Search first.** A search the word rules want is dropped when `Hmsg` is at least 0.9 sure the
  message needs no web (`WEB_NOT_SURE`) and the user did not say to search; a message the word
  rules miss is searched when the chances `Hmsg` gives "asks for a search" and "needs live data"
  add up to at least 0.5 (`readings.web_need`, `WEB_SURE`), it is not a follow-up and it names
  no file, path or link (Kiwibro opens those with its own tools). With the
  word rules this catches 63% of the held-out messages the teacher says need a live search (the
  word rules alone catch 31%), and the searches it adds are right at least as often as theirs.
- **Memory.** Facts are not captured from a message `Hmsg` is at least 0.7 sure is hypothetical,
  about someone else or a passing mood (`KEEP_SKIP`). A memory or note that only shares a word
  with the message is left out when `Hrel` is at least 98% sure it does not bear on it
  (`RELATE_FLOOR` 0.02: dropping a true memory costs more than letting a lookalike in); pinned
  items and the user's profile always stay.
- **Follow-ups and the same subject.** When `Hshf` reads a message as carrying on the
  conversation (a follow-up such as "and in Rust?", or another question on the same subject:
  `readings.continues`), memories and notes are looked up with the exchange before it as well.
  The helpers start no search from a bare follow-up (`readings.follows_up`).
- **The turn's note** gains up to three lines: the demands the answer must honour, the dates the
  message means (`resolve_time` works "last week", "since March", "3 days ago" out from today's
  date), and, when `Hshf` is at least 0.85 sure the topic changed (`NEW_TOPIC_SURE`), that the
  message stands on its own. `Hshf` is the least certain helper. On held-out real conversations
  it agrees with the teacher on 62% of pairs across the three readings (the teacher, asked
  again with the options reordered, agrees with itself on 87%); most of the gap is the line
  between a follow-up and a standalone question on the same subject, which Kiwibro treats
  alike. Carrying on versus a new topic it gets right 86% of the time (teacher: 96%), and at
  0.85 a marked new topic is right 94% of the time: two of 888 held-out pairs had a follow-up
  marked new.

The whole reading is in `done.inference.reading`; intent and topic are recorded there but no
code decides on them yet. Without the helpers in `sense.bin`, or with
Kiwi Sense off, every function gives a neutral answer and Kiwibro behaves as before.

Training (`scripts/helpers/`, run on Google Colab): `label.py` collects real messages from open
chat datasets and has a teacher model label them (intents, web need, time, topic, keep, phrases,
topic shifts, which memories bear on a question; eight messages to a prompt for the message
fields). Real conversations hold too few short follow-ups, so for other real exchanges the
teacher also writes five next messages of set kinds (an elliptical follow-up, one that points
back, one on the same subject, a new topic, a short new topic). `train.py` trains each head
with the feature table quantised while training, keeps every conversation on one side of the
held-out split, packs the heads into `sense.bin` and reports how often each agrees with
held-out labels and how Kiwibro's decisions come out at its own thresholds. The language helper learns from labelled sentences in 55
languages, with English full of names, code words and quoted foreign phrases so that it does not
turn English back.

### Steering (`steer.py`, `agent._steer_reply`)

Steering notices a reply that goes wrong and writes the correction for the model. A sentence is
a problem only when the facts of the turn say so:

| verdict | the reply | when it is a problem |
|---|---|---|
| `other_identity` | speaks as another assistant ("I am ChatGPT") | always |
| `adopted_user` | speaks as the user ("I am <the user's name>") | always |
| `denial` | says it cannot do what a tool it has can do | when that tool is available this turn and no tool has run |
| `unbacked_claim` | claims an action that did not happen ("I've saved the file") | when no tool has run this turn |
| `unkept_promise` | announces a step and stops ("Let me search for that.") | when the reply ends there without a tool call |
| `meta_leak` | talks about its instructions ("The user is asking about …") or copies the turn's note | when it opens the reply, or when it repeats the note |
| `off_topic` | answers the previous question again | when the new question is about something else |
| `wrong_result` | gives a different number than the sum works out to | when Kiwibro calculated the sum itself (below) |

Each verdict carries a short note for the model. The agent reads the opening of a streamed reply
(the first 500 characters, `EARLY_CHARS`), checks each finished sentence there, and stops the
stream at a wrong one (`Agent._read_opening`). A reply that is wrong at the end is retried once
with the note at a temperature of 0.3 (`RETRY_TEMPERATURE`); if the retry fails the same way,
`steer.repair` removes the offending sentences. The verdict kinds appear in
`done.inference.steered` and in the chat as a *Kiwi Sense caught it* line.

Some mistakes need no second attempt, because code knows the right text. Such a verdict carries a
`rewrite` and the sentence is replaced where it stands: a reply that repeats the user's own words
back as its own (“My dog is named Biscuit”) is turned round (“Your dog is named Biscuit”), and a
reply that ignores facts the user just stated becomes a one-line acknowledgement of them.

### Kiwibro does it itself (`agent._act_instead`, `compute.worked`, `plan.search_request`)

What code can do for certain is not left to the model:

| the message | what Kiwibro does before or after the model replies |
|---|---|
| asks for a sum or unit conversion (“12% of 480”, “26.2 miles in km”) | `compute.worked` calculates up to three of them (`MAX_WORKED`) and puts the exact results in the turn's note; `compute.gives` then checks the reply states them |
| asks to search, or asks about the world as it is now, and the model called no web tool | makes the search and hands the results to the model. Never for the user's own things (notes, files, memories) |
| dictates a note, or says “save that as a note”, and the model called no `note` tool | saves the note (origin `kiwibro`) and tells the model it is saved |
| states facts about the user | saved before the reply (§6); the model is told what was just learned |
| holds several questions | they are listed in the turn's note (up to five), and a reply that skips one is asked for it once |
| asks who Kiwibro is or what it can do | a tool call is refused: the answer is in the prompt |

A stand-in action shows in `done.inference.acted_instead` and as a chip under the reply. When a
final answer repeats text the model already wrote earlier in the turn, the earlier piece is
emptied and a `retract` event removes it from the page. A reply wrapped in `<answer>`, `<output>`
or a similar tag is unwrapped (`toolcall.unwrap`), in the stream as well.

Per-model habits are kept in the `model_traits` table (schema v8: model, kind, count, last
time). A model that was corrected often is reminded of its habit at the start of later turns
(`Agent._standing_reminders`, in a volatile note, never in message 0). Circling is a habit too:
`LOOP` counts the replies a model went round in circles in, and from `LOOP_HABIT` (2) the
model's requests are sampled against repetition. `LOOP` is not a verdict: the reply itself is
judged by the degenerate-output check (§7), and the trait only changes how that model is sampled.
Traits are read over the last `TRAIT_DAYS` (30) days.

---

## 4b. Kiwi Mind

Kiwi Mind is the model every chat runs on. The user never selects, loads or switches
anything in it; the model picked in the header is a helper for it.

The desktop and CLI start the native Gemma 4 E4B build. Its checked trunk, image projector,
and draft head live in `<data>/mind/candidate/`. One managed llama.cpp process serves chat,
tool calls, vision, and memory requests. The app retains source-labelled transcript excerpts
as the active context fills. [Native pack, training, and verification](MIND-CANDIDATE.md)

### Archived Kiwi Mind 3.0 architecture

The following describes the earlier archived stack. [Archived model files](https://huggingface.co/yunusemrejr/kiwimind/tree/archive-spark-qwen-3.1)

- **Base.** Spark X2.6 4B (Apache-2.0, `XHToken/Spark-X2.6-4B` on Hugging Face): 36
  transformer blocks, width 2,560, vocabulary 131,072. The release is text only. Every
  weight was fine-tuned on Kiwibro's own practice conversations, then quantized to GGUF
  IQ2_M, about 3.2 bits per weight.
- **Layers.** A route layer and eight skill layers, all activated LoRA adapters (aLoRA,
  rank 16) on blocks 24 to 35. The route layer is `route.gguf`. Each skill is one file,
  `skills/<name>.gguf`: `chat`, `web`, `code`, `terminal`, `computer`, `tools`, `write`
  and `see`.
- **Vision.** `vision.gguf` holds a CLIP ViT-L/14 image encoder (224 px, 256 tokens per
  picture) and its two-layer projector. A message with a picture is answered under the
  `see` skill, so no separate vision helper is needed.
- **Files.** The pack lives in `<data>/mind/`: `kiwimind-trunk.gguf` (1.64 GB), the
  route and skill files, `vision.gguf` and `manifest.json`. The manifest lists each file
  with its size and SHA-256, the engine (`"llama"`), the skills, `route.heavy_at`, the
  vision file and the context length (`ctx`, 16,384).

### How a reply is made

- **Route first.** Every assistant turn opens with a route in the thinking channel, for
  example `<think>code light act</think>`. It names the skill, whether the request is light
  or heavy, and whether the reply says something or acts. A grammar holds the route to
  that form.
- **Route then generate.** Kiwibro asks for the route under the route layer. Then it
  asks for the reply under the routed skill's layer, which switches on after `</think>`.
  Once the skill is known, a forced call or a reply with tools disabled already has a
  complete route and goes straight to generation.
- **Shared reading.** Everything before `<think>` is read by the shared model alone, so
  changing the skill between turns re-reads nothing. Each reply's route is kept, and later
  prompts repeat it exactly, so the server keeps what it has already read.
- **Skill and weight.** The first reply to a user message chooses the skill and weighs the
  request. The tool steps that follow keep both and only choose between saying and acting.
- **Heavy.** The route request also returns the probability of the word "heavy". At or
  above `route.heavy_at` the request is heavy. A heavy request answered in words goes to
  the helper model if the user chose one. A step that acts stays with Kiwi Mind.
- **Tool calls.** When the route says act, the reply opens with `<tool_call>`, and a
  llama.cpp grammar holds the call to the tools on offer and to valid JSON.

### The engine: llama.cpp

- **Server.** Kiwibro starts one `llama-server` on `127.0.0.1`, at a free port with a
  random key. It is a llama.cpp build of the kind the direct engine uses: the GPU build
  when the GPU switch is on, otherwise a CPU build. It ends with Kiwibro.
- **Slots.** The server has three slots: two for conversations (the least recently used
  one gives way) and one for Kiwibro's background requests. The slots share one KV cache
  budget and the context length from the manifest.
- **Layers.** The layers are loaded as LoRA adapters. Each request names the layer that is
  on in its `lora` field: the chosen one at scale 1, the others at 0.
- **Memory expert** (`mind/little.py`). A trained Qwen3 0.6B GGUF at Q4_K_M starts on demand
  in its own loopback `llama-server`, on two low-priority CPU threads with thinking disabled.
  It uses a short extraction prompt and sends its proposed facts through the existing
  source-grounding and conflict checks. Background work yields to chat and the server exits
  after five idle minutes or when Kiwibro stops. An existing stock Qwen3 installation can
  still serve memory jobs if the trained expert is unavailable.
- **Earlier Qwen3 stack.** Kiwi Mind 2.0.1 has a separately verified trunk, control head,
  action unit and seven skill adapters. It starts lazily with the bundled WebAssembly host
  on Node.js when the Spark stack is unavailable. Spark reads pictures and keeps its own
  automatic adapter selection.

### In the app (`mind/service.py`, `pack.py`, `llama.py`, `conductor3.py`, `render3.py`)

- **Packs.** `Pack.check()` verifies files against their manifests and caches the result until
  a file changes. The primary, text fallback and memory packs are fetched independently from
  the Kiwi Mind Hugging Face repository and can resume interrupted downloads. Older installs
  can add the two Qwen packs without downloading the Spark weights again.
- **Leading.** `LLMClient` uses `Conductor3` with Spark or the older conductor with the text
  fallback. The agent gives Kiwi Mind its tool catalog and applies the same argument, workspace
  and approval checks to calls from either engine. The Hugging Face model card records the
  three model lineages. Each has its own tokenizer, weights and runtime state.
- **Checked in code.** What a small model gets wrong in form is caught by the app, for
  every brain. A damaged tool call is refused before it runs (`toolcall`,
  `prompts.DAMAGED_CALL`). A written file is parsed (`syntaxcheck.check`: Python by
  `compile`, JSON, TOML, `bash -n`, `node --check`, confined like the file tools); a
  problem goes into the tool result and, if it is still there at the end, under the reply
  (`_report_broken_files`). A reply written while the web could not be reached starts with
  `prompts.NO_CONNECTION_LINE`, and markers with no source behind them are removed
  (`_honest_reply`, `grounding.without_unsourced_markers`). A reply that names a file of
  the user's message in a turn where no tool ran gets `prompts.NOTHING_DONE` under it
  (`_report_nothing_done`). The prompt keeps the layout the skills were trained on
  (`render.split_notes`, the clock line, the order of the first blocks).
- **Images.** A pack with vision layers answers pictures itself, under `see`. Without them,
  a picture goes to a helper that can see.
- **Utility work.** The memory extractor marks eligible jobs with
  `little.background("memory")`. The trained memory expert is preferred for these jobs, with
  the native engine too: the main model has one slot, and a memory pass on it would replace the
  chat's prompt there. The expert waits while the main model is answering.
  Summaries and other utility jobs use the active main model or the selected external helper.
- **API.** `GET /api/mind` reports `usable`, `installed`, `version`, `bytes`, `engine`
  (`"llama"` or `"wasm"`), `vision`, `node` (null for a 3.x pack), the state of the host,
  the helper, `little` (`available`, `running`, `pid`, `port`, why it is not used) and a
  running download. `POST /api/mind/download` fetches the pack and
  `POST /api/mind/download/cancel` stops that. `/health` carries `mind`, with the little
  helper under `mind.little`. A turn's stream
  carries `brain` events naming who writes: `kiwimind` with its skill, or the helper.

### Training

`scripts/mind/train3.py` trains a 3.x pack on a cloud GPU, one stage per run:

| Stage | What it does |
|---|---|
| `judge` | The teacher marks real first messages light or heavy. |
| `trunk` | The full fine-tune of Spark X2.6 4B on the practice conversations. |
| `gguf` | Conversion to GGUF and quantization to IQ2_M with an importance matrix. |
| `adapters` | The route layer and the text skills, trained on the quantized trunk. |
| `vision-features`, `vision-a`, `vision-b` | CLIP features of the photographs, then the projector alone, then the projector with the `see` skill. |
| `eval` | Held-back loss, route accuracy, tool calls and the heavy threshold. |
| `export` | The pack folder and its manifest. |
| `parity` | First tokens from `llama-server` against the training code, pictures included. |

The first pack: held-back loss 1.46 as downloaded, 0.74 after the fine-tune, 0.99 at IQ2_M
and 0.95 with the layers on; the route names the right skill for 93% of held-back replies.
Packs before 3.0 were trained by `scripts/mind/train.py`, described below.

### Packs before 3.0

This part covers the 2.x format: `kiwimind-trunk.fkm`, `skills/*.kms`, `head.kmh`,
`units.kmh` and `tokenizer.json`. `Pack.engine()` returns `"wasm"` for it, and `_build()` in
`service.py` then builds `MindHost`, `MindClient` and `Conductor`.

- **Trunk.** Qwen3-0.6B (28 layers, width 1024, 151,936 words), trained further with its
  weights held on the 4-bit grid they are stored in; the embedding table is 8-bit. One file,
  `kiwimind-trunk.fkm`, 413 MB.
- **Skills.** Seven LoRA sets (rank 16) on layers 16 to 27: `chat`, `web`, `code`,
  `terminal`, `computer`, `tools`, `write`. One file each, `skills/<name>.kms`, 8.7 MB.
  Layers 0 to 15 do not depend on the skill, so their reading is done once and kept.
- **Control head and action unit.** `head.kmh` (0.9 MB) reads the state entering layer 16
  and gives eight scores: one per skill and one for "heavy". `units.kmh` (0.8 MB) gives how
  likely the reply is a tool call and which tool it expects. The manifest's `open_at` names
  the reading from which Kiwibro opens a reply as a tool call, when the held-back cases show
  that this helps.
- **Engine.** `kiwimind.c`, one C file without dependencies, compiled to WebAssembly by
  `build.sh` in three builds, committed. `host/host.mjs`, a Node program without packages,
  serves the engine on a random port of `127.0.0.1` behind a bearer key, and leaves when its
  stdin closes.
- **Host.** `MindHost` starts the host with four slots and half the processor's threads
  (2 to 8). It needs Node.js 18.14 or newer (`find_node`: the PATH, then nvm); without it the
  selected model answers.
- **Skill switch.** With a 2.0 pack (`"scoped": true` in the manifest) a switch costs
  nothing. With an older pack the conductor changes skill only when the new one leads by
  `SWITCH_MARGIN` (0.15).
- **Training.** `scripts/mind/train.py` runs on one GPU in seven stages: `gen`, `trunk`,
  `skills`, `head`, `eval`, `export`, `parity`. `heavy.py` then trains the head's heavy
  score on states read from the running host.

---

## 5. Context management

Token estimation (no tokenizer dependency): `estimate_tokens(text)`, roughly
`ascii_chars / 3.6 + non_ascii_chars * 0.9` (C-speed counting: `str.isascii`
fast path / one `encode('ascii','ignore')` pass), plus 4 tokens per message
overhead and a 1.1 safety factor on totals. Server-reported `prompt_tokens`
calibrate the estimator per model (EMA, clamped 0.75–1.4), so budgets track the
real tokenizer instead of drifting with the heuristic.

Budget per request:

```
model   = the model's record: loaded_context_length if loaded, else its trained context
context = loaded context (or min(max_context_length, 32768) when not loaded)
reserve = min(settings.max_output_tokens, max(512, context // 8))
budget  = max(1024, context - reserve - 512)                      # context.compute_budget
```

The tool schemas render outside the messages (~3.5k tokens for the auto set), so
`prepare(..., reserve_tokens=…)` keeps them out of the message budget and compaction
starts before the window overflows. When the auto set would take more than 35 % of the
budget (a small window that cannot be enlarged), the minimal set is sent instead
(`AgentManager._tool_list`); other tools still run when called by name.

**Messages longer than the window.** A user message over ~40 % of the budget (3.6 characters
per token, at least 4,000 characters) is stored in the document library (`library.stash_text`);
the user message's meta gets a fixed `prompt_text` (head + tail + the handle to
`doc_read`/`doc_search` the rest) that `to_llm_message` sends instead, so the prompt stays
KV-stable. The transcript, the episodic index and memory extraction keep the full text.
Messages up to 400,000 characters are accepted.

History sent: system prompt + retrieval memory block + notes block + messages with
`seq > conversation.summary_through_seq` + newest user message. Tool transcripts are
included (they are part of the past) with age-decayed caps: the 2 newest tool
results keep ~4000 chars, the next 4 get ~1200, older ones ~300 (head+tail, so
conclusions survive), so stale tool output does not dominate a long prompt.
Inside one turn, tool rounds after the first reuse the prepared context via
`ContextEngine.extend` (append-only, full `prepare` fallback past the trigger)
instead of rebuilding history from SQLite every round.

Automatic compaction (`ContextEngine.prepare`):

1. Compute estimate at ~75 % of budget before every LLM call. If over, summarise
   only the oldest slice needed to land at ~92 % of the trigger (keeping at least
   the last 4 messages verbatim, and more whenever that suffices) into
   `conversations.summary`, merged with the previous summary, advancing
   `summary_through_seq`. The summariser's transcript represents the whole
   segment (per-message caps shrink adaptively) so old detail is condensed, not
   dropped unseen. One summariser call, non-streaming, bounded (summary ≤ 600
   tokens). Repeat up to 3 passes if needed.
2. If still over: drop old tool results first, then hard-trim oldest messages, and
   set a `trimmed` flag. The user sees only a subtle "context compacted" chip.
3. Keep the newest user message and the last assistant reply always. Compaction never
   summarises the request being worked on (a long tool turn would otherwise fold the
   user's own message into the summary), hard-trimming keeps it, and a mid-turn
   compaction (`extend` past the trigger) keeps the turn's note.
4. On a context-limit HTTP 400 from the model server (`ContextLimitError`): summarise half of
   the remaining history and retry; after 2 failures truncate to system prompt + last 6 messages
   and retry.

The UI receives `event: context {used, budget, percent, compacted}` after context
work and on `meta`, rendered as a minimal ring/bar near the composer.

### Session ledger (`ledger.py`)

A summary keeps the gist and loses the detail, so a long chat also gets an exact index that
no model writes.

- **Rows.** Every message is stored word for word (table `messages`). On top of that the
  agent adds one `ledger` row per step: `record_user` for what was asked, `record_tool` for
  a file that changed, a command that ran (with its exit code), a page that was read, a note
  or a task. The row comes from the tool name and its arguments, so it is always exact.
- **In the prompt.** `block()` lists the steps that the rolling summary has already
  covered (`summary_through_seq`), grouped as *Asked*, *Files changed*, *Commands*,
  *Pages* and *Notes and tasks*, each entry with its step numbers, in at most 1,400
  characters. Over that budget the oldest entries of the longest line go first and the
  line says how many were dropped. The block only grows at a compaction, so the prompt
  prefix stays cached between turns.
- **Reading a step again.** `recall("step 14")` or `recall("steps 14-16")` returns those
  messages in full (`step_text`, up to 6,000 characters each), labelled *this chat, step
  14, tool result*; `recall("words to find")` searches the whole chat as before.

---

## 6. Memory

Durable, global (not per conversation), SQLite-backed.

Schema: `memories(id, kind, content, normalized, tags, source_conversation_id,
confidence, pinned, created_at, updated_at, last_used_at, use_count, origin)` with FTS5
index. Kinds: `fact`, `preference`, `project`, `person`, `decision`. `origin` (schema v4):
`you` (added or edited in the Memory sheet), `chat` (the `remember` tool), `learned`
(background extraction); NULL for older rows. The sheet labels each memory with its origin
and links back to the chat it came from.

- **Extraction**: after each completed assistant turn (after `done` is emitted), if
  enabled, the chat is queued for one background worker. It runs once no reply has
  streamed for `MEMORY_IDLE_S` (20 s) and no warm-up runs, one chat at a time, and a reply
  starting cancels it mid-request (the chat is re-queued; the watermark is untouched).
  It runs only when the pending window holds a memorable user statement or is full
  (`memory.worth_extracting`; see `docs/MEMORY.md`); otherwise the watermark stays put.
  Measured through the model server on a CPU-only laptop: an extraction beside the next reply
  slowed its first token from 2.8 s to 8.4 s and stored a fact that reply had just changed. The
  worker asks the selected model for strict JSON operations
  (`{"ops":[{"op":"add|update|delete","id?":"...","kind":"...","content":"..."}]}`)
  given the last few turns plus a compact list of existing memories (top ~40). With no
  helper selected and the little helper present it asks that one instead, with its own
  prompt (the user's words only, worked examples, answers as `kind | User ...` lines);
  `memory.lines_to_ops` reads the lines as `add` operations and drops any line that is
  not about the user or names something the user did not write.
  Validate: content 3–300 chars, kind whitelist, no duplicates, max 5 ops applied
  per turn; cap 400 memories total (prune oldest low-confidence non-pinned).
- **Dedupe**: normalise (lowercase, collapse whitespace, strip punctuation) and
  compare with `difflib.SequenceMatcher` ≥ 0.86 or token Jaccard ≥ 0.72; merge by
  keeping the clearer/longer content and bumping `updated_at`.
- **Retrieval for prompt**: pinned memories first, then FTS5 matches for the newest
  user text, then most recently used; render compact bullets under
  `## Memory` capped at ~800 tokens. Mark retrieved memories' `last_used_at`.
- **Recall by meaning**: when no memory shares a key term with the message, the one memory
  that answers it in other words is added (`memory._meaning_matches`: the closest memory by Kiwi
  Sense, only at `MEANING_MATCH` 0.41; "my wife" finds "married to Selin"). One-line memories give
  Sense little to read, so only the closest one rides.
- **Explicit remember tool**: `remember(content, kind, action, old)` writes immediately.
  `action: save` (default) adds or merges; `update` replaces the memory `old` refers to
  (words from it or its id; ≥ 50 % of its key words must match) — "I moved to Ankara"
  rewrites "lives in Istanbul" instead of adding a contradiction; `forget` deletes the
  memory the content refers to (pinned memories are kept and the model is told so).
  Saves and updates must be grounded in what the user said in the chat
  (`memory.grounded`), and facts about the assistant itself are refused — small models
  otherwise store "Kiwibro is a local AI agent…".
- **The user's memories are protected**: extraction never deletes a `you` or pinned
  memory, and pruning at the cap never evicts them.
- **Titles**: conversation titles are derived deterministically from the first user
  message (fast, no extra model round-trip); a model-written title is accepted only
  when it validates, so `done` never waits on it.
- **User control**: memory sheet with search, add, edit, pin, delete, and a
  "forget all" action; an SSE `memory` event tells the UI to refresh counts.
- Model swap or a new conversation never touches memories or past messages; the
  transcript stores the model used per message but is otherwise immutable.

### Earlier messages and recall by meaning

When a question refers to an earlier exchange, `context.py` recalls it. The order is: the chat's
newest messages that share words with the question; then, when none does, the messages that
answer it in other words (`context._recall_by_meaning`: the newest 240 messages of the chat are
compared with Kiwi Sense, and a match needs `MEANING_RECALL_MATCH` 0.44); then the words of the
two newest messages. Recalled messages are put in the turn note, not in message 0.

### Notes

A note is a longer page: a title (at most 120 characters, otherwise its first line), a markdown
body (at most 20,000 characters) and up to eight lower-case tags. Notes live in the `notes` table
with a full-text index (`notes_fts`, schema v6); the notes list is ordered pinned first, then by
last change. The user writes notes in the Notes panel; the model writes them with the `note` tool
(`note(action, title, content)`), which records the chat as `source_conversation_id`. The
notes block of a turn holds the two notes that match the message best, at most 600 characters
(`Notebook.relevant`, `Notebook.render_block`).

---

## 7. Agent loop & tools

`POST /api/chat` starts a worker thread per turn that pushes SSE events into a
queue; the HTTP response streams that queue. Events and approval flow are in
`docs/API.md`.

Tool rounds per turn are configurable (`max_tool_rounds` setting, default 16, range 1–32). After the final step, append a short note if truncated.
Every assistant tool-call message is stored; every tool result is stored as a
`tool` message (content capped). Reasoning text is stored on assistant messages but
not re-sent as history.

Tool catalog (OpenAI function schemas): `tools.TOOL_SPECS` holds 47 tools; `tools.AUTO_TOOLS`
is the set of 23 sent by default (Kiwi Mind always gets all of them, §4b). The main entries:

| tool | args | permission default | notes |
|---|---|---|---|
| `web_search` | `query`, `max_results?` (1–8) | auto | providers in tiers (below); results ranked by words and meaning; 10 min cache |
| `fetch_page` | `url`, `max_chars?` (≤8000) | auto | http(s) only; SSRF guard (reject localhost/private/link-local/IPv6 unique-local, re-resolve redirects); readable text |
| `read_file` | `path`, `start?`, `end?` | auto | workspace-sandboxed, ≤200 KB |
| `list_files` | `path?` | auto | depth ≤ 2, ≤ 200 entries, hidden-heavy dirs pruned |
| `write_file` | `path`, `content` | ask | workspace-sandboxed, mkdir parents, ≤256 KB, preview in approval card |
| `replace_in_file` | `path`, `old`, `new` | ask | exactly-one-match replace, workspace-sandboxed |
| `run_command` | `command`, `cwd?` | ask | cwd inside workspace, 60 s timeout, 6 KB output cap, blocklist |
| `remember` | `content`, `kind?` | auto | writes memory immediately |
| `note` | `action`, `title?`, `content?` | auto | saves, appends, reads and searches notes |
| `component` | `action`, `query?`, `name?`, `path?`, `values?` | ask | searches the component library, shows a part, writes a kit into the workspace |

### Tool layer

Tools live in `kiwibro/tools.py` (`ToolSpec` catalog) with implementations split by
domain: `kiwibro/research.py` (parallel `multi_search`/`fetch_pages`/`web_research`
evidence packs with `[n]` citations, URL dedupe + term-overlap rerank, fetch cache),
`kiwibro/codebase.py` (`glob_files`, `file_outline`, atomic `apply_patch` with diff,
`file_manage`, `multi_command` pipelines, read-only `git`, sandboxed
`run_python`/`run_javascript` snippets in `.kiwibro-sandbox/` scratch dirs),
`kiwibro/desktop.py` (`system_info`, `disk_usage`, `open_path`, `clipboard`, `notify`,
`screenshot` — all degrade with a plain message when the desktop binary is absent),
`kiwibro/delegate.py` + `kiwibro/routing.py` (capability registry over the engine's model
records; `model_info`, `delegate`, `describe_image` and map-reduce `study_file` keep the main
model in charge while the *smallest adequate* installed model answers bounded side-questions,
loaded for the call and unloaded after it). Persistent terminals (`terminal_session`), grep
(`grep_files`) and batched reads (`read_files`) ride on `kiwibro/sandbox.py`; the persistent
`task_board` and the multi-tab `browser` ride on `kiwibro/tasks.py` / `kiwibro/browser.py`.
Optional plug-ins register through `kiwibro/extensions.py` into the same catalog.

Browser tabs are scoped to a chat and kept in memory. `follow` uses the link number from the
current page, `navigate` accepts a URL in an existing tab and `back` restores the previous
observation without a new request. The default mode reads HTTP first and runs Chrome for an
empty JavaScript shell. The `headless` mode uses a temporary Chrome profile, disables direct
browser networking and brokers bounded public GET and HEAD requests through `browser_render.py`.

Efficiency rules of the loop:

- **Tool profiles** (`tool_profile` setting: auto/full/minimal/coding/research/
  desktop) send a task-shaped schema subset per turn — fixed for the turn so the
  prompt prefix stays cache-stable — minus user-denied tools.
- **Parallel batches**: approvals are sequential, then independent read/web calls
  run concurrently (`MAX_PARALLEL_TOOLS`); writes/commands stay serial. Results
  are recorded in original call order.
- **Loop guard**: an identical (tool, args) call is refused on its third repeat in
  a turn; bursts of writes/deletes are graded by `safety.decide` against
  `MAX_WRITES_PER_TURN` (escalating to ask, or deny in autonomous mode).
- **Result shaping**: long outputs are head+tail truncated before storage; the
  context engine additionally decays stale tool results with age.
- **Steering**: `POST /api/chat/steer` queues a user note mid-turn; the worker
  persists it as a user message at the next round boundary (SSE `steering`).
- **Safeguards**: `apply_patch` is all-or-nothing; every write-risk call is
  checkpointed first (see below); recursive deletes refuse
  >100 entries at once; snippets run without a shell under timeout/output caps.
- **Turn stats**: `done` carries `stats {tool_calls, tool_rounds, duration_ms}`.

Web search (`search.py`): six providers, in three tiers. Tier 0 is Yahoo and Brave; tier 1 is
Bing (HTML) and DuckDuckGo; tier 2 is Wikipedia and Bing RSS, the strict providers. Each tier is
queried in parallel, and the next tier runs only when the results so far are too few. A provider
that is blocked goes into a cooldown of 120 s. Each provider call has an 8 s timeout. The merged
results are deduplicated and ranked by the words they share with the query and by Kiwi Sense
closeness (`search.best_first`), so the result that answers the query is first. Requests carry a
desktop Chrome user agent and `Accept-Language: en-US,en;q=0.9`. `fetch_page` returns the page's
text.

Follow-up searches are completed before they run (`research.anchor_query`): a query that only
points at something ("how old is he") gets the subject the conversation is about added, when the
subject is named in earlier messages.

### Scheduled prompts (`schedule.py`)

The `schedule` tool (actions `add`, `list`, `remove`, `pause`, `resume`; it asks before it changes
anything) stores a prompt with a time: `in N minutes|hours`, `at HH:MM`, `YYYY-MM-DD HH:MM`,
`every N minutes|hours` (five minutes at least), `daily at HH:MM`, `every WEEKDAY at HH:MM`.
`ScheduleStore` keeps at most 50 entries of up to 2,000 characters in `schedules.json` in the data
folder, written atomically. `ScheduleRunner` looks every 30 seconds and runs the oldest due entry
as an ordinary turn in the conversation that created it (`AgentManager.run_scheduled`; if that
chat was deleted, in a new one with the same privacy), one at a time and only while no reply is
being written and the window has not been closed. The first line
of the answer goes out as a desktop notice. An entry that came due while Kiwibro was closed runs
once after the start; one that is more than a day late is moved to its next time instead.

A scheduled turn runs with nobody there to approve it: a call that would ask for approval is
refused with a result that says so, and the `schedule` tool itself is refused, so a scheduled
prompt cannot create or change scheduled prompts. `GET /api/schedules` lists the entries;
`PATCH` and `DELETE /api/schedules/<id>` pause, resume and remove one.

### Tool-call pipeline for small models

Small (1–4B, heavily quantised) models are the design target, so every call passes a
pipeline that turns near-misses into valid calls and keeps actions reversible
(`agent._prepare_tool_call` → `run_one`):

1. **Rescue** (`kiwibro/toolcall.py`). Arguments go through a lenient JSON parser
   (single quotes, bare keys, missing/trailing commas, comments, Python literals,
   unescaped inner quotes, missing closers). Tool names resolve through aliases and
   fuzzy matching (`websearch`, `bash`, `functions.web_search`); argument names map
   onto the schema (`q`→`query`, `file`→`path`, `start_line`→`start`); values are
   coerced and clamped to it (`"20"`→`8` for `max_results`); `{"arguments": {…}}`
   wrappers are peeled. A validation error returns the exact signature plus an
   example, and the result notes what was fixed so the model learns the right form.
2. **Text-written calls**. With no structured `tool_calls`, `extract_calls` recovers
   calls written as text: Hermes `<tool_call>`, Qwen `<function=…>`, Llama
   `<|python_tag|>`, Mistral `[TOOL_CALLS]`, harmony `to=functions.x`, DeepSeek
   markers and `tool_code` fences always count; bare JSON, ReAct and `name(…)` lines
   count only for known tools, outside "for example" prose, when the call dominates
   the reply. `StreamFilter` holds call markup back while streaming. A model whose
   record does not declare tool support (`model_info["tools"]` is false) gets the **text
   tool protocol**: a byte-stable manual in message 0 (settings-only tool set) and tool
   history rewritten as plain text.
3. **Decide**. `safety.decide` (policy, command risk, autonomy, breakers) merges
   `guard.inspect_call` (content); the stricter verdict wins. The guard refuses
   web-bound arguments that carry secrets, blocks overwrites containing elision
   placeholders (`# ... rest unchanged`) or clobbering binary files, and escalates
   large shrinks, big folder deletes and overwriting moves.
4. **Checkpoint** (`kiwibro/checkpoints.py`). Before a write-risk call runs, every
   file it may touch is snapshotted, and before a command runs, the workspace files
   it was graded to change or remove (`Decision.targets`: globs expanded, folders
   walked without `.git` and build output, newest 500 first; `git reset --hard` and
   friends copy the working tree). Snapshots go into `<data dir>/checkpoints` (zlib,
   content-addressed, journaled per conversation; ≤512 MB / 20k rows, pruned oldest
   first). `undo_changes` restores the newest change(s), optionally for one path; a
   restore snapshots the current state first, so undoing never loses data.
5. **Execute** under `safety.applied`; `guard.reveal` fills `[SECRET_n]`
   placeholders back in for local write/exec tools only.
6. **Postprocess** (`guard.postprocess`). Secrets in output (provider keys, tokens,
   private keys, URL passwords, high-entropy credential assignments) become stable
   `[SECRET_n]` placeholders held in memory only, so they never reach chat history.
   Output scoring as prompt injection (override phrases, chat-template tokens,
   exfiltration or "don't tell the user" requests, Unicode tag characters) is fenced
   with a warning and taints the conversation for three turns, which makes
   `safety.decide` escalate exec/write calls. Web and document output also has
   chat-template tokens broken up (`< |im_start| >`) and invisible characters removed.
7. **Page** (`library.page_output`). Output longer than ~15% of the context window
   (1.5–8k chars) is stored in the document library as `D<n>`; the context keeps
   head + tail plus `doc_read`/`doc_search` hints, so nothing is lost and small
   windows are not flooded.

An empty reply after tool results gets one transient nudge that is never stored.

**Documents** (`kiwibro/library.py`, separate `library.db`). FTS5/BM25 index with
streaming extraction (PDF via `pdftotext` with a pure-Python fallback, DOCX, ODT,
EPUB, PPTX, XLSX, HTML, Markdown, text, code, CSV, JSON) into ~1k-char chunks that
keep headings and locations (page, lines, slide, sheet). `doc_search` first indexes
new or changed workspace documents (time-budgeted; files over 8 MB via `doc_add`);
`doc_read` pages through a document with explicit `Next:` hints; `doc_list` shows
documents or one outline. Memory stays flat: a 28 MB log indexes with ~3 MB RSS growth.
`convert_document` (`kiwibro/convert.py`) routes conversions to installed tools — pandoc
(text formats), pandoc + WeasyPrint (PDF output), LibreOffice (Office formats), pdftotext
(PDF input) — as fixed argv without a shell, never overwriting (`name-2.ext`). Extension
tools declare the files they create or change (`ExtensionTool.touches`), so checkpoints and
`undo_changes` cover them without name lists. `study_file` extracts through the same
readers and, for long documents, map-reduces over the chunks most relevant to the question.

**Offline compute** (`kiwibro/compute.py`). `calculate` (a core tool) evaluates math
through an allow-listed AST walker (exact big integers, power/factorial guards),
converts units across 12 categories and does date arithmetic; `analyze_table`
profiles, filters, groups and aggregates CSV/TSV/JSON/JSONL by streaming rows with
bounded heaps and reservoir samples.

Extension tools (`calculate`, `analyze_table`, `doc_*`, `undo_changes`) are
`ExtensionTool` records in their modules, registered into the `tools.py` catalog by
`kiwibro/extensions.py`; they carry their own permission default and profile category.

Permission evaluation per call goes through `safety.decide` (below): the result is
`auto` (run), `deny` (refused with reasons the model can act on) or `ask` → create
an approval, emit `event: approval` (with `level`/`reasons`), block the loop until
the user resolves it (`allow`, `always`, `deny`) or 120 s timeout (deny). `always`
upgrades that tool to `auto` persistently (critical actions stay refused).
Approvals are keyed by UUID and live in memory.

Staying on task (`directives.py`): a ledger derived from the user's messages keeps
the goal, the current request, standing constraints and choices ("never push
without asking", "use TypeScript") and what the user changed their mind about.
It rides in the per-turn note when it adds something, so small models keep
following instructions after compaction and topic switches; course changes
("actually…", "instead…") supersede what they overlap. After a turn with real
work (3+ write/exec actions, smart/autonomous) the model gets one transient
checklist from the ledger to verify its work before finishing.

Doing a whole request (`plan.py`): "tell me what X is, then search the web for Y,
and finally write a doc at ~/Desktop/notes/y.md" is split by code into ordered steps
(sequencing words, sentences, list items; what the user says before the first
instruction is context) and each step is classified: *answer*, *web*, *write*, *run*,
*read* or *other* (a constraint code cannot check). A write or read step gets its
target from the message: a path, a place ("on my desktop", from `user-dirs.dirs`) plus
a file name, or a place alone. No model call is involved.

- **Steps in view.** With several steps, or a place outside the workspace, the steps
  and the exact path to use ride in the per-turn note. The UI shows them as a
  checklist (SSE `plan`), ticked off as they finish.
- **Places the user named.** A file tool whose path points at a file the user named
  in this message runs in a workspace rooted at that file's folder, so the call is
  confined and graded there (a new file is *low*: no approval in smart mode). A named
  file may be written or edited; a named folder ("on my desktop") allows reading and
  new files only, never its existing files. A model that drops the folder
  (`raspberry.md`) is routed to the named file. Home itself, credentials, start-up
  files, system folders and Kiwibro's data are never targets. A path outside the
  workspace that the user did not name is refused at once, without an approval card
  for a call that could not run.
- **Progress on the tool result.** When a call completes a step (a search that found
  something, a write to the target), one line is appended to that round's last tool
  result: what is next, or that every tool step is done with the files checked on
  disk and only the parts of the reply not yet given. It is stored, so the next
  request's prefix matches what the server has cached.
- **Verified finish.** When the model stops, code checks the plan: the target file
  exists and is not (almost) empty, web steps searched, each explain-step's topic
  appears in the reply. What is left becomes one transient nudge (at most two per
  turn); a plan that checks out ends the turn without the generic self-check round,
  which only runs for steps code cannot check. A turn that still ends with open steps
  says so in one honest line.
- **Research pacing.** A search nearly repeating one made earlier in the turn (Jaccard
  ≥ 0.6 on its words) is refused with a pointer to the results above. After three
  rounds of searching the result says to answer; after five, or one round after the
  plan's tool steps are done, searches are refused. Seen live: a 4B model searched
  six rounds of near-identical queries ("let me get the details, then produce the
  bulletin") for 30 minutes and never wrote the bulletin. A page that an earlier search
  of the turn already showed keeps its title and URL but not its snippet
  (`research.drop_seen_snippets`): every 500 prompt tokens cost ~15 s of prefill here.
- **Whole files in one call.** While a planned file is unwritten the reply cap rises
  to 6,144 tokens (within the window's free room), so thinking plus the file fit. A
  call cut off by the cap (`finish_reason: length`) is refused instead of run, since
  repaired JSON would save a truncated file.
- **Thinking budget.** A request that should act (a planned tool step is open, or tool
  results are in) may stream 4,000 characters of reasoning before it does; past that it
  is cut and retried once with thinking off and `prompts.ACT_NOW` naming the next step.
  Later rounds think again. Seen live: `spark-x2.6-4b` drafted the same file in its
  thinking for 20 minutes (29,500 characters, the call written out inside the
  reasoning) and never called `write_file`. 30 acting rounds measured a median of 440
  characters (p90 1,640, max 3,540). Switching thinking off re-prefills the prompt once for
  this model (47 s for 1.6k tokens, 190 s for a 6k-token chat; a `/no_think` soft switch is
  ignored), still far cheaper than an unbounded think. Live: cut after ~5 min, file
  written 6 min later, instead of 20+ min and no file.
- **Greetings need no tools.** For "hi" or "thanks" tool calls are refused with a
  one-line reason (small models otherwise read files or the task board to say hello).

Safety (`safety.py`, `sandbox.py`, `guard.py`, `checkpoints.py`):

- **Grading.** `safety.classify_command` reads a shell command the way bash does:
  quotes, comments, heredocs, `$(…)`/backticks/process substitution, pipelines,
  wrappers (`env`, `xargs`, `timeout`, `find -exec`, `bash -c`, `eval`), variables
  and symlinks set earlier on the same line, brace/`$IFS`/ANSI-C tricks, the
  scripts it runs (by `#!` line) and statically decodable payloads
  (`echo … | base64 -d | sh`). It knows where paths point: workspace, regenerable
  build output, the rest of `$HOME`, credentials, start-up files, Kiwibro's own
  code and data (`safety.APP_DIR`, the data dir), system files, and grades
  `safe < low < medium < high < critical`. Credentials, start-up files and
  Kiwibro's own places are recognised before the workspace, so a working folder
  that contains them (`~/.config`, a `~/Desktop` holding the checkout) does not
  unlock them. Removals and in-place edits (`sed -i`, `perl -pi`, `awk -i inplace`)
  of files only known at run time (`xargs`, `find -exec`, `$(…)`) are high; globs
  count every file they match and brace ranges expand; one command that changes or
  removes more than 20 existing files in total is high whatever the route (several
  globs, a loop, `truncate`, `tee`, `ln -sf`, Ruby or inline code that lists folders,
  `zip -m`, `7z -sdel`, scripted `vim`/`ex`/`ed`, `git rm -r`); a symlink is graded
  where it is made, before it is followed; `mv` into `/tmp` is a removal
  (commands get a private `/tmp`); removing a file larger than an undo copy
  (`config.UNDO_FILE_BYTES`) is high. Each graded part carries flags: `loss` (can
  destroy data Kiwibro cannot put back), `outside` (a high part that has to leave
  the sandbox to work), and `Risk.paths`, the workspace files to copy before it runs.
  File, code, desktop and remote tools are graded by `safety.assess`.
- **Policy.** `safety.decide` combines the grade with the per-tool permission
  (`deny` always wins), the `autonomy` setting, graded per-turn circuit breakers
  (mass deletes/edits escalate one level per multiple of the limit), a
  conversation-wide breaker over the last hour (`SESSION_DELETE_LIMIT` = 24
  removals, `SESSION_WRITE_LIMIT` = 120 file changes, so a long unattended session
  cannot spread a spree over many turns), conversation taint from prompt
  injection, and `guard.inspect_call` (stricter wins). Critical is always denied;
  autonomous mode turns every "ask" into a deny with reasons. Denials reach the
  model as `Decision.denial_text()`. `Decision.allow_key` is what "allow in this
  chat" remembers: the tool and the kind of step, without its operands;
  `Decision.can_always` is false for `loss` steps and for anything a breaker,
  taint or the guard escalated, so those are approved one at a time.
- **Confinement.** `safety.confine` wraps commands, terminals and
  `run_python`/`run_javascript` in a transient systemd user scope
  (`MemoryMax`, `TasksMax`) and bubblewrap: read-only root, writable workspace
  (snippets: writable scratch only, no network), private `/tmp`, own PID
  namespace, `~/.ssh`/credential dirs and the session bus hidden. Every layer is
  feature-detected and self-tested; the `sandbox` setting picks auto/strict
  (no network)/off. Start-up files and Kiwibro's code and data that lie inside a
  writable mount are mounted read-only again on top of it, and credential dirs are
  hidden on top (bubblewrap applies mounts in order). A high-risk call the user
  explicitly approved runs unconfined only when it has to leave the box
  (`Decision.escape`: `git push` needs `~/.ssh`, a change outside the workspace);
  an approved removal or edit inside the workspace stays confined.
- **Processes.** `sandbox.run_process` puts each command in its own process group
  and kills the whole group on timeout; stdin is EOF; one env builder drops
  code-injection variables (`LD_PRELOAD`, `GIT_EXTERNAL_DIFF`, …) and sets HOME to
  `safety.tool_home()` (`~/.cache/kiwibro/home`, writable in the sandbox) with
  `GIT_CONFIG_GLOBAL` pointing at the user's `~/.gitconfig`; a user-approved
  high-risk command gets the real HOME.
- **Failure loops.** After 3 failed tool calls in a row the result carries a
  coaching line; after 6 the agent refuses further calls this turn
  (`prompts.TOOLS_PAUSED`) so the model answers instead of guessing until the
  round limit. Refusing keeps the tool list, and so the KV-cached prefix, intact.
- **Degenerate output.** `inference.is_degenerate` watches the streamed tail of
  content and reasoning (near content-free filler, a unit repeated end to end, the
  same sentence line after line, and `loop_start`: a block of up to three lines
  repeated, as in "**The fix**" + the same bullet a dozen times, which it cuts at the
  third copy; markdown markers and case are ignored, fenced code is skipped, lists,
  FAQs and tables never match; and `said_again_at`: a reply that says again what it
  had said, seen when the last 24 words stand in the last line for the third time, or
  the last 48 words anywhere in the reply for the third time, whatever changed between
  the copies), and every 250 characters `inference.is_looping`
  checks for circling deliberation (≥0.15 five-word-phrase recurrence with ≥4 hedges
  per 100 words; code blocks ignored). Kiwi Mind's tool calls never reach that stream (the
  conductor holds them back), so `mind.conductor.CallWatch` checks a call while it is written:
  once a second it names the step on the status line ("Writing page.html · 84 lines") and runs
  `is_degenerate` plus a near-loop test (40 lines that differ only in their numbers) on the
  call's unescaped text, raising `DegenerateOutput(circling=True)`. The agent raises out of the stream (closing the
  stream stops the server generating). A reply that repeated itself keeps its good start (up
  to the block's first copy) and is *continued*: the start goes back as an assistant
  message with `prompts.DEGENERATE_CONTINUE` and anti-repetition sampling
  (`repeat_penalty` 1.15, `frequency_penalty` 0.3) for that request only; the stored
  reply is the start plus the continuation, as the user saw it. A circling reply is
  cleared and redone with `prompts.DEGENERATE_NUDGE`. A second collapse ends the round
  with what is good (or `DEGENERATE_GAVE_UP`). A reply that was saying itself again
  ends at once with what it said first, up to its last whole sentence: the answer had
  been given, and sampling against repetition would garble the figures such a reply
  copies, so it is not continued and the model gets no `LOOP` mark. Nothing degenerate
  is stored.
- **Paths.** Every file-tool path is resolved and must stay inside the workspace;
  a conversation is bound to its own folder (`workspaces.py`, schema v3): a temporary one when
  it is made, or one the user picked; a temporary folder the system cleared is made again,
  empty. The model may switch folders on its own only to a folder the user's message names.
- **Remote.** `remote.py` uses the system ssh/scp in BatchMode; hosts from
  `~/.ssh/config` or `remote_hosts` are trusted, others need approval; commands are
  graded for a server (`sudo` high, wiping `/` or `~` critical).

### Components (`components.py`, `components/library/`)

Ready parts, so a model builds on proven work instead of a blank page. The library is plain
data: one folder per component with a `component.json` (name, kind, title, summary, when to
use it, blanks, next step) and, for a kit, a `files/` tree.

- **Kinds.** A *kit* is a set of starter files whose contents and names may carry
  `{{blank}}` placeholders; a *recipe* is a list of proven steps written in terms of
  Kiwibro's own tools.
- **Areas.** 78 components: `web/` (page, site, form, app shell, PWA, Flask API, FastAPI
  service, 3D scene, hinged panel, music loop), `ui/` (dashboard, data table, chart, flowchart, dialog and toast, navigation, settings,
  gallery, and a UI review recipe), `code/` (Python CLI and package, terminal app with curses, Node CLI and server, C
  program, SQLite store, API client, scraper, Docker files, test starters, and recipes to
  fix a bug, add a feature, refactor, review, explain a project and repair failing tests),
  `data/` (CSV report, JSON tool, answer from a table), `write/` (README, report, summary,
  email draft), `script/` (bash, Python, backup, batch rename, cron job, watch and run),
  `ubuntu/` (GTK app, desktop entry, systemd service, deb package), `terminal/` (diagnose,
  git review, ports and processes, project setup), `computer/` (find files, free space,
  organise a folder, convert documents, daily brief, explain a screenshot) and `browser/`
  (research, compare, extract a table, follow docs, monitor a page, read a page, news,
  price check, find a download).
- **Chosen by code.** Each manifest lists `match` phrases and, for the parts whose call is
  easy to say by accident, `unless` phrases that rule it out (a "3d printer" message is no
  call for a 3D scene). Both are judged the same way. `components.suggest(message)`
  looks for them in the user's message (words in order, at most two words apart; a kit
  only when the message asks for something to be made) and the agent puts the result in
  the turn note: for a kit the exact `component(action="use", ...)` call, for a recipe its
  steps. The longest phrase wins, then the number of phrases, then the one said first; a
  tie or a message over 600 characters names nothing. `textfacts.worked` adds exact letter
  and word counts to the sums `compute.worked` already hands the model.
- **The tool.** `component(action=search|list|show|use, ...)`. `search` ranks by the words
  of the name, title, summary and "when" line and returns at most six; `use` fills the
  blanks and writes a kit into the workspace through the same path checks and checkpoint as
  `write_file`, so nothing lands outside the workspace and `undo_changes` takes the files
  back. Each result ends with the component's own `Next:` line, the step the model should
  take after it.
- **Adding one.** A new folder with a `component.json` is enough; `tests/test_components.py`
  checks every component in the library (fields, blanks, that a kit's files fill in and its
  Python compiles).

### Looking at a page (`pagecheck.py`, `pageloop.py`, `agent._looking`)

A page that Kiwi Mind wrote and called finished was often broken: a script error, a flat black
picture, a kit notice left on the screen. Code now looks before the turn ends.

- **The look.** `pagecheck.look` opens the page in headless Chrome (`--headless=new`, a fresh
  profile, software GL, a virtual-time budget so CSS and canvas animations advance, never
  `--no-sandbox`), one run at a time. A small script placed first in a copy of the page, on one
  line so the page's own line numbers stay what they were, records uncaught errors, failed
  files, `console.error` and animation frames, and reports once through the console. Findings are
  plain sentences with no example values; the picture is compared with a second one two seconds
  later; in goal mode a phone-width render and a yes/no question to the vision model are added.
  Without Chrome the look says so and is not counted against the page.
- **The loop.** `_look_or_review` runs at the point where a turn would end. Native Kiwi Mind
  can also inspect a single newly written workspace page immediately when requested and allowed.
  `Pages` (in
  `pageloop.py`) holds the pages the turn wrote; a stylesheet or script next to one makes it due
  again. A page that is due is looked at; Kiwibro says its own constant lines (`prompts.LOOK_*`)
  around the look; with problems, the verdict opens the model's next message, so the prompt keeps
  ending in the tool result. With no change after a verdict, or after the limit, the turn ends on
  "I stopped" and what is still wrong. A finished kit that passes ends with the "good now" line and
  the kit line; one that fails has the "finished" refusal lifted and is told to call `component` again with the
  same name and folder and other values, with the lines it keeps its settings in. That one call may
  overwrite the page the kit wrote in this turn (`components.use(replace=...)`); any other existing file
  is never overwritten. A kit blank marked `"is": "color"` takes a hex code, an `rgb()`/`hsl()` form or a
  CSS colour name; anything else is replaced by the blank's default, with one line in the result.
- **`/goal`.** `pageloop.parse_goal` reads the command in `start_chat`; the same loop runs with
  eight looks, the phone render and the vision question, and a limit of 32 rounds. Work that is
  not a page is parsed again and the model is asked to check it against the goal up to three
  times (`prompts.GOAL_REVIEW`, never stored). `_goal_line` ends the turn with what a check showed
  and no earlier line of the turn said: a page already reported by "It is good now" or "I stopped" is
  left out, and with nothing left there is no goal line.

### Knowledge base (`knowledge.py`, `knowledge/base/`)

A read-only reference that ships with Kiwibro, for what a small model half-remembers and
for when the web is away or has nothing.

- **Content.** 24 Markdown files, one topic each (`# Topic`, then `## Title` and a body of
  at most 700 characters): about 2,000 entries, half a megabyte. Facts that stay true:
  commands, language rules, formulas, constants, countries, dates of history. The loader
  stops reading at `MAX_BYTES` (200 MB) and logs an error, and a test holds the shipped
  base under it. Nothing writes to the folder at run time.
- **Search by code.** No tool is added, so the model's tool catalog stays as it was
  trained. `knowledge.note(message)` builds a block for the turn's note before the model
  answers. `knowledge.passages(query)` answers a `web_search` that found nothing, and
  counts as something found, so the source check can use it.
- **When it speaks.** Only on a question about a subject (what is, who was, when did, how
  do I). Not on one about the user's files, this chat, Kiwibro itself or the day's news,
  and not when a ready part already fits the message. Words are weighed by rarity. An
  entry must hold every specific word of the question and most of its weight, with the
  subject in its title; one word alone finds only the entry named exactly so. A word the
  base has never seen means no entry.

### Shown in the chat (`preview.py`, `showfiles.js`)

- **What is shown.** Files a turn wrote (`write_file`, `apply_patch`, `replace_in_file`, a
  component), or named in the output of a command it ran and changed during the turn: HTML
  pages, SVG, PNG, JPEG, GIF, WebP, MP4, WebM, MP3, WAV and OGG. At most 40 per turn; a
  file over 5 MB is listed, not shown. Previews load when they scroll into view and
  nothing plays by itself.
- **Serving.** `GET /api/preview/<chat>/<path>` resolves the path inside the chat's
  workspace (`Workspace.resolve`), refuses hidden files, secret-named files and unknown
  types, and answers with a Content-Security-Policy: `sandbox allow-scripts` (an opaque
  origin, so no cookies and no API), files from the chat's own preview tree, scripts and
  styles also from four public libraries (jsDelivr, unpkg, cdnjs, esm.sh), nothing else.
  The app page allows frames from the preview route only, so a previewed page cannot send
  itself to another address.
- **Folder badge.** `GET /api/workspace/info` gives the folder as `~/…`, its git
  branch and whether it is a temporary folder. The badge under the chat is a button shown for
  every chat: "Temporary folder", or the folder's name, with the branch. It opens the picker
  (`folderpick.js`), which lists folders with `GET /api/workspace/folders` and applies the
  choice with `POST /api/workspace/set`. Above the listing it offers up to five recent
  folders from `GET /api/workspace/recent` (`Database.recent_workspaces`, filtered in
  `workspaces.recent_folders`): one tap chooses a folder, through the same path as "Use this
  folder". On the new-chat screen the choice is kept in the
  page; the chat is made with it when the first message is sent (or a file is attached, since
  a file is stored in the chat's own folder). In a safe copy the badge gives way to the safe
  copy strip, which reads "Safe copy of" and the folder's name.
- **Buttons.** Open and Show in folder go through `POST /api/workspace/open`, which applies
  the `open_path` rules (`safety.decide` and the safe-copy gate). Copy path and Open in new
  tab need no server.

### Safe copy (`safecopy.py`, `safemode.py`)

A conversation can work on a copy of a folder instead of the folder. The real folder
changes only when the user applies a proof they have read.

- **Session.** `safecopy.start(real, root, id)` copies the folder to
  `<data>/safecopy/<id>/work/` and tracks it in a git repository of its own
  (`repo.git/`, outside the copy). `/`, the home folder itself and a folder that contains
  Kiwibro's own data are refused, as is a folder over the limits (20,000 files, 2 GiB,
  64 MiB a file). A session no chat points at any more is removed at start once it is
  14 days old.
- **Confinement.** While a session is on, `safemode.refusal_for` is asked before any
  approval decision: file tools and `git` are rebased onto the copy; commands run only
  through `safety.confine` with the copy as the single writable path and no network, and
  are refused when no sandbox is available; `remote`, `open_path`, `clipboard`,
  `screenshot`, `notify`, `system_info`, `disk_usage`, `describe_image`, `workspace`, `terminal_session`,
  `delegate` and every extension tool are refused. The web tools, memory, notes and
  `component` keep working. Permission settings cannot widen this.
- **History.** Every turn that changed the copy ends in a commit (`commit_turn`), so each
  step of the work can be inspected or taken back inside the copy.
- **Proof.** `Session.proof()` compares the copy with the real folder as it is now and
  returns: the files added, changed and deleted with totals, the diff, the files it
  left out (too large, binary, ignored), conflicts (a file that changed in the real folder
  since the copy was taken: these block the apply), the commit that records the real
  folder's state before the apply (`refs/kiwibro/before`), the exact command that restores
  it, and the `rm` commands for files deleted in the copy. Before the proof is handed out
  the undo is rehearsed on a scratch copy and compared byte for byte (`verified`). The proof
  carries a fingerprint.
- **Apply.** `Session.apply(fingerprint)` refuses a fingerprint that no longer matches
  (the copy or the real folder moved since the proof). It writes added and changed files
  only, each through a temporary file and `os.replace`; it never removes or renames
  anything in the real folder and refuses symlinks and anything under `.git`. A failed
  write records what was written and raises `partial`, so the undo still covers it.
- **Undo.** `Session.revert_last()` restores the files from the `before` commit and lists
  files the apply added; those are kept and handed over as `rm` commands like every other
  deletion.
- **Routes.** `POST /api/safecopy/start`, `GET /api/safecopy/status`, `GET
  /api/safecopy/proof`, `POST /api/safecopy/apply`, `POST /api/safecopy/undo`, `POST
  /api/safecopy/end`. Apply and undo also leave a message in the chat with the files and
  the undo command, so the record stays with the conversation.

### Without internet (`connectivity.py`)

- **The check.** `online()` opens a TCP connection to three public addresses at once
  (no DNS, no HTTP) and is online as soon as one accepts. A good answer is reused for
  45 s, a bad one for 8 s; a web request that fails at the network level calls
  `suspect()` so the next look happens at once. `KIWIBRO_OFFLINE=1` or `0` fixes the
  answer.
- **What changes.** Web tools return at once with one plain line instead of waiting out
  their timeouts; the turn's context carries `OFFLINE_LINE`, which tells the model to
  answer from what it knows and from local files, notes, memory and documents and to say
  what may be outdated; `/health` reports `online`, and the page shows it.
- **What does not.** Kiwi Mind, the helper models, Kiwi Sense, files, commands, notes,
  memory, the document library and components run on this computer and need no
  connection.

---

## 8. Database & settings

SQLite at `data_dir/kiwibro.db`, `PRAGMA journal_mode=WAL`, `foreign_keys=ON`,
`busy_timeout=5000`. Schema version 8 (migrations forward-only, version table):

```sql
conversations(id TEXT PK, title TEXT, title_auto INTEGER DEFAULT 1, model TEXT,
  summary TEXT DEFAULT '', summary_through_seq INTEGER DEFAULT 0,
  extracted_through_seq INTEGER DEFAULT 0 /* v2 */,
  created_at TEXT, updated_at TEXT, workspace TEXT /* v3 */,
  private INTEGER DEFAULT 0 /* v5: never remembered, never shown to other chats */)
messages(id TEXT PK, conversation_id TEXT FK ON DELETE CASCADE, seq INTEGER,
  role TEXT, content TEXT, reasoning TEXT, tool_calls TEXT, tool_call_id TEXT,
  tool_name TEXT, model TEXT, tokens INTEGER, meta TEXT, created_at TEXT,
  UNIQUE(conversation_id, seq))
summary_segments(...)                        -- v2: one bounded summary per seq range
memories(id TEXT PK, kind TEXT, content TEXT, normalized TEXT, tags TEXT,
  source_conversation_id TEXT, confidence REAL DEFAULT 1, pinned INTEGER DEFAULT 0,
  created_at TEXT, updated_at TEXT, last_used_at TEXT,
  use_count INTEGER DEFAULT 0 /* v2 */, origin TEXT /* v4: you | chat | learned */)
notes(id TEXT PK, title TEXT, body TEXT, tags TEXT /* JSON list */, pinned INTEGER,
  origin TEXT /* you | kiwibro */, source_conversation_id TEXT,
  created_at TEXT, updated_at TEXT)          -- v6; notes_fts (FTS5) indexes title, body, tags
model_traits(model TEXT, kind TEXT, count INTEGER, last_at TEXT,
  PRIMARY KEY (model, kind))                 -- v8: per-model steering habits (§4a)
permissions(tool TEXT PK, mode TEXT)         -- auto | ask | deny
settings(key TEXT PK, value TEXT)            -- JSON values
usage(id INTEGER PK AUTOINCREMENT, conversation_id TEXT, model TEXT,
  prompt_tokens INTEGER, completion_tokens INTEGER, created_at TEXT)
```

v7 drops the settings of the old external-server engine (its address, its token and the
engine choice); they are neither read nor returned.

Default settings (`config.default_settings`): model `null` (auto = the loaded chat model, else
the first chat model), server_url `""` (from `KIWIBRO_SERVER_URL`, attached mode only),
direct_runtime `""`, direct_models_dir `""`, direct_threads `0` (every physical core),
direct_gpu `auto`, agent_enabled `true`, memory_enabled `true`, sense_enabled `true`,
max_output_tokens `2048`, temperature `0.6`, workspace `~/Kiwibro`, workspace_mode `temp`, user_name `""`,
tool_profile `auto`, reasoning `auto`, autonomy `smart`, sandbox `auto`, remote_hosts `[]`,
max_tool_rounds `16`, and the permissions table above. The Settings API returns the merged values.

---

## 9. Frontend contract

Single page, no build step, ES modules, no external resources. Files:
`templates/index.html`, `static/css/*.css`, `static/js/*.js` (listed in §2),
`static/img/kiwibro.svg` + generated PNG icons + favicon, and `static/sense/` (the Kiwi Sense
data file and WebAssembly core, §4a).

Design language:

- GNOME/Ubuntu dark: base `#1b1b1f`, surfaces `#242429`/`#2c2c32`, text `#f4f2f0`,
  muted `#9a9aa3`, hairline `rgba(255,255,255,.07)`, radius 12–14 px. Accent: kiwi
  green `#9BCE6B` with a warmer secondary `#E95420` used sparingly (recording dot,
  danger, focus). Font stack `Ubuntu, 'Segoe UI', system-ui, sans-serif`; code
  `'Ubuntu Mono', monospace`.
- Layout: 56 px header bar (kiwi icon + wordmark left, centered model pill, right
  icon buttons: settings). 264 px sidebar (New chat button, conversation list, the
  places Notes, Memory, Models and How it works, tiny footer stats) collapsible. Chat column
  max-width ~760 px. Composer as a floating rounded field with agent toggle, send/stop, context ring.
- Empty state: large kiwi mark, "Kiwibro" wordmark, one-line subtitle, 3 quiet
  suggestion chips. Very low text overall.
- Messages: user bubbles right-aligned with accent tint; assistant plain text with
  markdown, code blocks (language label + copy button), tool activity as thin
  collapsible rows with icons and status dots, reasoning collapsed by default.
  A reply Kiwi Sense corrected carries a *Kiwi Sense caught it* line.
- Approval card inline in the transcript: tool icon + name, one-line summary,
  expandable details (command / file path + preview), risk badge, buttons
  `Allow`, `Always` (Manual mode) or `Allow in this chat` (automatic modes), `Deny`;
  a step that can destroy data (`can_always: false`) offers `Allow` and `Deny` only.
- Sheets:
  - memory sheet (search, kind chips, rows with pin/edit/delete and an origin
    label — *Added by you*, *Saved in a chat*, *Learned* — that links to its chat, add field);
  - Notes sheet (`notes.js`): a list on the left and an editor on the right, one pane at a time
    on phones, edits saved as one types, tags and pinning, and the notes Kiwibro saved in chats;
  - Models sheet (`models.js`): the models on this computer with their source, fit and size,
    the engine (the llama.cpp build in use, the installed builds, *Install engine*), and the
    Hugging Face search and downloads;
  - How it works (`how.js`): fifteen small animated figures, one per idea of the design, one of
    which runs Kiwi Sense in the browser;
  - settings sheet (`sheets.js`): llama.cpp runtime (empty = the engine Kiwibro installed or
    found), Models folder (an extra folder; Kiwibro's own and LM Studio's read-only folder are
    always listed), CPU threads, model server address (empty = models on this computer), the
    running servers, permissions, behaviour, workspace path, data location and "forget all".
    Permissions is one Automatic/Manual switch: Automatic shows only what to do with risky steps
    (ask me / refuse them); the per-tool Auto/Ask/Deny list appears in Manual only.
- Model popover with state dots, context size and tool-capable marker; selecting swaps
  instantly (toast) and the header dot pulses amber while the model loads and warms.
- Rich replies (`markdown.js` + `richblocks.js` + `mathml.js`): code is highlighted by a small
  escape-first tokenizer; `diff` blocks colour added/removed lines; `csv`/`tsv` blocks
  render as tables with the source folded below; complete `html` and `svg` blocks
  render as live previews (final render only, never while streaming) with Preview/Code
  tabs. SVG goes through an `<img>` data URI; HTML through an iframe with an opaque
  origin and a CSP that blocks every network request, with refresh tags removed and
  link clicks inert. Scripts stay paused until the user presses *Run scripts*: a page
  can still navigate its own frame, and a prompt-injected page could ask the model for
  one that carries chat text out in a URL. LaTeX maths in replies becomes MathML
  (`mathml.js`); anything it does not know stays as written.
- Streaming: `fetch` POST to `/api/chat`, read `response.body` via
  `ReadableStream` + `TextDecoder`, parse SSE blocks (`event:`/`data:`), render
  deltas through a markdown renderer that is safe (escape HTML first; no remote
  images; links `rel="noreferrer noopener"`). Abort via `AbortController` and
  `/api/chat/stop`.
- Persistence: active conversation id in `localStorage`; sidebar refresh after
  title events; no reload while streaming. Reduced-motion respected.
- Responsive: < 860 px sidebar becomes a slide-over drawer; header remains.
- No external fonts/CDNs/analytics. Everything must work offline except tools.

---

## 10. Packaging ("native app")

- `static/img/kiwibro.svg` — hand-crafted geometric kiwi bird mark (dark-friendly),
  plus PNGs 512/256/128/64, `favicon.ico`, `favicon.svg`.
- `scripts/run.sh` — check deps (Flask/requests/bs4), start `python3 app.py`,
  optionally open the browser. `--open` flag. `scripts/python.sh` finds an interpreter with
  Kiwibro's dependencies, creating a local virtualenv when needed.
- `scripts/kiwibro.sh` — desktop entry point: start server in background if not
  healthy (nohup + log), wait for `/health`, then open Chrome `--app=` window with
  `--class=Kiwibro`; fall back to `xdg-open`.
- `scripts/kiwibro.desktop.in` — template for the desktop entry (Name=Kiwibro,
  Comment=Local AI agent, Exec=kiwibro.sh, Categories=Utility;Chat;AI); the installer writes
  `kiwibro.desktop` with the repository path in place of `@ROOT@`.
- `scripts/install.sh` — installs the `.desktop` file and icons into
  `~/.local/share/{applications,icons}`, refreshed with `update-desktop-database`;
  prints one line on completion. Must not require root.
- `scripts/sense/` — builds the Kiwi Sense data file (§4a); `kiwibro/sense/build.sh` compiles the
  WebAssembly core. Both outputs are committed, so running Kiwibro needs neither.
- `scripts/helpers/` — labels data with a teacher model and trains the Kiwi Sense helpers into
  the same data file (§4a), on Google Colab.
- Optional: the `wasmtime` package runs the Kiwi Sense WebAssembly core on the server;
  without it the Python twin runs.
- `README.md` — hero screenshot, features, install, run, engine setup (*Install engine* or an
  existing llama.cpp build), privacy, architecture summary, license.

---

## 11. Acceptance checklist (QA)

- [ ] `python3 -m pytest -q` green (all unit/API tests, no network, no model server: the
      engine tests use a fake llama.cpp-compatible server and a fake Hugging Face / GitHub).
- [ ] Server boots clean, `/health` OK, UI loads with zero console errors.
- [ ] Live chat against the llama.cpp engine (local mode) and against an attached server
      streams tokens; no raw error surfaces.
- [ ] Model switch mid-conversation works; past chats and memories unchanged.
- [ ] Tool flow: web search auto-runs; `write_file`/`run_command` ask permission,
      allow/always/deny all behave; denied tool does not execute.
- [ ] Memory survives restart, dedupes near-identical facts, appears in prompt,
      editable/deletable in UI.
- [ ] Context: long conversation compacts automatically (summary chip), no
      context-length error surfaced, works after compaction.
- [ ] Mobile/responsive pass; dark theme consistent; screenshots captured.
- [ ] README accurate; repo clean; `.desktop` launcher works; icon renders.
