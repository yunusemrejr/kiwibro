<div align="center">

<img src="docs/screenshots/hero.png" alt="Kiwibro, a quiet local AI agent" width="920">

# Kiwibro

**A local AI agent for Linux that makes small models useful.**

[![CI](https://github.com/yunusemrejr/kiwibro/actions/workflows/ci.yml/badge.svg)](https://github.com/yunusemrejr/kiwibro/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-9BCE6B.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org)

`Flask` · `llama.cpp` · `Browser GUI with a native Ubuntu soul` · `No cloud`

</div>

---

Kiwibro thinks with a small model stack of its own, Kiwi Mind, and gives it what a small
model lacks: a steady character, a memory, a notebook, tools that work even when the model
fumbles the call, and a second, tiny model that reads every reply and steps in when it goes
wrong. Any other open model you add becomes a helper for the heavy answers, run by Kiwibro
itself with [llama.cpp](https://github.com/ggml-org/llama.cpp); no other app is needed.

- **Kiwi Mind.** Compact Gemma 4 E4B handles chat, images, structured tools, and memory
  extraction through the local llama.cpp engine. A matched draft head accelerates compatible
  CPU deployments.
- **Helper models.** Download a model from Hugging Face inside the app, or use the ones LM
  Studio already downloaded. Kiwi Mind stays in charge of tools and steps and hands a
  heavy answer to the helper. Switch on *Leads the chat* for a helper and it writes
  every turn instead; Kiwi Mind still reads your messages, saves memories and answers
  when the helper cannot, and its large model loads only then. Swap or drop the helper
  mid-chat; memories, notes and transcripts stay.
- **Basil-1B.** [Rhine-AI/basil-1b](https://huggingface.co/Rhine-AI/basil-1b), a block-diffusion
  model for maths and code (English only), is not a GGUF file, so llama.cpp cannot run it. Put
  its folder under the models directory (`models/Rhine-AI/basil-1b`) and run
  `scripts/install_basil.sh` once: it builds a private CPU PyTorch environment under
  `runtime/basil` and pins the three reference files it needs by commit and checksum. Then
  Basil appears with the other helpers. It runs at about one token a second on a laptop CPU,
  reasons only when asked and calls no tools, so use it as a helper for short answers.
- **Kiwi Sense.** A 5.5 MB reading model (WebAssembly) reads each message before the model
  does and watches each reply as it streams.
  A model that claims to be another assistant, says it cannot search when it can, or
  announces work it never did is stopped after that sentence and put right.
- **Memory and notes.** Facts about you are learned in the background and found again by
  words or by meaning. Kiwibro keeps a notebook it can write to and read from, and so
  can you.
- **Find a reply and branch from it.** Press **Ctrl+Shift+F** to search messages on this
  computer. In an open chat, leave the search blank to browse your questions. Select a
  result and choose *Branch here* to continue from that reply in a separate chat. A
  branch copies history through that point. Files keep their current contents.
  Private chats are searchable only from inside the chat.
- **Long chats stay sharp.** Older turns are summarised, the exact words of an earlier
  exchange come back when you ask about it, and the model never re-reads what it has
  already read.
- **Tools that survive small models.** 47 tools; broken or misspelled calls are repaired,
  calls written as plain text are recovered, and a follow-up search like "how old is he?"
  is completed with the name it points at.
- **Safe copy.** Point Kiwibro at a folder and it works in a sandboxed copy. Your folder
  changes only after you have read what changed and the git command that undoes it. It
  never deletes: deletions come as commands for you to run.
- **Components.** 78 ready parts, from a web page to a 3D scene, a music loop or a terminal app to a GTK app for Ubuntu, that any model
  can search and build on instead of starting from a blank page.
- **Looks at what it makes.** Before a reply about a page is final, Kiwibro opens the page in
  Chrome, says what is wrong (a script error, a blank picture, a notice left on screen) and has it
  fixed. Start a message with `/goal` and it keeps working and checking until it is right.
- **Knowledge base.** About 2,000 short entries on 24 topics, from Linux commands and Python
  to maths, history and the countries of the world, kept as read-only text. Code looks a
  question up before the model answers, with or without the internet, and adds nothing when
  the match is weak.
- **Works without internet.** Kiwi Mind, your files, notes and memory need no connection.
  When it drops, Kiwibro says so and carries on with what is on the computer.
- **Light.** One Python process of under 80 MB. The model leaves memory after 30 idle
  minutes. On a laptop with integrated graphics the model runs on the GPU.
- **Local.** SQLite on disk, loopback server, no telemetry, no accounts.

<br>

<div align="center">
<img src="docs/screenshots/chat.png" alt="A chat with highlighted code" width="440">
<img src="docs/screenshots/library.png" alt="Models: installed, downloads and Hugging Face" width="440">
<br>
<img src="docs/screenshots/notes.png" alt="The notebook" width="440">
<img src="docs/screenshots/how.png" alt="How it works, in animated figures" width="440">
</div>

## Quick start

```bash
git clone https://github.com/yunusemrejr/kiwibro.git
cd kiwibro
./scripts/run.sh        # installs Flask, requests and beautifulsoup4 into a local .venv
```

Open **<http://127.0.0.1:8777>**. On first start *Models* offers:

1. **Install Kiwi Mind.** In *Models*, download the trunk, vision projector, and draft head.
   Kiwibro verifies each file against its SHA-256 and resumes interrupted downloads.
2. **Add a helper model (optional).** A bigger local model that writes the heavy answers.
   *Install engine* downloads the official llama.cpp build for your machine (Vulkan when a
   GPU is there, otherwise CPU), checks it against the sha256 GitHub publishes, and keeps
   it in Kiwibro's own folder; a `llama-server` already on the machine (on `PATH`, or the
   builds LM Studio installed) is used without this step. Then search Hugging Face in
   *Models*, open a repository and pick a file. Each file shows whether it fits your
   memory. Models LM Studio downloaded appear on their own.

Kiwibro never downloads or runs a program you did not ask for.

To install it as a desktop app with its icon and launcher (no root needed):

```bash
./scripts/install.sh
```

Closing the window leaves the local server running, and it updates itself: when the code
on disk changes (after `git pull`) and no reply is running, it restarts onto the new
version and an open window reloads, keeping an unsent draft. Code that does not import is
never switched to. The server runs in its own systemd user scope as a process named
`kiwibro`; right-click the app icon for **Restart Kiwibro** and **Quit Kiwibro**, or use
`kiwibro --restart` / `kiwibro --quit`.

### Requirements

- Linux (developed on Ubuntu; any GTK/GNOME desktop works)
- Python 3.10+
- llama.cpp, which Kiwi Mind 3.0 runs on; *Install engine* in *Models* sets it up
- Node.js 18.14 or newer, only for a Kiwi Mind pack before 3.0 (its WebAssembly engine)
- Chrome or Chromium for the app window, or any modern browser
- Optional: `pip install wasmtime` lets the server run Kiwi Sense as WebAssembly (the
  browser always does). Without it an identical pure-Python reader runs.

## Using it

| Action | How |
|---|---|
| New chat | `Ctrl/⌘ + N` |
| Find a chat | `Ctrl/⌘ + K` |
| Choose a helper model | The model pill in the header |
| Notes, Memory, Models, How it works | The sidebar |
| Settings and permissions | The sliders button or `Ctrl/⌘ + ,` |
| Send / newline | `Enter` / `Shift + Enter` |
| Stop a reply | The square stop button |
| Close a panel | `Esc` |

### Kiwi Mind

Kiwi Mind runs Gemma 4 E4B with its feed-forward width reduced from 10,240 to 8,192
across 42 layers. The native chat template handles tool calls. The matching projector reads
attached images, and the same local model handles summaries and memory extraction. Tools
keep their existing permissions, approval controls, and result checks.

| | |
|---|---|
| On disk | 6.02 GB including vision and draft files |
| Quantization | Q4_K_M trunk and Q8_0 draft head |
| Context | One 8,192-token slot with transcript compaction and recall in long chats |

On supported CPUs, multi-token prediction drafts up to two tokens. The trunk verifies
every proposal. The test laptop's GPU Auto setting selected CPU drafting. Detailed visual
requests can use a bounded tool call to select a component, while the browser checks the
rendered file. [Model pack](https://huggingface.co/yunusemrejr/kiwimind/tree/main/candidate) ·
[Laptop measurements and training](docs/MIND-CANDIDATE.md)

### Models

*Models* shows Kiwi Mind first, then the helper models on this computer: how much disk
each takes and whether it fits in memory.

| Where a model lives | What Kiwibro can do |
|---|---|
| Kiwibro's folder (`~/.local/share/kiwibro/models`) | Use it, delete it and get the space back |
| LM Studio's folder (native or Flatpak install) | Use it. Remove it in LM Studio |
| A folder you named, or llama.cpp's cache | Use it. Delete the file there |

An interrupted download resumes when started again; downloads are checked against the file's sha256 and can be
cancelled. *Engine* lists the llama.cpp builds Kiwibro installed; older ones can be
deleted. To use a model server you run yourself (any OpenAI-compatible llama.cpp
server), give Kiwibro its address in Settings.

Picking a model loads it and reads Kiwibro's prompt into it in the background, so the
first reply starts in seconds. Measured on a Ryzen 5 7530U laptop with Radeon integrated
graphics and a 4B model:

| | CPU | Integrated GPU (Vulkan) |
|---|---|---|
| Reading the prompt | 54 tok/s | 85–107 tok/s |
| Writing the reply | 7.4 tok/s | 8.9–11.7 tok/s |
| CPU time per reply token | 0.81 s | 0.04 s |

### Kiwi Sense

Every model drifts in its own way. Kiwi Sense is a small reading model that runs beside
whichever language model is loaded and never asks that model anything, so it works the
same for all of them. It reads each finished sentence of a reply in under a millisecond
and checks it against the facts of the turn:

| The reply says | It is a problem when |
|---|---|
| "I am ChatGPT" | always: this is Kiwibro |
| "I can't browse the web" | a web tool is available |
| "I've saved the file" | no tool has run |
| "Let me search for that." | the reply ends there |
| "The user is asking about…" | it opens the reply |
| an answer to the previous question | the question changed |

The stream is cut after the sentence, the model gets one short correction and tries
again; if it fails the same way, the wrong sentences are removed. A model that needed a
correction before is reminded at the start of later turns. Kiwi Sense also finds
memories and notes by meaning, ranks search results, and reads which task a message is
about.

Kiwi Sense also carries five tiny helpers that read every message before the model
does. They only decide, never write, and take a few milliseconds:

- **English only.** A message in another language gets a short reply, written by code,
  asking you to write in English. Quoted foreign words, names, code and links inside an
  English message are fine. *Settings* can switch it off.
- **Search or not.** Questions about live things (weather, prices, scores) are searched
  first, and a question the model can answer on its own is not.
- **Dates.** "Last week", "since March" or "3 days ago" are worked out to real dates for
  the model.
- **What the answer must honour.** "3 bullet points", "under 100 words", "for a
  beginner" are picked out and passed on.
- **Topic switches.** A follow-up ("and in Rust?") or another question on the same subject
  is read with the exchange before it; only a plain change of topic is answered on its own.
- **What to remember and recall.** Nothing is saved from a hypothetical or a passing
  mood, and a memory or note that only shares a word with your message stays out.

Specialist classifiers also recognize browser, 3D, code and data workflows. A confident
prediction can suggest a short sequence to the active model. Tool execution still
goes through the usual workspace scope and permission checks.

### Memory and notes

After a reply Kiwibro learns durable facts ("prefers Python", "lives in Istanbul") when
you said something worth keeping. Tell it something changed and it updates the fact; ask
it to forget and it does. Only the memories that matter to the current message go into
the prompt. *Memory* shows where each one came from and lets you add, edit, pin or
delete any of them.

*Notes* is a notebook for longer things: lists, plans, findings. Kiwibro writes to it
with its `note` tool when you ask ("save that as a note"), reads the relevant notes at
the start of a turn, and you can write there yourself, in Markdown, with tags and pins.

Some model families run with settings of their own (`kiwibro/families.py`). Nanbeige4.3-3B
loops its 22 layers twice per token, so its memory of the chat is as large as a 44-layer
model's. Its official files were trained with that memory compressed, and Kiwibro runs
them the same way: on the laptop above, a 32K window takes 5.8 GB of graphics memory
instead of 8.9 GB, and the model loads in 4.5 s instead of 9.1 s, at the same writing speed.
It also gets the sampling its model card asks for and the tool-call format its adapter
was trained on.

### Long chats

You never manage the context window. When a chat approaches the model's limit, the older
part becomes a rolling summary and recent turns stay word for word. Ask about something
from long ago and the exact earlier exchange is found again, by its words or by its
meaning. A paste longer than the window is stored as a document the model reads in
pages. The start of the prompt never changes between turns, so the engine keeps what it
has already read and each new turn only costs the new words.

Every step of a chat also stays stored in full. A short index of what was asked, which
files changed, which commands ran and which pages were read stays in view after older
turns are summarised, and the model can read any step again word for word
(`recall("step 14")`).

### Adapters

A LoRA adapter (`.gguf`) placed in `~/.local/share/kiwibro/adapters` is loaded with the
model it fits and switched on for the task it is for: code, math, writing, summaries,
translation or research. Adapters adjust themselves: when a reply goes wrong with an
adapter and comes out right without it, the adapter is turned down to half strength and
then off. *Models* shows each adapter's strength and can restore it.

### Permissions

*Automatic* (default): every step is graded. Safe and undoable work in your workspace
runs on its own, dangerous commands are refused, and risky steps (outside the workspace,
`git push`, stopping other programs) ask you first. **Allow in this chat** stops repeat
questions for that kind of step in that chat; a step that can destroy data (a removal,
`git reset --hard`, a forced push) is asked about every time. *Manual* shows an Auto /
Ask / Deny choice per tool.

Every new chat works in a temporary folder of its own, so its files stay apart. The
system clears temporary folders when the computer restarts, so move what you want to
keep. "Work on ~/Desktop/my-app" switches that chat to the folder, or click the folder name
under the chat: the list shows the folders you used lately first, one tap to choose. Chats made before
this existed keep working in the Settings folder (`~/Kiwibro` by default), and a
Settings choice can make every new chat use that folder too.

### Safe copy

*Work in a safe copy* takes a folder and gives Kiwibro a copy of it to work in. Inside a
safe copy it has only its own browser, a sandboxed terminal without network, and the copy:
no path outside it can be read or written, whatever the permission settings say.

Every step is recorded in git. *Review changes* shows what changed and where, and the git
command that puts the old files back; Kiwibro runs that command on a scratch copy first,
so the undo is proven before you apply anything. *Apply* then writes the new and changed
files into your folder. Nothing is ever deleted or renamed there: files deleted in the
copy are listed as `rm` commands for you to run.

## Features

| | |
|---|---|
| **Chat** | Streaming replies, Markdown with highlighted code, coloured diffs, CSV tables, maths, live previews of HTML and SVG the model writes (sandboxed, offline), the files a turn makes shown under the reply (pages, pictures, video, sound) with the working folder and git branch above them and buttons to open, show in folder and copy, collapsible reasoning, stop. |
| **Character** | Every model knows it is Kiwibro, what it can do and where it works: a system prompt that never changes between turns, with time, memory and the current goal arriving with each message, and Kiwi Sense holding the model to it. |
| **Agent tools (49)** | Web research (`web_search`, `multi_search`, `fetch_pages`, `web_research`, `browse_page`, tabbed `browser`), code (`grep_files`, `glob_files`, `read_files`, `file_outline`, `apply_patch`, `file_manage`, `git`, `multi_command`, `terminal_session`), sandboxed `run_python` / `run_javascript`, desktop (`system_info`, `disk_usage`, `open_path`, `clipboard`, `notify`, `screenshot`, `look_at_page`), model teamwork (`model_info`, `delegate`, `describe_image`, `study_file`), `task_board`, `recall`, `remember`, `note`, documents, `convert_document`, `calculate`, `analyze_table`, `undo_changes`, `remote` and `workspace`. |
| **Does it itself** | Kiwibro answers standalone arithmetic and unit conversions directly, stores dictated notes as written, and captures clear user facts before generation. It can open a requested public tab or build a supported named 3D scene before asking the model. |
| **Workflow specialists** | Two small classifiers trained in Google Colab add optional navigation and 3D workflow hints for Kiwi Mind or the selected helper. The bundled weights use about 32 KB on disk and run in Python on the CPU. **How it works** lists the models, binaries, fallbacks, and held-out results. |
| **Small-model tool calls** | Broken JSON, misspelled tool or argument names and out-of-range values are repaired against the schema; calls written as text (Hermes, Qwen, Llama, Mistral, DeepSeek, ReAct, JSON) are recovered; errors show the exact valid usage. Models without native tool support use a text protocol. |
| **Web search** | Several engines in tiers, results merged and ranked by words and meaning, follow-up queries completed with their subject, a search budget so research does not circle. |
| **Whole requests** | "Tell me about X, then search for Y, and write a doc at this location" becomes a checklist; the result is checked on disk before the turn ends. |
| **Scheduled prompts** | "Every day at 09:00, summarise the news about solar panels" is kept and run on time in the chat it was asked in, with a desktop notice when the answer is there. Ask Kiwibro to list, pause, resume or remove them. A scheduled run can do what needs no approval and cannot schedule anything itself. |
| **Documents** | A local full-text index of PDF, Word, ODT, EPUB, PowerPoint, Excel, HTML, Markdown, text, code, CSV and JSON. Very long tool output is stored there and read in pages. |
| **Attachments** | Images, audio, video and documents by paste or drop. A vision model describes images when your model cannot see. |
| **Thinking** | A *Think* control (auto / on / off) spends reasoning tokens only where they help, capped inside the request. |
| **Undo** | Every file the agent writes, edits, moves or deletes is checkpointed first, and so are the workspace files a command is about to change or remove (`rm`, `sed -i`, `git reset --hard`). |
| **Command sandbox** | Commands run sealed with bubblewrap: read-only system, writable workspace, credentials hidden, memory and process caps. |
| **Servers** | The `remote` tool runs commands and copies files on hosts from your `~/.ssh/config`. |
| **How it works** | Fifteen short animated figures inside the app explain the ideas behind Kiwibro, from the context window to how its own model was trained, with a live Kiwi Sense you can type into. |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `KIWIBRO_HOST` | `127.0.0.1` | Bind address (keep loopback) |
| `KIWIBRO_PORT` | `8777` | HTTP port |
| `KIWIBRO_DATA_DIR` | `~/.local/share/kiwibro` | Database, logs, models, adapters and the engine |
| `KIWIBRO_MODELS_DIR` | none | Extra GGUF folders (`:`-separated) |
| `KIWIBRO_ADAPTERS_DIR` | none | Extra adapter folders (`:`-separated) |
| `KIWIBRO_LLAMA_SERVER` | none | A `llama-server` to use instead of the installed build |
| `KIWIBRO_SERVER_URL` | none | Attach to a model server you run yourself |
| `KIWIBRO_SERVER_KEY` | none | API key for that server |
| `KIWIBRO_IDLE_SLEEP_S` | `1800` | Idle seconds before the model leaves memory (`0` = never) |
| `KIWIBRO_WARMUP` | `1` | `0` turns off loading the model ahead of the first message |
| `KIWIBRO_OWN_MODELS_ONLY` | `0` | `1` ignores models from other apps' folders |
| `KIWIBRO_OWN_RUNTIME_ONLY` | `0` | `1` ignores llama.cpp builds from other apps |

Everything else (model, graphics acceleration, CPU threads, permissions, sandbox,
workspace, temperature, thinking, tool profile, Kiwi Sense) is in Settings and stored
in SQLite.

## How it works

```
Browser GUI (vanilla JS, SSE)          Kiwi Sense (WebAssembly)
        │                                     │ reads every reply
        ▼                                     ▼
Flask API ── agent loop ── tools (risk policy + sandbox)
        │         │
        │         └─ context engine (budget, summaries, recall)
        ▼
llama.cpp child process (GPU or CPU), one per loaded model
        │
        ▼
SQLite (chats, memories, notes, settings)
```

The app explains itself under *How it works*. For the code: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
and [docs/API.md](docs/API.md).

## Privacy and safety

- The server binds to `127.0.0.1` only and rejects non-local `Host` headers.
- Chats, memories, notes and settings stay in `~/.local/share/kiwibro/kiwibro.db`.
- No analytics, no accounts, no CDNs, no fonts fetched from the internet. The network is
  used for what you ask for: web tools, model downloads from Hugging Face and the engine
  download from GitHub.
- File tools are confined to the workspace; page fetching refuses localhost, private and
  link-local addresses.
- Every tool call is graded. Wiping your home folder, `sudo`, writing shell start-up
  files, changing Kiwibro's own code or data, or sending credentials off the machine
  are always refused, even when those files sit inside the chat's working folder.
- Removals and bulk edits are held back. A command that removes or rewrites files
  nobody can name beforehand (`ls | xargs rm`, `find … -exec sed -i`), more than 20
  existing files at once by any route (globs, brace ranges, loops, one-liners, `zip -m`),
  a file too large to keep an undo copy of, or more than 24 removals in
  one chat within an hour asks you first, and is refused when nobody is watching. An
  approved removal inside the workspace still runs in the sandbox.
- Secrets found in tool output are replaced with placeholders before the model sees them
  and are never saved in chat history.
- Text in web pages, documents or files that tries to instruct the AI is fenced as
  untrusted, and makes risky tools ask first for the next few turns.
- Nothing from a chat marked Private is saved to memory or notes.

## Verification

```bash
python3 -m pytest -q              # unit, API and security tests (offline, scripted model)
python3 tests/e2e/run_e2e.py      # end-to-end checks against the real app and a fake model server
node tests/e2e/browser/run_browser.mjs --mode mock   # browser rig (needs playwright-core and Chrome)
```

The evidence log, including runs on real models and known limits, is in
[docs/QA.md](docs/QA.md). CI runs the test suite on every push.

## Development

```bash
python3 -m pip install --user -r requirements.txt pytest
python3 -m pytest -q
python3 app.py
```

Project layout and contracts are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Contributions are welcome: keep it local, calm and dependency-light. Release notes are in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT © 2026 Yunus Emre Vurgun
