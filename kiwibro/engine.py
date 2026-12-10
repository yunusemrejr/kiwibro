"""The engine: Kiwibro runs llama.cpp itself, one ``llama-server`` child per loaded model.

Models are GGUF files. Kiwibro keeps its own in ``<data>/models`` (downloads land
there and can be deleted from the app) and also reads, without ever changing them,
the folders other apps on this computer keep theirs in (LM Studio's, llama.cpp's
cache). The llama.cpp build is Kiwibro's own, installed into ``<data>/runtime`` from
the official releases (:mod:`kiwibro.runtime`); until that exists, a build from
Settings, ``KIWIBRO_LLAMA_SERVER``, PATH or another app's folder is used. Each server
listens on a private localhost port and speaks the OpenAI-compatible protocol
:class:`kiwibro.llm.LLMClient` uses.

What the launch flags buy (measured, Ryzen 5 7530U, spark-x2.6-4b IQ2_M): on the
integrated Radeon through Vulkan, prefill 85–107 tok/s and decode 8.9–11.7 tok/s at
0.04 CPU-seconds per generated token; on the CPU, every physical core (prefill 54
tok/s, decode 7.4; fewer threads were slower and cost more energy per token). KV chunk
reuse (``--cache-reuse``) for prompts whose middle changed, one unified KV pool shared
by the slots, host-RAM prompt caching, and per-request thinking budgets
(``thinking_budget_tokens``), so a thought is ended inside the request instead of by a
retry that re-reads the chat.
"""

from __future__ import annotations

import atexit
import ctypes
import http.cookiejar
import json
import logging
import os
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

import requests

from . import adapters as adapters_mod
from . import basil, families
from . import gguf

log = logging.getLogger(__name__)

# Other apps' folders Kiwibro reads from and never writes to: LM Studio's (native and
# Flatpak installs) and the caches older LM Studio builds and llama.cpp's own -hf use.
LMSTUDIO_ROOTS = ("~/.lmstudio", "~/.var/app/ai.lmstudio.lm-studio/.lmstudio")
EXTRA_MODEL_DIRS = ("~/.cache/lm-studio/models", "~/.cache/llama.cpp")
# Where a model file lives: only Kiwibro's own can be deleted from the app.
SOURCE_OWN, SOURCE_FOLDER, SOURCE_LMSTUDIO, SOURCE_SHARED = "kiwibro", "folder", "lmstudio", "shared"
SOURCE_MIND = "kiwimind"
SOURCE_LABELS = {
    SOURCE_OWN: "Kiwibro", SOURCE_FOLDER: "Your folder", SOURCE_LMSTUDIO: "LM Studio", SOURCE_SHARED: "This computer",
}
DEFAULT_CONTEXT = 32768
DEFAULT_PARALLEL = 4  # one slot for the chat, others for background calls (one shared KV pool)
MAX_RESIDENT = 2  # chat model + one helper; a third evicts the least recently used idle one
START_TIMEOUT_S = 300.0
RUNTIME_TRIES = 4  # runtimes tried in order when one exits while loading (GPU builds, then CPU)
SCAN_TTL_S = 30.0
CACHE_REUSE_CHUNK = 256
# Sliding-window and hybrid models (spark-x2.6, qwen3.8, lfm2) can only rewind to a saved
# "context checkpoint"; llama.cpp saves ~2 per request (54 MB each for spark-x2.6) and keeps
# 32 per slot, so a long chat grew host memory by ~110 MB a turn up to ~1.7 GB per slot.
# With 4, a turn after six tool rounds re-read 445 tokens more (~5 s on the iGPU) and memory
# stayed flat; 8 keeps most of that saving for longer tool turns.
CTX_CHECKPOINTS = 8
# llama-server unloads the model after this long without a request and reloads it on the
# next one: an idle Kiwibro holds no model memory (KIWIBRO_IDLE_SLEEP_S; 0 = never).
IDLE_SLEEP_S = 1800
SPEC_TYPE = "ngram-mod"
NATIVE_CPU_DRAFT = (
    ("--spec-ngram-mod-n-match", "24"), ("--spec-ngram-mod-n-min", "48"), ("--spec-ngram-mod-n-max", "64"),
)
NATIVE_MTP_FLAGS = frozenset({
    "--device", "--spec-type", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-ngl", "--spec-draft-device",
})
UNSUPPORTED_KEYS = frozenset({"ttl", "draft_model"})  # knobs llama.cpp has no use for
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT = re.compile(r"(?:^|[-_.])((?:I?Q\d(?:_[A-Z0-9]+)*)|F16|BF16|F32|MXFP4)(?:$|[-_.])", re.IGNORECASE)
_PR_SET_PDEATHSIG = 1


class EngineError(Exception):
    """A calm, user-facing reason the engine cannot serve a request."""


_LOOPBACK_LOCAL = threading.local()


def _loopback_session() -> requests.Session:
    """Thread-local HTTP session with keep-alive pooling and no cookie jar for loopback llama-server traffic."""
    session = getattr(_LOOPBACK_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.trust_env = False
        session.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=16)
        session.mount("http://", adapter)
        _LOOPBACK_LOCAL.session = session
    return session


def loopback_request(method: str, url: str, **kwargs: Any) -> requests.Response:
    """Talk to a managed model directly, independent of external proxy and auth settings."""
    destination = urlsplit(url)
    if (destination.scheme != "http" or destination.hostname not in ("127.0.0.1", "::1")
            or destination.username is not None):
        raise requests.exceptions.InvalidURL("The managed model must use a literal loopback address.")
    return _loopback_session().request(method, url, allow_redirects=False, **kwargs)


NO_RUNTIME = "Kiwibro's engine is not installed yet. Open Models and choose Install engine."


class _Crashed(EngineError):
    """The runtime exited before serving: the next runtime may still work."""


class _PackDraftCrashed(_Crashed):
    """The runtime could not start with the pack's generic draft."""


# --- discovery: models ------------------------------------------------------------


@dataclass(frozen=True)
class PackDraft:
    path: str
    type: str
    n_max: int
    p_min: float | None
    with_vision: bool


@dataclass
class LocalModel:
    id: str
    path: str
    size_bytes: int
    publisher: str
    repo: str
    arch: str = ""
    name: str = ""
    params: str = ""
    quantization: str = ""
    context_length: int | None = None
    tools: bool = False
    thinking: bool = False
    thinking_toggle: bool = False
    embeddings: bool = False
    projector: str | None = None
    aliases: tuple[str, ...] = ()
    source: str = SOURCE_FOLDER
    pack_adapters: tuple[adapters_mod.Adapter, ...] = ()
    pack_mtp: str | None = None
    pack_draft: PackDraft | None = None
    pack_draft_reason: str | None = None

    def draft_status(self, *, active: bool = False, reason: str | None = None) -> dict[str, Any] | None:
        if self.pack_draft is None and self.pack_draft_reason is None:
            return None
        return {
            "type": self.pack_draft.type if self.pack_draft else None,
            "active": active,
            "reason": None if active else self.pack_draft_reason or reason or "Kiwi Mind is not running.",
        }

    @property
    def deletable(self) -> bool:
        return self.source == SOURCE_OWN

    @property
    def kind(self) -> str:
        if self.embeddings:
            return "embeddings"
        return "vlm" if self.projector else "llm"


def lmstudio_roots() -> list[Path]:
    return [Path(root).expanduser() for root in LMSTUDIO_ROOTS if Path(root).expanduser().is_dir()]


def _lmstudio_downloads(root: Path) -> Path | None:
    """LM Studio's configured models folder. The Flatpak build records paths as it sees
    them inside its sandbox (``~/.lmstudio/...``), which is ``root`` from outside."""
    try:
        folder = json.loads((root / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(folder, str) or not folder:
        return None
    path = Path(folder).expanduser()
    inner = Path.home() / ".lmstudio"
    if not path.is_dir() and path.is_relative_to(inner):
        path = root / path.relative_to(inner)
    return path


def model_sources(custom: str | None = None, data_dir: str | Path | None = None) -> list[tuple[Path, str]]:
    """Folders to scan with where each belongs, in priority order (first wins when two hold
    the same id): a custom folder, Kiwibro's own ``<data>/models``, LM Studio's, shared caches."""
    candidates: list[tuple[Path, str]] = []
    for raw in (custom, *os.environ.get("KIWIBRO_MODELS_DIR", "").split(os.pathsep)):
        if raw and raw.strip():
            candidates.append((Path(raw.strip()).expanduser(), SOURCE_FOLDER))
    if data_dir:
        candidates.append((Path(data_dir).expanduser() / "models", SOURCE_OWN))
    if not os.environ.get("KIWIBRO_OWN_MODELS_ONLY"):
        for root in lmstudio_roots():
            downloads = _lmstudio_downloads(root)
            if downloads is not None:
                candidates.append((downloads, SOURCE_LMSTUDIO))
            candidates.append((root / "models", SOURCE_LMSTUDIO))
        candidates += [(Path(extra).expanduser(), SOURCE_SHARED) for extra in EXTRA_MODEL_DIRS]
    seen: set[str] = set()
    out: list[tuple[Path, str]] = []
    for path, source in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved.is_dir() and str(resolved) not in seen:
            seen.add(str(resolved))
            out.append((resolved, source))
    return out


def model_dirs(custom: str | None = None, data_dir: str | Path | None = None) -> list[Path]:
    return [path for path, _source in model_sources(custom, data_dir)]


def _strip_gguf(name: str) -> str:
    return re.sub(r"[-_.]gguf$", "", name, flags=re.IGNORECASE)


def _quant_from_name(filename: str) -> str:
    stem = _SHARD.sub("", filename)
    stem = re.sub(r"\.gguf$", "", stem, flags=re.IGNORECASE)
    matches = _QUANT.findall(stem)
    return matches[-1].upper() if matches else ""


def _gguf_files(directory: Path, depth: int = 3) -> Iterator[Path]:
    """GGUF files up to ``depth`` folders down (publisher/repo/file), hidden folders skipped."""
    base = len(directory.parts)
    for current, dirs, files in os.walk(directory, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")) if len(Path(current).parts) - base < depth else []
        for name in sorted(files):
            if name.lower().endswith(".gguf"):
                yield Path(current) / name


class ModelScanner:
    """Turns model folders into :class:`LocalModel` records; header reads are cached per file."""

    def __init__(self) -> None:
        self._meta: dict[tuple[str, int, int], dict[str, Any]] = {}

    def _summary(self, path: Path) -> dict[str, Any] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        key = (str(path), stat.st_size, int(stat.st_mtime))
        if key not in self._meta:
            try:
                meta = gguf.read_metadata(path)
                # A LoRA adapter is not a model (see adapters.py).
                self._meta[key] = {} if meta.get("general.type") == "adapter" else gguf.summarize(meta)
            except (OSError, gguf.GGUFError) as exc:
                log.info("skipping %s: %s", path, exc)
                self._meta[key] = {}
        return self._meta[key] or None

    def scan(self, directories: list[Path] | list[tuple[Path, str]]) -> list[LocalModel]:
        """Models in ``directories`` (paths, or ``(path, source)`` pairs from model_sources)."""
        models: dict[str, LocalModel] = {}
        for item in directories:
            directory, source = item if isinstance(item, tuple) else (item, SOURCE_FOLDER)
            groups: dict[Path, list[Path]] = {}
            for path in _gguf_files(directory):
                groups.setdefault(path.parent, []).append(path)
            for folder, files in groups.items():
                for model in self._folder(directory, folder, files):
                    if model.id in models:
                        continue  # an earlier folder already has this id
                    model.source = source
                    models[model.id] = model
            for folder, config in basil.checkpoints(directory):
                model = self._basil(directory, folder, config)
                if model.id not in models:
                    model.source = source
                    models[model.id] = model
        return list(models.values())

    @staticmethod
    def _basil(root: Path, folder: Path, config: dict[str, Any]) -> LocalModel:
        """A Basil checkpoint (see basil.py): it thinks on request, calls no tools and has a 16k window."""
        parts = folder.relative_to(root).parts if folder != root else ()
        publisher = parts[0] if len(parts) >= 2 else ""
        repo = parts[-1] if parts else str(config.get("name") or folder.name)
        base = repo.lower()
        window = config.get("max_seq_len")
        return LocalModel(
            id=f"{publisher.lower()}/{base}" if publisher else base,
            path=str(folder / basil.WEIGHTS), size_bytes=(folder / basil.WEIGHTS).stat().st_size,
            publisher=publisher, repo=repo, arch=basil.ARCH, name=str(config.get("name") or repo).replace("-", " ").title(),
            params="1B", quantization="BF16 · CPU only", context_length=window if type(window) is int else None,
            thinking=True, thinking_toggle=True, aliases=tuple(sorted({f"{publisher.lower()}/{base}", base})),
        )

    def _folder(self, root: Path, folder: Path, files: list[Path]) -> list[LocalModel]:
        projectors: list[Path] = []
        weights: list[tuple[Path, int, dict[str, Any]]] = []
        for path in files:
            shard = _SHARD.search(path.name)
            if shard and shard.group(1) != "00001":
                continue  # later shards load with the first one
            summary = self._summary(path)
            if summary is None:
                continue
            if summary.get("projector") or "mmproj" in path.name.lower():
                projectors.append(path)
                continue
            size = path.stat().st_size
            if shard:
                pattern = _SHARD.sub("", path.name)
                size = sum(p.stat().st_size for p in files if _SHARD.search(p.name) and _SHARD.sub("", p.name) == pattern)
            weights.append((path, size, summary))
        parts = folder.relative_to(root).parts if folder != root else ()
        publisher = parts[0] if len(parts) >= 2 else ""
        out: list[LocalModel] = []
        for path, size, summary in weights:
            repo = parts[-1] if parts else re.sub(r"\.gguf$", "", _SHARD.sub("", path.name), flags=re.IGNORECASE)
            base = _strip_gguf(repo).lower()
            model_id = f"{publisher.lower()}/{base}" if publisher else base
            quant = summary.get("quantization") or _quant_from_name(path.name)
            if len(weights) > 1:  # several quantisations side by side: id@quant
                model_id = f"{model_id}@{(quant or path.stem).lower()}"
            stem = _SHARD.sub("", path.name)
            stem = re.sub(r"\.gguf$", "", stem, flags=re.IGNORECASE).lower()
            alias_set = {model_id, base, re.sub(r"-instruct$", "", base), stem,
                         f"{publisher.lower()}/{stem}" if publisher else stem}
            out.append(LocalModel(
                id=model_id, path=str(path), size_bytes=size, publisher=publisher, repo=repo,
                arch=summary.get("arch", ""), name=summary.get("name", ""),
                params=summary.get("size_label", ""), quantization=quant,
                context_length=summary.get("context_length"), tools=bool(summary.get("tools")),
                thinking=bool(summary.get("thinking")), thinking_toggle=bool(summary.get("thinking_toggle")),
                embeddings=bool(summary.get("embeddings")),
                projector=str(projectors[0]) if projectors and not summary.get("embeddings") else None,
                aliases=tuple(sorted(a for a in alias_set if a)),
            ))
        return out


# --- discovery: runtimes ------------------------------------------------------------


GPU_KINDS = frozenset({"vulkan", "cuda", "rocm", "metal"})


@dataclass(frozen=True)
class Runtime:
    path: str  # the llama-server executable
    version: str
    kind: str  # cpu | vulkan | cuda | rocm | unknown
    source: str  # custom | kiwibro | path | found

    @property
    def label(self) -> str:
        build = f" ({self.kind.upper()})" if self.kind != "unknown" else ""
        if self.source == "basil":
            return "Basil CPU runtime (PyTorch)"
        if self.source == "kiwibro":
            return f"llama.cpp {self.version}{build}"
        if self.source == "found":
            return f"llama.cpp {self.version}{build}, found on this computer"
        return {"custom": "Custom llama.cpp build", "path": "llama.cpp on PATH"}[self.source]

    @property
    def own(self) -> bool:
        """Kiwibro installed this build itself."""
        return self.source == "kiwibro"

    @property
    def maybe_gpu(self) -> bool:
        """A build that may offload to a GPU (a custom or system build might: ask it)."""
        return self.kind in GPU_KINDS or self.kind == "unknown"


@dataclass(frozen=True)
class Device:
    """A GPU a llama.cpp build can offload to, as its ``--list-devices`` names it."""

    id: str  # Vulkan0, CUDA0, ...
    name: str
    total_mb: int
    free_mb: int


_DEVICE_LINE = re.compile(r"^\s*([A-Za-z]+\d+):\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*MiB free\)")
_SOFTWARE_GPU = re.compile(r"llvmpipe|lavapipe|swiftshader|software", re.IGNORECASE)
_DEVICES: dict[tuple[str, int], tuple[Device, ...]] = {}
_DEVICES_LOCK = threading.Lock()


def parse_devices(text: str) -> tuple[Device, ...]:
    """Hardware GPUs in ``llama-server --list-devices`` output (software renderers left out)."""
    found = []
    for line in text.splitlines():
        match = _DEVICE_LINE.match(line)
        if match and not _SOFTWARE_GPU.search(match.group(2)):
            found.append(Device(match.group(1), match.group(2), int(match.group(3)), int(match.group(4))))
    return tuple(found)


def gpu_devices(runtime: Runtime) -> tuple[Device, ...]:
    """The GPUs ``runtime`` can use (asked once per build; a CPU build has none).

    Measured on a Ryzen 5 7530U (Radeon Vega 7 iGPU, RADV) with a Vulkan build and
    spark-x2.6-4b: prefill 85–107 tok/s against 54 on all six CPU cores,
    decode 8.9–11.7 against 7.4 tok/s, up to a third less energy per token and 0.04
    CPU-seconds per generated token instead of 0.81, so the processor stays free and cool."""
    if not runtime.maybe_gpu:
        return ()
    try:
        key = (runtime.path, int(Path(runtime.path).stat().st_mtime))
    except OSError:
        return ()
    with _DEVICES_LOCK:
        if key in _DEVICES:
            return _DEVICES[key]
    try:
        result = subprocess.run(
            [runtime.path, "--list-devices"], capture_output=True, timeout=30, env=_runtime_env(runtime),
            cwd=str(Path(runtime.path).parent), check=False,
        )
        devices = parse_devices((result.stdout + result.stderr).decode("utf-8", errors="replace"))
    except (OSError, subprocess.TimeoutExpired):
        devices = ()
    with _DEVICES_LOCK:
        _DEVICES[key] = devices
    return devices


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version)[:4]) or (0,)


def _kind(name: str) -> str:
    lowered = name.lower()
    for kind in ("cuda", "vulkan", "rocm", "metal"):
        if kind in lowered:
            return kind
    return "cpu"


def _executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def found_runtimes() -> list[Runtime]:
    """llama.cpp builds another app left on this computer (LM Studio bundles them as
    ``extensions/backends/llama.cpp-*/llama-server``). Used only while Kiwibro has no
    build of its own."""
    found: list[Runtime] = []
    for root in lmstudio_roots():
        backends = root / "extensions" / "backends"
        if not backends.is_dir():
            continue
        for engine in sorted(backends.iterdir()):
            server = engine / "llama-server"
            if not engine.name.startswith("llama.cpp-") or not _executable(server):
                continue
            try:
                manifest = json.loads((engine / "backend-manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            name = str(manifest.get("name") or engine.name.rsplit("-", 1)[0])
            version = str(manifest.get("version") or engine.name.rsplit("-", 1)[-1])
            found.append(Runtime(str(server), version, _kind(name), "found"))
    return found


def _has_nvidia() -> bool:
    return Path("/dev/nvidia0").exists() or Path("/proc/driver/nvidia").exists()


_OWN_BUILD = re.compile(r"^(?P<tag>[A-Za-z0-9.]+)-(?P<kind>[a-z0-9]+)$")


def own_runtimes(data_dir: str | Path | None) -> list[Runtime]:
    """The llama.cpp builds in Kiwibro's ``<data>/runtime`` folder: the ones it installed
    (``<tag>-<kind>/``, the current one first), then any build placed there by hand."""
    if not data_dir:
        return []
    root = Path(data_dir).expanduser() / "runtime"
    try:
        current = str(json.loads((root / "current.json").read_text(encoding="utf-8")).get("name") or "")
    except (OSError, ValueError, AttributeError):
        current = ""
    try:
        found = [root / "llama-server", *sorted(root.glob("*/llama-server"), reverse=True),
                 *sorted(root.glob("*/bin/llama-server"))]
    except OSError:
        return []
    out: list[Runtime] = []
    for path in found:
        if not _executable(path) or path.parent.name.startswith("."):
            continue
        named = _OWN_BUILD.match(path.parent.name) if path.parent != root else None
        if named and named.group("kind") in (*GPU_KINDS, "cpu"):
            out.append(Runtime(str(path), named.group("tag"), named.group("kind"), "kiwibro"))
        else:
            out.append(Runtime(str(path), "own", "unknown", "custom"))
    out.sort(key=lambda runtime: Path(runtime.path).parent.name != current)  # stable: current first
    return out


def find_runtimes(custom: str | None = None, *, gpu: bool = False, data_dir: str | Path | None = None) -> list[Runtime]:
    """Usable llama.cpp servers, best first: a custom build, Kiwibro's own, ``llama-server``
    on PATH, then builds found on this computer (with ``gpu`` the ones that find a GPU
    here lead; without it the CPU builds do)."""
    out: list[Runtime] = []
    for raw in (custom, os.environ.get("KIWIBRO_LLAMA_SERVER")):
        if raw and _executable(Path(raw).expanduser()):
            out.append(Runtime(str(Path(raw).expanduser()), "custom", "unknown", "custom"))
    out += own_runtimes(data_dir)
    system = shutil.which("llama-server")
    if system:
        out.append(Runtime(system, "system", "unknown", "path"))
    usable = [] if os.environ.get("KIWIBRO_OWN_RUNTIME_ONLY") else [
        r for r in found_runtimes() if r.kind != "cuda" or _has_nvidia()]

    def rank(runtime: Runtime) -> tuple[int, tuple[int, ...], int]:
        placed = 0 if runtime.kind == "cpu" else 1  # a GPU build without a GPU is a slower CPU build
        if gpu and runtime.kind in GPU_KINDS and gpu_devices(runtime):
            placed = -1
        return (placed, tuple(-n for n in _version_key(runtime.version)), 0 if runtime.kind == "cpu" else 1)

    out += sorted(usable, key=rank)
    seen: set[str] = set()
    return [r for r in out if not (r.path in seen or seen.add(r.path))]


# --- host facts ---------------------------------------------------------------------


def physical_cores() -> int:
    """Physical cores this process may use: SMT siblings slow llama.cpp's matrix work down."""
    try:
        allowed = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = os.cpu_count() or 4
    cores: set[tuple[str, str]] = set()
    physical = core = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "physical id":
                    physical = value
                elif key == "core id":
                    core = value
                elif not key and core:
                    cores.add((physical, core))
                    physical = core = ""
        if core:
            cores.add((physical, core))
    except OSError:
        pass
    count = len(cores) or max(1, allowed // 2)
    return max(1, min(count, allowed))


def available_memory_mb() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# --- payload -------------------------------------------------------------------------


def adapt_payload(payload: dict[str, Any], family: families.Family | None = None) -> dict[str, Any]:
    """A chat request body as llama-server wants it.

    ``reasoning_effort: "none"`` is understood natively (thinking off). Other
    effort words are template-specific (spark-x2.6 raises on "medium"), so they
    become a plain thinking-on switch. Knobs llama.cpp has no use for are dropped.
    """
    out = families.request_defaults(family, {k: v for k, v in payload.items() if k not in UNSUPPORTED_KEYS})
    out.setdefault("cache_prompt", True)
    if out.get("tools"):
        # Kiwibro asks for independent calls in one reply (fewer rounds, fewer prefills);
        # llama.cpp allows only one per reply unless asked (it turns this off by itself for
        # templates that cannot express several).
        out.setdefault("parallel_tool_calls", True)
    effort = out.get("reasoning_effort")
    kwargs = dict(out.get("chat_template_kwargs") or {})
    if effort == "none":
        kwargs.setdefault("enable_thinking", False)
    elif effort is not None:
        out.pop("reasoning_effort")
        kwargs.setdefault("enable_thinking", True)
    if kwargs:
        out["chat_template_kwargs"] = kwargs
    return out


# --- processes -----------------------------------------------------------------------


def reap_leftovers() -> int:
    """Collect model servers that died with the image before a self-update ``execv``: the new
    image never started them, so nothing waits for them and they linger as zombies. Only
    children that have already exited are touched. Returns how many were collected."""
    collected = 0
    me = str(os.getpid())
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 1 and fields[0] == "Z" and fields[1] == me:
            try:
                if os.waitpid(int(stat.parent.name), os.WNOHANG)[0]:
                    collected += 1
            except ChildProcessError:
                pass
    return collected


class _Spawner:
    """Starts child processes from one long-lived thread.

    ``PR_SET_PDEATHSIG`` fires when the *thread* that forked the child exits, so
    a server started from a short-lived request thread would be killed with it.
    From here, servers die with Kiwibro (including its self-update ``execv``)."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[Callable[[], Any], queue.Queue[Any]]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def run(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="kiwibro-engine-spawner", daemon=True)
                self._thread.start()
        reply: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._jobs.put((fn, reply))
        ok, value = reply.get()
        if not ok:
            raise value
        return value

    def _loop(self) -> None:
        while True:
            fn, reply = self._jobs.get()
            try:
                reply.put((True, fn()))
            except BaseException as exc:  # handed back to the caller
                reply.put((False, exc))


_SPAWNER = _Spawner()


def _die_with_parent() -> None:  # pragma: no cover - runs in the forked child
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    except (OSError, AttributeError):
        pass


@dataclass
class Server:
    model: LocalModel
    runtime: Runtime
    process: subprocess.Popen[bytes]
    port: int
    context_length: int
    parallel: int
    threads: int
    log_path: str
    gpu: str = ""  # the GPU it offloads to ("" on the CPU)
    adapters: tuple[Any, ...] = ()  # LoRA adapters in launch order (request ids)
    started_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.monotonic)
    in_flight: int = 0
    draft: dict[str, Any] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        poll = getattr(self.process, "poll", None)
        return callable(poll) and poll() is None

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model.id, "pid": self.process.pid, "port": self.port,
            "context_length": self.context_length, "parallel": self.parallel, "threads": self.threads,
            "runtime": self.runtime.label, "started_at": int(self.started_at), "busy": self.in_flight > 0,
            "gpu": self.gpu, "adapters": [a.name for a in self.adapters],
        }


def _flags_of(runtime: Runtime) -> frozenset[str]:
    """The long options a runtime's ``--help`` lists (older builds lack newer flags)."""
    try:
        result = subprocess.run(
            [runtime.path, "--help"], capture_output=True, timeout=20, env=_runtime_env(runtime),
            cwd=str(Path(runtime.path).parent), check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return frozenset()
    text = (result.stdout + result.stderr).decode("utf-8", errors="replace")
    return frozenset(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", text))


def _runtime_env(runtime: Runtime) -> dict[str, str]:
    env = dict(os.environ)
    folder = str(Path(runtime.path).parent)
    env["LD_LIBRARY_PATH"] = folder + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def _can_load_loras(flags: frozenset[str], model: LocalModel, adapters: tuple[Any, ...]) -> bool:
    if not adapters or model.embeddings:
        return False
    if model.source == SOURCE_MIND:
        # The scaled argument splits the decoded CSV field at every colon.
        return "--lora-scaled" in flags and all(":" not in adapter.path for adapter in adapters)
    return not flags or {"--lora", "--lora-init-without-apply"} <= flags


def _native_mtp_eligible(
    runtime: Runtime, flags: frozenset[str], model: LocalModel, *, parallel: int, speculative: bool,
    adapters: tuple[Any, ...],
) -> bool:
    """Check the packed E4B draft profile before deciding its placement."""
    return (
        speculative and bool(model.pack_mtp) and model.source == SOURCE_MIND and model.arch == "gemma4"
        and not model.embeddings and parallel == 1 and runtime.own and runtime.version == "b12443"
        and NATIVE_MTP_FLAGS <= flags
        and (not model.projector or {"--mmproj", "--no-mmproj-offload"} <= flags)
        # Server-side MTP cannot opt out on individual requests that activate a LoRA.
        and all(adapter.scale == 0 for adapter in adapters)
    )


def _draft_skip_reason(
    model: LocalModel, flags: frozenset[str], *, speculative: bool, on_cpu: bool,
) -> str | None:
    draft = model.pack_draft
    if draft is None or model.source != SOURCE_MIND or model.embeddings or model.pack_mtp:
        return "This model cannot use a native draft."
    if model.projector and (not flags or "--mmproj" in flags) and not draft.with_vision:
        return "The native draft does not support the loaded vision projector."
    required = {"--spec-type", "--spec-draft-model", "--spec-draft-n-max", "--spec-draft-ngl", "--flash-attn"}
    if on_cpu:
        required.add("--spec-draft-device")
    if draft.p_min is not None:
        required.add("--spec-draft-p-min")
    if flags and not required <= flags:
        return "This llama.cpp runtime lacks the required native draft options."
    if not speculative:
        return "Speculative decoding was disabled for this launch."
    return None


def idle_sleep_seconds() -> int:
    try:
        return max(0, int(os.environ.get("KIWIBRO_IDLE_SLEEP_S", IDLE_SLEEP_S)))
    except ValueError:
        return IDLE_SLEEP_S


def server_args(
    runtime: Runtime, flags: frozenset[str], model: LocalModel, *, port: int, api_key: str,
    context_length: int, parallel: int, threads: int, cache_ram_mb: int | None, speculative: bool = True,
    offload: bool | None = None, adapters: tuple[Any, ...] = (), idle_sleep_s: int = 0,
) -> list[str]:
    """The llama-server command line for one model (flags the runtime lacks are left out).

    ``offload``: True puts every layer that fits on the GPU, False keeps a GPU build on
    the CPU, None (a CPU build) says nothing about devices."""
    def has(flag: str) -> bool:
        return not flags or flag in flags  # unknown help output: assume a current build

    args = [runtime.path, "--model", model.path, "--host", "127.0.0.1", "--port", str(port),
            "--alias", model.id, "--ctx-size", str(context_length), "--threads", str(threads)]
    if has("--threads-batch"):
        args += ["--threads-batch", str(threads)]
    if has("--api-key"):
        args += ["--api-key", api_key]
    if offload and has("--gpu-layers"):
        # "auto" fits as many layers as the GPU holds (older builds take only a number).
        args += ["--gpu-layers", "auto" if has("--fit") else "999"]
    elif offload is False:
        args += ["--device", "none"] if has("--device") else ["--gpu-layers", "0"]
    if idle_sleep_s > 0 and has("--sleep-idle-seconds"):
        args += ["--sleep-idle-seconds", str(idle_sleep_s)]
    if model.embeddings:
        return args + ["--embeddings", "--parallel", "1"]
    load_loras = _can_load_loras(flags, model, adapters)
    if load_loras:
        if model.source == SOURCE_MIND:
            # Requests without a lora field use the server's global scales.
            for adapter in adapters:
                path_scale = f"{adapter.path}:0"
                if ',' in path_scale or '"' in path_scale:
                    path_scale = '"' + path_scale.replace('"', '""') + '"'
                args += ["--lora-scaled", path_scale]
        else:
            for adapter in adapters:
                args += ["--lora", adapter.path]
            args.append("--lora-init-without-apply")
    args += ["--parallel", str(parallel)]
    if has("--kv-unified") and parallel > 1:
        args.append("--kv-unified")  # one KV pool: a long chat may use most of the window
    if has("--jinja"):
        args.append("--jinja")  # the model's own template: tool calls and the thinking switch
    family = families.family_of(model.arch)
    if has("--flash-attn"):
        args += ["--flash-attn", families.flash_attn(family)]
    args += families.server_flags(family, model.quantization, has)
    if has("--reasoning-format") and model.source != SOURCE_MIND:
        args += ["--reasoning-format", "deepseek"]  # managed models use template auto-detection
    if has("--cache-reuse"):
        args += ["--cache-reuse", str(CACHE_REUSE_CHUNK)]
    if cache_ram_mb is not None and has("--cache-ram"):
        args += ["--cache-ram", str(cache_ram_mb)]
    if has("--ctx-checkpoints"):
        args += ["--ctx-checkpoints", str(CTX_CHECKPOINTS)]
    if parallel > 1 and has("--no-cache-idle-slots"):
        # By default every new request copies idle slots out to the RAM prompt cache and
        # clears them, so a memory or title call between two chat turns moved the chat's
        # whole state out and back (and with a small cache lost it: a 3.5k-token re-read).
        # Kept in place, the chat stays resident; when the pool is full llama.cpp purges
        # the least recently used idle slot, which is the background one.
        args.append("--no-cache-idle-slots")
    if has("--no-webui"):
        args.append("--no-webui")
    if has("--metrics"):
        args.append("--metrics")
    if model.projector and has("--mmproj"):
        args += ["--mmproj", model.projector]
    on_cpu = offload is False or (offload is None and runtime.kind == "cpu")
    if on_cpu and model.pack_mtp and _native_mtp_eligible(
        runtime, flags, model, parallel=parallel, speculative=speculative, adapters=adapters if load_loras else (),
    ):
        args += ["--spec-type", "draft-mtp", "--spec-draft-model", model.pack_mtp,
                 "--spec-draft-n-max", "2", "--spec-draft-ngl", "0", "--spec-draft-device", "none"]
        if model.projector:
            args.append("--no-mmproj-offload")
        return args

    draft = model.pack_draft
    if draft is not None and _draft_skip_reason(model, flags, speculative=speculative, on_cpu=on_cpu) is None:
        args += ["--spec-type", f"draft-{draft.type}", "--spec-draft-model", draft.path,
                 "--spec-draft-n-max", str(draft.n_max)]
        if draft.p_min is not None:
            args += ["--spec-draft-p-min", str(draft.p_min)]
        args += ["--spec-draft-ngl", "0" if on_cpu else "999"]
        if on_cpu:
            args += ["--spec-draft-device", "none"]
        return args

    native_cpu_draft = (
        os.environ.get("KIWIMIND_CPU_DRAFT") == "1"
        and model.source == SOURCE_MIND and model.arch == "gemma4" and not offload
        and runtime.own and runtime.version == "b12443"
        and all(flag in flags for flag, _ in NATIVE_CPU_DRAFT)
    )
    if speculative and has("--spec-type") and (not model.projector or native_cpu_draft):
        # Drafts from n-grams already in the context: no draft model, idle on free text,
        # and ~45% faster decode when a reply repeats what it read (files, code edits).
        args += ["--spec-type", SPEC_TYPE]
        if native_cpu_draft:
            for flag, value in NATIVE_CPU_DRAFT:
                args += [flag, value]
    return args


# --- the engine -----------------------------------------------------------------------


class DirectEngine:
    """Runs one llama-server child per loaded model; thread-safe."""

    def __init__(
        self, settings_provider: Callable[[], dict[str, Any]], data_dir: str | Path | None = None, *,
        managed: dict[str, Callable[[], LocalModel | None]] | None = None,
    ) -> None:
        self._settings = settings_provider
        self._managed = dict(managed or {})
        self._data_dir = Path(data_dir).expanduser() if data_dir else None
        self.api_key = secrets.token_urlsafe(24)
        self._scanner = ModelScanner()
        self._models: list[LocalModel] = []
        self._scanned_at = 0.0
        self._scan_key: tuple[Any, ...] = ()
        self._servers: dict[str, Server] = {}
        self._starting: dict[str, threading.Event] = {}
        self._unavailable_gpu: set[str] = set()
        self._unsupported_arch: set[tuple[str, str, str]] = set()  # (runtime.path, version, arch) known unsupported
        self._preferred_runtime: dict[tuple[str, bool, str | None], str] = {}  # (model.id, gpu, custom) -> runtime.path
        self._flags: dict[str, frozenset[str]] = {}
        self._lock = threading.RLock()
        self._last_error: str | None = None
        self._adapters: list[Any] = []
        self._adapters_at = 0.0
        self._bad_adapters: set[str] = set()  # model ids whose adapters made llama.cpp exit
        self.adapter_health = adapters_mod.Health(  # which adapters spoiled replies lately
            self._data_dir / "adapter_health.json" if self._data_dir else None)
        for folder in ("models", "adapters", "runtime"):  # Kiwibro's own folders
            if self._data_dir is not None:
                try:
                    (self._data_dir / folder).mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass
        self._reap_stale()
        atexit.register(self.shutdown)

    # --- settings ---

    def _custom_runtime(self) -> str | None:
        return str(self._settings().get("direct_runtime") or "").strip() or None

    def _custom_models_dir(self) -> str | None:
        return str(self._settings().get("direct_models_dir") or "").strip() or None

    def _gpu_on(self) -> bool:
        return self._settings().get("direct_gpu", "auto") != "off"

    def _runtimes(self) -> list[Runtime]:
        return find_runtimes(self._custom_runtime(), gpu=self._gpu_on(), data_dir=self._data_dir)

    def has_runtime(self) -> bool:
        """Whether there is a llama.cpp build to run models with."""
        return bool(self._runtimes())

    # --- task adapters ---

    def adapters(self, force: bool = False) -> list[Any]:
        """Every LoRA adapter found (Kiwibro's adapters folder, then the model folders)."""
        with self._lock:
            if not force and self._adapters_at and time.monotonic() - self._adapters_at < SCAN_TTL_S:
                return list(self._adapters)
        found = adapters_mod.scan(adapters_mod.adapter_dirs(
            self._data_dir, model_dirs(self._custom_models_dir(), self._data_dir)))
        with self._lock:
            self._adapters, self._adapters_at = found, time.monotonic()
        return list(found)

    def adapters_for(self, model: LocalModel) -> tuple[Any, ...]:
        """The adapters that fit ``model`` (same architecture and base), at most MAX_ADAPTERS."""
        if model.embeddings or model.id in self._bad_adapters:
            return ()
        if model.id in self._managed:
            return model.pack_adapters
        fit = [a for a in self.adapters() if adapters_mod.fits(a, model.arch, model.name, model.id, model.repo)]
        return tuple(fit[:adapters_mod.MAX_ADAPTERS])

    def lora_for(self, model_id: str, messages: list[dict[str, Any]], off: bool = False,
                 task: str | None = None) -> list[dict[str, Any]] | None:
        """The per-request ``lora`` field for a running model: the adapter for this task on
        (turned down when it spoiled replies lately), the others off; ``off`` switches all
        of them off. ``task`` is the caller's reading of the task; without it the messages
        are read. None when the model runs without adapters (nothing is sent)."""
        server = self.loaded(model_id)
        if server is None or not server.adapters:
            return None
        if off:
            task = ""
        elif task is None:
            task = adapters_mod.task_of(messages)
        return adapters_mod.request_scales(server.adapters, task, self.adapter_health.counts(), off)

    def adapters_on(self, model_id: str, messages: list[dict[str, Any]], task: str | None = None) -> list[Any]:
        """The adapters a request with these messages runs with (scale above zero)."""
        server = self.loaded(model_id)
        scales = self.lora_for(model_id, messages, task=task)
        if server is None or not scales:
            return []
        return [server.adapters[item["id"]] for item in scales if item["scale"] > 0]

    def describe_adapters(self) -> list[dict[str, Any]]:
        """Every adapter found, with how much of its scale it runs at now and why."""
        out = []
        for adapter in self.adapters():
            trouble = self.adapter_health.trouble(adapter.path)
            try:
                size = os.path.getsize(adapter.path)
            except OSError:
                size = 0
            out.append({**adapter.describe(), "trouble": trouble, "strength": adapters_mod.strength(trouble),
                        "size_bytes": size})
        return out

    # --- catalog ---

    def models(self, force: bool = False) -> list[LocalModel]:
        key = (self._custom_models_dir(), os.environ.get("KIWIBRO_MODELS_DIR"))
        with self._lock:
            fresh = time.monotonic() - self._scanned_at < SCAN_TTL_S and key == self._scan_key
            if fresh and not force:
                return list(self._models)
        found = self._scanner.scan(model_sources(self._custom_models_dir(), self._data_dir))
        with self._lock:
            self._models, self._scanned_at, self._scan_key = found, time.monotonic(), key
            return list(found)

    def find(self, model_id: str | None) -> LocalModel | None:
        if not model_id:
            return None
        wanted = str(model_id).strip().lower()
        if wanted in self._managed:
            return self._managed[wanted]()
        models = self.models()
        for model in models:
            if model.id == wanted:
                return model
        for model in models:
            if wanted in model.aliases:
                return model
        # Some ids name a model after its maker ("liquid/lfm2.5-1.2b" for a community
        # upload): the name part alone still identifies it.
        name = wanted.rsplit("/", 1)[-1]
        matches = [model for model in models if name in model.aliases]
        return matches[0] if len(matches) == 1 else None

    def family(self, model_id: str | None) -> families.Family | None:
        """The runtime profile for ``model_id``'s architecture, if Kiwibro has one (families.py)."""
        model = self.find(model_id)
        return families.family_of(model.arch) if model is not None else None

    def canonical(self, model_id: str | None) -> str | None:
        """The id this engine uses for ``model_id`` (an alias or an id an older version saved)."""
        model = self.find(model_id)
        return model.id if model else None

    def runtime(self) -> Runtime | None:
        runtimes = self._runtimes()
        return runtimes[0] if runtimes else None

    def runtime_choice(self) -> tuple[Runtime, frozenset[str], bool | None] | None:
        """The build a server of Kiwibro's own starts on, the options it knows and whether it uses the GPU,
        chosen as for any model (Kiwi Mind 3 runs on it). None when no llama.cpp is installed."""
        runtime = self.runtime()
        if runtime is None:
            return None
        if runtime.path not in self._flags:
            self._flags[runtime.path] = _flags_of(runtime)
        return runtime, self._flags[runtime.path], (self._gpu_on() if gpu_devices(runtime) else None)

    def raw_entries(self) -> list[dict[str, Any]]:
        """One record per model file, in the shape llm.normalize_model reads."""
        with self._lock:
            running = {mid: s for mid, s in self._servers.items() if s.alive()}
        entries = []
        for model in self.models():
            server = running.get(model.id)
            entry: dict[str, Any] = {
                "id": model.id, "object": "model", "type": model.kind, "publisher": model.publisher,
                "arch": model.arch, "compatibility_type": "safetensors" if model.arch == basil.ARCH else "gguf",
                "quantization": model.quantization,
                "state": "loaded" if server else "not-loaded",
                "max_context_length": model.context_length or DEFAULT_CONTEXT,
                "capabilities": ["tool_use"] if model.tools else [],
            }
            if server:
                entry["loaded_context_length"] = server.context_length
            entries.append(entry)
        return entries

    def native_entries(self) -> list[dict[str, Any]]:
        """File facts per model (size, source, reasoning switch), merged by llm.merge_native_metadata."""
        with self._lock:
            running = {mid: s for mid, s in self._servers.items() if s.alive()}
        entries = []
        for model in self.models():
            capabilities: dict[str, Any] = {"vision": bool(model.projector), "trained_for_tool_use": model.tools}
            if model.thinking:
                options = ["off", "on"] if model.thinking_toggle else ["on"]
                # Basil reasons only when asked: a thought costs minutes at CPU speed
                capabilities["reasoning"] = {"allowed_options": options, "default": "off" if model.arch == basil.ARCH else "on"}
            entry: dict[str, Any] = {
                "key": model.id, "display_name": model.name or model.repo, "architecture": model.arch,
                "params_string": model.params, "size_bytes": model.size_bytes,
                "quantization": {"name": model.quantization}, "capabilities": capabilities,
                "path": model.path, "source": model.source, "deletable": model.deletable,
                "loaded_instances": [],
            }
            server = running.get(model.id)
            if server:
                entry["loaded_instances"] = [{"id": model.id, "config": {
                    "context_length": server.context_length, "parallel": server.parallel, "flash_attention": True,
                }}]
            entries.append(entry)
        return entries

    # --- serving ---

    def loaded(self, model_id: str) -> Server | None:
        model = self.find(model_id)
        with self._lock:
            server = self._servers.get(model.id) if model else None
            return server if server and server.alive() else None

    def acquire(self, model_id: str) -> Server:
        """A running server for ``model_id``, already marked busy (see :meth:`release`).

        Marking happens under the lock that eviction checks, so a server handed out
        here can never be stopped before its request is done."""
        while True:
            server = self.ensure(model_id)
            with self._lock:
                if server.alive() and self._servers.get(server.model.id) is server:
                    server.in_flight += 1
                    server.last_used = time.monotonic()
                    return server
            # stopped between ensure() and here (evicted or crashed): start it again

    def release(self, server: Server) -> None:
        with self._lock:
            server.in_flight = max(0, server.in_flight - 1)
            server.last_used = time.monotonic()

    @contextmanager
    def lease(self, model_id: str) -> Iterator[str]:
        """The URL serving ``model_id`` (started just in time), held busy."""
        server = self.acquire(model_id)
        try:
            yield server.url
        finally:
            self.release(server)

    def ensure(self, model_id: str, context_length: int | None = None, parallel: int | None = None) -> Server:
        model = self.find(model_id)
        if model is None:
            raise EngineError(f"{model_id} is not among the installed models.")
        while True:
            with self._lock:
                server = self._servers.get(model.id)
                wanted_ctx = self._window(model, context_length or (server.context_length if server else None))
                # The managed laptop pack budgets one full context for its
                # active turn. More slots divide that window or add cache pressure.
                default_parallel = 1 if model.id in self._managed else DEFAULT_PARALLEL
                wanted_par = 1 if model.embeddings else int(parallel or (server.parallel if server else default_parallel))
                if server and server.alive() and (context_length is None or server.context_length == wanted_ctx) \
                        and (parallel is None or server.parallel == wanted_par):
                    return server
                pending = self._starting.get(model.id)
                if pending is None:
                    pending = self._starting[model.id] = threading.Event()
                    break
            pending.wait(START_TIMEOUT_S + 5)  # another thread is starting it; then re-check
        try:
            if server is not None:
                self._stop(model.id)
            return self._start(model, wanted_ctx, wanted_par)
        finally:
            with self._lock:
                self._starting.pop(model.id, None)
            pending.set()

    def _window(self, model: LocalModel, requested: int | None) -> int:
        trained = model.context_length or DEFAULT_CONTEXT
        return max(512, min(int(requested or DEFAULT_CONTEXT), trained))

    def _cache_ram_mb(self) -> int | None:
        """Host-RAM prompt cache for chats pushed out of the KV pool: a sixth of free memory,
        1–4 GiB (llama.cpp's default is 8). It fills only as slots are purged, and one long
        spark-x2.6 chat with its checkpoints is about 1.2 GB there."""
        free = available_memory_mb()
        return None if free is None else max(1024, min(4096, free // 6))

    def _make_room(self, model: LocalModel) -> None:
        """Stop idle servers until this model fits: least recently used first."""
        factor = basil.MEMORY_FACTOR if model.arch == basil.ARCH else 1
        need_mb = factor * model.size_bytes // (1024 * 1024) + 1024
        while True:
            with self._lock:
                idle = sorted((s for mid, s in self._servers.items() if mid != model.id and s.in_flight == 0),
                              key=lambda s: s.last_used)
                crowded = len(self._servers) >= MAX_RESIDENT
            free = available_memory_mb()
            if not idle or not (crowded or (free is not None and free < need_mb)):
                return
            log.info("stopping %s to make room for %s", idle[0].model.id, model.id)
            if not self._stop(idle[0].model.id, only_idle=True):
                return  # it just took a request: leave it, the new model loads beside it

    def _start(self, model: LocalModel, context_length: int, parallel: int) -> Server:
        if model.arch == basil.ARCH:
            return self._start_basil(model, context_length, parallel)
        runtimes = self._runtimes()
        if not runtimes:
            raise EngineError(NO_RUNTIME)
        arch = (model.arch or "").lower()
        pref_key = (model.id, self._gpu_on(), self._custom_runtime())
        preferred = self._preferred_runtime.get(pref_key)
        if preferred:
            runtimes = sorted(runtimes, key=lambda r: 0 if r.path == preferred else 1)
        if arch:
            runtimes = [r for r in runtimes if (r.path, r.version, arch) not in self._unsupported_arch]
            if not runtimes:
                err = EngineError(f"No installed llama.cpp build supports {model.id} ({arch}).")
                self._last_error = str(err)
                raise err
        candidates = runtimes[:RUNTIME_TRIES]
        self._make_room(model)
        last: EngineError | None = None
        draft_failed = False
        loras = self.adapters_for(model)

        def drop_adapters() -> tuple[Any, ...]:
            log.warning("direct engine: %s did not start with its adapters (%s); starting without them",
                        model.id, ", ".join(a.name for a in loras))
            self._bad_adapters.add(model.id)
            return ()

        skipped_runtimes: set[str] = set()
        abort_start = False
        for runtime in candidates:
            if abort_start:
                break
            if runtime.path in skipped_runtimes:
                continue
            spec_modes = (True, False)
            spec_idx = 0
            while spec_idx < len(spec_modes):
                speculative = spec_modes[spec_idx]
                try:
                    server = self._launch(runtime, model, context_length, parallel, speculative, loras)
                except _Crashed as exc:  # e.g. an older engine that lacks this architecture
                    log.info("direct engine: %s could not run %s%s: %s", runtime.label, model.id,
                             "" if speculative else " (no speculative decoding)", exc)
                    last = exc
                    draft_failed |= isinstance(exc, _PackDraftCrashed)
                    if "unknown model architecture" in str(exc).lower():
                        # This binary cannot parse the architecture regardless of flags/adapters.
                        if arch:
                            self._unsupported_arch.add((runtime.path, runtime.version, arch))
                        skipped_runtimes.add(runtime.path)
                        break
                    if loras and speculative:
                        # Retry once on the same runtime without adapters before blaming speculation.
                        loras = drop_adapters()
                        continue
                    spec_idx += 1
                    continue
                except EngineError as exc:
                    last = exc
                    if loras and model.id in self._managed:
                        loras = drop_adapters()
                        continue  # optional managed adapter: retry the verified trunk alone
                    abort_start = True
                    break
                if draft_failed and server.draft and not server.draft["active"]:
                    server.draft = model.draft_status(reason="llama.cpp could not start with the native draft.")
                with self._lock:
                    self._servers[model.id] = server
                    self._preferred_runtime[pref_key] = runtime.path
                self._last_error = None
                return server
        self._last_error = str(last)
        raise last or EngineError(f"Could not start {model.id}.")

    def _start_basil(self, model: LocalModel, context_length: int, parallel: int) -> Server:
        """Basil runs in its own CPU environment, not on llama.cpp (see basil.py). The server answers one
        reply at a time, so the slots the caller asks for only describe how many requests may wait."""
        installed = basil.runtime(self._data_dir)
        if installed is None:
            err = EngineError(basil.install_hint(self._data_dir))
            self._last_error = str(err)
            raise err
        python, source = installed
        self._make_room(model)
        threads = int(self._settings().get("direct_threads") or 0) or physical_cores()
        port = _free_port()
        args = basil.command(python, source, Path(model.path).parent, model.id, port, threads)
        env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if key in os.environ}
        env["BASIL_API_KEY"] = self.api_key
        log_path = self._log_path(model)
        log.info("direct engine: starting %s (CPU, %d threads)", model.id, threads)

        def spawn() -> subprocess.Popen[bytes]:
            handle = open(log_path, "ab")  # noqa: SIM115 - the child owns it from here
            try:
                return subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, env=env,
                    preexec_fn=_die_with_parent, close_fds=True,
                )
            finally:
                handle.close()

        try:
            process = _SPAWNER.run(spawn)
        except OSError as exc:
            err = EngineError(f"Could not start Basil: {exc}")
            self._last_error = str(err)
            raise err from exc
        runtime = Runtime(path=str(python), version="", kind="cpu", source="basil")
        server = Server(model, runtime, process, port, context_length, parallel, threads, log_path)
        self._write_pid(server)
        try:
            self._wait_ready(server)
        except EngineError as exc:
            self._kill(server)
            self._last_error = str(exc)
            raise
        with self._lock:
            self._servers[model.id] = server
        self._last_error = None
        log.info("direct engine: %s ready on port %d in %.1fs", model.id, port, time.time() - server.started_at)
        return server

    def _launch(
        self, runtime: Runtime, model: LocalModel, context_length: int, parallel: int, speculative: bool = True,
        loras: tuple[Any, ...] = (),
    ) -> Server:
        if runtime.path not in self._flags:
            self._flags[runtime.path] = _flags_of(runtime)
        settings = self._settings()
        threads = int(settings.get("direct_threads") or 0) or physical_cores()
        port = _free_port()
        devices = gpu_devices(runtime)
        gpu_mode = settings.get("direct_gpu", "auto")
        offload = gpu_mode != "off" and model.id not in self._unavailable_gpu if devices else None
        flags = self._flags[runtime.path]
        if not _can_load_loras(flags, model, loras):
            loras = ()
        # Keep E4B on its measured CPU draft profile on the tested single-GPU Ryzen laptop.
        if (offload and gpu_mode == "auto" and runtime.kind == "vulkan" and len(devices) == 1
                and (devices[0].id, devices[0].name) == ("Vulkan0", "AMD Radeon Graphics (RADV RENOIR)")
                and _native_mtp_eligible(runtime, flags, model, parallel=parallel, speculative=speculative,
                                         adapters=loras)):
            log.info("direct engine: choosing CPU drafting for %s on RADV Renoir", model.id)
            offload = False
        args = server_args(
            runtime, flags, model, port=port, api_key=self.api_key,
            context_length=context_length, parallel=parallel, threads=threads, cache_ram_mb=self._cache_ram_mb(),
            speculative=speculative, offload=offload, adapters=loras, idle_sleep_s=idle_sleep_seconds(),
        )
        draft_active = model.pack_draft is not None and not model.pack_mtp and "--spec-draft-model" in args
        draft_reason = None
        if model.pack_draft is not None and not draft_active:
            on_cpu = offload is False or (offload is None and runtime.kind == "cpu")
            draft_reason = _draft_skip_reason(model, flags, speculative=speculative, on_cpu=on_cpu)
        draft_status = model.draft_status(active=draft_active, reason=draft_reason)
        log_path = self._log_path(model)
        gpu = devices[0].name if offload else ""
        log.info("direct engine: starting %s (%s, ctx %d, %d slots, %d threads%s)",
                 model.id, runtime.label, context_length, parallel, threads, f", GPU {gpu}" if gpu else "")

        def spawn() -> subprocess.Popen[bytes]:
            handle = open(log_path, "ab")  # noqa: SIM115 - the child owns it from here
            try:
                return subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    env=_runtime_env(runtime), cwd=str(Path(runtime.path).parent),
                    preexec_fn=_die_with_parent, close_fds=True,
                )
            finally:
                handle.close()

        try:
            process = _SPAWNER.run(spawn)
        except OSError as exc:
            crash = _PackDraftCrashed if draft_active else _Crashed
            raise crash(f"Could not start llama.cpp: {exc}") from exc
        server = Server(model, runtime, process, port, context_length, parallel, threads, log_path, gpu, tuple(loras),
                        draft=draft_status)
        self._write_pid(server)
        try:
            self._wait_ready(server)
        except EngineError as exc:
            self._kill(server)
            if draft_active:
                raise _PackDraftCrashed(str(exc)) from exc
            if "--spec-draft-model" in args and not isinstance(exc, _Crashed):
                raise _Crashed(str(exc)) from exc  # retry this runtime with the trunk alone
            raise
        log.info("direct engine: %s ready on port %d in %.1fs", model.id, port, time.time() - server.started_at)
        return server

    def _wait_ready(self, server: Server) -> None:
        deadline = time.monotonic() + START_TIMEOUT_S
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay = 0.05
        while time.monotonic() < deadline:
            if not server.alive():
                raise _Crashed(f"The model server stopped while loading {server.model.id}: {self._log_tail(server)}")
            try:
                response = loopback_request("GET", f"{server.url}/health", timeout=2, headers=headers)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(delay)
            if delay < 0.15:
                delay = min(0.15, delay + 0.025)
        raise EngineError(f"The model server did not finish loading {server.model.id} in time.")

    @staticmethod
    def _log_tail(server: Server) -> str:
        try:
            lines = Path(server.log_path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return "no log"
        tail = lines[-80:]
        for line in reversed(tail):
            if "unknown model architecture" in line.lower():
                return line.strip()[:300]
        errors = [line for line in tail if re.search(r"\b(error|failed|unknown|invalid)\b", line, re.I)]
        specific = [line for line in errors if "exiting due to model loading error" not in line.lower()]
        chosen = specific[-1] if specific else (errors[-1] if errors else (lines[-1] if lines else "no output"))
        return chosen.strip()[:300]

    def load(self, model_id: str, context_length: int | None = None, parallel: int | None = None) -> bool:
        try:
            self.ensure(model_id, context_length=context_length or DEFAULT_CONTEXT, parallel=parallel or DEFAULT_PARALLEL)
            return True
        except EngineError as exc:
            log.info("direct engine could not load %s: %s", model_id, exc)
            self._last_error = str(exc)
            return False

    def unload(self, model_id: str) -> bool:
        """Stop a model's server; False when it is not running or still answering a request."""
        model = self.find(model_id)
        return self._stop(model.id if model else str(model_id), only_idle=True)

    def fallback_managed_gpu(self, model_id: str, failed_url: str) -> bool:
        """Release a lost device before the managed model can start on CPU."""
        with self._lock:
            server = self._servers.get(model_id)
            if (
                model_id not in self._managed or model_id in self._starting
                or server is None or not server.gpu or server.url != failed_url
            ):
                return False
            stopped = threading.Event()
            self._starting[model_id] = stopped
            self._unavailable_gpu.add(model_id)
            del self._servers[model_id]
        try:
            self._kill(server)
        finally:
            with self._lock:
                del self._starting[model_id]
                stopped.set()
        log.warning("direct engine: graphics device lost for %s, using CPU for this session", model_id)
        return True

    def stop_idle(self, min_idle_s: float) -> int:
        """Stop every server that answers nothing and was last used at least ``min_idle_s`` ago."""
        cutoff = time.monotonic() - min_idle_s
        with self._lock:
            idle = [mid for mid, s in self._servers.items() if s.in_flight == 0 and s.last_used <= cutoff]
        return sum(self._stop(mid, only_idle=True) for mid in idle)

    def _stop(self, model_id: str, *, only_idle: bool = False) -> bool:
        with self._lock:
            server = self._servers.get(model_id)
            if server is None or (only_idle and server.in_flight > 0):
                return False
            del self._servers[model_id]
        if server is None:
            return False
        self._kill(server)
        return True

    def _kill(self, server: Server) -> None:
        if server.alive():
            server.process.terminate()
            try:
                server.process.wait(3)
            except subprocess.TimeoutExpired:
                server.process.kill()
                server.process.wait(2)
        self._remove_pid(server)

    def shutdown(self) -> None:
        with self._lock:
            servers = list(self._servers.values())
            self._servers.clear()
        for server in servers:
            if server.alive() and callable(getattr(server.process, "terminate", None)):
                server.process.terminate()
        for server in servers:
            if server.alive() and callable(getattr(server.process, "wait", None)):
                try:
                    server.process.wait(3)
                except subprocess.TimeoutExpired:
                    if callable(getattr(server.process, "kill", None)):
                        server.process.kill()
                    server.process.wait(2)
            self._remove_pid(server)

    # --- bookkeeping ---

    def _run_dir(self) -> Path | None:
        if self._data_dir is None:
            return None
        path = self._data_dir / "engine"
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        return path

    def _log_path(self, model: LocalModel) -> str:
        folder = self._run_dir()
        name = re.sub(r"[^a-z0-9.@-]+", "_", model.id) + ".log"
        return str(folder / name) if folder else os.devnull

    def _write_pid(self, server: Server) -> None:
        folder = self._run_dir()
        if folder:
            try:
                (folder / f"{server.process.pid}.pid").write_text(
                    f"{server.runtime.path}\n{server.port}\n", encoding="utf-8",
                )
            except OSError:
                pass

    def _remove_pid(self, server: Server) -> None:
        folder = self._run_dir()
        pid = getattr(server.process, "pid", None)
        if folder and pid is not None:
            (folder / f"{pid}.pid").unlink(missing_ok=True)

    def _reap_stale(self) -> None:
        """Stop servers an earlier Kiwibro left behind (killed before it could clean up)."""
        folder = self._run_dir()
        if folder is None:
            return
        for pidfile in folder.glob("*.pid"):
            try:
                pid = int(pidfile.stem)
                parts = pidfile.read_text(encoding="utf-8").splitlines()
                exe = parts[0].strip() if parts else ""
                port = parts[1].strip() if len(parts) > 1 else ""
                cmdline = [arg.decode(errors="replace") for arg in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if arg]
                if cmdline and cmdline[0] == exe and (not port or port in cmdline):
                    os.kill(pid, signal.SIGTERM)
                    log.info("stopped a llama.cpp server (pid %d) left by an earlier run", pid)
            except (OSError, ValueError):
                pass
            pidfile.unlink(missing_ok=True)

    def status(self) -> dict[str, Any]:
        runtimes = self._runtimes()
        with self._lock:
            servers = [s.describe() for s in self._servers.values() if s.alive()]
        models = self.models()
        sources = model_sources(self._custom_models_dir(), self._data_dir)
        dirs = [str(p) for p, _source in sources]
        used = [d for d in dirs if any(m.path.startswith(d + os.sep) for m in models)]
        devices = gpu_devices(runtimes[0]) if runtimes else ()
        folders = []
        for folder, source in sources:
            inside = [m for m in models if m.path.startswith(str(folder) + os.sep)]
            folders.append({"path": str(folder), "source": source, "label": SOURCE_LABELS[source],
                            "models": len(inside), "bytes": sum(m.size_bytes for m in inside)})
        return {
            "available": bool(runtimes) and bool(models),
            "runtime": ({"path": runtimes[0].path, "label": runtimes[0].label, "kind": runtimes[0].kind,
                         "source": runtimes[0].source, "version": runtimes[0].version,
                         "own": runtimes[0].own} if runtimes else None),
            "runtimes": [{"path": r.path, "label": r.label, "source": r.source} for r in runtimes],
            "model_dirs": used + [d for d in dirs if d not in used],  # folders holding models first
            "sources": folders,
            "models_count": sum(1 for m in models if not m.embeddings),
            "threads": int(self._settings().get("direct_threads") or 0) or physical_cores(),
            # The GPU the next model would run on ("" = CPU), and whether any build here has one.
            "gpu": devices[0].name if devices and self._gpu_on() else "",
            "gpu_available": any(r.kind in GPU_KINDS and gpu_devices(r) for r in runtimes),
            "servers": servers,
            "adapters": self.describe_adapters(),
            "adapters_dir": str(self._data_dir / "adapters") if self._data_dir else "",
            "own_models_dir": str(self._data_dir / "models") if self._data_dir else "",
            "own_runtime_dir": str(self._data_dir / "runtime") if self._data_dir else "",
            "idle_sleep_s": idle_sleep_seconds(),
            "error": self._last_error,
        }
