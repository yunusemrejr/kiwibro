"""Basil-1B, a block-diffusion model that llama.cpp cannot run.

A Basil checkpoint is a folder with ``config.json`` (``model_type`` ``basil_duodit``),
``model.safetensors`` and a ``tokenizer`` folder, kept like every other model under
``models/author/name``. The engine runs it with ``scripts/basil_server.py`` inside a
private CPU PyTorch environment that ``scripts/install_basil.sh`` builds under
``runtime/basil``. This module only knows where things are and how the server is started;
the engine owns the process.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

ARCH = "basil_duodit"
STEPS = 16  # refinement steps per 32-token block: 8 garbles the text, 32 is twice as slow for the same answer
WEIGHTS = "model.safetensors"
SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "basil_server.py"
INSTALLER = Path(__file__).resolve().parent.parent / "scripts" / "install_basil.sh"
MAX_DEPTH = 3
MEMORY_FACTOR = 2  # the bf16 weights are held as float32 on the CPU


def install_hint(data_dir: Path | None) -> str:
    where = f" {data_dir}" if data_dir else ""
    return f"Basil's CPU runtime is not installed. Run {INSTALLER}{where} once, then choose Basil again."


def read_config(folder: Path) -> dict[str, Any] | None:
    """The folder's config when it holds a complete Basil checkpoint."""
    try:
        if not (folder / WEIGHTS).is_file() or not (folder / "tokenizer" / "tokenizer.json").is_file():
            return None
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) and config.get("model_type") == ARCH else None


def checkpoints(directory: Path, depth: int = MAX_DEPTH) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Basil checkpoint folders under ``directory`` (symlinks are not followed)."""
    try:
        if directory.is_symlink() or not directory.is_dir():
            return
        found = read_config(directory)
        if found is not None:
            yield directory, found
            return
        if depth <= 0:
            return
        for child in sorted(directory.iterdir()):
            yield from checkpoints(child, depth - 1)
    except OSError:
        return


def runtime(data_dir: Path | None) -> tuple[Path, Path] | None:
    """(python, source folder) of the installed CPU runtime, or None."""
    if data_dir is None:
        return None
    home = data_dir / "runtime" / "basil"
    python, source = home / "venv" / "bin" / "python", home / "src"
    ready = python.exists() and all((source / name).is_file() for name in ("model.py", "dit.py", "formatting.py"))
    return (python, source) if ready and SERVER_SCRIPT.is_file() else None


def command(python: Path, source: Path, folder: Path, model_id: str, port: int, threads: int) -> list[str]:
    """The server's argv; the engine's key travels in the environment, never on the command line."""
    return [
        str(python), "-I", str(SERVER_SCRIPT), "--model-dir", str(folder), "--source", str(source),
        "--id", model_id, "--port", str(port), "--threads", str(threads), "--steps", str(STEPS),
    ]
