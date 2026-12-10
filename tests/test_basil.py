"""Basil-1B: found beside the GGUF models, started in its own CPU environment, deletable as a folder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from kiwibro import basil, hub
from kiwibro.engine import DirectEngine, EngineError

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "basil_server.py"


def _load_server():
    spec = importlib.util.spec_from_file_location("basil_server_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # torch is imported only when a model is loaded
    return module


server = _load_server()


def _checkpoint(models: Path, publisher: str = "Rhine-AI", repo: str = "basil-1b") -> Path:
    folder = models / publisher / repo
    (folder / "tokenizer").mkdir(parents=True)
    (folder / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / basil.WEIGHTS).write_bytes(b"\0" * 4096)
    (folder / "config.json").write_text(
        json.dumps({"model_type": basil.ARCH, "name": repo, "max_seq_len": 16384}), encoding="utf-8")
    return folder


def _runtime(data: Path) -> None:
    home = data / "runtime" / "basil"
    (home / "venv" / "bin").mkdir(parents=True)
    (home / "venv" / "bin" / "python").write_text("", encoding="utf-8")
    (home / "src").mkdir()
    for name in ("model.py", "dit.py", "formatting.py"):
        (home / "src" / name).write_text("", encoding="utf-8")


def test_engine_lists_a_basil_checkpoint(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "models")
    engine = DirectEngine(lambda: {}, tmp_path)
    model = engine.find("rhine-ai/basil-1b")
    assert model is not None
    assert (model.arch, model.params, model.context_length) == (basil.ARCH, "1B", 16384)
    assert model.thinking and model.thinking_toggle and not model.tools
    assert model.path.endswith(basil.WEIGHTS) and model.deletable
    assert engine.find("basil-1b").id == model.id  # the bare repo name resolves too


def test_incomplete_or_foreign_folders_are_ignored(tmp_path: Path) -> None:
    models = tmp_path / "models"
    folder = _checkpoint(models)
    (folder / "tokenizer" / "tokenizer.json").unlink()
    other = _checkpoint(models, "someone", "other")
    (other / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    broken = _checkpoint(models, "someone", "broken")
    (broken / "config.json").write_text("{not json", encoding="utf-8")
    assert DirectEngine(lambda: {}, tmp_path).models() == []


def test_runtime_is_found_only_when_complete(tmp_path: Path) -> None:
    assert basil.runtime(tmp_path) is None
    _runtime(tmp_path)
    python, source = basil.runtime(tmp_path)
    assert python.name == "python" and source.name == "src"
    (source / "dit.py").unlink()
    assert basil.runtime(tmp_path) is None


def test_start_without_the_runtime_names_the_installer(tmp_path: Path) -> None:
    _checkpoint(tmp_path / "models")
    engine = DirectEngine(lambda: {}, tmp_path)
    with pytest.raises(EngineError, match="install_basil.sh"):
        engine.ensure("rhine-ai/basil-1b")


def test_command_keeps_the_key_off_the_command_line() -> None:
    args = basil.command(Path("/v/bin/python"), Path("/v/src"), Path("/m/basil"), "rhine-ai/basil-1b", 4321, 6)
    assert args[:3] == ["/v/bin/python", "-I", str(basil.SERVER_SCRIPT)]
    assert args[args.index("--port") + 1] == "4321" and args[args.index("--steps") + 1] == str(basil.STEPS)
    assert not any("key" in arg.lower() for arg in args)


def test_delete_removes_the_whole_checkpoint(tmp_path: Path) -> None:
    models = tmp_path / "models"
    folder = _checkpoint(models)
    weights = folder / basil.WEIGHTS
    freed = hub.delete_model(weights, models)
    assert freed >= 4096 and not folder.exists() and not (models / "Rhine-AI").exists() and models.exists()


def test_delete_never_leaves_the_models_folder(tmp_path: Path) -> None:
    models = tmp_path / "models"
    _checkpoint(tmp_path / "elsewhere")
    with pytest.raises(hub.HubError):
        hub.delete_model(tmp_path / "elsewhere" / "Rhine-AI" / "basil-1b" / basil.WEIGHTS, models)
    assert (tmp_path / "elsewhere" / "Rhine-AI" / "basil-1b" / basil.WEIGHTS).exists()


def test_server_splits_reasoning_from_the_answer() -> None:
    assert server.split_reply("2+2", False, True) == ("", "2+2")
    assert server.split_reply("<think>\nadd\n</think>\n\n4", True, True) == ("add", "4")
    # a partial closing tag is held back until it is complete
    assert server.split_reply("<think>\nadd</thi", True, False) == ("add", "")
    assert server.split_reply("<thi", True, False) == ("", "")
    assert server.split_reply("<think>\nadd", True, True) == ("add", "")


def test_server_folds_a_conversation_into_one_turn() -> None:
    assert server.chat_text([{"role": "user", "content": " hi "}]) == "hi"
    folded = server.chat_text([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Q1"}, {"type": "image_url"}]},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "user", "content": "   "},
        "stray",
    ])
    assert folded == "Instructions: Be brief.\n\nUser: Q1\n\nAssistant: A1\n\nUser: Q2"
