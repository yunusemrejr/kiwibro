"""Checksummed native drafts and speculative launch policy."""

from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest

from kiwibro import engine
from kiwibro.mind.native_generic import describe_pack
from kiwibro.mind.pack import MANIFEST, TRUNK3, Pack, PackError
from kiwibro.mind.service import Mind
from tests.test_mind_native_generic import pack_at
from tests.test_native_pack_mtp import FLAGS as MTP_FLAGS, RUNTIME, build, file_entry
from tests.test_native_pack_mtp import launches, mtp_pack  # noqa: F401

DRAFT = "draft.gguf"
FLAGS = MTP_FLAGS | {"--fit", "--flash-attn", "--spec-draft-p-min"}


def add_draft(pack, **overrides):
    manifest = pack.manifest()
    path = pack.path(DRAFT)
    path.write_bytes(b"draft weights")
    manifest["files"][DRAFT] = file_entry(path)
    manifest["draft"] = {"file": DRAFT, "type": "dflash2", "n_max": 7,
                         "trunk_sha256": manifest["files"][TRUNK3]["sha256"], **overrides}
    if manifest["base"] == "Qwen/Qwen3.5-2B":
        manifest["arch"] = "qwen35"
    pack.path(MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(("kind", "offload", "missing", "trunk", "placement"), [
    ("vulkan", True, set(), ("--gpu-layers", "auto"), ["--spec-draft-ngl", "999"]),
    ("vulkan", True, {"--fit"}, ("--gpu-layers", "999"), ["--spec-draft-ngl", "999"]),
    ("vulkan", False, set(), ("--device", "none"), ["--spec-draft-ngl", "0", "--spec-draft-device", "none"]),
    ("vulkan", False, {"--device"}, ("--gpu-layers", "0"),
     ["--spec-draft-ngl", "0", "--spec-draft-device", "none"]),
    ("cpu", None, set(), None, ["--spec-draft-ngl", "0", "--spec-draft-device", "none"]),
])
def test_verified_qwen35_draft_follows_trunk_placement(tmp_path, kind, offload, missing, trunk, placement):
    pack = pack_at(tmp_path, base="Qwen/Qwen3.5-2B")
    add_draft(pack, p_min=0.0, with_vision=True)
    model = describe_pack(pack).model
    args = build(model, runtime=replace(RUNTIME, kind=kind), flags=FLAGS - missing, offload=offload)
    assert model.arch == "qwen35"
    if trunk:
        assert args[args.index(trunk[0]) + 1] == trunk[1]
    assert args[args.index("--flash-attn") + 1] == "auto"
    assert args[args.index("--mmproj") + 1] == model.projector
    assert args[args.index("--spec-type"):] == [
        "--spec-type", "draft-dflash2", "--spec-draft-model", str(pack.path(DRAFT).resolve()),
        "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0", *placement,
    ]


@pytest.mark.parametrize("draft_type", ["dflash", "dflash2", "dspark", "eagle3", "lilicorr"])
def test_supported_types_and_optional_probability(tmp_path, draft_type):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack, type=draft_type)
    args = build(describe_pack(pack).model, flags=FLAGS)
    assert args[args.index("--spec-type") + 1] == f"draft-{draft_type}"
    assert "--spec-draft-p-min" not in args


@pytest.mark.parametrize(("fields", "reason"), [
    ({"trunk_sha256": "0" * 64}, "exact SHA-256"),
    ({"type": "mtp"}, "type is not supported"),
    ({"type": []}, "type is not supported"),
    ({"n_max": 0}, "n_max"),
    ({"n_max": 17}, "n_max"),
    ({"n_max": True}, "n_max"),
    ({"file": "unlisted.gguf"}, "checksummed GGUF"),
    ({"file": TRUNK3}, "separate GGUF"),
    ({"p_min": float("nan")}, "p_min"),
    ({"p_min": None}, "p_min"),
    ({"with_vision": 1}, "with_vision"),
])
def test_invalid_draft_is_ignored_with_a_reason(tmp_path, fields, reason):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack, **fields)
    model = describe_pack(pack).model
    assert model.pack_draft is None
    status = model.draft_status()
    assert status["active"] is False and reason in status["reason"]
    args = build(model, flags=FLAGS)
    assert args[args.index("--spec-type") + 1] == "ngram-mod"


def test_checked_draft_bytes_cannot_be_changed(tmp_path):
    pack = pack_at(tmp_path)
    add_draft(pack)
    pack.path(DRAFT).write_bytes(b"other weights")
    with pytest.raises(PackError, match="damaged"):
        describe_pack(pack)


def test_checksummed_symlink_works_for_a_staged_pack(tmp_path):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack)
    path = pack.path(DRAFT)
    staged = path.rename(tmp_path / DRAFT)
    path.symlink_to(staged)
    args = build(describe_pack(pack).model, flags=FLAGS)
    assert args[args.index("--spec-draft-model") + 1] == str(path)


def test_retargeted_external_symlink_does_not_reuse_verified_sha256(tmp_path):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack)
    path = pack.path(DRAFT)
    good = path.rename(tmp_path / "good.gguf")
    path.symlink_to(good)
    assert describe_pack(pack).model.pack_draft is not None

    wrong = tmp_path / "wrong.gguf"
    stat = good.stat()
    wrong.write_bytes(b"x" * stat.st_size)
    os.utime(wrong, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    path.unlink()
    path.symlink_to(wrong)
    for candidate in (pack, Pack(tmp_path, subdir="candidate")):
        with pytest.raises(PackError, match=r"damaged .*draft[.]gguf"):
            describe_pack(candidate)


@pytest.mark.parametrize("digest", [None, "0" * 64], ids=["missing", "wrong"])
def test_draft_requires_matching_file_sha256(tmp_path, digest):
    pack = pack_at(tmp_path)
    add_draft(pack)
    assert describe_pack(pack).model.pack_draft is not None
    manifest = pack.manifest()
    entry = manifest["files"][DRAFT]
    if digest is None:
        del entry["sha256"]
    else:
        entry["sha256"] = digest
    pack.path(MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackError, match="damaged"):
        describe_pack(pack)


def test_mtp_keeps_its_behavior_and_rejects_a_competing_draft(mtp_pack):
    before = build(describe_pack(mtp_pack).model)
    add_draft(mtp_pack)
    model = describe_pack(mtp_pack).model
    assert model.pack_draft is None
    assert "both draft and mtp" in model.draft_status()["reason"]
    assert before[before.index("--spec-type") + 1] == "draft-mtp"
    assert build(model) == before


def test_pack_without_draft_or_mtp_keeps_ngram_mod(tmp_path):
    model = describe_pack(pack_at(tmp_path, vision=False)).model
    assert model.draft_status() is None and model.pack_mtp is None
    args = build(model, flags=FLAGS)
    assert args[args.index("--spec-type"):] == ["--spec-type", "ngram-mod"]


def test_swift_manifest_passes_through_tuned_values(tmp_path):
    pack = pack_at(tmp_path, base="Qwen/Qwen3.5-2B", vision=False)
    add_draft(pack, n_max=3, p_min=0.4)
    args = build(describe_pack(pack).model, flags=FLAGS)
    assert args[args.index("--spec-draft-n-max") + 1] == "3"
    assert args[args.index("--spec-draft-p-min") + 1] == "0.4"


@pytest.fixture
def direct(tmp_path, monkeypatch, launches):
    runner = engine.DirectEngine(lambda: {"direct_threads": 6}, tmp_path)
    runner._flags[RUNTIME.path] = FLAGS
    monkeypatch.setattr(runner, "_runtimes", lambda: [RUNTIME])
    monkeypatch.setattr(engine, "gpu_devices", lambda _runtime: ())
    monkeypatch.setattr(runner, "adapters_for", lambda _model: ())
    monkeypatch.setattr(runner, "_write_pid", lambda _server: None)
    monkeypatch.setattr(runner, "_wait_ready", lambda _server: None)
    monkeypatch.setattr(runner, "_kill", lambda _server: None)
    yield runner
    runner.shutdown()


@pytest.mark.parametrize("fields", [{}, {"with_vision": False}])
def test_draft_is_skipped_only_when_projector_would_load(tmp_path, direct, launches, fields):
    pack = pack_at(tmp_path)
    add_draft(pack, **fields)
    model = describe_pack(pack).model
    server = direct._launch(RUNTIME, model, 8192, 1)
    (args,) = launches
    assert "--mmproj" in args and "--spec-type" not in args
    assert server.draft["active"] is False and "vision projector" in server.draft["reason"]
    args = build(model, flags=FLAGS - {"--mmproj"})
    assert "--mmproj" not in args and "draft-dflash2" in args


def test_disabled_speculation_and_missing_flags_skip_the_draft(tmp_path):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack, p_min=0.3)
    model = describe_pack(pack).model
    assert "--spec-type" not in build(model, flags=FLAGS, speculative=False)
    args = build(model, flags=FLAGS - {"--spec-draft-p-min"})
    assert args[args.index("--spec-type") + 1] == "ngram-mod"


@pytest.mark.parametrize("failure", [engine._Crashed, engine.EngineError])
def test_startup_failure_retries_without_speculation(tmp_path, monkeypatch, direct, launches, failure):
    pack = pack_at(tmp_path)
    add_draft(pack, with_vision=True, p_min=0.3)
    model = describe_pack(pack).model
    killed = []
    monkeypatch.setattr(direct, "_kill", killed.append)

    def wait_ready(_server):
        if len(launches) == 1:
            raise failure("draft startup failed")

    monkeypatch.setattr(direct, "_wait_ready", wait_ready)
    server = direct._start(model, 8192, 1)
    first, retry = launches
    assert len(killed) == 1 and "draft-dflash2" in first
    assert not any(arg.startswith("--spec-") for arg in retry) and "--mmproj" in retry
    assert server.draft == {"type": "dflash2", "active": False,
                            "reason": "llama.cpp could not start with the native draft."}


def test_mind_status_reports_unloaded_active_and_invalid_draft(tmp_path, monkeypatch, direct):
    pack = pack_at(tmp_path, vision=False)
    add_draft(pack)
    loaded = SimpleNamespace(server=None, unload=lambda _model: None)
    mind = Mind(tmp_path, helper=lambda: None, helper_stream=None, native_engine=lambda: loaded)
    loaded.loaded = lambda _model: loaded.server
    monkeypatch.setattr(mind, "runtime", lambda: RUNTIME)
    status = mind.describe()
    assert not status["mtp"]
    assert status["draft"] == {"type": "dflash2", "active": False, "reason": "Kiwi Mind is not running."}
    loaded.server = direct._launch(RUNTIME, describe_pack(pack).model, 8192, 1)
    loaded.server.process.pid = -1
    assert mind.describe()["draft"] == {"type": "dflash2", "active": True, "reason": None}
    loaded.server = None
    add_draft(pack, trunk_sha256="0" * 64)
    status = mind.describe()["draft"]
    assert status["active"] is False and "exact SHA-256" in status["reason"]
