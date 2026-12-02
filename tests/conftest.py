"""Shared pytest fixtures for every test module.

`env` (defined in test_backend) is a Flask app wired to a fake model client and a
temporary data dir and workspace; re-exporting it here makes it available to
all test files without each one importing it.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

import pytest

# The task board picks its file when kiwibro is imported, so the default data folder is pointed at a
# throwaway one before that import: no test run writes into the user's own Kiwibro data.
_DEFAULT_DATA = tempfile.mkdtemp(prefix="kiwibro-tests-")
os.environ["KIWIBRO_DATA_DIR"] = _DEFAULT_DATA
atexit.register(shutil.rmtree, _DEFAULT_DATA, ignore_errors=True)

from test_backend import env  # noqa: E402,F401  (re-exported fixture)


@pytest.fixture(autouse=True)
def hermetic_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test scans this machine's model folders or finds a real llama.cpp build.

    Tests that need another app's folders (see test_engine) delete these switches again."""
    monkeypatch.setenv("KIWIBRO_OWN_MODELS_ONLY", "1")
    monkeypatch.setenv("KIWIBRO_OWN_RUNTIME_ONLY", "1")


@pytest.fixture(autouse=True)
def private_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Code that falls back to the default data folder lands in a test folder, never in the user's own."""
    monkeypatch.setenv("KIWIBRO_DATA_DIR", str(tmp_path_factory.mktemp("default-data")))


@pytest.fixture(autouse=True)
def no_search_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test sends a query to a real search engine.

    Kiwibro may run a search the user asked for by itself, so a test message can lead to
    one. Tests that exercise a provider replace these two functions with their own."""
    import requests

    from kiwibro import search

    def offline(*_args, **_kwargs):
        raise requests.ConnectionError("search providers are switched off in tests")

    monkeypatch.setattr(search, "_get", offline)
    monkeypatch.setattr(search, "_post", offline)
    # ...and none opens the pages of a result: the test that covers page reading puts this back.
    from kiwibro import research

    monkeypatch.setattr(research, "read_results", lambda engine, query, results, **_kwargs: results)
    monkeypatch.setattr(research, "THIN_RESULTS", 0)  # nor searches a second time for a thin first answer


@pytest.fixture(autouse=True)
def online_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test probes the network for connectivity: the switch says online unless a test says otherwise.

    Tests that simulate dead providers then fail exactly as before, and a probe never opens a
    real connection during a test."""
    from kiwibro import connectivity

    monkeypatch.setenv(connectivity.ENV_SWITCH, "0")
    connectivity._reset()


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine has no internet for this test (the switch, so nothing is probed)."""
    from kiwibro import connectivity

    monkeypatch.setenv(connectivity.ENV_SWITCH, "1")
    connectivity._reset()
