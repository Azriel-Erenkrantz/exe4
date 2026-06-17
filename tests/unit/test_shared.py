"""Tests for shared infrastructure: config, gatekeeper, logging, version."""

import pytest

from graphrl.shared.config import (
    clear_config_cache,
    config_dir,
    load_config,
    project_root,
    resolve_path,
)
from graphrl.shared.gatekeeper import ApiGatekeeper
from graphrl.shared.logging_setup import configure_logging, get_logger
from graphrl.shared.version import VERSION_TUPLE, __version__


def test_config_loads_and_resolves():
    assert "version" in load_config("ppo")
    assert resolve_path("data").is_absolute()
    assert config_dir() == project_root() / "config"
    clear_config_cache()


def test_version():
    assert __version__ == "1.0.0"
    assert VERSION_TUPLE == (1, 0, 0)


def test_logging():
    configure_logging()
    assert get_logger("graphrl.test").name == "graphrl.test"


def _gk():
    return ApiGatekeeper("default", sleep=lambda _s: None, clock=lambda: 0.0)


def test_gatekeeper_passes_through():
    assert _gk().call(lambda x: x + 1, 41) == 42


def test_gatekeeper_retries_then_succeeds():
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 2:
            raise RuntimeError("transient")
        return "ok"

    assert _gk().call(flaky) == "ok"
    assert state["n"] == 2


def test_gatekeeper_gives_up():
    def always_fail():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        _gk().call(always_fail)
