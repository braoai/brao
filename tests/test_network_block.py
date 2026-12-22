"""The network is blocked in unit tests; live tests are opt-in and get sockets back."""

from __future__ import annotations

import asyncio
import json
import socket
import tomllib

import pytest
from pytest_socket import SocketBlockedError

from tests.conftest import REPO_ROOT


@pytest.mark.filterwarnings("ignore:A test tried to use socket")
def test_tcp_connection_is_blocked() -> None:
    with pytest.raises(SocketBlockedError):
        socket.create_connection(("192.0.2.1", 80), timeout=0.1)  # TEST-NET-1, never routed


def test_unix_sockets_stay_available_for_asyncio() -> None:
    left, right = socket.socketpair()
    left.close()
    right.close()
    assert asyncio.run(asyncio.sleep(0, result=42)) == 42


_INNER_TESTS = """
import socket

import pytest
from pytest_socket import SocketBlockedError


def test_regular():
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


@pytest.mark.live
def test_live():
    socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()
"""


@pytest.fixture
def inner_project(pytester: pytest.Pytester) -> pytest.Pytester:
    """A throwaway project with this repo's pytest options and conftest."""
    options = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["pytest"]
    ini = options["ini_options"]
    pytester.makepyprojecttoml(
        "[tool.pytest.ini_options]\n"
        f"addopts = {json.dumps(ini['addopts'])}\n"
        f"markers = {json.dumps(ini['markers'])}\n"
    )
    conftest = (REPO_ROOT / "tests" / "conftest.py").read_text()
    pytester.makeconftest(conftest.replace('pytest_plugins = ["pytester"]', ""))
    pytester.makepyfile(test_inner=_INNER_TESTS)
    return pytester


def test_live_tests_are_deselected_by_default(inner_project: pytest.Pytester) -> None:
    result = inner_project.runpytest_subprocess()
    result.assert_outcomes(passed=1, deselected=1)


def test_live_marker_opts_in_and_gets_sockets(inner_project: pytest.Pytester) -> None:
    result = inner_project.runpytest_subprocess("-m", "live")
    result.assert_outcomes(passed=1, deselected=1)


def test_other_marker_filters_do_not_run_live_tests(inner_project: pytest.Pytester) -> None:
    # Any -m replaces the default `not live` (xfail: a marker --strict-markers knows).
    result = inner_project.runpytest_subprocess("-m", "not xfail")
    result.assert_outcomes(passed=1, skipped=1)
