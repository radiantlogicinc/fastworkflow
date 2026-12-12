"""The no-network guard of the offline test files (tests/test_parameter_loop.py, tests/test_no_agent_not_run_entries.py,
tests/test_refusal_gaps.py, and every file that imports their ``_offline`` fixture), in one place (bd fix-9lcf).

A guarded connection is REFUSED with ``ConnectionRefusedError`` (an ``OSError``), as a machine with no network refuses
it, never with an ``AssertionError``. That matters for one client: ``huggingface_hub`` asks the Hub whether the sentence
encoder's files are fresh (a HEAD request, ``embedding_head._load_model``) once per process, and falls back to its local
cache only on a connection error. An ``AssertionError`` is not one, so a file run alone (no earlier test had loaded the
encoder) failed every test that reached the head, while a larger run passed. A machine without the encoder in its cache
still fails, loudly: there is nothing to fall back to.

Any other connection stays a test failure, twice over: the guard raises ``AssertionError`` naming the address (as
before), and in case the code under test swallowed it, the guard's teardown fails the test with every address it
refused (``check``). Only connections to the Hugging Face Hub (a host name ending in ``huggingface.co`` or ``hf.co``,
learned from the ``getaddrinfo`` call that resolved it) are refused quietly. Local connections (a Unix socket,
``127.0.0.1``, ``::1``, ``localhost``) go through.
"""
from __future__ import annotations

import socket

import pytest

#: Host names whose connections are refused quietly (the encoder's freshness check, which then reads the cache).
HUB_HOSTS = ("huggingface.co", "hf.co")
_LOCAL = ("127.0.0.1", "::1", "localhost")


def _is_hub(host: str) -> bool:
    host = host.rstrip(".").lower()
    return any(host == hub or host.endswith("." + hub) for hub in HUB_HOSTS)


class NetworkGuard:
    """What the guard refused during one test."""

    def __init__(self, message: str):
        self.message = message
        self.refused: list[str] = []          # connections that are not the Hub's: each one fails the test
        self.hub: list[str] = []              # the Hub's, refused quietly
        self._host_of: dict[str, str] = {}    # resolved address -> the host name that was asked for

    def install(self, monkeypatch) -> "NetworkGuard":
        real_getaddrinfo = socket.getaddrinfo
        real_connect = socket.socket.connect
        guard = self

        def getaddrinfo(host, *args, **kwargs):
            results = real_getaddrinfo(host, *args, **kwargs)
            if isinstance(host, (bytes, str)):
                name = host.decode() if isinstance(host, bytes) else host
                for *_, sockaddr in results:
                    guard._host_of[str(sockaddr[0])] = name
            return results

        def connect(self, address):
            if self.family == socket.AF_UNIX or (isinstance(address, tuple) and str(address[0]) in _LOCAL):
                return real_connect(self, address)
            where = str(address[0]) if isinstance(address, tuple) else str(address)
            host = guard._host_of.get(where, where)
            if _is_hub(host):
                guard.hub.append(host)
                raise ConnectionRefusedError(
                    f"the test guard refused a connection to the Hugging Face Hub ({host}); the local cache is used")
            guard.refused.append(f"{host} {address!r}")
            raise AssertionError(f"{guard.message}: a network connection to {host} {address!r}")

        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", connect)
        return self

    def check(self) -> None:
        """Fail the test when a connection other than the Hub's was attempted, even if the code swallowed the error."""
        if self.refused:
            pytest.fail(f"{self.message}: network connection(s) attempted: {self.refused}", pytrace=False)


def refuse_network(monkeypatch, message: str) -> NetworkGuard:
    """Install the guard for one test; call ``check()`` on the result at teardown."""
    return NetworkGuard(message).install(monkeypatch)
