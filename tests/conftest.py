"""Every test is offline, including real SDK serialization against a mock transport."""

import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def is_loopback(address):
        return isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}

    def blocked_connect(instance, address):
        if is_loopback(address):
            return original_connect(instance, address)
        raise AssertionError("Network is prohibited in the offline test suite")

    def blocked_connect_ex(instance, address):
        if is_loopback(address):
            return original_connect_ex(instance, address)
        raise AssertionError("Network is prohibited in the offline test suite")

    def blocked_create_connection(*args, **kwargs):
        raise AssertionError("Network is prohibited in the offline test suite")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)


@pytest.fixture
def repo_root():
    from tests.support.resources import REPO_ROOT

    return REPO_ROOT


@pytest.fixture
def fixtures_root():
    from tests.support.resources import FIXTURES_ROOT

    return FIXTURES_ROOT
