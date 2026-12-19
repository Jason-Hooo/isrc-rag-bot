"""確認測試無法連線外部服務"""

import socket

import pytest

from tests.fakes import NetworkBlockedError


def test_external_address_is_blocked():
    with socket.socket() as sock, pytest.raises(NetworkBlockedError):
        sock.connect(("192.0.2.1", 443))


def test_external_hostname_is_blocked():
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("example.com", 443), timeout=1)
