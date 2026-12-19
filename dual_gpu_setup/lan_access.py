"""Authentication and client network restrictions for a LAN gateway."""

from __future__ import annotations

import base64
import hmac
import ipaddress
import os
from urllib.request import Request


TOKEN_ENV = "DGPU_LAN_TOKEN"
TOKEN_HEADER = "X-DGPU-Gateway-Token"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LanAccess:
    def __init__(self, bind_host: str, networks: list[str] | tuple[str, ...] = (),
                 token: str | None = None):
        value = os.environ.get(TOKEN_ENV, "") if token is None else token
        self.networks = tuple(ipaddress.ip_network(network, strict=True) for network in networks)
        if bind_host not in LOOPBACK_HOSTS and (not self.networks or len(value) < 32):
            raise ValueError(f"LAN access requires {TOKEN_ENV} with at least 32 characters and --lan-allow CIDR.")
        self.token = value.encode("utf-8") if bind_host not in LOOPBACK_HOSTS or networks else b""
        if self.networks and len(self.token) < 32:
            raise ValueError(f"{TOKEN_ENV} must have at least 32 characters.")

    def permits(self, peer: str) -> bool:
        ip = ipaddress.ip_address(peer)
        return ip.is_loopback or any(ip in network for network in self.networks)

    def authenticated(self, authorization: str, separate_token: str) -> bool:
        if separate_token and hmac.compare_digest(separate_token.encode("utf-8"), self.token):
            return True
        scheme, _, credentials = authorization.partition(" ")
        if scheme.lower() == "basic":
            try:
                decoded = base64.b64decode(credentials, validate=True)
            except ValueError:
                return False
            return hmac.compare_digest(decoded, b"dgpu:" + self.token)
        return scheme.lower() == "bearer" and hmac.compare_digest(credentials.encode("utf-8"), self.token)


def gateway_request(url: str, **kwargs) -> Request:
    request = Request(url, **kwargs)
    token = os.environ.get(TOKEN_ENV, "")
    if token:
        request.add_unredirected_header(TOKEN_HEADER, token)
    return request
