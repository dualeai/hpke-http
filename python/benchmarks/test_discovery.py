"""Measure the HTTPX2 adapter with an in-memory transport and no network delay."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import httpx2
import pytest

from hpke_http import Server
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE
from tests.exchange import open_request

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize("mode", ["pin", "discover"])
def test_httpx2_adapter_roundtrip(benchmark: Any, mode: Literal["pin", "discover"]) -> None:
    keys = make_local_keys()
    psk = b"a 32-byte minimum benchmark credential"
    psk_id = b"benchmark-tenant"
    server = Server(keys.server_private_key, keys.key_record)
    record = server.key_record or b""

    async def transport(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(200, headers={"content-type": "application/octet-stream"}, content=record)
        reply = open_request(server, await request.aread(), psk).right.protect(200, body=b"ok")
        return httpx2.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=reply)

    loop = asyncio.new_event_loop()
    url = "https://api.example.test/protected"
    key: dict[str, Any] = (
        {"trusted_roots": [keys.root_public_key]} if mode == "discover" else {"pinned_key": keys.server_public_key}
    )
    source = HPKEEndpoint(url, transport=httpx2.MockTransport(transport), **key)
    client = HPKEAsyncClient(source, psk, psk_id)

    def roundtrip() -> bytes:
        return loop.run_until_complete(client.get("https://api.example.test/items")).content

    try:
        if benchmark(roundtrip) != b"ok":
            raise AssertionError("adapter benchmark returned the wrong body")
    finally:
        loop.run_until_complete(client.aclose())
        loop.run_until_complete(source.aclose())
        loop.close()
        server.close()


def test_httpx2_shared_client_lifecycle(benchmark: Any) -> None:
    """Measure client setup and close when a long-lived source owns the pool."""
    endpoint = "https://api.example.test/protected"
    source = HPKEEndpoint(
        endpoint,
        trusted_roots=[make_local_keys().root_public_key],
        transport=httpx2.MockTransport(lambda _request: httpx2.Response(503)),
    )
    loop = asyncio.new_event_loop()

    def lifecycle() -> None:
        client = HPKEAsyncClient(source, b"a 32-byte minimum benchmark credential", b"benchmark-tenant")
        loop.run_until_complete(client.aclose())

    try:
        benchmark(lifecycle)
    finally:
        loop.run_until_complete(source.aclose())
        loop.close()
