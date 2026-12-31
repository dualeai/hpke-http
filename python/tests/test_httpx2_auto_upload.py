"""HTTPX2 uses one protected POST for each shape of the app body."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator

import httpx2
import pytest

from hpke_http import Server
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.exchange import open_request

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
ENDPOINT = "https://api.example.test/protected"
LOGICAL_URL = "https://api.example.test/upload"


@pytest.mark.asyncio
async def test_pinned_key_uses_one_post_for_each_body_shape() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    calls: list[str] = []
    bodies: list[bytes] = []

    async def source() -> AsyncIterator[bytes]:
        yield b"first-"
        yield b"second"

    async def transport(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.method)
        assert request.method == "POST"
        assert request.headers["content-type"] == REQUEST_MEDIA_TYPE
        opened = open_request(server, await request.aread(), PSK)
        bodies.append(opened.body)
        return httpx2.Response(
            200,
            headers={"content-type": RESPONSE_MEDIA_TYPE},
            content=opened.right.protect(200, (), b"ok"),
        )

    try:
        async with (
            HPKEEndpoint(
                ENDPOINT, pinned_key=keys.server_public_key, transport=httpx2.MockTransport(transport)
            ) as endpoint,
            HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
        ):
            assert (await client.post(LOGICAL_URL, content=b"bytes")).content == b"ok"
            assert (await client.post(LOGICAL_URL, content=source())).content == b"ok"
            caller_file = io.BytesIO(b"file-content")
            assert (await client.post(LOGICAL_URL, files={"file": ("one.txt", caller_file)})).content == b"ok"
            assert caller_file.closed is False
        assert calls == ["POST", "POST", "POST"]
        assert bodies[:2] == [b"bytes", b"first-second"]
        assert b'name="file"' in bodies[2]
        assert b"file-content" in bodies[2]
    finally:
        server.close()
