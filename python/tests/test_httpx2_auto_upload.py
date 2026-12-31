"""HTTPX2 uses one protected POST for each shape of the app body."""

from __future__ import annotations

import io
import os
from collections.abc import AsyncIterator
from typing import Any, cast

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


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "most"), [(200_000, 1), (1024 * 1024, 10)], ids=["whole", "in parts"])
async def test_the_small_parts_of_a_form_go_out_together(size: int, most: int) -> None:
    # HTTPX2 gives each header and each value of a form alone, and a file in parts of 64 KiB: here more than 40 parts.
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    outer: list[bytes] = []

    class Transport(httpx2.AsyncBaseTransport):
        """Keep the outer parts. MockTransport joins them."""

        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            outer.extend([part async for part in cast("httpx2.AsyncByteStream", request.stream)])
            opened = open_request(server, b"".join(outer), PSK)
            assert opened.body == clear
            return httpx2.Response(
                200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=opened.right.protect(200, (), b"ok")
            )

    options: dict[str, Any] = {
        "headers": {"content-type": "multipart/form-data; boundary=x"},
        "data": {f"field{number}": str(number) for number in range(20)},
        "files": {"file": ("a.bin", os.urandom(size))},
    }
    clear = httpx2.Request("POST", LOGICAL_URL, **options).read()

    async with (
        HPKEEndpoint(ENDPOINT, pinned_key=keys.server_public_key, transport=Transport()) as source,
        HPKEAsyncClient(source, PSK, PSK_ID) as client,
    ):
        options["files"] = {"file": ("a.bin", io.BytesIO(options["files"]["file"][1]))}
        assert (await client.post(LOGICAL_URL, **options)).content == b"ok"
    server.close()
    assert len(outer) <= most
