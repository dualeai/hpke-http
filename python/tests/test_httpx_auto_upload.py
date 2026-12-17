"""HTTPX uses one v4 request stream for each logical body shape."""

from __future__ import annotations

import io
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from typing import cast

import httpx
import pytest

from hpke_http import Response, Server
from hpke_http.middleware import PinnedKey
from hpke_http.middleware.httpx import DiscoveredEndpoint, HPKEAsyncClient
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.local_keys import record_body
from tests.stream_request import open_stream_request

KEY_ID = b"primary-2026-09"
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
ENDPOINT = "https://api.example.test/protected"
LOGICAL_URL = "https://api.example.test/upload"


@pytest.mark.asyncio
async def test_a_content_chunk_that_is_not_bytes_stops_the_upload() -> None:
    keys = make_local_keys(KEY_ID)

    async def source() -> AsyncGenerator[bytes, None]:
        yield b"first-"
        # bytes(5) would send five zero bytes with no error.
        yield cast("bytes", 5)

    transport = httpx.MockTransport(lambda _request: httpx.Response(500))
    async with (
        HPKEAsyncClient(
            PinnedKey(keys.server_public_key), PSK, PSK_ID, transport=transport, endpoint=ENDPOINT
        ) as client,
        aclosing(source()) as chunks,
    ):
        with pytest.raises(TypeError, match="bytes-like object is required"):
            await client.post(LOGICAL_URL, content=chunks)


@pytest.mark.parametrize(("psk", "psk_id"), [([1] * 40, PSK_ID), (PSK, [1, 2]), (PSK, 3)])
def test_both_key_sources_refuse_a_psk_that_is_not_bytes(psk: object, psk_id: object) -> None:
    keys = make_local_keys(KEY_ID)
    with pytest.raises(TypeError, match="bytes-like object is required"):
        HPKEAsyncClient(PinnedKey(keys.server_public_key), psk, psk_id, endpoint=ENDPOINT)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError, match="bytes-like object is required"):
        HPKEAsyncClient(DiscoveredEndpoint(ENDPOINT, trusted_roots=[keys.root_public_key]), psk, psk_id)  # pyright: ignore[reportArgumentType]


@pytest.mark.asyncio
async def test_pinned_key_uses_one_post_for_each_body_shape() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    calls: list[str] = []
    bodies: list[bytes] = []

    async def source() -> AsyncIterator[bytes]:
        yield b"first-"
        yield b"second"

    async def transport(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        assert request.method == "POST"
        assert request.headers["content-type"] == REQUEST_MEDIA_TYPE
        opened = open_stream_request(server, await request.aread(), PSK)
        bodies.append(opened.request.body)
        return httpx.Response(
            200,
            headers={"content-type": RESPONSE_MEDIA_TYPE},
            content=opened.protect_response(Response(status=200, body=b"ok")),
        )

    try:
        async with HPKEAsyncClient(
            PinnedKey(keys.server_public_key),
            PSK,
            PSK_ID,
            transport=httpx.MockTransport(transport),
            endpoint=ENDPOINT,
        ) as client:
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
async def test_discovery_reads_key_before_one_use_source() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    calls: list[str] = []
    source_reads = 0

    async def source() -> AsyncIterator[bytes]:
        nonlocal source_reads
        source_reads += 1
        yield b"body"

    async def transport(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if request.method == "GET":
            assert source_reads == 0
            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                content=record_body(keys),
            )
        opened = open_stream_request(server, await request.aread(), PSK)
        assert opened.request.body == b"body"
        return httpx.Response(
            200,
            headers={"content-type": RESPONSE_MEDIA_TYPE},
            content=opened.protect_response(Response(status=200, body=b"ok")),
        )

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
        ) as key_source:
            async with HPKEAsyncClient(key_source, PSK, PSK_ID) as client:
                assert (await client.post(LOGICAL_URL, content=source())).content == b"ok"
        assert calls == ["GET", "POST"]
        assert source_reads == 1
    finally:
        server.close()
