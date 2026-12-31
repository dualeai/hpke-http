"""Check live reader state across raw byte cuts and late failures."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from hpke_http import (
    Client,
    Header,
    Method,
    ProtocolError,
    RequestHead,
    ResponseHead,
    ResponseReader,
    Server,
    ServerKey,
    StateError,
)
from hpke_http.middleware._exchange import CheckedStream
from hpke_http.testing import make_local_keys
from tests.exchange import open_request

PSK = b"a 32-byte minimum driver credential"
PSK_ID = b"driver-tenant"
SSE = (Header("content-type", "text/event-stream"),)
MAX_EVENT_LEN = 1024


def _response_parts() -> tuple[ResponseReader, bytes, bytes, bytes]:
    keys = make_local_keys()
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID)
    server = Server(keys.server_private_key, keys.key_record)
    wire, reader = client.protect(RequestHead(Method.GET, "api.example.test", "/events"))
    writer, start = open_request(server, wire, PSK).right.begin(200, SSE)
    return reader, start, writer.seal_event(b": ready\n\n"), writer.finish()


@pytest.mark.asyncio
async def test_driver_yields_a_checked_event_then_waits_for_outer_eof() -> None:
    reader, start, first, end = _response_parts()
    waiting_for_eof = asyncio.Event()
    release_eof = asyncio.Event()
    closed = False

    async def chunks() -> AsyncIterator[bytes]:
        for byte in start + first + end:
            yield bytes((byte,))
        waiting_for_eof.set()
        await release_eof.wait()

    async def close_outer() -> None:
        nonlocal closed
        closed = True

    driver = CheckedStream(reader, chunks(), close_outer, MAX_EVENT_LEN)
    try:
        await driver.start()
        assert (driver.reply, driver.mode) == (ResponseHead(200, SSE), "sse")
        iterator = driver.iter_sse()
        assert await anext(iterator) == b": ready\n\n"
        waiting = asyncio.ensure_future(anext(iterator))
        await asyncio.wait_for(waiting_for_eof.wait(), 2)
        assert not waiting.done()
        release_eof.set()
        with pytest.raises(StopAsyncIteration):
            await waiting
        with pytest.raises(StateError):
            await anext(driver.iter_sse())
    finally:
        release_eof.set()
        await driver.aclose()
    assert closed


@pytest.mark.asyncio
async def test_driver_keeps_the_first_event_visible_before_late_bad_tag() -> None:
    reader, start, first, end = _response_parts()
    bad_end = bytearray(end)
    bad_end[-1] ^= 1
    closed = False

    async def chunks() -> AsyncIterator[bytes]:
        yield start + first + bytes(bad_end)

    async def close_outer() -> None:
        nonlocal closed
        closed = True

    driver = CheckedStream(reader, chunks(), close_outer, MAX_EVENT_LEN)
    try:
        await driver.start()
        iterator = driver.iter_sse()
        assert await anext(iterator) == b": ready\n\n"
        with pytest.raises(ProtocolError) as failure:
            await anext(iterator)
        assert failure.value.code == "authentication_failed"
    finally:
        await driver.aclose()
    assert closed
