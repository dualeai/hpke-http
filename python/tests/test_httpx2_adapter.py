"""The HTTPX2 adapter over a transport in memory, with the real server of the library."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx2
import pytest

from hpke_http import (
    Header,
    Server,
    StateError,
    TransportError,
)
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint
from hpke_http.protocol import ResponseReader
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE
from tests.cancelled_call import CancelledCall, Canceller, with_each_canceller
from tests.exchange import open_request
from tests.worker_gate import WorkerGate

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"


@pytest.mark.asyncio
async def test_httpx2_adapter_protects_complete_exchange_without_ambient_headers() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)
    request_name = "Ada" * 1024
    response_id = "item-" + "1" * 1024
    response_body = b'{"id":"' + response_id.encode() + b'"}'

    async def transport(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        assert "x-default" not in request.headers
        assert "x-logical" not in request.headers
        opened = open_request(server, await request.aread(), PSK)
        assert opened.head.path == "/items?limit=2"
        assert json.loads(opened.body) == {"name": request_name}
        assert all(field.name != "accept-encoding" for field in opened.head.headers)
        assert Header("authorization", "Bearer inner-secret") in opened.head.headers
        assert Header("cookie", "session=inner-secret") in opened.head.headers
        assert Header("x-default", "logical-default") in opened.head.headers
        assert Header("x-logical", "yes") in opened.head.headers
        envelope = opened.right.protect(
            status=201,
            headers=(
                Header("content-type", "application/json"),
                Header("content-length", str(len(response_body))),
                Header("set-cookie", "first=1; Path=/"),
                Header("set-cookie", "second=2; Path=/"),
            ),
            body=response_body,
        )
        return httpx2.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=envelope)

    endpoint = HPKEEndpoint(
        "https://api.example.test/protected",
        pinned_key=key_pair.server_public_key,
        transport=httpx2.MockTransport(transport),
    )
    adapter = HPKEAsyncClient(endpoint, PSK, PSK_ID, headers={"x-default": "logical-default"})
    async with endpoint, adapter:
        response = await adapter.post(
            "https://api.example.test/items?limit=2",
            headers={
                "authorization": "Bearer inner-secret",
                "cookie": "session=inner-secret",
                "x-logical": "yes",
            },
            json={"name": request_name},
        )
        assert response.status_code == 201
        assert response.json() == {"id": response_id}
        assert response.headers["content-length"] == str(len(response_body))
        assert response.headers.get_list("set-cookie") == ["first=1; Path=/", "second=2; Path=/"]

    with pytest.raises(StateError):
        await adapter.get("https://api.example.test/after-close")
    server.close()


@pytest.mark.asyncio
async def test_httpx2_a_bad_reply_after_the_upload_closes_its_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = WorkerGate()
    monkeypatch.setattr(ResponseReader, "close", gate.watch("close", ResponseReader.close))
    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx2.MockTransport(lambda _request: httpx2.Response(500)),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):
        with pytest.raises(TransportError):
            await client.post("https://api.example.test/upload", content=b"small")
    assert gate.closed


class _SlowClose(httpx2.AsyncByteStream):
    """A reply that needs time to close, and closes only once.

    The pool of HTTPX2 2.18.2 does the same: if a cancel stops that close, a second one does nothing.
    """

    def __init__(self) -> None:
        self.body = b""
        self.closing = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    async def aclose(self) -> None:
        if not self.closing.is_set():
            self.closing.set()
            await self.release.wait()
            self.closed = True


@with_each_canceller
@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["finite", "live, read to its end", "live, left early"])
async def test_a_cancel_does_not_stop_the_close_of_a_reply(canceller: Canceller, reply: str) -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)
    stream = _SlowClose()

    async def transport(request: httpx2.Request) -> httpx2.Response:
        right = open_request(server, await request.aread(), PSK).right
        if reply == "finite":
            stream.body = right.protect(200, (), b"ok")
        else:
            writer, start = right.begin(200, (Header("content-type", "text/event-stream"),))
            stream.body = start + writer.seal_event(b"data: 1\n\n") + writer.finish()
        return httpx2.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, stream=stream)

    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx2.MockTransport(transport),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):

        async def use() -> None:
            async with client.stream("GET", "https://api.example.test/items") as response:
                if response.mode == "sse":
                    async for _event in response.iter_sse():
                        if reply == "live, left early":
                            break

        call = CancelledCall(use())
        await asyncio.wait_for(stream.closing.wait(), 5)
        await call.cancel(canceller)
        stream.release.set()
        assert await call.was_cancelled()
        assert stream.closed
