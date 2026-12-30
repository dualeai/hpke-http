"""httpx adapter coverage against the native server binding."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import cast

import httpx
import pytest

from hpke_http import (
    Header,
    Limits,
    ProtocolError,
    Server,
    StartReader,
    StateError,
    TransportError,
)
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint
from hpke_http.protocol import RequestWriter, ResponseReader
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE, filter_request_headers, filter_response_headers
from tests.exchange import open_request, refuse
from tests.worker_gate import WorkerGate

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"


@pytest.mark.asyncio
async def test_httpx_adapter_protects_complete_exchange_without_ambient_headers() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)
    request_name = "Ada" * 1024
    response_id = "item-" + "1" * 1024
    response_body = b'{"id":"' + response_id.encode() + b'"}'

    async def transport(request: httpx.Request) -> httpx.Response:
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
        return httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=envelope)

    endpoint = HPKEEndpoint(
        "https://api.example.test/protected",
        pinned_key=key_pair.server_public_key,
        transport=httpx.MockTransport(transport),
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
async def test_httpx_adapter_rejects_ambient_client_state() -> None:
    key_pair = make_local_keys(KEY_ID)
    url, pin = "https://api.example.test/protected", key_pair.server_public_key
    async with HPKEEndpoint(url, pinned_key=pin, trust_env=False) as endpoint:
        assert endpoint._http.trust_env is False  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        async with HPKEAsyncClient(endpoint, PSK, PSK_ID, headers={"x-default": "1"}) as adapter:
            assert adapter._http.trust_env is False  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


def test_transport_filters_are_direction_aware_and_honor_connection_nominations() -> None:
    for name in (
        "connection",
        "expect",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authentication-info",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ):
        fields = ((name, "field-value"), ("x-logical", "yes"))
        assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
        assert filter_response_headers(fields) == (Header("x-logical", "yes"),)

    fields = (("accept-encoding", "12"), ("x-logical", "yes"))
    assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
    assert filter_response_headers(fields) == (Header("accept-encoding", "12"), Header("x-logical", "yes"))

    assert filter_request_headers((("content-length", "12"),)) == (Header("content-length", "12"),)

    for filter_headers in (filter_request_headers, filter_response_headers):
        with pytest.raises(TransportError) as captured:
            filter_headers((("content-encoding", "gzip"),))
        assert captured.value.code == "inner_content_encoding"
        # The engine writes this field itself, and refuses it from an adapter.
        assert filter_headers((("content-encoding", "Identity"), ("x-app", "1"))) == (Header("x-app", "1"),)

    fields = (
        ("Connection", "X-Hop, X-Other"),
        ("X-Hop", "remove-me"),
        ("x-other", "remove-me-too"),
        ("content-length", "12"),
        ("expect", "100-continue"),
        ("set-cookie", "first=1"),
        ("set-cookie", "second=2"),
    )
    assert filter_request_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )
    assert filter_response_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "headers", "expected_code"),
    [
        (503, {"content-type": RESPONSE_MEDIA_TYPE}, "outer_status"),
        (200, {"content-type": "application/octet-stream"}, "outer_content_type"),
        (200, {"content-type": RESPONSE_MEDIA_TYPE, "content-encoding": "gzip"}, "outer_content_encoding"),
    ],
)
async def test_httpx_adapter_rejects_invalid_outer_responses(
    status: int,
    headers: dict[str, str],
    expected_code: str,
) -> None:
    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, content=b"")

    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://gateway.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(transport),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID, target_origin="https://api.example.test") as adapter,
    ):
        with pytest.raises(TransportError) as captured:
            await adapter.get("https://api.example.test/items")
    assert captured.value.code == expected_code


@pytest.mark.asyncio
async def test_httpx_adapter_bounds_unannounced_outer_response_bytes() -> None:
    closed = False
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)

    class OversizedStream(httpx.AsyncByteStream):
        def __init__(self, envelope: bytes) -> None:
            self.envelope = envelope

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self.envelope

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    async def transport(request: httpx.Request) -> httpx.Response:
        opened = open_request(server, await request.aread(), PSK)
        envelope = opened.right.protect(200, (), b"ab")
        response = httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, stream=OversizedStream(envelope))
        assert "content-length" not in response.headers
        return response

    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(transport),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID, limits=Limits(max_body_len=1)) as adapter,
    ):
        with pytest.raises(ProtocolError) as captured:
            await adapter.get("https://api.example.test/items")
    assert captured.value.code == "limit_exceeded"
    assert closed
    server.close()


@pytest.mark.asyncio
async def test_httpx_adapter_maps_response_stream_failure_to_network_error() -> None:
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"partial envelope"
            raise httpx.ReadError("response stream failed")

        async def aclose(self) -> None:
            pass

    async def transport(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, stream=BrokenStream())

    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(transport),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as adapter,
    ):
        with pytest.raises(TransportError) as captured:
            await adapter.get("https://api.example.test/items")
    assert captured.value.code == "network_error"


@pytest.mark.asyncio
async def test_httpx_adapter_enforces_https_and_request_limit() -> None:
    stream_read = False

    async def oversized_stream() -> AsyncIterator[bytes]:
        nonlocal stream_read
        stream_read = True
        yield b"xx"

    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID, limits=Limits(max_request_bytes=1)) as adapter,
    ):
        with pytest.raises(TransportError) as insecure:
            await adapter.get("http://api.example.test/items")
        assert insecure.value.code == "invalid_target"
        with pytest.raises(ProtocolError) as oversized:
            await adapter.post("https://api.example.test/items", content=b"xx")
        assert oversized.value.code == "limit_exceeded"
        with pytest.raises(ProtocolError) as streamed_oversized:
            await adapter.post("https://api.example.test/items", content=oversized_stream())
        assert streamed_oversized.value.code == "limit_exceeded"
        assert stream_read


async def _parts(count: int) -> AsyncIterator[bytes]:
    for _ in range(count):
        yield os.urandom(64 * 1024)


@pytest.mark.asyncio
async def test_httpx_a_bad_reply_after_the_upload_closes_its_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = WorkerGate()
    monkeypatch.setattr(ResponseReader, "close", gate.watch("close", ResponseReader.close))
    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):
        with pytest.raises(TransportError):
            await client.post("https://api.example.test/upload", content=b"small")
    assert gate.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [409, 421, 503])
async def test_httpx_a_refusal_before_the_end_of_an_upload_reaches_the_app(status: int) -> None:
    keys = make_local_keys(KEY_ID)

    class EarlyReply(httpx.AsyncBaseTransport):
        """Answer after the start of the request. MockTransport reads the whole body first."""

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            reader = StartReader()
            async for part in cast(httpx.AsyncByteStream, request.stream):
                _, start = reader.feed(part)
                if start is not None:
                    reply = refuse(server, start, PSK, status)
                    return httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=reply)
            pytest.fail("the upload ended before its start")

    with Server(keys.server_private_key, keys.key_record) as server:
        async with (
            HPKEEndpoint(
                "https://api.example.test/protected", pinned_key=keys.server_public_key, transport=EarlyReply()
            ) as endpoint,
            HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
            asyncio.timeout(5),
        ):
            # This upload does not end in the time of the test.
            response = await client.post("https://api.example.test/upload", content=_parts(1 << 40))
    assert (response.status_code, response.content) == (status, b"")


class _BodyInItsOwnTask(httpx.AsyncBaseTransport):
    """Send the body in its own task, and cancel that task with no wait when the reply ends, as aiohttp does."""

    def __init__(self, reply_now: asyncio.Event) -> None:
        self.reply_now = reply_now

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async def write() -> None:
            async for _part in cast(httpx.AsyncByteStream, request.stream):
                pass

        writer = asyncio.ensure_future(write())
        await self.reply_now.wait()

        class Reply(httpx.AsyncByteStream):
            async def aclose(self) -> None:
                writer.cancel()

        return httpx.Response(413, stream=Reply())


@pytest.mark.asyncio
async def test_httpx_a_transport_that_sends_the_body_in_its_own_task(monkeypatch: pytest.MonkeyPatch) -> None:
    # Like httpx-aiohttp: the request closes the writer when it ends, also while that task waits for a worker push.
    gate = WorkerGate()
    monkeypatch.setattr(RequestWriter, "push", gate.hold(RequestWriter.push))
    monkeypatch.setattr(RequestWriter, "close", gate.watch("close", RequestWriter.close))
    reply_now = asyncio.Event()
    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=_BodyInItsOwnTask(reply_now),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):
        task = asyncio.ensure_future(client.post("https://api.example.test/upload", content=_parts(8)))
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            reply_now.set()
            # The request ends while the push is held.
            ended_before_the_push = bool((await asyncio.wait({task}, timeout=3))[0])
            # The request closed its writer when it ended: the held push can give no bytes.
            closed_at_the_end = all(writer in gate.closed for writer in gate.held)
        finally:
            gate.release.set()
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]
    assert isinstance(outcome, TransportError), repr(outcome)
    assert ended_before_the_push
    assert closed_at_the_end
