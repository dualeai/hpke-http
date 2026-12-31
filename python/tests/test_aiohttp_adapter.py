"""aiohttp adapter coverage through a real ephemeral TLS transport."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import io
import os
import ssl
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Self, cast

import aiohttp
import pytest
import trustme
from aiohttp import web
from starlette.datastructures import UploadFile
from starlette.requests import Request as StarletteRequest
from starlette.types import Receive, Scope, Send
from yarl import URL

from hpke_http import (
    Header,
    ProtocolError,
    RequestStart,
    Server,
    StartReader,
    StateError,
    TransportError,
)
from hpke_http.middleware import aiohttp as aiohttp_adapter
from hpke_http.middleware.aiohttp import HPKEClientSession, HPKEEndpoint, HPKEResponse
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.protocol import RequestWriter
from hpke_http.testing import LocalKeys, make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.cancelled_call import SlowEnd
from tests.exchange import open_request
from tests.local_keys import UNUSED_ROOT
from tests.test_live_sse import live_host
from tests.worker_gate import WorkerGate

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"

_Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


@asynccontextmanager
async def _https_endpoint(
    handler: _Handler, *, connections: int = 100
) -> AsyncGenerator[tuple[URL, aiohttp.TCPConnector], None]:
    """Serve one aiohttp handler over a trusted ephemeral TLS connection."""
    authority = trustme.CA()
    certificate = authority.issue_cert("127.0.0.1", "localhost")
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    certificate.configure_cert(server_tls)  # pyright: ignore[reportUnknownMemberType]
    client_tls = ssl.create_default_context()
    authority.configure_trust(client_tls)  # pyright: ignore[reportUnknownMemberType]

    application = web.Application()
    application.router.add_post("/protected", handler)
    application.router.add_get("/protected", handler)
    # By default, the server can wait 10 seconds at its stop for the rest of an upload that it refused.
    runner = web.AppRunner(application, shutdown_timeout=0.1)
    await runner.setup()
    connector: aiohttp.TCPConnector | None = None
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_tls)
        await site.start()
        address = cast(tuple[str, int], runner.addresses[0])
        endpoint = URL.build(scheme="https", host="127.0.0.1", port=address[1], path="/protected")
        connector = aiohttp.TCPConnector(ssl=client_tls, limit=connections)
        yield endpoint, connector
    finally:
        if connector is not None and not connector.closed:
            await connector.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_aiohttp_adapter_protects_buffered_json_exchange() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)
    request_name = "Ada" * 1024
    request_body = b'{"name":"' + request_name.encode() + b'"}'
    response_value = "yes" * 1024
    response_body = b'{"ok":"' + response_value.encode() + b'"}'

    async def transport(request: web.Request) -> web.Response:
        assert request.method == "POST"
        assert request.headers["accept"] == RESPONSE_MEDIA_TYPE
        assert request.headers["accept-encoding"] == "identity"
        assert request.headers["cache-control"] == "no-store"
        assert request.headers["content-type"] == REQUEST_MEDIA_TYPE
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        outer_envelope = await request.read()
        opened = open_request(server, outer_envelope, PSK)
        assert opened.head.path == "/items"
        assert opened.body == request_body
        assert Header("content-type", "application/json") in opened.head.headers
        envelope = opened.right.protect(
            status=200,
            headers=(
                Header("content-type", "application/json; charset=utf-8"),
                Header("content-length", str(len(response_body))),
                Header("set-cookie", "first=1; Path=/"),
                Header("set-cookie", "second=2; Path=/"),
            ),
            body=response_body,
        )
        return web.Response(body=envelope, headers={"content-type": RESPONSE_MEDIA_TYPE})

    try:
        async with (
            _https_endpoint(transport) as (endpoint, connector),
            HPKEEndpoint(str(endpoint), pinned_key=key_pair.server_public_key, connector=connector) as source,
        ):
            session = HPKEClientSession(source, PSK, PSK_ID, target_origin="https://api.example.test")
            async with session:
                async with session.post("https://api.example.test/items", json={"name": request_name}) as response:
                    assert response.status == 200
                    assert await response.json() == {"ok": response_value}
                    # The writer drops it for a body that it compresses.
                    assert "content-length" not in response.headers
                    assert response.headers.getall("set-cookie") == ["first=1; Path=/", "second=2; Path=/"]
            assert session.closed
            with pytest.raises(StateError):
                await session.get("https://api.example.test/after-close")
    finally:
        server.close()


@pytest.mark.asyncio
async def test_aiohttp_file_form_over_8_mib_over_tls(tmp_path: Path) -> None:
    keys = make_local_keys(KEY_ID)
    source_path = tmp_path / "form-upload.bin"
    expected_hash = hashlib.sha256()
    with source_path.open("wb") as output:
        for _ in range(9):
            chunk = os.urandom(1024 * 1024)
            expected_hash.update(chunk)
            output.write(chunk)
    seen: list[tuple[str, str, int, bytes]] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["path"] == "/upload"
        request = StarletteRequest(scope, receive)
        async with request.form(max_files=1, max_fields=1) as form:
            upload = form["file"]
            assert isinstance(upload, UploadFile)
            assert upload.filename is not None
            digest = hashlib.sha256()
            size = 0
            while chunk := await upload.read(64 * 1024):
                size += len(chunk)
                digest.update(chunk)
            seen.append((cast(str, form["note"]), upload.filename, size, digest.digest()))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        lambda _id, _scope: PSK,
        lambda _id, _deadline, _scope: True,
        transport_path="/protected",
        expected_authority="api.example.test",
    )
    async with live_host(middleware, tmp_path) as (url, tls):
        connector = aiohttp.TCPConnector(ssl=tls)
        async with (
            HPKEEndpoint(url, pinned_key=keys.server_public_key, connector=connector) as endpoint,
            HPKEClientSession(endpoint, PSK, PSK_ID, target_origin="https://api.example.test") as session,
        ):
            form = aiohttp.FormData()
            form.add_field("note", "one")
            with source_path.open("rb") as source:
                form.add_field("file", source, filename="form-upload.bin")
                async with session.post("https://api.example.test/upload", data=form) as response:
                    assert await response.read() == b"ok"
    assert seen == [("one", "form-upload.bin", 9 * 1024 * 1024, expected_hash.digest())]


@pytest.mark.asyncio
async def test_aiohttp_pinned_form_and_async_data_use_one_post() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    bodies: list[bytes] = []
    methods: list[str] = []

    async def source() -> AsyncIterator[bytes]:
        yield b"raw-"
        yield b"body"

    async def transport(request: web.Request) -> web.Response:
        methods.append(request.method)
        assert request.method == "POST"
        assert request.headers["content-type"] == REQUEST_MEDIA_TYPE
        opened = open_request(server, await request.read(), PSK)
        bodies.append(opened.body)
        return web.Response(
            body=opened.right.protect(200, (), b"ok"),
            headers={"content-type": RESPONSE_MEDIA_TYPE},
        )

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            async with (
                HPKEEndpoint(str(endpoint), pinned_key=keys.server_public_key, connector=connector) as keys_at,
                HPKEClientSession(keys_at, PSK, PSK_ID, target_origin="https://api.example.test") as session,
            ):
                form = aiohttp.FormData()
                form.add_field("upload", io.BytesIO(b"file-content"), filename="one.bin")
                async with session.post("https://api.example.test/upload", data=form) as response:
                    assert await response.read() == b"ok"
                async with session.post("https://api.example.test/upload", data=source()) as response:
                    assert await response.read() == b"ok"
        assert methods == ["POST", "POST"]
        assert b'filename="one.bin"' in bodies[0]
        assert b"file-content" in bodies[0]
        assert bodies[1] == b"raw-body"
    finally:
        server.close()


@pytest.mark.asyncio
async def test_each_buffered_body_has_its_bytes_and_its_content_type() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    seen: list[tuple[bytes, list[str]]] = []

    async def transport(request: web.Request) -> web.Response:
        opened = open_request(server, await request.read(), PSK)
        types = [field.value for field in opened.head.headers if field.name == "content-type"]
        seen.append((opened.body, types))
        return web.Response(
            body=opened.right.protect(200, (), b"ok"),
            headers={"content-type": RESPONSE_MEDIA_TYPE},
        )

    url = "https://api.example.test/items"
    try:
        async with (
            _https_endpoint(transport) as (endpoint, connector),
            HPKEEndpoint(str(endpoint), pinned_key=keys.server_public_key, connector=connector) as keys_at,
            HPKEClientSession(keys_at, PSK, PSK_ID, target_origin="https://api.example.test") as session,
        ):
            for data in (None, b"raw", bytearray(b"raw"), "\u00e9", {"a": "1 2", "b": ["x", "y"]}):
                await session.post(url, data=data)
            await session.post(url, json={"a": 1})
            await session.post(url, data="text", headers={"Content-Type": "text/csv"})
            with pytest.raises(TypeError, match="data must be"):
                await session.post(url, data=5)
            with pytest.raises(ValueError, match="mutually exclusive"):
                await session.post(url, data=b"raw", json=1)
    finally:
        server.close()
    assert seen == [
        (b"", []),
        (b"raw", []),
        (b"raw", []),
        (b"\xc3\xa9", ["text/plain; charset=utf-8"]),
        (b"a=1+2&b=x&b=y", ["application/x-www-form-urlencoded"]),
        (b'{"a":1}', ["application/json"]),
        (b"text", ["text/csv"]),
    ]


@pytest.mark.asyncio
async def test_a_form_chunk_that_is_not_bytes_stops_the_upload() -> None:
    keys = make_local_keys(KEY_ID)

    async def source() -> AsyncIterator[bytes]:
        yield b"first-"
        # bytes(5) would send five zero bytes with no error.
        yield cast("bytes", 5)

    async def transport(request: web.Request) -> web.Response:
        await request.read()
        return web.Response(status=500)

    async with _https_endpoint(transport) as (endpoint, connector):
        async with (
            HPKEEndpoint(str(endpoint), pinned_key=keys.server_public_key, connector=connector) as keys_at,
            HPKEClientSession(keys_at, PSK, PSK_ID, target_origin="https://api.example.test") as session,
        ):
            form = aiohttp.FormData()
            form.add_field("upload", source(), filename="one.bin", content_type="application/octet-stream")
            # A complete upload would give outer_status for the reply 500.
            with pytest.raises(TypeError, match="bytes-like object is required"):
                await session.post("https://api.example.test/upload", data=form)


@pytest.mark.asyncio
async def test_buffered_aiohttp_response_accessors() -> None:
    response = HPKEResponse(
        status=404,
        headers=(("content-type", "application/json; charset=utf-8"),),
        body=b'{"detail":"missing"}',
        url=URL("https://api.example.test/missing"),
        method="GET",
    )
    assert not response.ok
    assert response.closed
    assert response.content_type == "application/json"
    assert response.reason == "Not Found"
    assert await response.read() == b'{"detail":"missing"}'
    assert await response.text() == '{"detail":"missing"}'
    assert await response.json() == {"detail": "missing"}
    with pytest.raises(aiohttp.ClientResponseError, match="Not Found"):
        response.raise_for_status()
    async with response as entered:
        assert entered is response
    response.release()
    response.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content_type", "expected"),
    [
        ("text/plain", "\u00e9"),
        ("text/plain; charset=latin-1", "\u00c3\u00a9"),
        ('text/plain; Charset="latin-1"', "\u00c3\u00a9"),
        # The charset is in the value of another parameter.
        ('text/plain; note="a;charset=latin-1"', "\u00e9"),
    ],
)
async def test_text_uses_the_declared_charset(content_type: str, expected: str) -> None:
    response = HPKEResponse(
        status=200,
        headers=(("content-type", content_type),),
        body=b"\xc3\xa9",
        url=URL("https://api.example.test/text"),
        method="GET",
    )
    assert await response.text() == expected
    assert await response.text(encoding="utf-8") == "\u00e9"


@pytest.mark.asyncio
async def test_aiohttp_json_accepts_structured_suffix_but_not_substring_match() -> None:
    problem = HPKEResponse(
        status=400,
        headers=(("content-type", "application/problem+json"),),
        body=b'{"detail":"bad"}',
        url=URL("https://api.example.test/problem"),
        method="GET",
    )
    assert await problem.json() == {"detail": "bad"}

    not_json = HPKEResponse(
        status=200,
        headers=(("content-type", "application/json-seq"),),
        body=b"{}",
        url=URL("https://api.example.test/not-json"),
        method="GET",
    )
    with pytest.raises(aiohttp.ContentTypeError, match="unexpected content type"):
        await not_json.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["cancel", "timeout"])
async def test_aiohttp_request_end_closes_the_writer_during_a_worker_push(
    trigger: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # aiohttp writes the body in its own task, and cancels that task with no wait when the request ends early. The
    # request closes the writer at once, also while that task waits for a worker push: that push then gives no bytes.
    gate = WorkerGate()
    monkeypatch.setattr(RequestWriter, "push", gate.hold(RequestWriter.push))
    monkeypatch.setattr(RequestWriter, "close", gate.watch("close", RequestWriter.close))

    async def handler(request: web.Request) -> web.StreamResponse:
        while await request.content.read(256 * 1024):
            pass
        return web.Response(status=500)

    key_pair = make_local_keys(KEY_ID)
    async with (
        _https_endpoint(handler) as (endpoint, connector),
        HPKEEndpoint(str(endpoint), pinned_key=key_pair.server_public_key, connector=connector) as source,
        HPKEClientSession(source, PSK, PSK_ID, target_origin="https://api.example.test") as session,
    ):

        async def upload() -> object:
            # aiohttp's timer starts with the request: give the TLS connect and the first push time to come.
            timeout = aiohttp.ClientTimeout(total=1.0) if trigger == "timeout" else None
            # Each push of a 64 KiB part goes to a worker thread.
            return await session.post("https://api.example.test/upload", data=_parts(64), timeout=timeout)

        task = asyncio.ensure_future(upload())
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            if trigger == "cancel":
                task.cancel()
            # The caller gets its error at the cancel or the deadline, not after the held push.
            ended_before_the_push = bool((await asyncio.wait({task}, timeout=3))[0])
            # The request closed its writer when it ended: the held push can give no bytes.
            closed_at_the_end = all(writer in gate.closed for writer in gate.held)
        finally:
            gate.release.set()
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]
    assert isinstance(outcome, asyncio.CancelledError if trigger == "cancel" else TransportError), repr(outcome)
    assert ended_before_the_push
    assert closed_at_the_end


async def _parts(count: int) -> AsyncIterator[bytes]:
    for _ in range(count):
        yield os.urandom(64 * 1024)


async def _read_start(request: web.Request) -> RequestStart:
    """Read no more of the upload than its first parts."""
    reader = StartReader()
    while part := await request.content.readany():
        _, start = reader.feed(part)
        if start is not None:
            return start
    # A short request is one last chunk, and only the end of the body ends that chunk.
    return reader.finish()


def _refuse_early(server: Server, after: asyncio.Event | None = None) -> _Handler:
    """Refuse each request during its upload, and not before ``after``."""

    async def handler(request: web.Request) -> web.StreamResponse:
        start = await _read_start(request)
        if after is not None:
            await after.wait()
        reply = server.authenticate(start, PSK).refuse(503)
        return web.Response(body=reply, headers={"content-type": RESPONSE_MEDIA_TYPE})

    return handler


@pytest.mark.asyncio
async def test_a_refusal_ends_an_upload_that_has_no_end() -> None:
    # aiohttp reads the reply during the upload. HTTPX2 sends the whole body first.
    keys = make_local_keys(KEY_ID)
    with Server(keys.server_private_key, keys.key_record) as server:
        async with (
            _https_endpoint(_refuse_early(server)) as (endpoint, connector),
            HPKEEndpoint(str(endpoint), pinned_key=keys.server_public_key, connector=connector) as source,
            HPKEClientSession(source, PSK, PSK_ID, target_origin="https://api.example.test") as session,
            asyncio.timeout(5),
        ):
            # This upload does not end in the time of the test.
            response = await session.post("https://api.example.test/upload", data=_parts(1 << 40))
            assert (response.status, await response.read()) == (503, b"")


UPLOAD_URL = "https://api.example.test/upload"
each_kind = pytest.mark.parametrize("kind", ["iterable", "form"])


def _upload(kind: str, work: SlowEnd) -> object:
    """Give ``data`` whose source sends one part, and then needs time to end after a cancel."""

    async def source() -> AsyncIterator[bytes]:
        yield os.urandom(64 * 1024)
        await work.wait()

    if kind == "iterable":
        return source()
    form = aiohttp.FormData()
    form.add_field("upload", source(), filename="one.bin", content_type="application/octet-stream")
    return form


@asynccontextmanager
async def _connected(
    handler: _Handler, keys: LocalKeys, *, connections: int = 100
) -> AsyncGenerator[tuple[HPKEEndpoint, HPKEClientSession], None]:
    async with (
        _https_endpoint(handler, connections=connections) as (url, connector),
        HPKEEndpoint(str(url), pinned_key=keys.server_public_key, connector=connector) as endpoint,
        HPKEClientSession(endpoint, PSK, PSK_ID, target_origin="https://api.example.test") as session,
        asyncio.timeout(5),
    ):
        yield endpoint, session


async def _loop_turns(count: int = 10) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@each_kind
@pytest.mark.parametrize("owner", ["reply", "session", "endpoint"])
async def test_a_close_after_a_refusal_lets_the_source_clean_up(kind: str, owner: str) -> None:
    # aiohttp cancels its upload task at the end of an early reply. A second cancel, from the close, would stop the
    # cleanup of an iterable. A form is read in a task of its own, and the close must not stop that task either.
    keys, work = make_local_keys(KEY_ID), SlowEnd()
    closing: asyncio.Task[None] | None = None
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=work.started), keys) as (endpoint, session):
            async with session.stream("POST", UPLOAD_URL, data=_upload(kind, work)) as reply:
                assert reply.status == 503
                await work.cancelled.wait()
                if owner != "reply":
                    closing = asyncio.create_task((session if owner == "session" else endpoint).close())
                    await _loop_turns()
            await _loop_turns()
            work.release.set()
            if closing is not None:
                await closing
            await _loop_turns()
            assert work.cleaned_up


def _early_events(server: Server, after: asyncio.Event) -> _Handler:
    """Send a whole event stream during the upload."""

    async def handler(request: web.Request) -> web.StreamResponse:
        start = await _read_start(request)
        await after.wait()
        right = server.authenticate(start, PSK).admit(accepted=True).right
        writer, first = right.begin(200, (Header("content-type", "text/event-stream"),))
        body = first + writer.seal_event(b"data: one\n\n") + writer.seal_event(b"data: two\n\n") + writer.finish()
        return web.Response(body=body, headers={"content-type": RESPONSE_MEDIA_TYPE})

    return handler


@pytest.mark.asyncio
async def test_events_that_end_before_the_upload_let_the_source_clean_up() -> None:
    keys, work = make_local_keys(KEY_ID), SlowEnd()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_early_events(server, after=work.started), keys) as (_, session):
            upload = _upload("iterable", work)
            async with session.stream("POST", UPLOAD_URL, data=upload) as reply:
                assert [event async for event in reply.iter_sse()] == [b"data: one\n\n", b"data: two\n\n"]
                await work.cancelled.wait()
            await _loop_turns()
            work.release.set()
            await _loop_turns()
            assert work.cleaned_up


@pytest.mark.asyncio
async def test_a_reply_that_nobody_read_fails_after_a_close_of_the_endpoint() -> None:
    # The whole reply is here, so aiohttp closed it, and the client still holds its events.
    keys, work = make_local_keys(KEY_ID), SlowEnd()
    work.release.set()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_early_events(server, after=work.started), keys) as (endpoint, session):
            async with session.stream("POST", UPLOAD_URL, data=_upload("iterable", work)) as reply:
                await work.cancelled.wait()
                await endpoint.close()
                with pytest.raises(TransportError) as raised:
                    _ = [event async for event in reply.iter_sse()]
                assert raised.value.code == "network_error"


@pytest.mark.asyncio
@each_kind
@pytest.mark.parametrize("end", ["refusal", "cancel"])
async def test_a_close_of_the_endpoint_waits_for_the_source(kind: str, end: str) -> None:
    # A program often ends just after the close, and asyncio.run() then cancels each task that still runs.
    keys, work, never = make_local_keys(KEY_ID), SlowEnd(), asyncio.Event()
    with Server(keys.server_private_key, keys.key_record) as server:
        handler = _refuse_early(server, after=work.started if end == "refusal" else never)
        async with _connected(handler, keys) as (endpoint, session):
            call = asyncio.create_task(session.post(UPLOAD_URL, data=_upload(kind, work)))
            await work.started.wait()
            if end == "cancel":
                call.cancel()
            await asyncio.wait({call})
            await work.cancelled.wait()
            closing = asyncio.create_task(endpoint.close())
            await _loop_turns(200)
            waited = not closing.done()
            work.release.set()
            await closing
            cleaned_up = work.cleaned_up
            never.set()
            assert (waited, cleaned_up) == (True, True)


@pytest.mark.asyncio
async def test_sources_can_close_their_own_endpoint() -> None:
    # Such a close must wait neither for its own source nor for the other one, which waits for it.
    keys, answer = make_local_keys(KEY_ID), asyncio.Event()
    # The two sources and this test.
    started, closed = asyncio.Barrier(3), asyncio.Barrier(3)
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=answer), keys) as (endpoint, session):

            async def source() -> AsyncIterator[bytes]:
                try:
                    yield os.urandom(1024)
                    await started.wait()
                    await asyncio.Event().wait()
                finally:
                    await endpoint.close()
                    await closed.wait()

            calls = [asyncio.create_task(session.post(UPLOAD_URL, data=source())) for _ in range(2)]
            await started.wait()
            answer.set()
            await asyncio.wait_for(closed.wait(), 2)
            await asyncio.wait(calls)


@pytest.mark.asyncio
async def test_a_source_of_a_nested_call_can_close_the_outer_endpoint() -> None:
    keys = make_local_keys(KEY_ID)
    started, closed, never = asyncio.Event(), asyncio.Event(), asyncio.Event()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with (
            _connected(_refuse_early(server, after=never), keys) as (outer_endpoint, outer_session),
            _connected(_refuse_early(server, after=closed), keys) as (_, inner_session),
        ):

            async def inner() -> AsyncIterator[bytes]:
                yield os.urandom(1024)
                await outer_endpoint.close()
                closed.set()

            async def outer() -> AsyncIterator[bytes]:
                try:
                    yield os.urandom(1024)
                    started.set()
                    await never.wait()
                finally:
                    await inner_session.post(UPLOAD_URL, data=inner())

            call = asyncio.create_task(outer_session.post(UPLOAD_URL, data=outer()))
            await started.wait()
            call.cancel()
            await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.asyncio
async def test_an_endpoint_does_not_share_its_connector() -> None:
    # A close of the endpoint must end the calls in flight, and only a close of the connector does.
    pin = make_local_keys(KEY_ID).server_public_key
    async with aiohttp.TCPConnector() as connector:
        with pytest.raises(ValueError, match="connector_owner"):
            HPKEEndpoint("https://api.example.test/p", pinned_key=pin, connector=connector, connector_owner=False)


@pytest.mark.asyncio
async def test_a_refused_upload_frees_its_connection_before_its_cleanup_ends() -> None:
    keys, work = make_local_keys(KEY_ID), SlowEnd()
    with Server(keys.server_private_key, keys.key_record) as server:
        handler = _refuse_early(server, after=work.started)
        async with _connected(handler, keys, connections=1) as (_, session):
            upload = _upload("iterable", work)
            assert (await session.post(UPLOAD_URL, data=upload)).status == 503
            next_call = session.post(UPLOAD_URL, data=b"next")
            assert (await asyncio.wait_for(next_call, 2)).status == 503
            assert not work.cleaned_up
            work.release.set()


@pytest.mark.asyncio
async def test_a_close_of_the_endpoint_does_not_wait_without_end(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hpke_http.middleware.aiohttp._CLEANUP_TIMEOUT_S", 0.05)
    keys, work = make_local_keys(KEY_ID), SlowEnd()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=work.started), keys) as (endpoint, session):
            upload = _upload("iterable", work)
            assert (await session.post(UPLOAD_URL, data=upload)).status == 503
            try:
                await asyncio.wait_for(endpoint.close(), 2)
                # The limit ends the wait only, and not the cleanup.
                assert not work.cleaned_up
            finally:
                work.release.set()
            await _loop_turns()
            assert work.cleaned_up


class _Flood:
    """A source with no end, which waits at a ``yield`` when the network is full. No cancel can reach it there."""

    def __init__(self) -> None:
        self.sent = 0
        self.ended = asyncio.Event()
        self.owner: HPKEEndpoint | None = None
        self.error: Exception | None = None

    async def __aiter__(self) -> AsyncGenerator[bytes, None]:
        try:
            while True:
                yield os.urandom(256 * 1024)  # Bytes that zstd cannot make smaller.
                self.sent += 1
        finally:
            await _loop_turns(50)
            if self.owner is not None:
                await self.owner.close()
            self.ended.set()
            if self.error is not None:
                raise self.error

    async def fill_the_network(self, then: asyncio.Event | None = None) -> None:
        """Wait until the network took parts and takes no more, and set ``then``."""
        before = 0
        while not self.sent or self.sent != before:
            before = self.sent
            await asyncio.sleep(0.1)
        if then is not None:
            then.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("own_generator", [True, False])
@pytest.mark.parametrize("end", ["refusal", "cancel", "timeout"])
async def test_a_source_cleans_up_after_an_end_on_a_full_network(end: str, own_generator: bool) -> None:  # noqa: FBT001
    keys, flood, answer = make_local_keys(KEY_ID), _Flood(), asyncio.Event()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=answer), keys) as (endpoint, session):
            timeout = aiohttp.ClientTimeout(total=1) if end == "timeout" else None
            data = aiter(flood) if own_generator else flood
            call = asyncio.create_task(session.post(UPLOAD_URL, data=data, timeout=timeout))
            await flood.fill_the_network(then=answer if end == "refusal" else None)
            if end == "cancel":
                call.cancel()
            await asyncio.wait({call})
            await endpoint.close()
            cleaned_up = flood.ended.is_set()
            answer.set()
            assert cleaned_up
            if end == "refusal":
                assert call.result().status == 503
            elif end == "cancel":
                assert call.cancelled()
            else:
                assert isinstance(call.exception(), TransportError)


@pytest.mark.asyncio
async def test_a_source_on_a_full_network_can_close_its_own_endpoint() -> None:
    keys, flood, answer = make_local_keys(KEY_ID), _Flood(), asyncio.Event()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=answer), keys) as (endpoint, session):
            flood.owner = endpoint
            call = asyncio.create_task(session.post(UPLOAD_URL, data=flood))
            await flood.fill_the_network(then=answer)
            assert (await call).status == 503
            await asyncio.wait_for(flood.ended.wait(), 2)


@pytest.mark.asyncio
async def test_a_source_that_fails_in_its_cleanup_does_not_hold_the_close() -> None:
    keys, flood, answer = make_local_keys(KEY_ID), _Flood(), asyncio.Event()
    flood.error = ValueError("the cleanup failed")
    logged: list[object] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: logged.append(context.get("exception")))
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=answer), keys) as (endpoint, session):
            call = asyncio.create_task(session.post(UPLOAD_URL, data=flood))
            await flood.fill_the_network(then=answer)
            assert (await call).status == 503
            await asyncio.wait_for(endpoint.close(), 2)
            assert flood.ended.is_set()
    gc.collect()  # asyncio logs the error of a task when it frees the task.
    assert logged == [flood.error]


class _Reader:
    """An async iterator that is not a generator, such as an open file: the caller can use it after the call."""

    def __init__(self) -> None:
        self.closed = False

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> bytes:
        return os.urandom(1024)

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_the_client_does_not_close_a_reader_of_the_caller() -> None:
    keys, reader = make_local_keys(KEY_ID), _Reader()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server), keys) as (endpoint, session):
            assert (await session.post(UPLOAD_URL, data=reader)).status == 503
            await endpoint.close()
            assert not reader.closed


@pytest.mark.asyncio
async def test_a_close_of_the_endpoint_ends_the_upload_of_an_open_reply() -> None:
    keys, flood, answer = make_local_keys(KEY_ID), _Flood(), asyncio.Event()
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_early_events(server, after=answer), keys) as (endpoint, session):
            filling = asyncio.create_task(flood.fill_the_network(then=answer))
            async with session.stream("POST", UPLOAD_URL, data=flood) as reply:
                await filling
                assert reply.status == 200
                await endpoint.close()
                assert flood.ended.is_set()


@pytest.mark.asyncio
async def test_two_closes_in_one_loop_turn_close_the_body_one_time() -> None:
    # The ends of nested ``async with`` blocks run with no loop turn between them.
    keys, flood, answer = make_local_keys(KEY_ID), _Flood(), asyncio.Event()
    logged: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: logged.append(context))
    with Server(keys.server_private_key, keys.key_record) as server:
        async with _connected(_refuse_early(server, after=answer), keys) as (endpoint, session):
            filling = asyncio.create_task(flood.fill_the_network(then=answer))
            async with session.stream("POST", UPLOAD_URL, data=flood) as reply:
                assert reply.status == 503
                await filling
            await endpoint.close()
            assert flood.ended.is_set()
    gc.collect()  # asyncio logs the error of a task when it frees the task.
    assert logged == []


@pytest.mark.asyncio
async def test_a_refused_request_leaves_the_form_and_its_file_untouched(tmp_path: Path) -> None:
    # aiohttp can build a form only once, and the build reads its files. A refused request must not do either.
    keys = make_local_keys()
    endpoint = HPKEEndpoint("https://127.0.0.1:1/protected", pinned_key=keys.server_public_key)
    session = HPKEClientSession(endpoint, PSK, PSK_ID)
    path = tmp_path / "upload.txt"
    path.write_bytes(b"file body")
    try:
        with path.open("rb") as upload:
            form = aiohttp.FormData()
            form.add_field("file", upload, filename="upload.txt")
            with pytest.raises(TransportError) as wrong_origin:
                await session.post("https://other.example/x", data=form)
            assert wrong_origin.value.code == "invalid_target"
            assert not upload.closed
            other = aiohttp.FormData()
            other.add_field("name", "value")
            with pytest.raises(ProtocolError) as wrong_method:
                await session.request("TRACE", "https://127.0.0.1:1/x", data=other)
            assert wrong_method.value.code == "unsupported_method"
            # The key GET fails before any POST, so the same form can go in a second call.
            async with HPKEEndpoint("https://127.0.0.1:1/protected", trusted_roots=[UNUSED_ROOT]) as no_key:
                with pytest.raises(TransportError) as failed_get:
                    await HPKEClientSession(no_key, PSK, PSK_ID).post("https://127.0.0.1:1/x", data=form)
                assert failed_get.value.code == "discovery_network"
            assert not upload.closed
            # A form that was built raises on a second build.
            form()
            other()
    finally:
        await session.close()
        await endpoint.close()


async def test_the_small_parts_of_a_form_go_out_together() -> None:
    # aiohttp writes each boundary, header and value of a form alone. A file part of 16 KiB or more ends a joined part.
    form = aiohttp.FormData()
    for number in range(20):
        form.add_field(f"field{number}", str(number))
    form.add_field("file", b"x" * 40_000, filename="a.bin")
    form.add_field("last", "value")
    payload = form()
    chunks = aiohttp_adapter._request_chunks(payload)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    parts = [part async for part in chunks]
    assert len(parts) == 2
    assert b"".join(parts) == await payload.as_bytes()
