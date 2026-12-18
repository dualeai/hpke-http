"""aiohttp adapter coverage through a real ephemeral TLS transport."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import socket
import ssl
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import aiohttp
import pytest
import trustme
from aiohttp import web
from starlette.datastructures import UploadFile
from starlette.requests import Request as StarletteRequest
from starlette.types import Receive, Scope, Send
from yarl import URL

from hpke_http import (
    Client,
    Header,
    Limits,
    ProtocolError,
    Response,
    Server,
    StateError,
    TransportError,
)
from hpke_http.middleware import PinnedKey
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.middleware.aiohttp import DiscoveredEndpoint, HPKEClientSession, HPKEResponse
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.protocol import ProtectedRequest, StreamRequestSealer
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.local_keys import UNUSED_ROOT, record_body
from tests.stream_request import open_stream_request
from tests.test_live_sse import live_host
from tests.worker_gate import WorkerGate

KEY_ID = b"primary-2026-09"
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
KEY_RECORD_FIXTURE = Path(__file__).resolve().parents[2] / "rust/hpke-http/tests/vectors/key-discovery-v3.json"

_Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


@asynccontextmanager
async def _https_endpoint(handler: _Handler) -> AsyncGenerator[tuple[URL, aiohttp.TCPConnector], None]:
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
    application.router.add_get("/bridge", handler)
    application.router.add_post("/bridge", handler)
    application.router.add_get("/library", handler)
    application.router.add_post("/library", handler)
    runner = web.AppRunner(application)
    await runner.setup()
    connector: aiohttp.TCPConnector | None = None
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_tls)
        await site.start()
        address = cast(tuple[str, int], runner.addresses[0])
        endpoint = URL.build(scheme="https", host="127.0.0.1", port=address[1], path="/protected")
        connector = aiohttp.TCPConnector(ssl=client_tls)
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
        opened = open_stream_request(server, outer_envelope, PSK)
        assert opened.request.path == "/items"
        assert opened.request.body == request_body
        assert Header("content-type", "application/json") in opened.request.headers
        envelope = opened.protect_response(
            Response(
                status=200,
                headers=(
                    Header("content-type", "application/json; charset=utf-8"),
                    Header("content-length", str(len(response_body))),
                    Header("set-cookie", "first=1; Path=/"),
                    Header("set-cookie", "second=2; Path=/"),
                ),
                body=response_body,
            )
        )
        return web.Response(body=envelope, headers={"content-type": RESPONSE_MEDIA_TYPE})

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            session = HPKEClientSession(
                PinnedKey(key_pair.server_public_key),
                PSK,
                PSK_ID,
                target_origin="https://api.example.test",
                connector=connector,
                endpoint=str(endpoint),
            )
            async with session:
                async with session.post("https://api.example.test/items", json={"name": request_name}) as response:
                    assert response.status == 200
                    assert await response.json() == {"ok": response_value}
                    assert response.headers["content-length"] == str(len(response_body))
                    assert response.headers.getall("set-cookie") == ["first=1; Path=/", "second=2; Path=/"]
            assert session.closed
            with pytest.raises(StateError):
                await session.get("https://api.example.test/after-close")
    finally:
        server.close()


# TODO: No test in this file fails when a pinned or discovered client sends a wrong PSK ID.
# The hosts here (lambda _id, open_stream_request) give the PSK for any ID. Both sides then use the same wrong ID.
# Check the ID as test_upload_stream.py and test_discovery.py do for HTTPX.
# Source: https://www.rfc-editor.org/rfc/rfc9180#section-5.1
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
    async with live_host(middleware, tmp_path) as (endpoint, tls):
        connector = aiohttp.TCPConnector(ssl=tls)
        async with HPKEClientSession(
            PinnedKey(keys.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=endpoint,
        ) as session:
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
        opened = open_stream_request(server, await request.read(), PSK)
        bodies.append(opened.request.body)
        return web.Response(
            body=opened.protect_response(Response(200, (), b"ok")),
            headers={"content-type": RESPONSE_MEDIA_TYPE},
        )

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            async with HPKEClientSession(
                PinnedKey(keys.server_public_key),
                PSK,
                PSK_ID,
                target_origin="https://api.example.test",
                connector=connector,
                endpoint=str(endpoint),
            ) as session:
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
        async with HPKEClientSession(
            PinnedKey(keys.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=str(endpoint),
        ) as session:
            form = aiohttp.FormData()
            form.add_field("upload", source(), filename="one.bin", content_type="application/octet-stream")
            with pytest.raises(TransportError) as captured:
                await session.post("https://api.example.test/upload", data=form)
    # A complete upload would give outer_status for the reply 500. aiohttp wraps the error of the chunk.
    assert captured.value.code == "network_error"
    assert captured.value.__cause__ is not None
    assert isinstance(captured.value.__cause__.__cause__, TypeError)


@pytest.mark.asyncio
async def test_a_discovered_source_refuses_a_psk_that_is_not_bytes() -> None:
    # The pinned key path checks it in Client. bytes([1] * 40) would give a 40-byte PSK with no error.
    async with DiscoveredEndpoint("https://api.example.test/protected", trusted_roots=[UNUSED_ROOT]) as source:
        with pytest.raises(TypeError, match="bytes-like object is required"):
            HPKEClientSession(source, [1] * 40, PSK_ID)  # pyright: ignore[reportArgumentType]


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
async def test_aiohttp_adapter_rejects_nonidentity_authenticated_content() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)

    async def transport(request: web.Request) -> web.Response:
        opened = open_stream_request(server, await request.read(), PSK)
        envelope = opened.protect_response(
            Response(
                status=200,
                headers=(Header("content-encoding", "gzip"),),
                body=b"compressed",
            )
        )
        return web.Response(body=envelope, headers={"content-type": RESPONSE_MEDIA_TYPE})

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            async with HPKEClientSession(
                PinnedKey(key_pair.server_public_key),
                PSK,
                PSK_ID,
                target_origin="https://api.example.test",
                connector=connector,
                endpoint=str(endpoint),
            ) as session:
                with pytest.raises(TransportError) as captured:
                    await session.get("https://api.example.test/items")
        assert captured.value.code == "inner_content_encoding"
    finally:
        server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "headers", "expected_code"),
    [
        (503, {"content-type": RESPONSE_MEDIA_TYPE}, "outer_status"),
        (200, {"content-type": "application/octet-stream"}, "outer_content_type"),
        (
            200,
            {"content-type": RESPONSE_MEDIA_TYPE, "content-encoding": "gzip"},
            "outer_content_encoding",
        ),
    ],
)
async def test_aiohttp_adapter_rejects_invalid_outer_responses(
    status: int,
    headers: dict[str, str],
    expected_code: str,
) -> None:
    async def transport(request: web.Request) -> web.Response:
        await request.read()  # Without it, the server waits 10 seconds for the rest of the body.
        return web.Response(status=status, headers=headers, body=b"not an envelope")

    key_pair = make_local_keys(KEY_ID)
    async with _https_endpoint(transport) as (endpoint, connector):
        async with HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=str(endpoint),
        ) as session:
            with pytest.raises(TransportError) as captured:
                await session.get("https://api.example.test/items")
    assert captured.value.code == expected_code


@pytest.mark.asyncio
async def test_aiohttp_adapter_bounds_the_actual_outer_response_body() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)

    async def transport(request: web.Request) -> web.StreamResponse:
        opened = open_stream_request(server, await request.read(), PSK)
        envelope = opened.protect_response(Response(status=200, body=b"ab"))
        response = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
        response.enable_chunked_encoding()
        await response.prepare(request)
        assert "content-length" not in response.headers
        await response.write(envelope)
        await response.write_eof()
        return response

    async with _https_endpoint(transport) as (endpoint, connector):
        async with HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            limits=Limits(max_body_len=1),
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=str(endpoint),
        ) as session:
            with pytest.raises(ProtocolError) as captured:
                await session.get("https://api.example.test/items")
    assert captured.value.code == "limit_exceeded"
    server.close()


@pytest.mark.asyncio
async def test_aiohttp_adapter_maps_connection_failures() -> None:
    key_pair = make_local_keys(KEY_ID)
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        port = cast(tuple[str, int], unavailable.getsockname())[1]
        async with HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=aiohttp.TCPConnector(ssl=False),
            endpoint=f"https://127.0.0.1:{port}/protected",
        ) as session:
            # Linux refuses a bound port that does not listen; macOS does not, so the request waits for the timeout.
            with pytest.raises(TransportError) as captured:
                await session.get("https://api.example.test/items", timeout=aiohttp.ClientTimeout(total=0.1))
    assert captured.value.code == "network_error"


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


@pytest.mark.parametrize("trust_env", [True, 1, "yes"])
def test_aiohttp_adapter_rejects_environment_credentials(trust_env: object) -> None:
    key_pair = make_local_keys(KEY_ID)
    with pytest.raises(ValueError, match="trust_env"):
        HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            trust_env=trust_env,
            endpoint="https://api.example.test/protected",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["cancel", "timeout"])
async def test_aiohttp_request_end_closes_the_sealer_during_a_worker_push(
    trigger: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # aiohttp writes the body in its own task, and cancels that task with no wait when the request ends early. The
    # request closes the sealer at once, also while that task waits for a worker push: that push then gives no record.
    gate = WorkerGate()
    monkeypatch.setattr(StreamRequestSealer, "push", gate.hold(StreamRequestSealer.push))
    monkeypatch.setattr(StreamRequestSealer, "close", gate.watch("close", StreamRequestSealer.close))

    async def handler(request: web.Request) -> web.StreamResponse:
        while await request.content.read(256 * 1024):
            pass
        return web.Response(status=500)

    key_pair = make_local_keys(KEY_ID)
    async with (
        _https_endpoint(handler) as (endpoint, connector),
        HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=str(endpoint),
        ) as session,
    ):

        async def upload() -> object:
            # aiohttp's timer starts with the request: give the TLS connect and the first push time to come.
            timeout = aiohttp.ClientTimeout(total=1.0) if trigger == "timeout" else None
            # Each 64 KiB part fills one record, so each push goes to a worker thread.
            return await session.post("https://api.example.test/upload", data=_parts(64), timeout=timeout)

        task = asyncio.ensure_future(upload())
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            if trigger == "cancel":
                task.cancel()
            # The caller gets its error at the cancel or the deadline, not after the held push.
            ended_before_the_push = bool((await asyncio.wait({task}, timeout=3))[0])
            # The request closed its sealer when it ended: the held push can give no record.
            closed_at_the_end = all(sealer in gate.closed for sealer in gate.held)
        finally:
            gate.release.set()
        outcome = (await asyncio.gather(task, return_exceptions=True))[0]
    assert isinstance(outcome, asyncio.CancelledError if trigger == "cancel" else TransportError), repr(outcome)
    assert ended_before_the_push
    assert closed_at_the_end


@pytest.mark.parametrize("where", ["head", "body"])
@pytest.mark.asyncio
async def test_an_aiohttp_key_get_timeout_is_a_transport_error_on_each_python(where: str) -> None:
    # On Python 3.10 an aiohttp timeout raises asyncio.TimeoutError, which is not the built-in TimeoutError there.
    release = asyncio.Event()

    async def handler(request: web.Request) -> web.StreamResponse:
        if where == "head":
            await release.wait()
        response = web.StreamResponse(headers={"content-type": "application/octet-stream"})
        await response.prepare(request)
        await response.write(b"x")
        await release.wait()
        return response

    async with _https_endpoint(handler) as (endpoint, connector):
        source = DiscoveredEndpoint(
            str(endpoint), trusted_roots=[UNUSED_ROOT], connector=connector, timeout=aiohttp.ClientTimeout(total=0.3)
        )
        try:
            with pytest.raises(TransportError) as captured:
                await source.get_key()
            assert captured.value.code == "discovery_network"
            # The aiohttp sites give this text; the outer key-GET deadline of SharedKey gives "key GET timed out".
            assert str(captured.value) == "key GET failed"
            assert isinstance(captured.value.__cause__, asyncio.TimeoutError)
        finally:
            release.set()
            await source.close()


async def _parts(count: int) -> AsyncIterator[bytes]:
    for _ in range(count):
        yield os.urandom(64 * 1024)


@pytest.mark.asyncio
async def test_aiohttp_a_bad_reply_after_the_upload_closes_the_response_right(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = WorkerGate()
    monkeypatch.setattr(ProtectedRequest, "close", gate.watch("close", ProtectedRequest.close))

    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        return web.Response(status=500)

    key_pair = make_local_keys(KEY_ID)
    async with (
        _https_endpoint(handler) as (endpoint, connector),
        HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            target_origin="https://api.example.test",
            connector=connector,
            endpoint=str(endpoint),
        ) as session,
    ):
        with pytest.raises(TransportError):
            await session.post("https://api.example.test/upload", data=b"small")
    assert len(gate.closed) == 1


@pytest.mark.asyncio
async def test_aiohttp_adapter_rejects_client_middlewares() -> None:
    # A retry middleware would send the one-use sealed body again (or the rest of it, without START).
    async def middleware(request: aiohttp.ClientRequest, handler: aiohttp.ClientHandlerType) -> aiohttp.ClientResponse:
        return await handler(request)

    key_pair = make_local_keys(KEY_ID)
    with pytest.raises(ValueError, match="middlewares"):
        HPKEClientSession(
            PinnedKey(key_pair.server_public_key),
            PSK,
            PSK_ID,
            middlewares=(middleware,),
            endpoint="https://api.example.test/protected",
        )
    with pytest.raises(ValueError, match="middlewares"):
        DiscoveredEndpoint("https://api.example.test/protected", trusted_roots=[UNUSED_ROOT], middlewares=(middleware,))


@pytest.mark.asyncio
async def test_aiohttp_endpoint_has_one_owner() -> None:
    async with DiscoveredEndpoint(
        "https://api.example.test/protected", trusted_roots=[UNUSED_ROOT], connector=aiohttp.TCPConnector(ssl=False)
    ) as source:
        with pytest.raises(ValueError, match="shared source owns the endpoint"):
            HPKEClientSession(source, PSK, PSK_ID, endpoint=source.endpoint)
    with pytest.raises(ValueError, match="endpoint is required with PinnedKey"):
        HPKEClientSession(PinnedKey("unused"), PSK, PSK_ID)


@pytest.mark.asyncio
async def test_aiohttp_bridge_and_library_sources_keep_distinct_keys() -> None:
    bridge_keys = make_local_keys(b"bridge-key")
    library_keys = make_local_keys(b"library-key")
    bridge_server = Server(bridge_keys.server_private_key, bridge_keys.key_record)
    library_server = Server(library_keys.server_private_key, library_keys.key_record)
    methods: list[tuple[str, str]] = []

    async def transport(request: web.Request) -> web.Response:
        path = request.path
        methods.append((path, request.method))
        server = bridge_server if path == "/bridge" else library_server
        if request.method == "GET":
            assert "authorization" not in request.headers
            return web.Response(
                headers={"content-type": "application/octet-stream"},
                body=server.key_record,
            )
        opened = open_stream_request(server, await request.read(), PSK)
        if path == "/library":
            assert any(
                field.name == "authorization" and field.value == "Bearer library" for field in opened.request.headers
            )
        return web.Response(
            headers={"content-type": RESPONSE_MEDIA_TYPE},
            body=opened.protect_response(Response(status=200, body=b"ok")),
        )

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            bridge_endpoint = str(endpoint.with_path("/bridge"))
            library_endpoint = str(endpoint.with_path("/library"))
            async with DiscoveredEndpoint(
                bridge_endpoint, trusted_roots=[bridge_keys.root_public_key], connector=connector
            ) as bridge_source:
                # aiohttp owns a connector per source. The two sources share only the origin.
                library_connector = aiohttp.TCPConnector(ssl=connector._ssl)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                async with DiscoveredEndpoint(
                    library_endpoint, trusted_roots=[library_keys.root_public_key], connector=library_connector
                ) as library_source:
                    for source in (bridge_source, library_source):
                        for _ in range(2):
                            async with HPKEClientSession(source, PSK, PSK_ID) as client:
                                headers = {"authorization": "Bearer library"} if source is library_source else {}
                                response = await client.get(str(endpoint.with_path("/items")), headers=headers)
                                assert await response.read() == b"ok"
        assert methods == [
            ("/bridge", "GET"),
            ("/bridge", "POST"),
            ("/bridge", "POST"),
            ("/library", "GET"),
            ("/library", "POST"),
            ("/library", "POST"),
        ]
    finally:
        bridge_server.close()
        library_server.close()


@pytest.mark.asyncio
async def test_aiohttp_refreshes_before_reading_a_one_use_body(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    methods: list[str] = []
    body_reads = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal body_reads
        body_reads += 1
        yield b"one-use-body"

    async def transport(request: web.Request) -> web.Response:
        methods.append(request.method)
        if request.method == "GET":
            return web.Response(
                headers={"content-type": "application/octet-stream"},
                body=record_body(keys),
            )
        opened = open_stream_request(server, await request.read(), PSK)
        assert opened.request.body == b"one-use-body"
        return web.Response(
            headers={"content-type": RESPONSE_MEDIA_TYPE},
            body=opened.protect_response(Response(status=200, body=b"ok")),
        )

    try:
        async with _https_endpoint(transport) as (endpoint, connector):
            async with DiscoveredEndpoint(
                str(endpoint), trusted_roots=[keys.root_public_key], connector=connector
            ) as source:
                async with HPKEClientSession(source, PSK, PSK_ID) as client:
                    original = client._discover_client  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                    calls = 0

                    async def expire_once() -> tuple[Client, KeyLease]:
                        nonlocal calls
                        selected, lease = await original()
                        calls += 1
                        if calls == 1:
                            now[1] += 61
                        return selected, lease

                    monkeypatch.setattr(client, "_discover_client", expire_once)
                    response = await client.post(str(endpoint.with_path("/upload")), data=body())
                    assert await response.read() == b"ok"
        assert methods == ["GET", "GET", "POST"]
        assert body_reads == 1
    finally:
        server.close()


@pytest.mark.asyncio
async def test_aiohttp_expired_lease_stops_before_post_start(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    keys = make_local_keys(KEY_ID)
    post_attempts = 0
    sent: list[bytes] = []
    body_reads = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal body_reads
        body_reads += 1
        yield b"one-use"

    async def expire_on_post(_session: object, _context: object, params: aiohttp.TraceRequestHeadersSentParams) -> None:
        nonlocal post_attempts
        if params.method == "POST":
            post_attempts += 1
            now[1] += 61

    async def record_chunk(_session: object, _context: object, params: aiohttp.TraceRequestChunkSentParams) -> None:
        if params.method == "POST" and params.chunk:
            sent.append(params.chunk)

    trace = aiohttp.TraceConfig()
    trace.on_request_headers_sent.append(expire_on_post)
    trace.on_request_chunk_sent.append(record_chunk)

    async def transport(request: web.Request) -> web.Response:
        if request.method == "GET":
            return web.Response(
                headers={"content-type": "application/octet-stream"},
                body=record_body(keys),
            )
        with suppress(ConnectionResetError):
            await request.read()
        return web.Response(status=400)

    async with _https_endpoint(transport) as (endpoint, connector):
        async with DiscoveredEndpoint(
            str(endpoint), trusted_roots=[keys.root_public_key], connector=connector, trace_configs=[trace]
        ) as source:
            async with HPKEClientSession(source, PSK, PSK_ID) as client:
                with pytest.raises(TransportError) as captured:
                    await client.post(str(endpoint.with_path("/upload")), data=body())
    assert captured.value.code == "discovery_expired"
    assert post_attempts == 1
    assert sent == []
    assert body_reads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["status", "type", "coding", "size", "cut", "longer", "signature", "version"])
async def test_aiohttp_bad_key_get_never_sends_post(fault: str) -> None:
    valid_record = bytes.fromhex(json.loads(KEY_RECORD_FIXTURE.read_text())["record"])
    methods: list[str] = []

    async def transport(request: web.Request) -> web.Response:
        methods.append(request.method)
        assert request.method == "GET"
        record = valid_record
        status = 503 if fault == "status" else 200
        headers = {"content-type": "text/plain" if fault == "type" else "application/octet-stream"}
        if fault == "coding":
            headers["content-encoding"] = "gzip"
        if fault == "size":
            record = b"x" * 6672
        elif fault == "cut":
            record = record[:-1]
        elif fault == "longer":
            record += b"\n"
        elif fault == "signature":
            record = valid_record[:-1] + bytes([valid_record[-1] ^ 1])
        elif fault == "version":
            record = b"HHKD\x02" + valid_record[5:]
        return web.Response(status=status, headers=headers, body=record)

    async with _https_endpoint(transport) as (endpoint, connector):
        async with DiscoveredEndpoint(
            str(endpoint),
            trusted_roots=[json.loads(KEY_RECORD_FIXTURE.read_text())["root_public_key_pem"]],
            connector=connector,
        ) as source:
            async with HPKEClientSession(source, PSK, PSK_ID) as client:
                with pytest.raises(TransportError) as captured:
                    await client.get(str(endpoint.with_path("/items")))
    assert methods == ["GET"]
    assert captured.value.code == {
        "status": "discovery_status",
        "signature": "untrusted_key",
        "version": "unsupported_key_record",
    }.get(fault, "discovery_response")
    assert captured.value.status_code == (503 if fault == "status" else None)


@pytest.mark.asyncio
async def test_aiohttp_rejects_local_headers_before_key_get() -> None:
    methods: list[str] = []

    async def transport(request: web.Request) -> web.Response:
        methods.append(request.method)
        return web.Response(status=503)

    async with _https_endpoint(transport) as (endpoint, connector):
        async with DiscoveredEndpoint(str(endpoint), trusted_roots=[UNUSED_ROOT], connector=connector) as source:
            async with HPKEClientSession(source, PSK, PSK_ID) as client:
                with pytest.raises(TransportError) as captured:
                    await client.get(str(endpoint.with_path("/items")), headers={"content-encoding": "gzip"})
    assert captured.value.code == "inner_content_encoding"
    assert methods == []


@pytest.mark.asyncio
async def test_aiohttp_wrong_origin_fails_before_body_read_or_get() -> None:
    touched = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal touched
        touched = True
        yield b"x"

    async with DiscoveredEndpoint(
        "https://api.example.test/protected", trusted_roots=[UNUSED_ROOT], connector=aiohttp.TCPConnector(ssl=False)
    ) as source:
        async with HPKEClientSession(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.post("https://other.example.test/items", data=body())
    assert captured.value.code == "invalid_target"
    assert not touched


@pytest.mark.asyncio
async def test_aiohttp_cancelled_key_get_sends_no_post() -> None:
    keys = make_local_keys(KEY_ID)
    entered = asyncio.Event()
    release = asyncio.Event()
    methods: list[str] = []

    async def transport(request: web.Request) -> web.Response:
        methods.append(request.method)
        entered.set()
        await release.wait()
        # The key is valid, so only the cancel prevents the POST.
        return web.Response(headers={"content-type": "application/octet-stream"}, body=record_body(keys))

    async with _https_endpoint(transport) as (endpoint, connector):
        async with DiscoveredEndpoint(
            str(endpoint), trusted_roots=[keys.root_public_key], connector=connector
        ) as source:
            async with HPKEClientSession(source, PSK, PSK_ID) as client:
                task = asyncio.ensure_future(client.get(str(endpoint.with_path("/items"))))
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 5)
                finally:
                    release.set()
    assert methods == ["GET"]
