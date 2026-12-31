"""Rules of the endpoint and its clients that are the same for HTTPX2 and aiohttp, over a real TLS server."""

from __future__ import annotations

import asyncio
import ssl
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from typing import Any

import aiohttp
import httpx2
import pytest
import trustme
from aiohttp import web

from hpke_http import (
    Client,
    Header,
    Limits,
    ProtocolError,
    Server,
    StartReader,
    StateError,
    TransportError,
    generate_key_pair,
)
from hpke_http.keys import generate_root_key_pair, sign_key_record
from hpke_http.middleware import _client
from hpke_http.middleware import aiohttp as aiohttp_adapter
from hpke_http.middleware import httpx2 as httpx2_adapter
from hpke_http.middleware._discovery import MAX_KEY_RECORD
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE
from tests.exchange import OpenedRequest, open_request, read_start
from tests.local_keys import UNUSED_ROOT

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
KEYS = make_local_keys(KEY_ID)
ROOTS: dict[str, Any] = {"trusted_roots": [KEYS.root_public_key]}
PINNED: dict[str, Any] = {"pinned_key": KEYS.server_public_key}
# No server listens there.
NO_SERVER = "https://127.0.0.1:1/protected"

each_library = pytest.mark.parametrize("library", ["httpx2", "aiohttp"])
each_key_source = pytest.mark.parametrize("key", [ROOTS, PINNED], ids=["roots", "pinned"])


def _endpoint(
    library: str, url: str, tls: ssl.SSLContext | None = None, *, connections: int = 10, timeout: float = 30, **key: Any
) -> Any:
    if library == "httpx2":
        limits = httpx2.Limits(max_connections=connections)
        return httpx2_adapter.HPKEEndpoint(url, verify=tls or True, limits=limits, timeout=timeout, **key)
    connector = aiohttp.TCPConnector(ssl=tls or True, limit=connections)
    return aiohttp_adapter.HPKEEndpoint(url, connector=connector, timeout=aiohttp.ClientTimeout(total=timeout), **key)


def _new_client(library: str, endpoint: Any, **options: Any) -> Any:
    adapter: Any = httpx2_adapter.HPKEAsyncClient if library == "httpx2" else aiohttp_adapter.HPKEClientSession
    return adapter(endpoint, PSK, PSK_ID, **options)


async def _close(owner: Any) -> None:
    await (owner.aclose() if hasattr(owner, "aclose") else owner.close())


async def _get(client: Any, url: str, **options: Any) -> bytes:
    reply = await client.get(url, **options)
    return reply.content if isinstance(reply, httpx2.Response) else await reply.read()


async def _post(client: Any, url: str, body: bytes | Iterator[bytes] | AsyncIterator[bytes], **options: Any) -> int:
    """Return the status of the reply. Only HTTPX2 takes a plain iterator."""
    if isinstance(client, httpx2_adapter.HPKEAsyncClient):
        return (await client.post(url, content=body, **options)).status_code
    return (await client.post(url, data=body, **options)).status


async def _cancel_after(turns: int, task: asyncio.Task[Any]) -> None:
    """Cancel the task after some turns of the loop, and wait for its end."""
    for _ in range(turns):
        await asyncio.sleep(0)
    task.cancel()
    done, _pending = await asyncio.wait((task,), timeout=5)
    assert done, "the task did not end"


def _pool_is_closed(endpoint: Any) -> bool:
    http = endpoint._http  # noqa: SLF001
    return http.is_closed if isinstance(http, httpx2.AsyncClient) else http.closed


class _Service:
    """The server side. A test replaces ``on_get`` or ``on_post``."""

    def __init__(self) -> None:
        self.server = Server(KEYS.server_private_key, KEYS.key_record)
        self.requests: list[web.Request] = []
        self.bodies: list[bytes] = []
        self.on_get: Callable[[web.Request], Awaitable[web.StreamResponse]] = self.send_key
        self.on_post: Callable[[web.Request], Awaitable[web.StreamResponse]] = self.send_ok
        self.origin = ""
        self.tls = ssl.create_default_context()

    @property
    def url(self) -> str:
        return self.origin + "/protected"

    @property
    def methods(self) -> list[str]:
        return [request.method for request in self.requests]

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(request)
        return await (self.on_get if request.method == "GET" else self.on_post)(request)

    async def send_key(self, _request: web.Request) -> web.Response:
        return web.Response(content_type="application/octet-stream", body=self.server.key_record)

    async def open(self, request: web.Request) -> OpenedRequest:
        raw = await request.read()
        # With a wrong ID on both sides, all other steps pass.
        assert read_start(raw)[0].psk_id == PSK_ID
        opened = open_request(self.server, raw, PSK)
        self.bodies.append(opened.body)
        return opened

    async def send_ok(self, request: web.Request) -> web.Response:
        opened = await self.open(request)
        body = opened.right.protect(200, (), b"ok")
        return web.Response(headers={"content-type": RESPONSE_MEDIA_TYPE}, body=body)

    async def send_live(self, request: web.Request) -> web.StreamResponse:
        """Send one event, and then nothing."""
        opened = await self.open(request)
        writer, start = opened.right.begin(200, (Header("content-type", "text/event-stream"),))
        reply = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
        await reply.prepare(request)
        await reply.write(start + writer.seal_event(b"data: 1\n\n"))
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    def open_connections(self) -> int:
        """Count the connections that sent a request and are open."""
        return len({request.transport for request in self.requests} - {None})

    async def sees_no_connection(self) -> bool:
        """Wait at most 5 seconds until the client closed each connection."""
        for _ in range(500):
            if not self.open_connections():
                return True
            await asyncio.sleep(0.01)
        return False


class _Clock:
    """The clock of the leases. A test moves it. The engine has its own clock, which stays."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.passed = 0.0
        monkeypatch.setattr("hpke_http.middleware._shared_key.time", self)

    def monotonic(self) -> float:
        return time.monotonic() + self.passed

    def time(self) -> float:
        return time.time() + self.passed


@asynccontextmanager
async def _service() -> AsyncGenerator[_Service, None]:
    service = _Service()
    authority = trustme.CA()
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    authority.issue_cert("127.0.0.1").configure_cert(server_tls)  # pyright: ignore[reportUnknownMemberType]
    authority.configure_trust(service.tls)  # pyright: ignore[reportUnknownMemberType]
    application = web.Application()
    application.router.add_route("*", "/{path:.*}", service.handle)
    # A handler that a test holds must not hold the end of the test.
    runner = web.AppRunner(application, shutdown_timeout=0.1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_tls).start()
        service.origin = f"https://127.0.0.1:{runner.addresses[0][1]}"
        yield service
    finally:
        await runner.cleanup()
        service.server.close()


@asynccontextmanager
async def _connected(library: str, service: _Service, **options: Any) -> AsyncGenerator[tuple[Any, Any], None]:
    endpoint = _endpoint(library, service.url, service.tls, **options)
    client = _new_client(library, endpoint)
    try:
        yield endpoint, client
    finally:
        await _close(client)
        await _close(endpoint)


# Arguments


@pytest.mark.parametrize(
    ("library", "option"),
    [
        *(("httpx2", name) for name in ("auth", "base_url", "cookies", "event_hooks", "follow_redirects")),
        *(("httpx2", name) for name in ("headers", "params", "trust_env")),
        *(("aiohttp", name) for name in ("auth", "base_url", "cookie_jar", "cookies", "headers", "middlewares")),
        *(("aiohttp", name) for name in ("request_class", "trace_configs", "trust_env")),
    ],
)
def test_an_endpoint_refuses_each_option_that_adds_credentials(library: str, option: str) -> None:
    adapter: Any = httpx2_adapter if library == "httpx2" else aiohttp_adapter
    # trust_env can only be False: also None and 0 are refused.
    for value in (True, None, 0):
        with pytest.raises(ValueError, match=option):
            adapter.HPKEEndpoint(NO_SERVER, **PINNED, **{option: value})


@pytest.mark.asyncio
@each_library
async def test_a_client_names_the_wrong_argument(library: str) -> None:
    other = "aiohttp" if library == "httpx2" else "httpx2"
    endpoint, wrong = _endpoint(library, NO_SERVER, **PINNED), _endpoint(other, NO_SERVER, **PINNED)
    for value in (wrong, NO_SERVER):
        with pytest.raises(TypeError, match=rf"hpke_http\.middleware\.{library}\.HPKEEndpoint"):
            _new_client(library, value)
    with pytest.raises(TypeError, match=r"limits must be hpke_http\.Limits"):
        _new_client(library, endpoint, limits=httpx2.Limits())
    with pytest.raises(TypeError, match="verify"):
        _new_client(library, endpoint, verify=False)
    adapter: Any = httpx2_adapter.HPKEAsyncClient if library == "httpx2" else aiohttp_adapter.HPKEClientSession
    # bytes([1] * 40) would give a PSK of 40 bytes with no error.
    with pytest.raises(TypeError, match="bytes-like object is required"):
        adapter(endpoint, [1] * 40, PSK_ID)
    for psk_id in (b"", "tenant-42", b"x" * 256):
        with pytest.raises((TypeError, ProtocolError)):
            adapter(endpoint, PSK, psk_id)
    await _close(endpoint)
    await _close(wrong)


@pytest.mark.asyncio
@each_library
async def test_an_endpoint_takes_one_key_source(library: str) -> None:
    for key in ({}, ROOTS | PINNED):
        with pytest.raises(TypeError, match="give one of trusted_roots and pinned_key"):
            _endpoint(library, NO_SERVER, **key)


def test_an_httpx2_endpoint_refuses_the_limits_of_a_client() -> None:
    with pytest.raises(TypeError, match=r"httpx2\.Limits"):
        httpx2_adapter.HPKEEndpoint(NO_SERVER, **PINNED, limits=Limits())


@pytest.mark.asyncio
@each_library
async def test_a_wrong_app_request_sends_nothing(library: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):
        reads = 0

        async def body() -> AsyncIterator[bytes]:
            nonlocal reads
            reads += 1
            yield b"x"

        for origin in (
            "https://other.example.test",
            service.origin.replace("https:", "http:"),
            service.origin.replace("//", "//user@"),
        ):
            with pytest.raises(TransportError) as captured:
                await _post(client, origin + "/items", body())
            assert captured.value.code == "invalid_target"
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items", headers={"content-encoding": "gzip"})
        assert captured.value.code == "inner_content_encoding"
        assert (reads, service.methods) == (0, [])


@pytest.mark.asyncio
@each_library
async def test_the_limits_of_a_client_reach_the_engine(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, _):
        small = _new_client(library, endpoint, limits=Limits(max_body_len=1, max_request_bytes=2))

        async def body() -> AsyncIterator[bytes]:
            yield b"123"

        # The reply has 2 bytes.
        for call in (_get(small, service.origin + "/items"), _post(small, service.origin + "/items", body())):
            with pytest.raises(ProtocolError) as captured:
                await call
            assert captured.value.code == "limit_exceeded"
        await _close(small)


@pytest.mark.asyncio
@each_library
async def test_a_reply_has_one_reader_of_its_own_kind(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):

        async def events(request: web.Request) -> web.Response:
            right = (await service.open(request)).right
            writer, start = right.begin(200, (Header("content-type", "text/event-stream"),))
            body = start + writer.seal_event(b"data: 1\n\n") + writer.finish()
            return web.Response(headers={"content-type": RESPONSE_MEDIA_TYPE}, body=body)

        async with client.stream("GET", service.origin + "/items") as finite:
            assert finite.mode == "finite"
            with pytest.raises(StateError):
                await anext(finite.iter_sse())
            assert await finite.read() == b"ok"
            with pytest.raises(StateError):
                await finite.read()
        service.on_post = events
        with pytest.raises(StateError, match=r"stream\(\)"):
            await _get(client, service.origin + "/items")
        async with client.stream("GET", service.origin + "/items") as live:
            assert live.mode == "sse"
            with pytest.raises(StateError):
                await live.read()
            assert [event async for event in live.iter_sse()] == [b"data: 1\n\n"]
            with pytest.raises(StateError):
                await anext(live.iter_sse())
        async with client.stream("GET", service.origin + "/items") as left:
            pass
        with pytest.raises(StateError):
            await anext(left.iter_sse())


# The key GET


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("type", "discovery_response"),
        ("coding", "discovery_response"),
        ("size", "discovery_response"),
        ("cut", "discovery_response"),
        ("version", "unsupported_key_record"),
    ],
)
async def test_a_bad_key_reply_gets_no_post(library: str, fault: str, code: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):
        record = service.server.key_record
        assert record is not None
        headers = {"content-type": "text/plain" if fault == "type" else "application/octet-stream"}
        if fault == "coding":
            headers["content-encoding"] = "gzip"
        # A record of the largest size reaches the engine, which gives this code. One byte more does not.
        largest = (b"HHKD\x03" + record[5:]).ljust(MAX_KEY_RECORD, b"x")
        body = {"size": largest + b"x", "cut": record[:-1], "version": largest}.get(fault, record)

        async def bad(_request: web.Request) -> web.Response:
            return web.Response(headers=headers, body=body)

        service.on_get = bad
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == code
        assert service.methods == ["GET"]


@pytest.mark.asyncio
@each_library
async def test_a_key_of_another_root_gets_no_post(library: str) -> None:
    async with _service() as service, _connected(library, service, trusted_roots=[UNUSED_ROOT]) as (_, client):
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == "untrusted_key"
        assert service.methods == ["GET"]


@pytest.mark.asyncio
@each_library
async def test_parallel_first_calls_share_one_get_after_a_caller_stops(library: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (endpoint, first):
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold(request: web.Request) -> web.Response:
            entered.set()
            await release.wait()
            return await service.send_key(request)

        service.on_get = hold
        second = _new_client(library, endpoint)
        stopped = asyncio.create_task(_get(first, service.origin + "/items"))
        active = [asyncio.create_task(_get(second, service.origin + "/items")) for _ in range(5)]
        await entered.wait()
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
        release.set()
        assert await asyncio.gather(*active) == [b"ok"] * 5
        assert await _get(first, service.origin + "/items") == b"ok"
        assert service.methods == ["GET", *["POST"] * 6]
        await _close(second)


@pytest.mark.asyncio
@each_library
async def test_a_new_key_comes_when_the_lease_of_the_old_key_ends(
    library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock(monkeypatch)
    new = make_local_keys(KEY_ID + 1)
    roots = [KEYS.root_public_key, new.root_public_key]
    async with _service() as service, _connected(library, service, trusted_roots=roots) as (_, client):
        assert await _get(client, service.origin + "/items") == b"ok"
        service.server.close()
        service.server = Server(
            new.server_private_key, new.key_record, accepted_keys=[(KEYS.server_private_key, KEYS.key_record)]
        )
        assert await _get(client, service.origin + "/items") == b"ok"
        clock.passed = 61
        assert await _get(client, service.origin + "/items") == b"ok"
        assert service.methods == ["GET", "POST", "POST", "GET", "POST"]


@pytest.mark.asyncio
@each_library
async def test_a_signed_key_after_its_end_date_gets_no_post(library: str) -> None:
    root = generate_root_key_pair()
    pair = generate_key_pair(KEY_ID)
    record = sign_key_record(root.private_key, pair.public_key, expires_at=int(time.time()) - 1, use_for_s=60)
    async with _service() as service, _connected(library, service, trusted_roots=[root.public_key]) as (_, client):
        service.server.close()
        service.server = Server(pair.private_key, record)
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == "expired_key"
        assert service.methods == ["GET"]


@pytest.mark.asyncio
@each_library
async def test_a_key_that_ends_before_the_start_is_replaced_before_a_read_of_the_body(
    library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):
        clock, made, order = _Clock(monkeypatch), list[Client](), list[str]()
        make_client = client._make_client  # noqa: SLF001

        async def end_the_first_key() -> Any:
            key_client, lease = await make_client()
            made.append(key_client)
            if len(made) == 1:
                clock.passed = 61
            return key_client, lease

        async def key(request: web.Request) -> web.Response:
            order.append("GET")
            return await service.send_key(request)

        async def body() -> AsyncIterator[bytes]:
            order.append("body")
            yield b"for one use"

        service.on_get = key
        monkeypatch.setattr(client, "_make_client", end_the_first_key)
        assert await _post(client, service.origin + "/items", body()) == 200
        assert order == ["GET", "GET", "body"]
        assert service.bodies == [b"for one use"]
        assert [key_client.closed for key_client in made] == [True, True]


@pytest.mark.asyncio
async def test_a_new_key_does_not_read_a_plain_body_again(monkeypatch: pytest.MonkeyPatch) -> None:
    # The HTTPX2 client reads the first bytes of a plain iterator before the start of the request.
    async with _service() as service, _connected("httpx2", service, **ROOTS) as (_, client):
        clock = _Clock(monkeypatch)

        def body() -> Iterator[bytes]:
            yield b"for one "
            clock.passed = 61  # The lease ends.
            yield b"use"

        assert await _post(client, service.origin + "/items", body()) == 200
        assert service.methods == ["GET", "GET", "POST"]
        assert service.bodies == [b"for one use"]


@pytest.mark.asyncio
@each_library
async def test_a_key_that_ends_after_the_start_sends_no_protected_byte(
    library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock, start = _Clock(monkeypatch), _client.start
    reads, received = 0, bytearray()

    async def end_after_the_start(*arguments: Any) -> Any:
        started = await start(*arguments)
        clock.passed += 61
        return started

    async def body() -> AsyncIterator[bytes]:
        nonlocal reads
        reads += 1
        yield b"for one use"

    async def receive(request: web.Request) -> web.Response:
        with suppress(ConnectionResetError):
            async for part in request.content.iter_any():
                received.extend(part)
        return web.Response(status=400)

    monkeypatch.setattr(_client, "start", end_after_the_start)
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):
        service.on_post = receive
        # An upload in parts, and a whole request.
        for call in (_post(client, service.origin + "/items", body()), _get(client, service.origin + "/items")):
            with pytest.raises(TransportError) as captured:
                await call
            assert captured.value.code == "discovery_expired"
    assert (reads, received) == (0, b"")


# Outer HTTP


@pytest.mark.asyncio
@each_library
async def test_a_proxy_of_the_environment_is_not_used(library: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")  # Nothing listens there.
    async with _service() as service, _connected(library, service, trust_env=False, **ROOTS) as (_, client):
        assert await _get(client, service.origin + "/items") == b"ok"


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize(
    ("headers", "code"),
    [
        ({"content-type": "application/octet-stream"}, "outer_content_type"),
        ({"content-type": RESPONSE_MEDIA_TYPE, "content-encoding": "gzip"}, "outer_content_encoding"),
    ],
)
async def test_an_outer_reply_with_wrong_fields_is_refused(library: str, headers: dict[str, str], code: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):

        async def wrong(request: web.Request) -> web.Response:
            # Only the fields are wrong.
            return web.Response(headers=headers, body=(await service.send_ok(request)).body)

        service.on_post = wrong
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == code


@pytest.mark.asyncio
@each_library
async def test_an_outer_cookie_never_reaches_a_later_exchange(library: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):

        async def key(request: web.Request) -> web.Response:
            reply = await service.send_key(request)
            reply.set_cookie("from-get", "outer-secret")
            return reply

        async def ok(request: web.Request) -> web.Response:
            reply = await service.send_ok(request)
            reply.set_cookie("from-post", "outer-secret")
            return reply

        service.on_get, service.on_post = key, ok
        for _ in range(2):
            assert await _get(client, service.origin + "/items") == b"ok"
        assert service.methods == ["GET", "POST", "POST"]
        assert not any("cookie" in request.headers for request in service.requests)


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize(("key", "code"), [(ROOTS, "discovery_status"), (PINNED, "outer_status")], ids=["GET", "POST"])
async def test_a_redirect_is_not_followed(library: str, key: dict[str, Any], code: str) -> None:
    async with _service() as service, _connected(library, service, **key) as (_, client):

        async def redirect(request: web.Request) -> web.Response:
            await request.read()
            return web.Response(status=307, headers={"location": "/other"})

        service.on_get = service.on_post = redirect
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == code
        assert [request.path for request in service.requests] == ["/protected"]


@pytest.mark.asyncio
@each_library
@each_key_source
async def test_a_refused_reply_gives_its_connection_back(library: str, key: dict[str, Any]) -> None:
    async with _service() as service, _connected(library, service, connections=1, **key) as (_, client):

        async def refuse(request: web.Request) -> web.StreamResponse:
            await request.read()
            reply = web.StreamResponse(status=503)
            await reply.prepare(request)
            await reply.write(b"x")
            await asyncio.Event().wait()
            return reply

        service.on_get = service.on_post = refuse
        for _ in range(2):
            with pytest.raises(TransportError) as captured:
                await asyncio.wait_for(_get(client, service.origin + "/items"), 5)
            assert captured.value.status_code == 503


@pytest.mark.asyncio
@each_library
async def test_a_lost_reply_is_not_sent_again(library: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):

        async def lose(request: web.Request) -> web.Response:
            opened = await service.open(request)
            opened.right.close()
            assert request.transport is not None
            request.transport.abort()
            return web.Response()

        service.on_post = lose
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == "network_error"
        assert isinstance(captured.value.__cause__, (httpx2.HTTPError, aiohttp.ClientError))
        assert service.methods == ["GET", "POST"]
        service.on_post = service.send_ok
        assert await _get(client, service.origin + "/items") == b"ok"
        assert service.methods == ["GET", "POST", "POST"]


@pytest.mark.asyncio
@each_library
async def test_a_finite_body_waits_for_the_outer_end(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        sent, release = asyncio.Event(), asyncio.Event()

        async def hold(request: web.Request) -> web.StreamResponse:
            opened = await service.open(request)
            reply = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
            await reply.prepare(request)
            await reply.write(opened.right.protect(200, (), b"complete"))
            sent.set()
            await release.wait()
            return reply

        service.on_post = hold
        waiting = asyncio.create_task(_get(client, service.origin + "/items"))
        await sent.wait()
        done, _ = await asyncio.wait((waiting,), timeout=0.2)
        assert not done
        release.set()
        assert await waiting == b"complete"
        assert not client._streams  # noqa: SLF001


@pytest.mark.asyncio
@each_library
async def test_a_refusal_before_the_end_of_an_upload_reaches_the_app(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        refused = asyncio.Event()

        async def refuse(request: web.Request) -> web.Response:
            reader, start = StartReader(), None
            while start is None:
                _, start = reader.feed(await request.content.readany())
            reply = service.server.authenticate(start, PSK).refuse(503)
            refused.set()
            return web.Response(headers={"content-type": RESPONSE_MEDIA_TYPE}, body=reply)

        async def body() -> AsyncIterator[bytes]:
            await refused.wait()
            yield b"the server does not need this"

        service.on_post = refuse
        assert await asyncio.wait_for(_post(client, service.origin + "/items", body()), 5) == 503


@pytest.mark.asyncio
@each_library
async def test_an_upload_that_loses_its_connection_is_a_network_error(library: str) -> None:
    # As for a client that misses a refusal, because the server closed the connection first.
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        closed = asyncio.Event()

        async def lose(request: web.Request) -> web.Response:
            await request.content.readany()
            assert request.transport is not None
            request.transport.abort()
            closed.set()
            return web.Response()

        async def body() -> AsyncIterator[bytes]:
            await closed.wait()
            yield b"no server reads this"

        service.on_post = lose
        with pytest.raises(TransportError) as captured:
            await asyncio.wait_for(_post(client, service.origin + "/items", body()), 5)
        assert captured.value.code == "network_error"
        assert service.methods == ["POST"]


# The request body


@pytest.mark.asyncio
@each_library
async def test_each_part_of_a_live_upload_goes_out_at_once(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        received, arrived = bytearray(), asyncio.Event()

        async def read(request: web.Request) -> web.Response:
            starts, start, rest = StartReader(), None, b""
            while start is None:
                rest = await request.content.readany()
                assert rest, "the head of a live upload is a chunk of its own"
                used, start = starts.feed(rest)
                rest = rest[used:]
            _, reader, right = service.server.authenticate(start, PSK).admit(accepted=True)

            def take(wire: bytes) -> None:
                received.extend(b"".join(reader.feed(wire)))
                if received:
                    arrived.set()

            take(rest)
            async for wire in request.content.iter_any():
                take(wire)
            received.extend(b"".join(reader.finish()))
            return web.Response(headers={"content-type": RESPONSE_MEDIA_TYPE}, body=right.protect(200, (), b"ok"))

        async def body() -> AsyncIterator[bytes]:
            yield b"one"
            await asyncio.wait_for(arrived.wait(), 2)
            yield b"two"

        service.on_post = read
        assert await _post(client, service.origin + "/items", body()) == 200
        assert received == b"onetwo"


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize(("size", "whole"), [(0, True), (1000, True), (1024 * 1024, False)])
async def test_a_small_body_goes_out_as_one_whole_request(library: str, size: int, whole: bool) -> None:  # noqa: FBT001
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        assert await _post(client, service.origin + "/items", bytes(size)) == 200
        [request] = service.requests
        assert ("content-length" in request.headers, "transfer-encoding" in request.headers) == (whole, not whole)
        assert service.bodies == [bytes(size)]


@pytest.mark.asyncio
@each_library
async def test_a_small_body_has_the_limits_and_the_errors_of_an_upload(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, _):

        async def send_nothing(request: web.Request) -> web.Response:
            opened = await service.open(request)
            return web.Response(headers={"content-type": RESPONSE_MEDIA_TYPE}, body=opened.right.protect(204))

        service.on_post = send_nothing
        # max_body_len is not a limit of an upload.
        small = _new_client(library, endpoint, limits=Limits(max_body_len=1, max_request_bytes=2))
        url = service.origin + "/items"
        assert await _post(small, url, b"12") == 204
        for body, length, code in (
            (b"123", None, "limit_exceeded"),
            (b"1", "0", "limit_exceeded"),
            (b"1", "2", "invalid_configuration"),
        ):
            with pytest.raises(ProtocolError) as captured:
                await _post(small, url, body, headers={} if length is None else {"content-length": length})
            assert captured.value.code == code
        assert service.bodies == [b"12"]
        await _close(small)


@pytest.mark.asyncio
async def test_a_plain_body_that_fails_sends_nothing_and_closes_its_client(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _service() as service, _connected("httpx2", service, **PINNED) as (_, client):
        closed, close = list[Client](), Client.close

        def watched(key_client: Client) -> None:
            closed.append(key_client)
            close(key_client)

        def fails() -> Iterator[bytes]:
            yield b"first"
            raise OSError("the app cannot read its file")

        monkeypatch.setattr(Client, "close", watched)
        with pytest.raises(OSError, match="cannot read its file"):
            await _post(client, service.origin + "/items", fails())
        # An open one would keep the PSK for as long as the app keeps the error.
        assert len(closed) == 1
        assert service.methods == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "code"),
    [({"content-length": "x"}, "invalid_configuration"), ({}, "network_error")],
    ids=["no start", "no connection"],
)
async def test_an_error_before_the_upload_does_not_keep_a_plain_source_open(headers: dict[str, str], code: str) -> None:
    states = list[str]()

    def source() -> Iterator[bytes]:
        states.append("open")
        try:
            for _ in range(6):
                yield bytes(100_000)
        finally:
            states.append("closed")

    async with httpx2_adapter.HPKEEndpoint(NO_SERVER, **PINNED) as endpoint, _new_client("httpx2", endpoint) as client:
        with pytest.raises((ProtocolError, TransportError)) as captured:
            await _post(client, NO_SERVER, source(), headers=headers)
        # ``captured`` holds the error and its frames, as an app that logs it later does.
        assert (captured.value.code, states) == (code, ["open", "closed"])


@pytest.mark.asyncio
@each_library
async def test_an_error_of_the_app_body_comes_out_unchanged(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (_, client):
        fault = RuntimeError("the app cannot read its data")

        async def fails() -> AsyncIterator[bytes]:
            yield b"first"
            raise fault

        with pytest.raises(RuntimeError) as captured:
            await _post(client, service.origin + "/items", fails())
        assert captured.value is fault

        async def not_bytes() -> AsyncIterator[Any]:
            yield b"first"
            yield 5  # bytes(5) would send five zero bytes with no error

        with pytest.raises(TypeError, match="bytes-like object is required"):
            await _post(client, service.origin + "/items", not_bytes())


# Time limits


@pytest.mark.asyncio
@each_library
async def test_a_slow_key_get_raises_timeout_error(library: str) -> None:
    async with _service() as service, _connected(library, service, get_timeout_s=0.2, **ROOTS) as (endpoint, client):

        async def hold(_request: web.Request) -> web.Response:
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def hold_body(request: web.Request) -> web.StreamResponse:
            reply = web.StreamResponse(headers={"content-type": "application/octet-stream"})
            await reply.prepare(request)
            await reply.write(b"x")
            return await hold(request)

        for service.on_get in (hold, hold_body):
            for call in (endpoint.get_key(), _get(client, service.origin + "/items")):
                with pytest.raises(TimeoutError, match="key GET timed out"):
                    await call
        assert set(service.methods) == {"GET"}


@pytest.mark.asyncio
@each_library
async def test_the_endpoint_timeout_limits_the_post_and_not_the_key_get(library: str) -> None:
    async with _service() as service, _connected(library, service, timeout=0.3, **ROOTS) as (_, client):

        async def slow_key(request: web.Request) -> web.Response:
            await asyncio.sleep(0.6)
            return await service.send_key(request)

        async def slow_reply(request: web.Request) -> web.Response:
            await asyncio.sleep(0.6)
            return await service.send_ok(request)

        service.on_get, service.on_post = slow_key, slow_reply
        with pytest.raises(TransportError) as captured:
            await _get(client, service.origin + "/items")
        assert captured.value.code == "network_error"
        assert service.methods == ["GET", "POST"]
        # The limit of one request replaces it, and a live reply has no read limit.
        own: Any = 30 if library == "httpx2" else aiohttp.ClientTimeout(total=30)
        assert await _get(client, service.origin + "/items", timeout=own) == b"ok"
        async with client.stream("GET", service.origin + "/items") as reply:
            assert await reply.read() == b"ok"


# Close


@pytest.mark.asyncio
@each_library
@each_key_source
async def test_a_closed_endpoint_refuses_each_new_call(library: str, key: dict[str, Any]) -> None:
    async with _service() as service, _connected(library, service, **key) as (endpoint, client):
        await _close(endpoint)
        await _close(endpoint)
        assert _pool_is_closed(endpoint)
        for call in (endpoint.get_key(), _get(client, service.origin + "/items")):
            with pytest.raises(StateError, match="endpoint is closed"):
                await call
        assert service.methods == []


@pytest.mark.asyncio
@each_library
async def test_an_endpoint_close_ends_the_calls_that_wait_for_the_key(library: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (endpoint, client):
        entered = asyncio.Event()

        async def hold(_request: web.Request) -> web.Response:
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        service.on_get = hold
        # A CancelledError would leave a task group with no error, and the work would be lost.
        with pytest.raises(ExceptionGroup) as captured:
            async with asyncio.TaskGroup() as group:
                for _ in range(2):
                    group.create_task(_get(client, service.origin + "/items"))
                await entered.wait()
                await _close(endpoint)
        assert captured.group_contains(StateError, match="endpoint is closed")
        assert service.methods == ["GET"]


@pytest.mark.asyncio
@each_library
async def test_a_cancelled_close_during_a_key_get_leaves_no_connection_open(
    library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (endpoint, client):
        clock = _Clock(monkeypatch)
        await asyncio.gather(*(_get(client, service.origin + "/items") for _ in range(3)))
        assert service.open_connections() > 1  # The key GET uses one, and the others are idle.
        clock.passed = 61
        entered = asyncio.Event()

        async def hold(_request: web.Request) -> web.Response:
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        service.on_get = hold
        call = asyncio.create_task(_get(client, service.origin + "/items"))
        await entered.wait()
        closing = asyncio.create_task(_close(endpoint))
        await asyncio.sleep(0)
        closing.cancel()
        with suppress(asyncio.CancelledError):
            await closing
        with pytest.raises(StateError):
            await call
        assert await service.sees_no_connection()


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("turns", range(1, 6))
@pytest.mark.parametrize("owner", ["client", "endpoint"])
async def test_a_cancelled_close_leaves_no_connection_open(library: str, owner: str, turns: int) -> None:
    # Count the connections at the server. A flag of the HTTP library is no proof: HTTPX2 sets it before it closes them.
    # With one connection, the cancel can come too late to do harm.
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, client):
        service.on_post = service.send_live
        started = asyncio.Semaphore(0)

        async def read() -> None:
            async with client.stream("GET", service.origin + "/items") as reply:
                async for _event in reply.iter_sse():
                    started.release()

        readers = [asyncio.create_task(read()) for _ in range(3)]
        for _ in readers:
            await asyncio.wait_for(started.acquire(), 5)
        assert service.open_connections() == 3
        closing = asyncio.create_task(_close(client if owner == "client" else endpoint))
        await _cancel_after(turns, closing)
        if owner == "client":
            await _close(client)  # A cancel can stop the close of a client. The next one ends the work.
        done, late = await asyncio.wait(readers, timeout=5)
        assert not late, "a live reply goes on"
        assert all(isinstance(reader.exception(), (StateError, TransportError)) for reader in done)
        assert await service.sees_no_connection()


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("turns", range(1, 11))
async def test_a_cancel_in_the_exit_of_a_live_reply_lets_the_next_call_start(library: str, turns: int) -> None:
    # The next call waits for the one connection before the exit.
    async with _service() as service, _connected(library, service, connections=1, **PINNED) as (_, client):
        service.on_post = service.send_live
        inside, leave = asyncio.Event(), asyncio.Event()

        async def use() -> None:
            async with client.stream("GET", service.origin + "/items") as reply:
                await anext(reply.iter_sse())
                inside.set()
                await leave.wait()

        using = asyncio.create_task(use())
        await asyncio.wait_for(inside.wait(), 5)
        service.on_post = service.send_ok
        following = asyncio.create_task(_get(client, service.origin + "/items"))
        await asyncio.sleep(0.05)
        leave.set()
        await _cancel_after(turns, using)
        assert await asyncio.wait_for(following, 5) == b"ok"


@pytest.mark.asyncio
@each_library
async def test_a_whole_reply_gives_its_connection_back_before_its_exit(library: str) -> None:
    async with _service() as service, _connected(library, service, connections=1, **PINNED) as (_, client):
        url = service.origin + "/items"
        async with client.stream("GET", url) as reply:
            assert await reply.read() == b"ok"
            assert await asyncio.wait_for(_get(client, url), 5) == b"ok"


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("connection", ["kept", "new"])
async def test_a_cancelled_call_lets_the_next_call_start(library: str, connection: str) -> None:
    # The next call waits for the one connection from the start. The cancel comes one turn of the loop later each time,
    # until a call ends before its cancel. With HTTPX (httpcore 1.0.9), most runs of "new" fail.
    async with _service() as service, _connected(library, service, connections=1, **PINNED) as (_, client):

        async def reply(request: web.Request) -> web.Response:
            answer = await service.send_ok(request)
            if connection == "new":
                answer.force_close()
            return answer

        service.on_post = reply
        url = service.origin + "/items"
        turns, cancelled = 0, True
        while cancelled:
            turns += 1
            call = asyncio.create_task(_get(client, url))
            following = asyncio.create_task(_get(client, url))
            await _cancel_after(turns, call)
            cancelled = call.cancelled()
            assert await asyncio.wait_for(following, 5) == b"ok", f"after a cancel at turn {turns}"
        assert turns > 5


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("owner", ["client", "endpoint"])
async def test_a_close_during_start_sends_no_request(library: str, owner: str, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, client):
        start = _client.start

        async def close_after_start(*arguments: Any) -> Any:
            started = await start(*arguments)
            await _close(client if owner == "client" else endpoint)
            return started

        monkeypatch.setattr(_client, "start", close_after_start)
        with pytest.raises(StateError, match=f"{owner} is closed"):
            await _get(client, service.origin + "/items")
        assert service.methods == []


@pytest.mark.asyncio
@each_library
async def test_an_endpoint_close_ends_a_post_and_a_call_that_waits_for_a_connection(library: str) -> None:
    async with _service() as service, _connected(library, service, connections=1, **PINNED) as (endpoint, client):
        entered = asyncio.Event()
        opened: list[OpenedRequest] = []

        async def hold(request: web.Request) -> web.Response:
            opened.append(await service.open(request))
            entered.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        service.on_post = hold
        sent = asyncio.create_task(_get(client, service.origin + "/items"))
        await entered.wait()
        waiting = asyncio.create_task(_get(client, service.origin + "/items"))
        await asyncio.sleep(0.1)
        await _close(endpoint)
        with pytest.raises(TransportError) as captured:
            await asyncio.wait_for(sent, 5)
        assert captured.value.code == "network_error"
        with pytest.raises(StateError, match="endpoint is closed"):
            await asyncio.wait_for(waiting, 5)
        assert len(opened) == 1


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("phase", ["key", "reply"])
async def test_a_closed_client_gives_no_reply(library: str, phase: str) -> None:
    async with _service() as service, _connected(library, service, **ROOTS) as (_, client):
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold_key(request: web.Request) -> web.Response:
            entered.set()
            await release.wait()
            return await service.send_key(request)

        async def hold_reply(request: web.Request) -> web.Response:
            entered.set()
            await release.wait()
            return await service.send_ok(request)

        if phase == "key":
            service.on_get = hold_key
        else:
            service.on_post = hold_reply
        call = asyncio.create_task(_get(client, service.origin + "/items"))
        await entered.wait()
        await _close(client)
        release.set()
        with pytest.raises(StateError, match="client is closed"):
            await call
        assert service.methods == ["GET"] + ["POST"] * (phase == "reply")
        assert client._psk == b""  # noqa: SLF001


@pytest.mark.asyncio
@each_library
async def test_a_live_reply_ends_with_its_client_or_its_endpoint(library: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, client):

        async def events(request: web.Request) -> web.StreamResponse:
            opened = await service.open(request)
            writer, start = opened.right.begin(200, (Header("content-type", "text/event-stream"),))
            reply = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
            await reply.prepare(request)
            await reply.write(start + writer.seal_event(b"data: 1\n\n"))
            await asyncio.Event().wait()
            return reply

        service.on_post = events
        other = _new_client(library, endpoint)
        with pytest.raises(StateError, match="use stream"):
            await _get(client, service.origin + "/items")
        url = service.origin + "/items"
        async with client.stream("GET", url) as first, other.stream("GET", url) as second:
            first_events, second_events = first.iter_sse(), second.iter_sse()
            assert await anext(first_events) == await anext(second_events) == b"data: 1\n\n"
            await _close(client)
            with pytest.raises(StateError, match="closed"):
                await asyncio.wait_for(anext(first_events), 3)
            await _close(endpoint)
            with pytest.raises(TransportError) as captured:
                await asyncio.wait_for(anext(second_events), 3)
            assert captured.value.code == "network_error"
        await _close(other)


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize(("owner", "phase"), [("client", "event"), ("endpoint", "start"), ("endpoint", "event")])
async def test_a_close_wakes_a_call_that_reads_a_reply(library: str, owner: str, phase: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, client):
        sent = asyncio.Event()

        async def events(request: web.Request) -> web.StreamResponse:
            opened = await service.open(request)
            writer, start = opened.right.begin(200, (Header("content-type", "text/event-stream"),))
            reply = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
            await reply.prepare(request)
            await reply.write(start + writer.seal_event(b"data: 1\n\n") if phase == "event" else start[:5])
            sent.set()
            await asyncio.Event().wait()
            return reply

        async def read() -> None:
            async with client.stream("GET", service.origin + "/items") as reply:
                async for _ in reply.iter_sse():
                    pass

        service.on_post = events
        call = asyncio.create_task(read())
        await sent.wait()
        await asyncio.sleep(0.05)
        await _close(client if owner == "client" else endpoint)
        done, _ = await asyncio.wait((call,), timeout=3)
        call.cancel()
        assert done
        with pytest.raises(StateError if owner == "client" else TransportError) as captured:
            await call
        assert captured.value.code == ("state_consumed" if owner == "client" else "network_error")


@pytest.mark.asyncio
@each_library
@pytest.mark.parametrize("owner", ["client", "endpoint"])
async def test_a_close_stops_an_upload_that_runs(library: str, owner: str) -> None:
    async with _service() as service, _connected(library, service, **PINNED) as (endpoint, client):
        running = asyncio.Event()

        async def source() -> AsyncIterator[bytes]:
            while True:
                yield b"a" * 65536
                running.set()
                await asyncio.sleep(0)

        call = asyncio.create_task(_post(client, service.origin + "/items", source()))
        await running.wait()
        await _close(client if owner == "client" else endpoint)
        done, _ = await asyncio.wait((call,), timeout=3)
        call.cancel()
        assert done
        with pytest.raises((StateError, TransportError)):
            await call


@pytest.mark.asyncio
async def test_a_form_whose_source_is_cancelled_ends_the_call() -> None:
    async with _service() as service, _connected("aiohttp", service, **PINNED) as (_, client):

        async def source() -> AsyncIterator[bytes]:
            yield b"a"
            raise asyncio.CancelledError

        form = aiohttp.FormData()
        form.add_field("upload", source(), filename="x.bin")
        with pytest.raises(TransportError):
            await asyncio.wait_for(client.post(service.origin + "/items", data=form), 3)


@pytest.mark.asyncio
@each_library
async def test_a_reply_with_a_bad_start_gives_its_connection_back(library: str) -> None:
    async with _service() as service, _connected(library, service, connections=1, **PINNED) as (_, client):

        async def bad(request: web.Request) -> web.StreamResponse:
            await request.read()
            reply = web.StreamResponse(headers={"content-type": RESPONSE_MEDIA_TYPE})
            await reply.prepare(request)
            await reply.write(b"\xff" * 200)  # a nonce, and a chunk length over the limit
            await asyncio.Event().wait()
            return reply

        service.on_post = bad
        # A kept error keeps its call alive, so that only a close frees the connection.
        errors: list[ProtocolError] = []
        for _ in range(2):
            with pytest.raises(ProtocolError) as captured:
                await asyncio.wait_for(_get(client, service.origin + "/items"), 3)
            errors.append(captured.value)
        assert [error.code for error in errors] == ["malformed_envelope"] * 2


@each_library
@each_key_source
def test_an_endpoint_belongs_to_one_event_loop(library: str, key: dict[str, Any]) -> None:
    made: list[Any] = []

    async def first() -> None:
        made.append(_endpoint(library, NO_SERVER, **key))
        if key is PINNED:
            await made[0].get_key()
        else:
            with pytest.raises(TransportError) as captured:
                await made[0].get_key()
            assert captured.value.code == "discovery_network"

    async def second() -> None:
        for call in (made[0].get_key(), _close(made[0])):
            with pytest.raises(StateError, match="another event loop"):
                await call

    with asyncio.Runner() as owner:
        owner.run(first())
        with asyncio.Runner() as other:
            other.run(second())
        assert not _pool_is_closed(made[0])
        owner.run(_close(made[0]))
        assert _pool_is_closed(made[0])
