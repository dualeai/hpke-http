"""Real TLS checks that a complete SSE event arrives before app completion."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

import aiohttp
import pytest
import trustme
import uvicorn
from starlette.types import ASGIApp, Receive, Scope, Send

from hpke_http import TransportError, _native
from hpke_http.middleware.aiohttp import HPKEClientSession
from hpke_http.middleware.aiohttp import HPKEEndpoint as AiohttpEndpoint
from hpke_http.middleware.aiohttp import HPKEStreamResponse as AiohttpStreamResponse
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx2 import HPKEAsyncClient
from hpke_http.middleware.httpx2 import HPKEEndpoint as Httpx2Endpoint
from hpke_http.middleware.httpx2 import HPKEStreamResponse as Httpx2StreamResponse
from hpke_http.testing import LocalKeys, make_local_keys

PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"live-tenant"


@asynccontextmanager
async def live_host(app: HPKEMiddleware, path: Path) -> AsyncGenerator[tuple[str, ssl.SSLContext], None]:
    ca = trustme.CA()
    cert = ca.issue_cert("127.0.0.1", "localhost")
    cert_path = path / "cert.pem"
    key_path = path / "key.pem"
    cert.cert_chain_pems[0].write_to_path(cert_path)
    cert.private_key_pem.write_to_path(key_path)
    client_tls = ssl.create_default_context()
    ca.configure_trust(client_tls)  # pyright: ignore[reportUnknownMemberType]
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        ssl_certfile=str(cert_path),
        ssl_keyfile=str(key_path),
        lifespan="off",
        log_level="error",
        ws_max_size=_native.MAX_CLIENT_MESSAGE,
        ws_per_message_deflate=False,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:

        async def wait_until_started() -> None:
            while not server.started:
                if task.done():
                    await task
                await asyncio.sleep(0.001)

        await asyncio.wait_for(wait_until_started(), 5)
        listener = server.servers[0].sockets[0]
        port = listener.getsockname()[1]
        yield f"https://127.0.0.1:{port}/protected", client_tls
    finally:
        # should_exit costs 0.1 to 0.2 s: uvicorn reads it every 0.1 s, then its shutdown sleeps 0.1 s.
        # uvicorn has no public way to stop at once, so wait on its undocumented server_state, as its shutdown does.
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        server.servers[0].close()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while server.server_state.connections or server.server_state.tasks:
            assert loop.time() < deadline, "the server kept a connection or call open"
            await asyncio.sleep(0.001)
        app.close()


def _middleware(app: ASGIApp, keys: LocalKeys) -> HPKEMiddleware:
    return HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        lambda _id, _scope: PSK,
        lambda _id, _deadline, _scope: True,
        transport_path="/protected",
        expected_authority="api.example.test",
    )


@pytest.mark.asyncio
async def test_both_clients_discover_over_https_and_reject_untrusted_tls(tmp_path: Path) -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["path"] == "/items"
        assert (await receive())["type"] == "http.request"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"discovered", "more_body": False})

    keys = make_local_keys()
    async with live_host(_middleware(app, keys), tmp_path) as (endpoint, client_tls):
        async with Httpx2Endpoint(endpoint, trusted_roots=[keys.root_public_key], verify=client_tls) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID, target_origin="https://api.example.test") as client:
                assert (await client.get("https://api.example.test/items")).content == b"discovered"
        connector = aiohttp.TCPConnector(ssl=client_tls)
        async with AiohttpEndpoint(endpoint, trusted_roots=[keys.root_public_key], connector=connector) as source:
            async with HPKEClientSession(source, PSK, PSK_ID, target_origin="https://api.example.test") as client:
                assert await (await client.get("https://api.example.test/items")).read() == b"discovered"
        async with Httpx2Endpoint(endpoint, trusted_roots=[keys.root_public_key]) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID, target_origin="https://api.example.test") as client:
                with pytest.raises(TransportError) as captured:
                    await client.get("https://api.example.test/items")
                assert captured.value.code == "discovery_network"
        async with AiohttpEndpoint(endpoint, trusted_roots=[keys.root_public_key]) as source:
            async with HPKEClientSession(source, PSK, PSK_ID, target_origin="https://api.example.test") as client:
                with pytest.raises(TransportError) as captured:
                    await client.get("https://api.example.test/items")
                assert captured.value.code == "discovery_network"


@asynccontextmanager
async def _live_client(
    app: ASGIApp, library: str, path: Path
) -> AsyncGenerator[HPKEAsyncClient | HPKEClientSession, None]:
    """Serve one app over TLS and give a client of one library for it."""
    keys = make_local_keys()
    pin = keys.server_public_key
    origin = "https://api.example.test"
    async with live_host(_middleware(app, keys), path) as (endpoint, tls):
        if library == "httpx2":
            async with (
                Httpx2Endpoint(endpoint, pinned_key=pin, verify=tls) as source,
                HPKEAsyncClient(source, PSK, PSK_ID, target_origin=origin) as client,
            ):
                yield client
        else:
            connector = aiohttp.TCPConnector(ssl=tls)
            async with (
                AiohttpEndpoint(endpoint, pinned_key=pin, connector=connector) as source,
                HPKEClientSession(source, PSK, PSK_ID, target_origin=origin) as client,
            ):
                yield client


def _status(response: Httpx2StreamResponse | AiohttpStreamResponse) -> int:
    return response.status if isinstance(response, AiohttpStreamResponse) else response.status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["httpx2", "aiohttp"])
async def test_each_checked_event_arrives_before_app_finishes(library: str, tmp_path: Path) -> None:
    release_second = asyncio.Event()
    release_end = asyncio.Event()
    app_finished = asyncio.Event()

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        request = await receive()
        assert request["type"] == "http.request"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream; charset=utf-8"), (b"content-length", b"99")],
            }
        )
        await send({"type": "http.response.body", "body": b": keepalive\r\n\r\n", "more_body": True})
        await release_second.wait()
        await send({"type": "http.response.body", "body": b"data: two\n\n", "more_body": True})
        await release_end.wait()
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        app_finished.set()

    async with _live_client(app, library, tmp_path) as client:
        async with AsyncExitStack() as stack:
            stream = client.stream("GET", "https://api.example.test/events")
            response = await asyncio.wait_for(stack.enter_async_context(stream), 5)
            assert _status(response) == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = response.iter_sse()
            assert await asyncio.wait_for(anext(events), 5) == b": keepalive\n\n"
            assert not app_finished.is_set()
            release_second.set()
            assert await asyncio.wait_for(anext(events), 5) == b"data: two\n\n"
            assert not app_finished.is_set()
            release_end.set()
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(events), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["httpx2", "aiohttp"])
async def test_live_context_exit_stops_the_server_call(library: str, tmp_path: Path) -> None:
    app_stopped = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": b": ready\n\n", "more_body": True})
        try:
            await asyncio.Event().wait()
        finally:
            app_stopped.set()

    async with _live_client(app, library, tmp_path) as client:
        async with AsyncExitStack() as stack:
            stream = client.stream("GET", "https://api.example.test/events")
            response = await asyncio.wait_for(stack.enter_async_context(stream), 5)
            assert await asyncio.wait_for(anext(response.iter_sse()), 5) == b": ready\n\n"
        await asyncio.wait_for(app_stopped.wait(), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("library", ["httpx2", "aiohttp"])
async def test_finite_status_is_checked_at_stream_entry(library: str, tmp_path: Path) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 422, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"invalid", "more_body": False})

    async with _live_client(app, library, tmp_path) as client:
        async with client.stream("GET", "https://api.example.test/invalid") as response:
            assert _status(response) == 422 and response.mode == "finite"
            assert await response.read() == b"invalid"
