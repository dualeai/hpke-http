"""Protected sockets from the aiohttp client to the middleware, over TLS on a real host."""

from __future__ import annotations

import asyncio
import ssl
import warnings
import weakref
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp
import pytest
from aiohttp import WSMsgType, web
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.types import ASGIApp
from starlette.websockets import WebSocket, WebSocketDisconnect

from hpke_http import ProtocolError, StateError, TransportError, _native
from hpke_http.middleware import _socket
from hpke_http.middleware.aiohttp import (
    HPKEClientSession,
    HPKEEndpoint,
    HPKEWebSocketRefusedError,
)
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.testing import make_local_keys
from tests.freed import is_freed, without_the_collector
from tests.test_live_sse import live_host

PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"live-tenant"
ORIGIN = "https://api.example.test"
LIVE = "wss://api.example.test/live"
KEYS = make_local_keys()


async def _echo(websocket: WebSocket) -> None:
    asked: list[str] = websocket.scope["subprotocols"]
    await websocket.accept(subprotocol=asked[0] if asked else None, headers=[(b"x-room", b"1")])
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            text = message.get("text")
            await (websocket.send_bytes(message["bytes"]) if text is None else websocket.send_text(text))
    except WebSocketDisconnect:
        return


def _app(handler: Callable[[WebSocket], object]) -> ASGIApp:
    return Starlette(routes=[WebSocketRoute("/live", handler)])


@asynccontextmanager
async def _client(
    app: ASGIApp, path: Path, **options: object
) -> AsyncGenerator[tuple[HPKEClientSession, HPKEEndpoint]]:
    settings: dict[str, object] = {
        "psk_resolver": lambda *_: PSK,  # pyright: ignore[reportUnknownLambdaType]
        "replay_admitter": lambda *_: True,  # pyright: ignore[reportUnknownLambdaType]
        **options,
    }
    middleware = HPKEMiddleware(
        app,
        KEYS.server_private_key,
        KEYS.key_record,
        transport_path="/protected",
        expected_authority="api.example.test",
        **settings,  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    )
    async with asyncio.timeout(60), live_host(middleware, path) as (endpoint, tls), _to(endpoint, tls) as both:
        yield both


@asynccontextmanager
async def _to(endpoint: str, tls: ssl.SSLContext) -> AsyncGenerator[tuple[HPKEClientSession, HPKEEndpoint]]:
    connector = aiohttp.TCPConnector(ssl=tls)
    async with (
        HPKEEndpoint(endpoint, trusted_roots=[KEYS.root_public_key], connector=connector) as source,
        HPKEClientSession(source, PSK, PSK_ID, target_origin=ORIGIN) as client,
    ):
        yield client, source


async def test_messages_of_each_size_go_both_ways(tmp_path: Path) -> None:
    async with _client(_app(_echo), tmp_path) as (client, _):
        async with client.ws_connect(LIVE, protocols=["chat", "log"], params={"room": 1}) as socket:
            assert (socket.protocol, socket.headers["x-room"]) == ("chat", "1")
            assert (socket.closed, socket.close_code) == (False, None)
            # The last size needs many frames.
            for size in (0, 1, 1_000_000):
                await socket.send_bytes(bytes(size))
                assert await socket.receive_bytes() == bytes(size)
            await socket.send_str("héllo")
            assert await socket.receive_str() == "héllo"
            await socket.send_json({"a": [1]})
            assert await socket.receive_json() == {"a": [1]}
            with pytest.raises(aiohttp.WSMessageTypeError):
                await socket.send_str("x")
                await socket.receive_bytes()
            # A time limit loses no message.
            with pytest.raises(TimeoutError):
                await socket.receive(timeout=0.01)
            await socket.send_str("after")
            assert await socket.receive_str(timeout=10) == "after"
        assert (socket.closed, socket.close_code) == (True, 1000)
        assert await socket.close() is False
        assert (await socket.receive()).type is WSMsgType.CLOSED
        with pytest.raises(aiohttp.ClientConnectionResetError):
            await socket.send_str("late")


async def test_a_nearly_full_head_passes_the_host_limit(tmp_path: Path) -> None:
    # live_host has the settings of the guide.
    token = "t" * (_native.DEFAULT_MAX_HEADER_BYTES - 1_000)

    async def app(websocket: WebSocket) -> None:
        await websocket.accept(headers=[(b"x-token", websocket.headers["x-token"].encode())])

    async with _client(_app(app), tmp_path) as (client, _):
        async with client.ws_connect(LIVE, headers={"x-token": token}) as socket:
            assert socket.headers["x-token"] == token
            assert (await socket.receive()).type is WSMsgType.CLOSE


async def test_the_close_of_the_app_ends_the_loop(tmp_path: Path) -> None:
    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        for number in range(3):
            await websocket.send_text(str(number))
        await websocket.close(4001, "bye")

    async with _client(_app(app), tmp_path) as (client, _):
        socket = await client.ws_connect("https://api.example.test/live")
        assert [message.data async for message in socket] == ["0", "1", "2"]
        assert (socket.closed, socket.close_code) == (True, 4001)

        socket = await client.ws_connect(LIVE)
        messages = [await socket.receive() for _ in range(5)]
        assert messages[3] == (WSMsgType.CLOSE, 4001, "bye")
        assert messages[4].type is WSMsgType.CLOSED


async def test_a_cancel_after_the_close_of_the_app_does_not_lose_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()
    close_outer = _socket.SocketCore._close_outer  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    async def held(core: _socket.SocketCore, error: BaseException | None) -> None:
        await gate.wait()
        await close_outer(core, error)

    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.close(4001, "bye")

    monkeypatch.setattr(_socket.SocketCore, "_close_outer", held)
    async with _client(_app(app), tmp_path) as (client, _):
        socket = await client.ws_connect(LIVE)
        # The Close is here, and the outer connection is still open.
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):
                await socket.receive()
        assert (socket.closed, socket.close_code) == (False, 4001)
        gate.set()
        assert await socket.receive() == (WSMsgType.CLOSE, 4001, "bye")
        assert (await socket.receive()).type is WSMsgType.CLOSED


async def test_the_app_gets_the_close_of_the_client(tmp_path: Path) -> None:
    ends: list[tuple[int, str | None]] = []

    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        with pytest.raises(WebSocketDisconnect) as end:
            await websocket.receive_text()
        ends.append((end.value.code, end.value.reason))

    async with _client(_app(app), tmp_path) as (client, _):
        async with client.ws_connect(LIVE) as socket:
            with pytest.raises(ProtocolError):
                await socket.close(code=1005)
            await socket.close(code=3000, message=b"done")
        assert ends == [(3000, "done")]


async def test_a_refusal_is_a_handshake_error_with_its_body(tmp_path: Path) -> None:
    async def app(websocket: WebSocket) -> None:
        await websocket.send_denial_response(JSONResponse({"why": "policy"}, 429, {"retry-after": "5"}))

    async with _client(_app(app), tmp_path) as (client, _):
        with pytest.raises(aiohttp.WSServerHandshakeError) as captured:
            await client.ws_connect(LIVE)
        error = captured.value
        assert isinstance(error, HPKEWebSocketRefusedError)
        assert (error.status, error.body) == (429, b'{"why":"policy"}')
        assert error.headers is not None
        assert error.headers["retry-after"] == "5"
        # No route: Starlette closes the socket before its accept.
        with pytest.raises(HPKEWebSocketRefusedError) as captured_route:
            await client.ws_connect("wss://api.example.test/other")
        assert captured_route.value.status == 403


async def test_a_server_that_does_not_know_the_psk(tmp_path: Path) -> None:
    def unknown(*_: object) -> bytes:
        raise LookupError

    async with _client(_app(_echo), tmp_path, psk_resolver=unknown) as (client, _):
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(LIVE)
        assert (captured.value.code, captured.value.close_code) == ("outer_closed", 4422)


async def test_an_app_that_does_not_answer(tmp_path: Path) -> None:
    ended = asyncio.Event()

    async def app(websocket: WebSocket) -> None:
        await websocket.receive()
        assert (await websocket.receive())["code"] == 1006
        ended.set()

    async with _client(_app(app), tmp_path) as (client, _):
        with pytest.raises(TimeoutError):
            await client.ws_connect(LIVE, open_timeout_s=0.5)
        await ended.wait()


async def test_a_call_can_be_the_coroutine_of_a_task(tmp_path: Path) -> None:
    """aiohttp permits this for its own requests and sockets."""

    async def item(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True})

    app = Starlette(routes=[WebSocketRoute("/live", _echo), Route("/items", item)])
    async with _client(app, tmp_path) as (client, _):
        async with asyncio.TaskGroup() as group:
            asked = group.create_task(client.get(f"{ORIGIN}/items"))
            opened = group.create_task(client.ws_connect(LIVE))
        assert await asked.result().json() == {"ok": True}
        async with opened.result() as socket:
            await socket.send_str("x")
            assert await socket.receive_str() == "x"


async def test_a_call_that_ends_before_its_start_gives_no_warning() -> None:
    """Python warns about each coroutine that nobody awaited, also about one inside the call."""
    async with (
        HPKEEndpoint("https://service.example.test/protected", pinned_key=KEYS.server_public_key) as endpoint,
        HPKEClientSession(endpoint, PSK, PSK_ID, target_origin=ORIGIN) as client,
    ):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            for call in (client.get(f"{ORIGIN}/items"), client.ws_connect(LIVE)):
                task = asyncio.create_task(call)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            client.get(f"{ORIGIN}/items").close()
            client.ws_connect(LIVE).close()
        assert not seen


async def test_a_cancelled_task_of_a_call_frees_the_body_at_once(tmp_path: Path) -> None:
    class Form(dict[str, str]):
        """A plain dict cannot have a weak reference."""

    asked = asyncio.Event()

    async def never(_request: Request) -> JSONResponse:
        asked.set()
        await asyncio.Event().wait()
        raise AssertionError

    app = Starlette(routes=[Route("/items", never, methods=["POST"])])
    async with _client(app, tmp_path) as (client, _):
        form = Form(name="value")
        seen = weakref.ref(form)
        with without_the_collector():
            task = asyncio.create_task(client.post(f"{ORIGIN}/items", data=form))
            del form
            await asked.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            del task
            assert await is_freed(seen)


@pytest.mark.parametrize("closes", ["client", "endpoint"])
async def test_a_close_of_the_client_or_the_endpoint_cuts_an_open_socket(closes: str, tmp_path: Path) -> None:
    ends: asyncio.Queue[int] = asyncio.Queue()

    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        ends.put_nowait((await websocket.receive()).get("code", 0))

    async with _client(_app(app), tmp_path) as (client, source):
        socket = await client.ws_connect(LIVE)
        waiting = asyncio.create_task(socket.receive())
        await asyncio.sleep(0)
        await (client.close() if closes == "client" else source.close())
        assert (await waiting).type is WSMsgType.CLOSED
        assert (socket.closed, socket.close_code) == (True, 1006)
        assert await ends.get() == 1006
        with pytest.raises(StateError):
            await client.ws_connect(LIVE)


async def test_a_cancelled_open_leaves_nothing_open(tmp_path: Path) -> None:
    asked, ended = asyncio.Event(), asyncio.Event()

    async def app(websocket: WebSocket) -> None:
        asked.set()
        await websocket.receive()
        await websocket.receive()
        ended.set()

    async with _client(_app(app), tmp_path) as (client, _):
        opening = asyncio.ensure_future(client.ws_connect(LIVE))
        await asked.wait()
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        await ended.wait()


@pytest.mark.parametrize(
    ("url", "code"),
    [("wss://other.example.test/live", "invalid_target"), ("ws://api.example.test/live", "invalid_target")],
)
async def test_a_wrong_target_opens_nothing(url: str, code: str) -> None:
    async with (
        HPKEEndpoint("https://127.0.0.1:1/protected", pinned_key=KEYS.server_public_key) as source,
        HPKEClientSession(source, PSK, PSK_ID, target_origin=ORIGIN) as client,
    ):
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(url)
        assert captured.value.code == code
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(LIVE)
        assert captured.value.code == "network_error"


async def test_a_pong_keeps_a_quiet_socket_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Client and server run in this process, so both have these times.
    monkeypatch.setattr(_native, "SOCKET_PING_SECS", 0.1)
    async with _client(_app(_echo), tmp_path) as (client, _):
        async with client.ws_connect(LIVE) as socket:
            await asyncio.sleep(1)
            await socket.send_str("still here")
            assert await socket.receive_str() == "still here"


async def test_a_slow_reader_stops_the_server_and_loses_nothing(tmp_path: Path) -> None:
    count, part = 60, bytes(200_000)

    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        for number in range(count):
            await websocket.send_bytes(number.to_bytes(4, "big") + part)
        await websocket.close()

    async with _client(_app(app), tmp_path) as (client, _):
        async with client.ws_connect(LIVE) as socket:
            await asyncio.sleep(0.5)
            got = [int.from_bytes(message.data[:4], "big") async for message in socket]
            assert got == list(range(count))
            assert socket.close_code == 1000


# An endpoint that is not an endpoint


@asynccontextmanager
async def _other_server(handler: Callable[[web.Request], object]) -> AsyncGenerator[HPKEClientSession]:
    """Serve one path on plain HTTP. The endpoint class needs HTTPS, so the test changes the URL after its check."""
    app = web.Application()
    app.router.add_get("/protected", handler)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host = runner.addresses[0]
    try:
        async with (
            HPKEEndpoint("https://127.0.0.1/protected", pinned_key=KEYS.server_public_key) as source,
            HPKEClientSession(source, PSK, PSK_ID, target_origin=ORIGIN) as client,
        ):
            url = client._endpoint.with_scheme("http").with_port(host[1])  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            client._endpoint = url  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            async with asyncio.timeout(20):
                yield client
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("status", [200, 302, 403, 503])
async def test_an_outer_reply_that_is_no_websocket(status: int) -> None:
    calls = 0

    async def handler(_request: web.Request) -> web.Response:
        nonlocal calls
        calls += 1
        return web.Response(status=status, headers={"location": "/protected"} if status == 302 else None)

    async with _other_server(handler) as client:
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(LIVE)
        assert (captured.value.code, captured.value.status_code) == ("outer_status", status)
    # No redirect.
    assert calls == 1


@pytest.mark.parametrize("protocols", [["chat", "chat"], ["chat,log"], ["chat log"], [""]])
async def test_the_client_refuses_a_wrong_subprotocol(protocols: list[str], tmp_path: Path) -> None:
    async with _client(_app(_echo), tmp_path) as (client, _):
        with pytest.raises(ProtocolError) as captured:
            await client.ws_connect(LIVE, protocols=protocols)
        assert captured.value.code == "invalid_configuration"
        with pytest.raises(TypeError, match="protocols"):
            await client.ws_connect(LIVE, protocols="chat")


async def test_a_websocket_with_no_subprotocol() -> None:
    got: list[aiohttp.WSMessage] = []

    async def handler(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        got.append(await socket.receive())
        return socket

    async with _other_server(handler) as client:
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(LIVE)
        assert captured.value.code == "outer_subprotocol"
    # The client sent no protected byte.
    assert [message.type for message in got] == [WSMsgType.CLOSE]


# The largest message of a server, which the client must read: the nonce, the length of the chunk, and the chunk.
LARGEST_ANSWER = bytes(32) + (0x8000_0000 | 65_552).to_bytes(4, "big") + bytes(65_552)


@pytest.mark.parametrize(
    ("answer", "code"),
    [(b"", "malformed_envelope"), (bytes(100), "authentication_failed"), (LARGEST_ANSWER, "authentication_failed")],
    ids=["empty", "short", "largest"],
)
async def test_a_bad_answer_closes_with_4400(answer: bytes, code: str) -> None:
    codes: list[int | None] = []

    async def handler(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse(protocols=[_native.SOCKET_PROTOCOL])
        await socket.prepare(request)
        first = await socket.receive_bytes()
        assert len(first) <= _native.MAX_CLIENT_MESSAGE
        assert len(LARGEST_ANSWER) == _native.MAX_SERVER_MESSAGE
        await socket.send_bytes(answer)
        await socket.receive()
        codes.append(socket.close_code)
        return socket

    async with _other_server(handler) as client:
        with pytest.raises(ProtocolError) as captured:
            await client.ws_connect(LIVE)
        assert captured.value.code == code
    assert codes == [4400]


async def test_a_server_that_leaves_before_its_answer() -> None:
    async def handler(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse(protocols=[_native.SOCKET_PROTOCOL])
        await socket.prepare(request)
        await socket.receive_bytes()
        return socket  # aiohttp closes it with 1000.

    async with _other_server(handler) as client:
        with pytest.raises(TransportError) as captured:
            await client.ws_connect(LIVE)
        assert captured.value.code == "network_error"


async def test_the_client_never_sends_a_message_over_the_host_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guide tells the operator to set the limit of the host to the size that the engine gives."""
    sizes: list[int] = []
    send = _socket.SocketCore._next  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    def measured(core: _socket.SocketCore) -> bytes | None:
        message = send(core)
        if message is not None:
            sizes.append(len(message))
        return message

    monkeypatch.setattr(_socket.SocketCore, "_next", measured)
    async with _client(_app(_echo), tmp_path) as (client, _):
        async with client.ws_connect(LIVE) as socket:
            await socket.send_bytes(bytes(500_000))
            assert await socket.receive_bytes() == bytes(500_000)
    assert max(sizes) <= _native.MAX_SERVER_MESSAGE < _native.MAX_CLIENT_MESSAGE
