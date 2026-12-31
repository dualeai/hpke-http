"""Sockets through HPKEMiddleware, with a host in memory."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import WebSocketRoute
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect

from hpke_http import (
    Client,
    Header,
    Limits,
    OpenSocket,
    Response,
    ServerKey,
    SocketClose,
    SocketHead,
    SocketOpening,
    _native,
)
from hpke_http.middleware import _native_async
from hpke_http.middleware._socket import SocketCore
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.testing import make_local_keys
from tests.cancelled_call import CancelledCall, Canceller, SlowEnd, with_each_canceller
from tests.refusal_log import logged_refusals

PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
KEYS = make_local_keys()
AUTHORITY = "api.example.test"
HEAD = SocketHead(
    AUTHORITY,
    "/live/a%20b?room=1",
    (Header("sec-websocket-protocol", "chat, log"), Header("origin", "https://app.example.test")),
)


class _Host:
    """The ASGI host of one WebSocket, and the client end of it."""

    def __init__(self, middleware: ASGIApp, **scope: object) -> None:
        self.to_app: asyncio.Queue[Message] = asyncio.Queue()
        self.from_app: asyncio.Queue[Message] = asyncio.Queue()
        self.code: int | None = None
        self.scope: Scope = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "scheme": "wss",
            "path": "/hpke",
            "raw_path": b"/hpke",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", AUTHORITY.encode()), (b"x-outer", b"1")],
            "client": ("203.0.113.7", 5000),
            "server": ("192.0.2.1", 443),
            "subprotocols": [_native.SOCKET_PROTOCOL],
            "extensions": {},
            "state": {},
            **scope,
        }
        self.to_app.put_nowait({"type": "websocket.connect"})
        self.call = asyncio.ensure_future(middleware(self.scope, self.to_app.get, self.from_app.put))

    # The outer socket of a client core.

    async def receive(self) -> bytes | None:
        message = await self.from_app.get()
        if message["type"] == "websocket.close":
            self.code = message["code"]
            return None
        assert message["type"] == "websocket.send"
        return message["bytes"]

    async def send(self, message: bytes) -> None:
        self.to_app.put_nowait({"type": "websocket.receive", "bytes": message})

    async def close(self, code: int) -> None:
        if self.code is None:
            self.code = code
            self.to_app.put_nowait({"type": "websocket.disconnect", "code": code})

    async def accepted(self) -> None:
        assert await self.from_app.get() == {"type": "websocket.accept", "subprotocol": "hpke-http-6"}


def _middleware(app: ASGIApp, **options: object) -> HPKEMiddleware:
    settings: dict[str, object] = {
        "psk_resolver": lambda psk_id, _scope: {PSK_ID: PSK}[psk_id],  # pyright: ignore[reportUnknownLambdaType]
        "replay_admitter": lambda *_: True,  # pyright: ignore[reportUnknownLambdaType]
        **options,
    }
    return HPKEMiddleware(app, KEYS.server_private_key, KEYS.key_record, transport_path="/hpke", **settings)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def _connect() -> tuple[SocketOpening, bytes]:
    with Client(ServerKey.pinned(KEYS.server_public_key), PSK, PSK_ID) as client:
        return client.connect(HEAD)


async def _answer(host: _Host) -> OpenSocket | Response:
    opening, first = _connect()
    await host.accepted()
    await host.send(first)
    message = await host.receive()
    assert message is not None
    return opening.read(message)


@asynccontextmanager
async def _open(app: ASGIApp, **options: object) -> AsyncGenerator[tuple[SocketCore, _Host, OpenSocket]]:
    host = _Host(app if isinstance(app, HPKEMiddleware) else _middleware(app, **options))
    async with asyncio.timeout(20):
        answer = await _answer(host)
        assert isinstance(answer, OpenSocket)
        core = SocketCore(host, answer.reader, answer.writer)
        running = asyncio.create_task(core.run())
        try:
            yield core, host, answer
        finally:
            for task in (running, host.call):
                task.cancel()
            await asyncio.wait((running, host.call))


async def _echo(websocket: WebSocket) -> None:
    await websocket.accept(subprotocol="chat", headers=[(b"x-room", websocket.query_params["room"].encode())])
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return
        if message.get("text") == "leave":
            await websocket.close(4001, "you asked")
            return
        text = message.get("text")
        await (websocket.send_bytes(message["bytes"]) if text is None else websocket.send_text(text))


ECHO = Starlette(routes=[WebSocketRoute("/live/{name}", _echo)])


async def test_an_app_gets_a_normal_websocket() -> None:
    async with _open(ECHO) as (client, host, answer):
        assert answer.headers == (Header("x-room", "1"), Header("sec-websocket-protocol", "chat"))
        for message in ("", "héllo", b"", b"\x00\xff", "é" * 200_000, bytes(1_000_000)):
            await client.send(message)
            assert await client.receive() == message
        await client.send("leave")
        assert await client.receive() == SocketClose(4001, "you asked")
        await host.call
        await _settle(lambda: host.code == 1000)


async def test_an_app_gets_the_close_of_the_client() -> None:
    ends: list[WebSocketDisconnect] = []

    async def app(websocket: WebSocket) -> None:
        await websocket.accept()
        with pytest.raises(WebSocketDisconnect) as end:
            await websocket.receive_text()
        ends.append(end.value)

    async with _open(Starlette(routes=[WebSocketRoute("/live/{name}", app)])) as (client, host, _):
        client.close(3000, "bye")
        assert await client.receive() == SocketClose(3000)
        await host.call
    assert [(end.code, end.reason) for end in ends] == [(3000, "bye")]


async def _run_with_waiting_messages(app: Callable[[Receive], Awaitable[None]], count: int) -> None:
    """Start ``app`` when ``count`` messages and the Close of the client wait in the queue of its socket."""
    waiting = asyncio.Event()

    async def open_app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.accept"})
        await waiting.wait()
        await app(receive)

    host = _Host(_middleware(open_app))
    async with asyncio.timeout(20):
        answer = await _answer(host)
        assert isinstance(answer, OpenSocket)
        for number in range(count):
            await host.send(answer.writer.send(str(number))[0])
        await host.send(answer.writer.end())
        await _settle(host.to_app.empty)
        waiting.set()
        await host.call


async def test_an_app_that_takes_waiting_messages_lets_other_tasks_run() -> None:
    taken: list[str] = []
    turns = 0

    async def others() -> None:
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    async def app(receive: Receive) -> None:
        other = asyncio.create_task(others())
        while (message := await receive())["type"] == "websocket.receive":
            taken.append(message["text"])
        other.cancel()

    await _run_with_waiting_messages(app, 900)
    assert taken == [str(number) for number in range(900)]
    # A loop turn for each message would cost more than the message.
    assert 0 < turns < 10


async def test_a_cancelled_receive_of_the_app_loses_no_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each receive lets the other tasks run first, and the cancel comes at that moment.
    monkeypatch.setattr(_native_async, "_TURN_LEN", 0)
    taken: list[str] = []

    async def app(receive: Receive) -> None:
        for _ in range(3):
            stopped = asyncio.ensure_future(receive())
            await asyncio.sleep(0)
            stopped.cancel()
            with suppress(asyncio.CancelledError):
                await stopped
            # If the receive had no wait, it would be done here, and this test would prove nothing.
            assert stopped.cancelled()
            taken.append((await receive())["text"])

    await _run_with_waiting_messages(app, 3)
    assert taken == ["0", "1", "2"]


async def test_the_scope_of_the_app_comes_from_the_protected_head() -> None:
    scopes: list[Scope] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        scopes.append(scope)
        assert await receive() == {"type": "websocket.connect"}
        await send({"type": "websocket.accept"})

    async with _open(app) as (client, _, answer):
        assert answer.headers == ()
        # The app ended with no Close.
        assert await client.receive() == SocketClose(1000)
    scope = scopes[0]
    assert (scope["type"], scope["scheme"], scope["path"]) == ("websocket", "wss", "/live/a b")
    assert (scope["raw_path"], scope["query_string"]) == (b"/live/a%20b", b"room=1")
    assert scope["subprotocols"] == ["chat", "log"]
    assert scope["extensions"] == {"websocket.http.response": {}}
    assert "method" not in scope
    assert [name for name, _ in scope["headers"]] == [
        b"date",
        b"sec-websocket-version",
        b"sec-websocket-protocol",
        b"origin",
        b"host",
    ]


# The app does not open the socket, or it fails


@with_each_canceller
async def test_a_cancel_after_a_refusal_lets_the_send_of_the_host_clean_up(canceller: Canceller) -> None:
    host_send = SlowEnd()
    calls: list[CancelledCall[None]] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.close"})

    # _Host starts the call that it gets. So give it this app, which starts the middleware as a call to cancel.
    async def start(scope: Scope, receive: Receive, send: Send) -> None:
        async def slow_send(message: Message) -> None:
            await (host_send.wait() if message["type"] == "websocket.send" else send(message))

        calls.append(CancelledCall(middleware(scope, receive, slow_send)))

    middleware = _middleware(app)
    host = _Host(start)
    _opening, first = _connect()
    await host.accepted()
    await host.send(first)
    await asyncio.wait_for(host_send.started.wait(), 2)
    for _ in range(10):  # the app ended, and the call waits only for the send of the refusal
        await asyncio.sleep(0)
    await calls[0].cancel(canceller)
    host_send.release.set()
    assert await calls[0].was_cancelled()
    assert host_send.cleaned_up


def _log(caplog: pytest.LogCaptureFixture) -> list[tuple[int | None, str]]:
    """Return the status and the level of each logged refusal."""
    return [(found.status, found.level) for found in logged_refusals(caplog.records)]


async def _refused(app: ASGIApp) -> tuple[Response, _Host]:
    host = _Host(_middleware(app))
    async with asyncio.timeout(20):
        answer = await _answer(host)
        assert isinstance(answer, Response)
        assert await host.receive() is None
        assert host.code == 1000
    return answer, host


async def test_an_app_refuses_with_a_close() -> None:
    late: list[OSError] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.close"})
        assert (await receive())["type"] == "websocket.disconnect"
        with pytest.raises(OSError) as error:
            await send({"type": "websocket.accept"})
        late.append(error.value)

    answer, host = await _refused(app)
    assert answer == Response(403)
    await host.call
    assert late


async def test_an_app_refuses_with_a_reply() -> None:
    async def app(websocket: WebSocket) -> None:
        await websocket.send_denial_response(JSONResponse({"why": "policy"}, 429, {"retry-after": "5"}))

    answer, host = await _refused(Starlette(routes=[WebSocketRoute("/live/{name}", app)]))
    assert (answer.status, answer.body) == (429, b'{"why":"policy"}')
    assert Header("retry-after", "5") in answer.headers
    await host.call


async def test_an_app_that_gives_no_answer_or_fails_gives_500(caplog: pytest.LogCaptureFixture) -> None:
    async def silent(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pass

    async def broken(_scope: Scope, _receive: Receive, _send: Send) -> None:
        raise RuntimeError("app fault")

    answer, host = await _refused(silent)
    assert answer == Response(500)
    await host.call
    answer, host = await _refused(broken)
    assert answer == Response(500)
    with pytest.raises(RuntimeError, match="app fault"):
        await host.call
    # Only the refusal of the silent app: the host logs the error of the other one.
    assert _log(caplog) == [(500, "ERROR")]


async def test_a_bad_answer_of_the_app_is_its_error() -> None:
    async def other(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "websocket.accept", "subprotocol": "not asked"})

    async def early(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "websocket.send", "text": "x"})

    for app in (other, early):
        answer, host = await _refused(app)
        assert answer == Response(500)
        with pytest.raises(Exception, match=r"configuration|sequence"):
            await host.call


async def test_an_app_that_fails_after_the_accept_gives_1011() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.send", "text": "one"})
        raise RuntimeError("app fault")

    async with _open(app) as (client, host, _):
        assert await client.receive() == "one"
        assert await client.receive() == SocketClose(1011)
        with pytest.raises(RuntimeError, match="app fault"):
            await host.call
        await _settle(lambda: host.code == 1000)


# The middleware does not open the socket


@pytest.mark.parametrize(
    ("scope", "closed", "status"),
    [
        ({"subprotocols": ["chat"]}, False, 400),
        ({"subprotocols": []}, False, 400),
        ({"query_string": b"x=1"}, False, 400),
        ({}, True, 503),
    ],
)
async def test_a_plain_refusal(
    *, scope: dict[str, object], closed: bool, status: int, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    middleware = _middleware(ECHO)
    if closed:
        middleware.close()
    host = _Host(middleware, extensions={"websocket.http.response": {}}, **scope)
    await host.call
    start, body = host.from_app.get_nowait(), host.from_app.get_nowait()
    assert (start["type"], start["status"]) == ("websocket.http.response.start", status)
    assert body == {"type": "websocket.http.response.body", "body": b"", "more_body": False}

    host = _Host(middleware, **scope)
    await host.call
    assert host.from_app.get_nowait() == {"type": "websocket.close"}
    assert _log(caplog) == [(status, "ERROR" if closed else "INFO")] * 2


async def test_another_path_goes_to_the_app() -> None:
    seen: list[str] = []

    async def app(scope: Scope, _receive: Receive, _send: Send) -> None:
        seen.append(scope["path"])

    await _Host(_middleware(app), path="/other").call
    assert seen == ["/other"]


async def _no_app(_scope: Scope, _receive: Receive, _send: Send) -> None:
    raise AssertionError("the app ran")


@pytest.mark.parametrize(
    ("first", "code"),
    [
        ({"type": "websocket.receive", "text": "x"}, 4400),
        ({"type": "websocket.receive", "bytes": b"x"}, 4400),
        ({"type": "websocket.receive", "bytes": None, "text": "x"}, 4400),
    ],
)
async def test_a_bad_first_message(first: Message, code: int) -> None:
    host = _Host(_middleware(_no_app))
    await host.accepted()
    host.to_app.put_nowait(first)
    assert await host.receive() is None
    assert host.code == code
    await host.call


async def test_a_client_that_sends_no_first_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    monkeypatch.setattr(_native, "SOCKET_OPEN_SECS", 0.05)
    host = _Host(_middleware(_no_app))
    await host.accepted()
    assert await host.receive() is None
    assert host.code == 4408
    await host.call

    host = _Host(_middleware(_no_app))
    await host.accepted()
    await host.close(1001)
    await host.call
    assert host.from_app.empty()
    # The second client left, and that is no refusal. The close code 4408 has no status.
    assert _log(caplog) == [(None, "INFO")]


def _fail(*_: object) -> bytes:
    raise RuntimeError("the store is away")


def _unknown(*_: object) -> bytes:
    raise LookupError


def _seen_before(*_: object) -> bool:
    return False


@pytest.mark.parametrize(
    ("options", "code", "status", "level"),
    [({"psk_resolver": _unknown}, 4422, 422, "INFO"), ({"psk_resolver": _fail}, 1011, 503, "ERROR")],
    ids=["unknown", "fault"],
)
async def test_a_refusal_with_no_reply(
    options: dict[str, object], code: int, status: int, level: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    host = _Host(_middleware(_no_app, **options))
    await host.accepted()
    await host.send(_connect()[1])
    assert await host.receive() is None
    assert host.code == code
    await host.call
    assert _log(caplog) == [(status, level)]


async def test_a_close_before_the_first_message(caplog: pytest.LogCaptureFixture) -> None:
    middleware = _middleware(_no_app)
    host = _Host(middleware)
    await host.accepted()
    middleware.close()
    await host.send(_connect()[1])
    async with asyncio.timeout(20):
        await host.call
    assert host.from_app.get_nowait() == {"type": "websocket.close", "code": 1011}
    assert _log(caplog) == [(503, "ERROR")]


async def test_an_open_socket_goes_on_after_a_close() -> None:
    middleware = _middleware(ECHO)
    async with _open(middleware) as (client, _, _):
        middleware.close()
        await client.send("still here")
        assert await client.receive() == "still here"


@pytest.mark.parametrize(
    ("options", "status", "level"),
    [
        ({"replay_admitter": _seen_before}, 409, "WARNING"),
        ({"replay_admitter": _fail}, 503, "ERROR"),
        ({"expected_authority": "other.example.test"}, 421, "WARNING"),
    ],
    ids=["replay", "store", "authority"],
)
async def test_a_refusal_with_a_reply(
    options: dict[str, object], status: int, level: str, caplog: pytest.LogCaptureFixture
) -> None:
    host = _Host(_middleware(_no_app, **options))
    assert await _answer(host) == Response(status)
    assert await host.receive() is None
    assert host.code == 1000
    await host.call
    assert _log(caplog) == [(status, level)]


async def test_the_callbacks_get_the_socket_scope() -> None:
    seen: list[tuple[object, ...]] = []

    async def resolve(psk_id: bytes, scope: Scope) -> bytes:
        seen.append((psk_id, scope["type"]))
        return PSK

    async def admit(replay_id: bytes, retain_until: int, scope: Scope) -> bool:
        seen.append((len(replay_id), retain_until > 0, scope["type"]))
        return True

    async with _open(ECHO, psk_resolver=resolve, replay_admitter=admit):
        pass
    assert seen == [(PSK_ID, "websocket"), (32, True, "websocket")]


async def test_a_message_of_the_client_over_the_limit_gives_1009() -> None:
    async with _open(ECHO, limits=Limits(max_body_len=1000)) as (client, host, _):
        await client.send(bytes(1001))
        assert await client.receive() == SocketClose(1009)
        await host.call


# The outer socket ends


async def _waiting_app(started: asyncio.Event, ends: list[Message]) -> ASGIApp:
    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        started.set()
        ends.append(await receive())
        with pytest.raises(OSError):
            await send({"type": "websocket.accept"})

    return app


@pytest.mark.parametrize("leaves", [True, False])
async def test_a_client_that_does_not_wait_for_the_answer(*, leaves: bool, caplog: pytest.LogCaptureFixture) -> None:
    started, ends = asyncio.Event(), list[Message]()
    host = _Host(_middleware(await _waiting_app(started, ends)))
    await host.accepted()
    await host.send(_connect()[1])
    await started.wait()
    if leaves:
        await host.close(1001)
    else:
        await host.send(b"too early")
        assert await host.receive() is None
        assert host.code == 4400
    await host.call
    assert [(end["type"], end["code"]) for end in ends] == [("websocket.disconnect", 1006)]
    assert _log(caplog) == []


async def test_a_lost_socket_is_1006_for_the_app() -> None:
    ends: list[Message] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.accept"})
        ends.append(await receive())
        with pytest.raises(OSError):
            await send({"type": "websocket.send", "text": "late"})

    async with _open(app) as (client, host, _):
        await host.close(4001)  # The app does not see an outer code.
        await host.call
        del client
    assert [(end["code"], end["reason"]) for end in ends] == [(1006, "")]


async def test_a_host_that_raises_another_error_is_a_lost_socket() -> None:
    ended = asyncio.Event()

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.accept"})
        assert (await receive())["code"] == 1006
        ended.set()

    middleware = _middleware(app)

    async def host_app(scope: Scope, receive: Receive, send: Send) -> None:
        async def failing(message: Message) -> None:
            if message["type"] == "websocket.send":
                raise RuntimeError("transport is closed")
            await send(message)

        await middleware(scope, receive, failing)

    host = _Host(host_app)
    await host.accepted()
    await host.send(_connect()[1])
    async with asyncio.timeout(20):
        await ended.wait()
        await host.call


async def test_a_cancel_of_the_host_ends_the_app() -> None:
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        await receive()
        await send({"type": "websocket.accept"})
        started.set()
        try:
            await receive()
        finally:
            # The cleanup of an app can take more than one turn.
            await asyncio.sleep(0.01)
            cleaned.set()

    before = asyncio.all_tasks()
    async with _open(app) as (_, host, _):
        await started.wait()
        host.call.cancel("host stops")
        with pytest.raises(asyncio.CancelledError):
            await host.call
        assert cleaned.is_set()
    await _settle(lambda: asyncio.all_tasks() <= before)


async def _settle(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():  # noqa: ASYNC110  # The state has no event.
            await asyncio.sleep(0)
