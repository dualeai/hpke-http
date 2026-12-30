"""FastAPI/Starlette middleware coverage at the ASGI boundary."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Literal, NoReturn, cast

import anyio
import pytest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import (
    AuthenticatedStreamRequest,
    CheckedRecord,
    Client,
    Header,
    Method,
    PreparsedStreamRequest,
    ProtectedRequest,
    ProtocolError,
    Request,
    Response,
    ResponseSealer,
    ServerKey,
    SseSplitter,
    StreamResponseRight,
)
from hpke_http.middleware import fastapi as fastapi_middleware
from hpke_http.middleware.fastapi import HPKEMiddleware, PSKResolver, ReplayAdmitter
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.worker_gate import WorkerGate

KEY_ID = b"primary-2026-09"
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
_GET = Request(method=Method.GET, authority="api.example.test", path="/items")


async def _resolve_psk(psk_id: bytes, _scope: Scope) -> bytes:
    assert psk_id == PSK_ID
    return PSK


@pytest.mark.asyncio
async def test_unknown_recipient_stops_before_credentials_replay_and_app() -> None:
    active = make_local_keys(KEY_ID)
    unknown = make_local_keys(b"unknown-key")
    client = Client(ServerKey.pinned(unknown.server_public_key), PSK, PSK_ID)
    calls: list[str] = []

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        calls.append("app")

    async def resolve(_id: bytes, _scope: Scope) -> bytes:
        calls.append("psk")
        return PSK

    async def admit(_id: bytes, _deadline: int, _scope: Scope) -> bool:
        calls.append("replay")
        return True

    middleware = HPKEMiddleware(
        app, active.server_private_key, active.key_record, resolve, admit, transport_path="/protected"
    )
    protected = client.protect(_GET)
    try:
        response = await _invoke(middleware, protected.envelope)
        assert response[0]["status"] == 400
        assert calls == []
    finally:
        protected.close()
        client.close()
        middleware.close()


@contextmanager
def _exchange(
    app: ASGIApp,
    request: Request = _GET,
    *,
    resolve: PSKResolver = _resolve_psk,
    admit: ReplayAdmitter | None = None,
    expected_authority: str | None = None,
) -> Generator[tuple[HPKEMiddleware, ProtectedRequest], None, None]:
    """Give one middleware and one protected request for it."""
    keys = make_local_keys(KEY_ID)
    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        resolve,
        admit or _ReplayStore().admit,
        transport_path="/protected",
        expected_authority=expected_authority,
    )
    with Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID) as client:
        protected = client.protect(request)
    try:
        yield middleware, protected
    finally:
        protected.close()
        middleware.close()


class _ReplayStore:
    def __init__(self) -> None:
        self.values: dict[bytes, int] = {}

    async def admit(self, replay_id: bytes, retain_until_exclusive: int, _scope: Scope) -> bool:
        if replay_id in self.values:
            return False
        self.values[replay_id] = retain_until_exclusive
        return True


@pytest.mark.asyncio
async def test_asgi_middleware_round_trip_with_canonical_ascii_headers() -> None:
    request_body = b'{"name":"' + b"Ada" * 1024 + b'"}'
    response_body = b'{"id":"' + b"item-1" * 1024 + b'"}'

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["method"] == "POST"
        assert (b"x-name", b"Ada") in scope["headers"]
        assert scope["headers"].count((b"content-length", str(len(request_body)).encode())) == 1
        request = await receive()
        assert request["body"] == request_body
        assert await receive() == {"type": "http.request", "body": b"", "more_body": False}
        await send(
            {
                "type": "http.response.start",
                "status": 201,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(response_body)).encode()),
                    (b"set-cookie", b"first=1; Path=/"),
                    (b"set-cookie", b"second=2; Path=/"),
                    (b"connection", b"x-hop"),
                    (b"x-hop", b"remove-me"),
                    (b"x-greeting", b"hello"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": response_body, "more_body": False})

    replay_store = _ReplayStore()

    with _exchange(
        app,
        Request(
            method=Method.POST,
            authority="api.example.test",
            path="/items",
            headers=(Header("x-name", "Ada"), Header("content-length", str(len(request_body)))),
            body=request_body,
        ),
        admit=replay_store.admit,
    ) as (middleware, protected):
        before_admission = int(time.time())
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 200
        assert (b"content-type", RESPONSE_MEDIA_TYPE.encode()) in messages[0]["headers"]
        assert (b"x-content-type-options", b"nosniff") not in messages[0]["headers"]
        response = protected.open_response(cast(bytes, messages[1]["body"]))
        assert response == Response(
            status=201,
            headers=(
                Header("content-type", "application/json"),
                Header("content-length", str(len(response_body))),
                Header("set-cookie", "first=1; Path=/"),
                Header("set-cookie", "second=2; Path=/"),
                Header("x-greeting", "hello"),
            ),
            body=response_body,
        )
        assert len(replay_store.values) == 1
        assert next(iter(replay_store.values.values())) > before_admission


@pytest.mark.asyncio
async def test_asgi_sends_each_complete_normalized_block_and_drops_tail() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/event-stream; charset=utf-8"),
                    (b"content-length", b"999"),
                    (b"content-encoding", b"identity"),
                    (b"connection", b"x-hop"),
                    (b"x-hop", b"private"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": b": keepalive\r", "more_body": True})
        await send({"type": "http.response.body", "body": b"\n\r", "more_body": True})
        await send({"type": "http.response.body", "body": b"\nid: 7\n\n: control\n\npartial", "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 200
        assert (b"content-length", b"999") not in messages[0]["headers"]
        assert (b"cache-control", b"no-store, no-transform") in messages[0]["headers"]
        reader = protected.into_opener()
        checked: list[CheckedRecord] = []
        for message in messages[1:]:
            part = cast(bytes, message["body"])
            offset = 0
            while offset < len(part):
                used, record = reader.feed(part[offset:])
                offset += used
                if record is not None:
                    checked.append(record)
        assert [record.kind for record in checked] == ["start", "data", "data", "data", "end"]
        assert checked[0].headers == (Header("content-type", "text/event-stream; charset=utf-8"),)
        assert [record.block for record in checked[1:4]] == [b": keepalive\n\n", b"id: 7\n\n", b": control\n\n"]
        assert reader.finish_eof() is None


@pytest.mark.parametrize("mode", ["finite", "sse"])
@pytest.mark.asyncio
async def test_asgi_seals_a_body_over_1_kib_sent_in_two_messages(mode: Literal["finite", "sse"]) -> None:
    # Over 1 KiB, so that a worker thread seals it.
    body = b"data: " + b"x" * 2000 + b"\n\n" if mode == "sse" else b"x" * 2000

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")] if mode == "sse" else []
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": body[:1000], "more_body": True})
        await send({"type": "http.response.body", "body": body[1000:], "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        wire = b"".join(cast(bytes, message["body"]) for message in messages[1:])
        if mode == "finite":
            assert protected.open_response(wire).body == body
            return
        reader = protected.into_opener()
        blocks: list[bytes | None] = []
        offset = 0
        while offset < len(wire):
            used, record = reader.feed(wire[offset:])
            offset += used
            if record is not None and record.kind == "data":
                blocks.append(record.block)
        assert blocks == [body]


@pytest.mark.asyncio
async def test_asgi_middleware_forwards_disconnect_after_the_logical_body() -> None:
    received: list[Message] = []

    # Check outside the app: the middleware turns a failed assertion in the app into status 500.
    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        received.extend([await receive() for _ in range(3)])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with _exchange(
        app, Request(method=Method.POST, authority="api.example.test", path="/items", body=b"logical body")
    ) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope, disconnect_after_body=True)
    assert received == [
        {"type": "http.request", "body": b"logical body", "more_body": True},
        {"type": "http.request", "body": b"", "more_body": False},
        {"type": "http.disconnect"},
    ]
    assert messages[0]["status"] == 200


@pytest.mark.parametrize("mode", ["finite", "sse"])
@pytest.mark.asyncio
async def test_asgi_receive_finishes_after_final_response_body(mode: Literal["finite", "sse"]) -> None:
    resumed = asyncio.Event()

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        assert (await receive())["type"] == "http.request"
        headers = [(b"content-type", b"text/event-stream")] if mode == "sse" else []
        body = b"data: done\n\n" if mode == "sse" else b"done"
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})
        assert (await receive())["type"] == "http.disconnect"
        resumed.set()

    with _exchange(app) as (middleware, protected):
        messages = await asyncio.wait_for(_invoke(middleware, protected.envelope), 2)
        assert resumed.is_set()
        assert messages[0]["status"] == 200
        assert messages[-1]["more_body"] is False


@pytest.mark.asyncio
async def test_asgi_task_that_outlives_the_call_cannot_send_or_read() -> None:
    kept: list[tuple[Receive, Send]] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        kept.append((receive, send))  # as a task that the app starts and that runs after the app ends
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: one\n\n", "more_body": False})

    request = Request(method=Method.POST, authority="api.example.test", path="/items", body=b"x" * 4096)
    with _exchange(app, request) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        sent = len(messages)
        receive, send = kept[0]
        with pytest.raises(OSError, match="protected response is closed"):
            await send({"type": "http.response.body", "body": b"data: late\n\n", "more_body": False})
        assert await receive() == {"type": "http.disconnect"}
    assert messages[0]["status"] == 200
    assert len(messages) == sent


async def _result_within(task: asyncio.Future[Any], seconds: float = 5) -> object:
    """Return what the task returned or raised.

    Never cancel the task: a middleware that waits through cancels, as it must for its app task, would then hang the
    test instead of failing it.
    """
    done, _pending = await asyncio.wait({task}, timeout=seconds)
    assert done, "the call did not end"
    if task.cancelled():
        return asyncio.CancelledError()
    error = task.exception()
    return error if error is not None else task.result()


_BIG_SSE = (b"data: " + b"y" * (16 * 1024 - 8) + b"\n\n") * 32


# Each site holds another worker call. One site is enough for the anyio cancel, which repeats on each loop turn.
@pytest.mark.parametrize(
    ("site", "cancel_kind"), [("sse", "anyio"), ("finite", "task"), ("into_sealer", "task"), ("spool", "task")]
)
@pytest.mark.asyncio
async def test_cancelled_call_waits_for_the_app_task_before_any_close(
    site: Literal["sse", "finite", "into_sealer", "spool"],
    cancel_kind: Literal["task", "anyio"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The host cancels the middleware call while the app task waits for a worker thread. No close may run while
    # the worker holds the object, and the app task must not outlive the call. anyio sends the cancel again on each
    # loop turn, as BaseHTTPMiddleware and anyio.fail_after do.
    gate = WorkerGate()
    held: dict[str, tuple[Any, str]] = {
        "sse": (ResponseSealer, "seal_sse_block"),
        "finite": (StreamResponseRight, "protect_response"),
        "into_sealer": (StreamResponseRight, "into_sealer"),
        "spool": (tempfile.SpooledTemporaryFile, "read"),
    }
    owner, name = held[site]
    monkeypatch.setattr(owner, name, gate.hold(getattr(owner, name)))
    for cls, method in (
        (ResponseSealer, "close"),
        (SseSplitter, "close"),
        (StreamResponseRight, "close"),
        (tempfile.SpooledTemporaryFile, "__exit__"),
        (tempfile.SpooledTemporaryFile, "close"),
        (fastapi_middleware._ResponseSink, "close"),  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    ):
        monkeypatch.setattr(cls, method, gate.watch(f"{cls.__name__}.{method}", getattr(cls, method)))
    app_tasks: list[asyncio.Task[Any]] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        task = asyncio.current_task()
        assert task is not None
        app_tasks.append(task)
        if site == "spool":
            while (await receive()).get("more_body", False):
                pass
        sse = site in {"sse", "into_sealer"}
        headers = [(b"content-type", b"text/event-stream")] if sse else []
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        if not sse:
            await send({"type": "http.response.body", "body": os.urandom(256 * 1024), "more_body": False})
            return
        while True:
            await send({"type": "http.response.body", "body": _BIG_SSE, "more_body": True})

    # Over 256 KiB, the request body goes to a file on disk, which needs a worker thread.
    body = os.urandom(1024 * 1024) if site == "spool" else b""
    request = Request(method=Method.POST, authority="api.example.test", path="/items", body=body)
    app_running_at_end: list[bool] = []
    scopes: list[anyio.CancelScope] = []

    with _exchange(app, request) as (middleware, protected):

        async def call() -> None:
            try:
                with anyio.CancelScope() as scope:
                    scopes.append(scope)
                    await _invoke(middleware, protected.envelope)
            finally:
                app_running_at_end.append(any(not task.done() for task in app_tasks))

        task = asyncio.ensure_future(call())
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            if cancel_kind == "task":
                task.cancel()
            else:
                scopes[0].cancel()
            for _ in range(200):  # the call's cleanup runs now, while the worker call is held
                await asyncio.sleep(0)
            gate.release.set()
            outcome = await _result_within(task)
        finally:
            gate.release.set()
            for app_task in app_tasks:
                app_task.cancel()
            await asyncio.gather(*app_tasks, return_exceptions=True)
            task.cancel()
            await asyncio.wait({task}, timeout=5)
    assert gate.closes_inside == []
    expected = {"task": asyncio.CancelledError, "anyio": type(None)}[cancel_kind]
    assert isinstance(outcome, expected), outcome
    sinks = [item for item in gate.closed if type(item).__name__ == "_ResponseSink"]
    assert len(sinks) == 1  # the close ran, also under repeated anyio cancels
    assert app_running_at_end == [False]  # so no app task can seal or send after the call


@pytest.mark.parametrize("site", ["into_sealer", "sse_finish", "outer_send"])
@pytest.mark.asyncio
async def test_a_task_that_the_app_starts_gets_nothing_from_a_late_call(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A task that the app starts can outlive the app and the call. Its worker call, or its outer send, ends after
    # the call ended. The next outer send must raise OSError, and nothing may go out after the end.
    gate = WorkerGate()
    held: dict[str, tuple[Any, str]] = {
        "into_sealer": (StreamResponseRight, "into_sealer"),
        "sse_finish": (ResponseSealer, "finish"),
    }
    if site in held:
        owner, name = held[site]
        monkeypatch.setattr(owner, name, gate.hold_after(getattr(owner, name)))
    monkeypatch.setattr(ResponseSealer, "close", gate.watch("ResponseSealer.close", ResponseSealer.close))
    outer_held = asyncio.Event()
    outer_release = asyncio.Event()
    call_ended = False
    late: list[str] = []
    children: list[asyncio.Future[Any]] = []

    async def outer_send(message: Message) -> None:
        if call_ended:
            late.append(message["type"])
        if site == "outer_send" and message["type"] == "http.response.start":
            outer_held.set()
            await outer_release.wait()

    async def child(send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        if site == "sse_finish":
            await send({"type": "http.response.body", "body": b"data: x\n\n", "more_body": False})

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        children.append(asyncio.ensure_future(child(send)))
        # The app ends while its task waits: the call then ends too.
        if site == "outer_send":
            await outer_held.wait()
        else:
            assert await asyncio.to_thread(gate.inside.wait, 5)

    with _exchange(app) as (middleware, protected):
        try:
            with contextlib.suppress(RuntimeError):  # "protected response ended without END"
                await _invoke(middleware, protected.envelope, send=outer_send)
            call_ended = True
        finally:
            gate.release.set()
            outer_release.set()
        outcome = (await asyncio.wait_for(asyncio.gather(*children, return_exceptions=True), 5))[0]
    assert isinstance(outcome, OSError), repr(outcome)
    assert str(outcome) == "protected response is closed"
    assert late == []
    if site == "into_sealer":
        sealer = cast(tuple[ResponseSealer, bytes], gate.results[0])[0]
        assert sealer in gate.closed


@pytest.mark.asyncio
async def test_a_cancelled_sse_send_ends_the_reply_and_the_next_send_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The app cancels one send during the seal of an SSE block, and goes on. The sealer used a record number that
    # never goes out, so the next send must fail, and the reply must end without END.
    gate = WorkerGate()
    seal = fastapi_middleware._seal_next_sse_block  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(fastapi_middleware, "_seal_next_sse_block", gate.hold_after(seal))
    log: list[str] = []
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        large = b"data: " + b"2" * 3000 + b"\n\n"
        task = asyncio.ensure_future(send({"type": "http.response.body", "body": large, "more_body": True}))
        assert await asyncio.to_thread(gate.inside.wait, 5)
        task.cancel()
        # The worker call ends after the cancel, as a real seal does. Its frame never goes out.
        gate.release.set()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        log.append("send cancelled")
        try:
            await send({"type": "http.response.body", "body": b"data: three\n\n", "more_body": False})
        except OSError as error:
            log.append(str(error))

    async def outer_send(message: Message) -> None:
        outer.append(message)

    with _exchange(app) as (middleware, protected):
        with pytest.raises(RuntimeError, match="protected response ended without END"):
            await _invoke(middleware, protected.envelope, send=outer_send)
    assert log == ["send cancelled", "protected response is closed"]
    assert outer[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


def _sse_records(protected: Any, messages: list[Message]) -> list[tuple[str, bytes | None]]:
    reader = protected.into_opener()
    records: list[tuple[str, bytes | None]] = []
    wire = b"".join(cast(bytes, message["body"]) for message in messages[1:])
    offset = 0
    while offset < len(wire):
        used, record = reader.feed(wire[offset:])
        offset += used
        if record is not None:
            records.append((record.kind, record.block))
    assert reader.finish_eof() is None
    return records


@pytest.mark.asyncio
async def test_a_cancel_before_the_seal_of_an_sse_block_keeps_the_reply() -> None:
    # The cancel comes before the seal of the block starts, so no record number is lost and the reply goes on.
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        task = asyncio.ensure_future(send({"type": "http.response.body", "body": b"data: two\n\n", "more_body": True}))
        # The send runs up to its first wait, before the seal.
        await asyncio.sleep(0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await send({"type": "http.response.body", "body": b"data: three\n\n", "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert _sse_records(protected, messages)[1:] == [("data", b"data: three\n\n"), ("end", b"")]


@pytest.mark.asyncio
async def test_a_cancel_in_the_host_send_of_the_last_part_sends_no_second_last_part() -> None:
    # The host takes the last part and then waits, as a host that writes before it drains. The cancel comes in that
    # wait. The client has END, so the call ends with no error, and nothing follows the last part.
    took_last = asyncio.Event()
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        task = asyncio.ensure_future(send({"type": "http.response.body", "body": b"data: two\n\n", "more_body": False}))
        await took_last.wait()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def outer_send(message: Message) -> None:
        outer.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            took_last.set()
            await asyncio.sleep(10)

    with _exchange(app) as (middleware, protected):
        await _invoke(middleware, protected.envelope, send=outer_send)
        assert [message.get("more_body") for message in outer[1:]] == [True, True, False]
        assert _sse_records(protected, outer)[1:] == [("data", b"data: two\n\n"), ("end", b"")]


@pytest.mark.asyncio
async def test_a_cancel_between_two_blocks_of_one_message_breaks_the_reply() -> None:
    # One send holds two events. The cancel comes after the first event reached the host and before the second seal.
    # The rest of the message is lost, so the reply must break: the client must not get a valid END.
    log: list[str] = []
    outer: list[Message] = []
    deadline: list[asyncio.Timeout] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        try:
            async with asyncio.timeout(None) as timeout:
                deadline.append(timeout)
                await send({"type": "http.response.body", "body": b"data: a\n\ndata: b\n\n", "more_body": True})
        except TimeoutError:
            log.append("send timed out")
        try:
            await send({"type": "http.response.body", "body": b"data: c\n\n", "more_body": False})
        except OSError as error:
            log.append(str(error))

    async def outer_send(message: Message) -> None:
        outer.append(message)
        # The start, the START record, then the frame of the first event.
        if len(outer) == 3:
            deadline[0].reschedule(asyncio.get_running_loop().time())

    with _exchange(app) as (middleware, protected):
        with pytest.raises(RuntimeError, match="protected response ended without END"):
            await _invoke(middleware, protected.envelope, send=outer_send)
    assert log == ["send timed out", "protected response is closed"]
    assert outer[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


@pytest.mark.asyncio
async def test_an_app_error_after_a_cancel_of_the_last_send_sends_no_second_last_part() -> None:
    # The host takes the last part and then waits. The cancel comes in that wait, and the app lets the error out. The
    # middleware must not send a second last part.
    took_last = asyncio.Event()
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        async with asyncio.timeout(None) as deadline:
            task = asyncio.ensure_future(
                send({"type": "http.response.body", "body": b"data: two\n\n", "more_body": False})
            )
            await took_last.wait()
            deadline.reschedule(asyncio.get_running_loop().time())
            await task

    async def outer_send(message: Message) -> None:
        outer.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            took_last.set()
            await asyncio.sleep(10)

    with _exchange(app) as (middleware, protected):
        with pytest.raises(RuntimeError, match="protected response ended without END"):
            await _invoke(middleware, protected.envelope, send=outer_send)
    assert [message.get("more_body") for message in outer[1:]] == [True, True, False]


@pytest.mark.asyncio
async def test_a_cancel_closes_the_result_of_a_finished_worker_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # The worker call ended, but its result is not delivered yet when the cancel comes. The result holds key
    # material (an authenticated request), and nobody gets it: it must be closed.
    gate = WorkerGate()
    monkeypatch.setattr(PreparsedStreamRequest, "authenticate", gate.hold_after(PreparsedStreamRequest.authenticate))
    monkeypatch.setattr(AuthenticatedStreamRequest, "close", gate.watch("close", AuthenticatedStreamRequest.close))

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        raise AssertionError("the cancel comes before the app starts")

    with _exchange(app) as (middleware, protected):
        task = asyncio.ensure_future(_invoke(middleware, protected.envelope))
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            task.cancel()
            for _ in range(200):
                await asyncio.sleep(0)
        finally:
            gate.release.set()
        outcome = await _result_within(task)
    assert isinstance(outcome, asyncio.CancelledError), repr(outcome)
    assert isinstance(gate.results[0], AuthenticatedStreamRequest)
    assert gate.results[0] in gate.closed


@pytest.mark.asyncio
async def test_an_app_error_on_the_cancel_is_dropped_and_not_logged() -> None:
    # The call reports its own cancel. An error that the app raises when it gets the cancel must not reach the
    # loop's log as "Task exception was never retrieved".
    started = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise ValueError("app cleanup failed") from None

    loop = asyncio.get_running_loop()
    logged: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: logged.append(context))
    try:
        with _exchange(app) as (middleware, protected):
            task = asyncio.ensure_future(_invoke(middleware, protected.envelope))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            outcome = await _result_within(task)
            del task
        gc.collect()
    finally:
        loop.set_exception_handler(previous)
    assert isinstance(outcome, asyncio.CancelledError), repr(outcome)
    assert [context.get("message") for context in logged] == []


class _SlowEnd:
    """An app task, or an outer receive, that needs time to end after a cancel."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()

    async def wait(self) -> NoReturn:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.release.wait()
            raise
        raise AssertionError("unreachable")


async def _outcome_of(invoke: Any) -> str:
    try:
        await invoke
    except asyncio.CancelledError as error:
        return f"cancelled: {error}"
    return "returned"


@pytest.mark.asyncio
async def test_a_cancel_during_the_final_wait_reaches_a_caller_that_handles_a_cancel() -> None:
    # The app ends normally, but the outer receive needs time to end. A cancel in that wait must not be lost, also
    # when the caller awaits the call inside its own "except CancelledError".
    watcher = _SlowEnd()

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"done", "more_body": False})

    with _exchange(app) as (middleware, protected):
        envelope = protected.envelope
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": envelope, "more_body": False}
            return await watcher.wait()

        async def call() -> str:
            try:
                raise asyncio.CancelledError("handled by the caller")
            except asyncio.CancelledError:
                return await _outcome_of(_invoke(middleware, envelope, receive=receive))

        task = asyncio.ensure_future(call())
        try:
            await asyncio.wait_for(watcher.cancelled.wait(), 2)
            task.cancel("late")
            for _ in range(20):
                await asyncio.sleep(0)
            task.cancel("later")  # a second cancel in the same wait: the first one and its message stay
            for _ in range(20):
                await asyncio.sleep(0)
        finally:
            watcher.release.set()
        assert await _result_within(task) == "cancelled: late"


@pytest.mark.asyncio
async def test_a_cancel_in_flight_keeps_its_message_over_a_cancel_during_the_wait() -> None:
    app_end = _SlowEnd()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        await app_end.wait()

    with _exchange(app) as (middleware, protected):
        task = asyncio.ensure_future(_outcome_of(_invoke(middleware, protected.envelope)))
        try:
            await asyncio.wait_for(app_end.started.wait(), 2)
            task.cancel("first")
            await asyncio.wait_for(app_end.cancelled.wait(), 2)
            task.cancel("second")
            for _ in range(20):
                await asyncio.sleep(0)
        finally:
            app_end.release.set()
        assert await _result_within(task) == "cancelled: first"


@pytest.mark.asyncio
async def test_a_cancel_while_the_disconnect_path_waits_for_the_app_stays_a_cancel() -> None:
    # The peer leaves, so the call cancels the app and waits for it. A cancel of the call in that wait must not
    # become the normal end of a call whose peer left.
    app_end = _SlowEnd()
    leave = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        await app_end.wait()

    with _exchange(app) as (middleware, protected):
        envelope = protected.envelope
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": envelope, "more_body": False}
            await leave.wait()
            return {"type": "http.disconnect"}

        task = asyncio.ensure_future(_outcome_of(_invoke(middleware, envelope, receive=receive)))
        try:
            await asyncio.wait_for(app_end.started.wait(), 2)
            leave.set()
            await asyncio.wait_for(app_end.cancelled.wait(), 2)
            task.cancel("late")
            for _ in range(20):
                await asyncio.sleep(0)
        finally:
            app_end.release.set()
        assert await _result_within(task) == "cancelled: late"


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_a_peer_that_leaves_ends_the_call_with_no_error(started: bool) -> None:  # noqa: FBT001
    # A client leaves an endless SSE stream at any time. The host would log an error of this call as a fault.
    waiting = asyncio.Event()
    stopped = asyncio.Event()
    sent: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        try:
            if started:
                headers = [(b"content-type", b"text/event-stream")]
                await send({"type": "http.response.start", "status": 200, "headers": headers})
            waiting.set()
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def outer_send(message: Message) -> None:
        sent.append(message)

    with _exchange(app) as (middleware, protected):
        parts = iter([{"type": "http.request", "body": protected.envelope, "more_body": False}])

        async def receive() -> Message:
            if (part := next(parts, None)) is not None:
                return part
            await waiting.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(_invoke(middleware, protected.envelope, receive=receive, send=outer_send), 5)
    assert stopped.is_set()
    assert [message["type"] for message in sent] == (["http.response.start", "http.response.body"] if started else [])


@pytest.mark.asyncio
async def test_asgi_middleware_discards_head_body_and_preserves_length_metadata() -> None:
    async def app(scope: Scope, _receive: Receive, send: Send) -> None:
        assert scope["method"] == "HEAD"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-length", b"7")],
            }
        )
        await send({"type": "http.response.body", "body": b"ignored", "more_body": False})

    with _exchange(app, Request(method=Method.HEAD, authority="api.example.test", path="/items")) as (
        middleware,
        protected,
    ):
        messages = await _invoke(middleware, protected.envelope)
        response = protected.open_response(cast(bytes, messages[1]["body"]))
        assert response == Response(status=200, headers=(Header("content-length", "7"),), body=b"")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [204, 205, 304])
async def test_asgi_middleware_rejects_nonempty_bodyless_statuses(status: int) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"invalid", "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 500
        assert messages[1]["body"] == b"application returned a forbidden response body"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [5, [1, 2]])
async def test_asgi_middleware_refuses_an_app_body_that_is_not_bytes(body: object) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        # bytes(5) would give the client five zero bytes with status 200.
        await send({"type": "http.response.body", "body": body, "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 500
        assert messages[1]["body"] == b"application returned an invalid ASGI response"


@pytest.mark.asyncio
async def test_a_request_in_single_bytes_opens_and_a_bad_start_stops_at_once() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    with _exchange(app) as (middleware, protected):
        reads = 0

        def bytes_of(data: bytes) -> Receive:
            async def receive() -> Message:
                nonlocal reads
                if reads == len(data):
                    await asyncio.Event().wait()  # as a host waits for the peer to leave
                reads += 1
                return {"type": "http.request", "body": data[reads - 1 : reads], "more_body": reads < len(data)}

            return receive

        # The first bytes give the format: the server does not read on.
        messages = await _invoke(middleware, b"", receive=bytes_of(b"XXXX" + protected.envelope[4:]))
        assert (messages[0]["status"], reads) == (400, 4)
        reads = 0
        messages = await _invoke(middleware, b"", receive=bytes_of(protected.envelope))
        assert reads == len(protected.envelope)
        assert protected.open_response(cast(bytes, messages[1]["body"])).body == b"ok"


@pytest.mark.asyncio
async def test_asgi_middleware_accepts_none_raw_path() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope, raw_path=None)
        assert messages[0]["status"] == 200
        assert protected.open_response(cast(bytes, messages[1]["body"])) == Response(status=200)


@pytest.mark.asyncio
async def test_asgi_middleware_fails_closed_when_replay_store_errors() -> None:
    application_called = False

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        nonlocal application_called
        application_called = True

    async def unavailable_store(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        raise RuntimeError("store unavailable")

    with _exchange(app, admit=unavailable_store) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 503
        assert messages[1]["body"] == b"replay admission unavailable"
        assert not application_called


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [1, "OK", None])
async def test_asgi_middleware_admits_only_true(answer: object) -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("the app must not run")

    async def admit(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        return cast(bool, answer)

    with _exchange(app, admit=admit) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 409


@pytest.mark.asyncio
async def test_asgi_middleware_rejects_a_duplicate_without_dispatch() -> None:
    application_calls = 0

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal application_calls
        application_calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app) as (middleware, protected):
        first = await _invoke(middleware, protected.envelope)
        duplicate = await _invoke(middleware, protected.envelope)
        assert first[0]["status"] == 200
        assert duplicate[0]["status"] == 409
        assert duplicate[1]["body"] == b"protected request replay rejected"
        assert application_calls == 1


@pytest.mark.asyncio
async def test_asgi_middleware_hides_unknown_psk_ids() -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive an unresolved request")

    def missing_psk(_psk_id: bytes, _scope: Scope) -> bytes:
        raise KeyError("private credential lookup detail")

    with _exchange(app, resolve=missing_psk) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 400
        assert messages[1]["body"] == b"invalid protected request"


@pytest.mark.asyncio
async def test_asgi_middleware_maps_psk_resolver_outages_to_503() -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive a request without credentials")

    async def unavailable_psk(_psk_id: bytes, _scope: Scope) -> bytes:
        raise RuntimeError("private resolver outage detail")

    with _exchange(app, resolve=unavailable_psk) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 503
        assert messages[1]["body"] == b"credential resolution unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected_status", "expected_body"),
    [
        ("invalid_request_time", 409, b"protected request time rejected"),
        ("clock_unavailable", 503, b"trusted clock unavailable"),
        ("authentication_failed", 400, b"invalid protected request"),
    ],
)
async def test_asgi_middleware_maps_authentication_failures(
    monkeypatch: pytest.MonkeyPatch, code: str, expected_status: int, expected_body: bytes
) -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive an unauthenticated request")

    def fail_authenticate(_stage: PreparsedStreamRequest, _psk: bytes) -> NoReturn:
        raise ProtocolError(code, "injected authentication failure")

    monkeypatch.setattr(PreparsedStreamRequest, "authenticate", fail_authenticate)

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == expected_status
        assert messages[1]["body"] == expected_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "expected_status", "expected_body"),
    [
        ("invalid_request_time", 409, b"protected request time rejected"),
        ("clock_unavailable", 503, b"trusted clock unavailable"),
    ],
)
async def test_a_slow_replay_store_gives_the_time_status_and_not_500(
    monkeypatch: pytest.MonkeyPatch, code: str, expected_status: int, expected_body: bytes
) -> None:
    # The engine checks the replay deadline again in admit. A slow store lets the deadline pass.
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive a request after its replay deadline")

    def late_admit(_stage: AuthenticatedStreamRequest, *, accepted: bool) -> NoReturn:
        assert accepted is True
        raise ProtocolError(code, "injected late admission")

    monkeypatch.setattr(AuthenticatedStreamRequest, "admit", late_admit)

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == expected_status
        assert messages[1]["body"] == expected_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_body"),
    [
        ("duplicate_host", 421, b"authenticated target does not match this endpoint"),
        ("encoded_response", 500, b"application returned unsupported content coding"),
        ("invalid_header", 500, b"application returned an invalid ASGI response"),
        ("invalid_sequence", 500, b"application returned an invalid ASGI response"),
    ],
)
async def test_asgi_middleware_turns_boundary_failures_into_controlled_outer_errors(
    failure: str, expected_status: int, expected_body: bytes
) -> None:
    application_called = False

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal application_called
        application_called = True
        if failure == "encoded_response":
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-encoding", b"gzip")],
                }
            )
            await send({"type": "http.response.body", "body": b"compressed", "more_body": False})
            return
        if failure == "invalid_header":
            await send({"type": "http.response.start", "status": 200, "headers": [(b"x-invalid", b"\xff")]})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})
            return
        if failure == "invalid_sequence":
            await send({"type": "http.response.body", "body": b"bad", "more_body": False})
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with _exchange(app) as (middleware, protected):
        extra_headers = ((b"host", b"other.example.test"),) if failure == "duplicate_host" else ()
        messages = await _invoke(middleware, protected.envelope, extra_headers=extra_headers)
        assert messages[0]["status"] == expected_status
        assert messages[1]["body"] == expected_body
        assert messages[1]["more_body"] is False
        assert application_called is (failure != "duplicate_host")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authority", "outer_status", "expected_calls"),
    [
        ("other.example.test", 421, 0),
        ("API.example.test:443", 200, 1),
    ],
)
async def test_explicit_authority_checks_the_authenticated_target(
    authority: str, outer_status: int, expected_calls: int
) -> None:
    calls = 0

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal calls
        calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(
        app, Request(method=Method.GET, authority=authority, path="/items"), expected_authority="api.example.test"
    ) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == outer_status
        assert calls == expected_calls
        if expected_calls:
            assert protected.open_response(cast(bytes, messages[1]["body"])).status == 204


@pytest.mark.asyncio
async def test_asgi_middleware_rejects_nonidentity_authenticated_request_content() -> None:
    application_called = False

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        nonlocal application_called
        application_called = True

    with _exchange(
        app,
        Request(
            method=Method.POST,
            authority="api.example.test",
            path="/items",
            headers=(Header("content-encoding", "gzip"),),
            body=b"compressed",
        ),
    ) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 400
        assert not application_called


@pytest.mark.asyncio
async def test_asgi_lifespan_closes_native_server() -> None:
    received = iter(
        (
            {"type": "lifespan.startup"},
            {"type": "lifespan.shutdown"},
        )
    )
    sent: list[Message] = []

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        assert (await receive())["type"] == "lifespan.startup"
        await send({"type": "lifespan.startup.complete"})
        assert (await receive())["type"] == "lifespan.shutdown"
        await send({"type": "lifespan.shutdown.complete"})

    async def receive() -> Message:
        return next(received)

    async def send(message: Message) -> None:
        sent.append(message)

    key_pair = make_local_keys(KEY_ID)
    middleware = HPKEMiddleware(
        app,
        key_pair.server_private_key,
        key_pair.key_record,
        _resolve_psk,
        _ReplayStore().admit,
        transport_path="/protected",
    )
    scope = cast(Scope, {"type": "lifespan", "asgi": {"version": "3.0", "spec_version": "2.0"}})

    await middleware(scope, receive, send)

    assert middleware.closed
    assert [message["type"] for message in sent] == [
        "lifespan.startup.complete",
        "lifespan.shutdown.complete",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["expect", "te", "upgrade"])
async def test_an_app_reply_loses_each_field_that_the_engine_refuses(name: str) -> None:
    # The engine refuses these fields in both directions. A reply with one must reach the client without it.
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(name.encode(), b"x"), (b"x-logical", b"yes")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with _exchange(app) as (middleware, protected):
        messages = await _invoke(middleware, protected.envelope)
        assert messages[0]["status"] == 200
        response = protected.open_response(cast(bytes, messages[1]["body"]))
        assert response == Response(status=200, headers=(Header("x-logical", "yes"),), body=b"ok")


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["raise", "return", "raise_at_startup"])
async def test_an_app_with_no_lifespan_support_keeps_the_middleware_open(ending: str) -> None:
    # ASGI: when the app raises for the lifespan scope, "the server must continue".
    # Source: https://asgi.readthedocs.io/en/latest/specs/lifespan.html#scope
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return
        if ending == "raise_at_startup":
            assert (await receive())["type"] == "lifespan.startup"
        if ending != "return":
            raise ValueError("no lifespan support")

    async def receive() -> Message:
        return {"type": "lifespan.startup"}

    async def send(_message: Message) -> None:
        raise AssertionError("the app sends no lifespan message")

    with _exchange(app) as (middleware, protected):
        with contextlib.nullcontext() if ending == "return" else pytest.raises(ValueError, match="no lifespan support"):
            await middleware({"type": "lifespan"}, receive, send)
        messages = await _invoke(middleware, protected.envelope)
        assert protected.open_response(cast(bytes, messages[1]["body"])).status == 204


async def _invoke(
    middleware: HPKEMiddleware,
    envelope: bytes,
    *,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    raw_path: bytes | None = b"/protected",
    disconnect_after_body: bool = False,
    send: Send | None = None,
    receive: Receive | None = None,
) -> list[Message]:
    messages: list[Message] = []
    scope = cast(
        Scope,
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/protected",
            "raw_path": raw_path,
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"api.example.test"),
                (b"content-type", REQUEST_MEDIA_TYPE.encode()),
                (b"content-length", str(len(envelope)).encode()),
                *extra_headers,
            ],
            "server": ("api.example.test", 443),
            "client": ("127.0.0.1", 50000),
        },
    )
    received: asyncio.Queue[Message] = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": envelope, "more_body": False})
    if disconnect_after_body:
        received.put_nowait({"type": "http.disconnect"})

    async def record(message: Message) -> None:
        messages.append(message)

    await middleware(scope, receive or received.get, send or record)
    return messages
