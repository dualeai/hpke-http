"""FastAPI/Starlette middleware coverage at the ASGI boundary."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import os
import tempfile
import threading
import time
import traceback
import weakref
from collections.abc import Awaitable, Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Literal, NoReturn, cast

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import (
    Authenticated,
    Client,
    Header,
    Method,
    ProtocolError,
    RequestHead,
    Response,
    ResponseHead,
    ResponseReader,
    ResponseRight,
    ResponseWriter,
    Server,
    ServerKey,
    SseSplitter,
)
from hpke_http.middleware import _native_async
from hpke_http.middleware import fastapi as fastapi_middleware
from hpke_http.middleware.fastapi import HPKEMiddleware, PSKResolver, ReplayAdmitter
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE
from tests.cancelled_call import CancelledCall, Canceller, SlowEnd, with_each_canceller
from tests.exchange import read_reply
from tests.freed import is_freed, without_the_collector
from tests.refusal_log import logged_refusals
from tests.worker_gate import WorkerGate

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
_GET = RequestHead(Method.GET, "api.example.test", "/items")
_POST = RequestHead(Method.POST, "api.example.test", "/items")


async def _resolve_psk(psk_id: bytes, _scope: Scope) -> bytes:
    assert psk_id == PSK_ID
    return PSK


@pytest.mark.asyncio
async def test_unknown_recipient_stops_before_replay_and_app() -> None:
    active = make_local_keys(KEY_ID)
    unknown = make_local_keys(KEY_ID + 1)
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
    try:
        response = await _invoke(middleware, client.protect(_GET)[0])
        assert (response[0]["status"], response[1]["body"]) == (422, b"")
        assert calls == ["psk"]
    finally:
        middleware.close()


@contextmanager
def _exchange(
    app: ASGIApp,
    head: RequestHead = _GET,
    body: bytes = b"",
    *,
    resolve: PSKResolver = _resolve_psk,
    admit: ReplayAdmitter | None = None,
    expected_authority: str | None = None,
) -> Generator[tuple[HPKEMiddleware, bytes, ResponseReader], None, None]:
    """Give one middleware, one protected request for it, and the reader of the reply."""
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
        wire, reader = client.protect(head, body)
    try:
        yield middleware, wire, reader
    finally:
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
        assert (b"incremental", b"?1") not in scope["headers"]
        request = await receive()
        assert request["body"] == request_body
        assert await receive() == {"type": "http.request", "body": b"", "more_body": False}
        await send(
            {
                "type": "http.response.start",
                "status": 201,
                "headers": [
                    (b"content-type", b"application/json"),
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
        replace(_POST, headers=(Header("x-name", "Ada"),)),
        request_body,
        admit=replay_store.admit,
    ) as (middleware, wire, reader):
        before_admission = int(time.time())
        messages = await _invoke(middleware, wire)
        assert messages[0]["status"] == 200
        assert (b"content-type", RESPONSE_MEDIA_TYPE.encode()) in messages[0]["headers"]
        assert (b"incremental", b"?1") in messages[0]["headers"]
        response = read_reply(reader, messages[1]["body"])
        assert response == Response(
            status=201,
            headers=(
                Header("content-type", "application/json"),
                Header("set-cookie", "first=1; Path=/"),
                Header("set-cookie", "second=2; Path=/"),
                Header("x-greeting", "hello"),
            ),
            body=response_body,
        )
        assert len(replay_store.values) == 1
        assert next(iter(replay_store.values.values())) > before_admission


@pytest.mark.asyncio
async def test_asgi_sends_each_whole_normalized_event_and_drops_the_tail() -> None:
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

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert messages[0]["status"] == 200
        assert (b"content-length", b"999") not in messages[0]["headers"]
        assert (b"cache-control", b"no-store, no-transform") in messages[0]["headers"]
        parts = [part for message in messages[1:] for part in reader.feed(message["body"])]
        assert parts == [
            ResponseHead(200, (Header("content-type", "text/event-stream; charset=utf-8"),)),
            b": keepalive\n\n",
            b"id: 7\n\n",
            b": control\n\n",
        ]
        assert list(reader.finish()) == []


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

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        if mode == "sse":
            assert _events(reader, messages) == [body]
        else:
            assert read_reply(reader, messages[1]["body"]) == Response(200, (), body)


@pytest.mark.asyncio
async def test_asgi_middleware_forwards_disconnect_after_the_logical_body() -> None:
    received: list[Message] = []

    # Check outside the app: the middleware turns a failed assertion in the app into status 500.
    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        received.extend([await receive() for _ in range(3)])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with _exchange(app, _POST, b"logical body") as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire, disconnect_after_body=True)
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

    with _exchange(app) as (middleware, wire, _reader):
        messages = await asyncio.wait_for(_invoke(middleware, wire), 2)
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

    with _exchange(app, _POST, b"x" * 4096) as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire)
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


# Each site holds another worker call.
@pytest.mark.parametrize("site", ["sse", "finite", "spool"])
@with_each_canceller
@pytest.mark.asyncio
async def test_cancelled_call_waits_for_the_app_task_before_any_close(
    site: Literal["sse", "finite", "spool"], canceller: Canceller, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The host cancels the middleware call while the app task waits for a worker thread. No close may run while
    # the worker holds the object, and the app task must not outlive the call.
    gate = WorkerGate()
    held: dict[str, tuple[Any, str]] = {
        "sse": (ResponseWriter, "seal_event"),
        "finite": (ResponseRight, "protect"),
        "spool": (tempfile.SpooledTemporaryFile, "read"),
    }
    owner, name = held[site]
    monkeypatch.setattr(owner, name, gate.hold(getattr(owner, name)))
    for cls, method in (
        (ResponseWriter, "close"),
        (SseSplitter, "close"),
        (ResponseRight, "close"),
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
        headers = [(b"content-type", b"text/event-stream")] if site == "sse" else []
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        if site != "sse":
            await send({"type": "http.response.body", "body": os.urandom(256 * 1024), "more_body": False})
            return
        while True:
            await send({"type": "http.response.body", "body": _BIG_SSE, "more_body": True})

    # Over 256 KiB, the request body goes to a file on disk, which needs a worker thread.
    body = os.urandom(1024 * 1024) if site == "spool" else b""
    app_running_at_end: list[bool] = []

    with _exchange(app, _POST, body) as (middleware, wire, _reader):

        async def invoke() -> None:
            try:
                await _invoke(middleware, wire)
            finally:
                app_running_at_end.append(any(not task.done() for task in app_tasks))

        call = CancelledCall(invoke())
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            await call.cancel(canceller)  # the call's cleanup runs now, while the worker call is held
            gate.release.set()
            cancelled = await call.was_cancelled()
        finally:
            gate.release.set()
            for app_task in app_tasks:
                app_task.cancel()
            await asyncio.gather(*app_tasks, return_exceptions=True)
            call.task.cancel()
            await asyncio.wait({call.task}, timeout=5)
    assert gate.closes_inside == []
    assert cancelled
    sinks = [item for item in gate.closed if type(item).__name__ == "_ResponseSink"]
    assert len(sinks) == 1  # the close ran
    assert app_running_at_end == [False]  # so no app task can seal or send after the call


@with_each_canceller
@pytest.mark.asyncio
async def test_a_cancel_after_the_reply_lets_the_app_clean_up(canceller: Canceller) -> None:
    work = SlowEnd()
    replied = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})
        replied.set()
        await work.wait()  # as a background task of Starlette

    with _exchange(app) as (middleware, wire, _reader):
        parts = iter([{"type": "http.request", "body": wire, "more_body": False}])

        async def receive() -> Message:
            if (part := next(parts, None)) is not None:
                return part
            await replied.wait()
            return {"type": "http.disconnect"}  # as uvicorn after the end of the reply

        call = CancelledCall(_invoke(middleware, wire, receive=receive))
        await asyncio.wait_for(work.started.wait(), 2)
        for _ in range(10):  # the call gets the disconnect, and then waits only for the app
            await asyncio.sleep(0)
        await call.cancel(canceller)
        work.release.set()
        assert await call.was_cancelled()
    assert work.cleaned_up


@pytest.mark.parametrize("site", ["protect", "outer_send"])
@pytest.mark.asyncio
async def test_a_task_that_the_app_starts_gets_nothing_from_a_late_call(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A task that the app starts can outlive the app and the call. Its worker call, or its outer send, ends after
    # the call ended. The next outer send must raise OSError, and nothing may go out after the end.
    gate = WorkerGate()
    if site == "protect":
        monkeypatch.setattr(ResponseRight, "protect", gate.hold_after(ResponseRight.protect))
    monkeypatch.setattr(ResponseWriter, "close", gate.watch("ResponseWriter.close", ResponseWriter.close))
    outer_held = asyncio.Event()
    outer_release = asyncio.Event()
    call_ended = False
    outer: list[Message] = []
    late: list[str] = []
    children: list[asyncio.Future[Any]] = []

    async def outer_send(message: Message) -> None:
        outer.append(message)
        if call_ended:
            late.append(message["type"])
        if site == "outer_send" and message["type"] == "http.response.start":
            outer_held.set()
            await outer_release.wait()

    async def child(send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")] if site == "outer_send" else []
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        # Over 16 KiB, so that a worker thread seals it.
        await send({"type": "http.response.body", "body": bytes(20_000), "more_body": False})

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        children.append(asyncio.ensure_future(child(send)))
        # The app ends while its task waits: the call then ends too.
        if site == "outer_send":
            await outer_held.wait()
        else:
            assert await asyncio.to_thread(gate.inside.wait, 5)

    with _exchange(app) as (middleware, wire, _reader):
        try:
            with contextlib.suppress(RuntimeError):  # "protected response ended before its last chunk"
                await _invoke(middleware, wire, send=outer_send)
            call_ended = True
        finally:
            gate.release.set()
            outer_release.set()
        outcome = (await asyncio.wait_for(asyncio.gather(*children, return_exceptions=True), 5))[0]
    assert isinstance(outcome, OSError), repr(outcome)
    assert str(outcome) == "protected response is closed"
    assert late == []
    if site == "protect":
        # The task used the reply right up, so the call could send a plain status only.
        assert [message.get("status") for message in outer] == [500, None]
    else:
        assert [type(item) for item in gate.closed] == [ResponseWriter]


@pytest.mark.asyncio
async def test_a_cancelled_sse_send_ends_the_reply_and_the_next_send_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    # The app cancels one send during the seal of an event, and goes on. The writer sealed a chunk that never
    # goes out, so the next send must fail, and the reply must have no last chunk.
    gate = WorkerGate()
    monkeypatch.setattr(ResponseWriter, "seal_event", gate.hold_after(ResponseWriter.seal_event))
    log: list[str] = []
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        large = b"data: " + b"2" * 20_000 + b"\n\n"
        task = asyncio.ensure_future(send({"type": "http.response.body", "body": large, "more_body": True}))
        assert await asyncio.to_thread(gate.inside.wait, 5)
        task.cancel()
        # The worker call ends after the cancel, as a real seal does. Its bytes never go out.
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

    with _exchange(app) as (middleware, wire, _reader):
        with pytest.raises(RuntimeError, match="protected response ended before its last chunk"):
            await _invoke(middleware, wire, send=outer_send)
    assert log == ["send cancelled", "protected response is closed"]
    assert outer[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


def _events(reader: ResponseReader, messages: list[Message]) -> list[Any]:
    """Read one whole SSE reply. Return what comes after its head."""
    head, *events = reader.feed(b"".join(message["body"] for message in messages[1:]))
    assert isinstance(head, ResponseHead)
    assert list(reader.finish()) == []
    return events


def _events_before_cut(reader: ResponseReader, messages: list[Message]) -> list[Any]:
    """Read one SSE reply that has no valid end. Return what comes after its head, up to the cut."""
    head, *events = reader.feed(b"".join(message["body"] for message in messages[1:]))
    assert isinstance(head, ResponseHead)
    with pytest.raises(ProtocolError) as error:
        list(reader.finish())
    assert error.value.code == "malformed_envelope"
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [100, 5000])
async def test_many_events_in_one_message_of_the_app_all_arrive(count: int) -> None:
    # 100 events need two turns of the task, and 5000 events need two jobs of a worker thread.
    events = b"".join(b"data: %d\n\n" % number for number in range(count))

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": events + b"data: in two", "more_body": True})
        await send({"type": "http.response.body", "body": b" messages\n\n", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        parts = _events(reader, await _invoke(middleware, wire))
    assert b"".join(parts) == events + b"data: in two messages\n\n"


class _CountedJobs(ThreadPoolExecutor):
    """Count the jobs that go to a worker thread."""

    jobs = 0

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        self.jobs += 1
        return super().submit(fn, *args, **kwargs)


@pytest.mark.parametrize("mode", ["finite", "sse"])
@pytest.mark.asyncio
async def test_a_small_call_needs_one_worker_job(mode: Literal["finite", "sse"]) -> None:
    # A move to a worker thread takes more time than the work on a small body. Only the key exchange goes there.
    body = b"data: " + b"y" * 1000 + b"\n\n"

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        assert (await receive())["body"] == b"x" * 1000
        headers = [(b"content-type", b"text/event-stream")] if mode == "sse" else []
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    executor = _CountedJobs(max_workers=1)
    asyncio.get_running_loop().set_default_executor(executor)
    with _exchange(app, _POST, b"x" * 1000) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        if mode == "sse":
            assert _events(reader, messages) == [body]
        else:
            assert read_reply(reader, messages[1]["body"]).body == body
    assert executor.jobs == 1


@pytest.mark.asyncio
async def test_an_unknown_psk_id_needs_no_worker_job() -> None:
    # Anybody can send such a request, with no PSK.
    executor = _CountedJobs(max_workers=1)
    asyncio.get_running_loop().set_default_executor(executor)
    with _exchange(_no_app, resolve=_unknown_id) as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire)
    assert (messages[0]["status"], messages[1]["body"]) == (422, b"")
    assert executor.jobs == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [b"", b"data: the start of an event, "], ids=["whole", "joined"])
@pytest.mark.parametrize("wait", ["turn", "lock", "worker"])
async def test_a_cancel_before_the_seal_of_an_event_breaks_the_reply(
    wait: str, held: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The cancel comes while the send waits, before the seal of its event starts. The message is lost. If the reply went
    # on, the client would get a valid end with no event "two", or with its start joined to "three".
    if wait == "turn":
        # Each send lets the other tasks run first.
        monkeypatch.setattr(_native_async, "_TURN_LEN", 0)
    release = asyncio.Event()
    worker_release = threading.Event()
    log: list[str] = []
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        others: list[asyncio.Future[Any]] = []
        before = {"type": "http.response.body", "body": b"data: one\n\n" + held, "more_body": True}
        if wait == "lock":
            # The host holds this send, and the next one waits for it.
            others.append(asyncio.ensure_future(send(before)))
        else:
            release.set()
            await send(before)
        if wait == "worker":
            # The only worker thread is busy, so the next job waits for it.
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
            others.append(asyncio.ensure_future(asyncio.to_thread(worker_release.wait, 5)))
            await asyncio.sleep(0)
        # Over 16 KiB, so that a worker thread seals it.
        event = b"data: two" + b" " * (20_000 if wait == "worker" else 0) + b"\n\n"
        task = asyncio.ensure_future(send({"type": "http.response.body", "body": event, "more_body": True}))
        await asyncio.sleep(0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        # If the send had no wait, it would be done here, and this test would prove nothing.
        assert task.cancelled()
        worker_release.set()
        release.set()
        await asyncio.gather(*others)
        try:
            await send({"type": "http.response.body", "body": b"data: three\n\n", "more_body": False})
        except OSError as error:
            log.append(str(error))

    async def outer_send(message: Message) -> None:
        outer.append(message)
        # The outer start, the protected head, then the event "one".
        if len(outer) == 3:
            await release.wait()

    with _exchange(app) as (middleware, wire, reader):
        with pytest.raises(RuntimeError, match="protected response ended before its last chunk"):
            await _invoke(middleware, wire, send=outer_send)
        assert _events_before_cut(reader, outer) == [b"data: one\n\n"]
    assert log == ["protected response is closed"]


@pytest.mark.asyncio
async def test_a_cancelled_send_breaks_the_reply_before_its_task_runs_again() -> None:
    # The host gets ready and the app cancels the waiting send in the same turn of the loop. The task in front runs
    # first and takes the lock again. If it could send the last part, the client would get a valid end with no "two".
    host_waits, release = asyncio.Event(), asyncio.Event()
    log: list[str] = []
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})

        async def in_front() -> None:
            await send({"type": "http.response.body", "body": b"data: one\n\n", "more_body": True})
            try:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            except OSError as error:
                log.append(str(error))

        first = asyncio.ensure_future(in_front())
        await host_waits.wait()
        second = asyncio.ensure_future(
            send({"type": "http.response.body", "body": b"data: two\n\n", "more_body": True})
        )
        await asyncio.sleep(0)
        release.set()
        second.cancel()
        await first
        with contextlib.suppress(asyncio.CancelledError):
            await second
        assert second.cancelled()

    async def outer_send(message: Message) -> None:
        outer.append(message)
        # The outer start, the protected head, then the event "one".
        if len(outer) == 3:
            host_waits.set()
            await release.wait()

    with _exchange(app) as (middleware, wire, reader):
        with pytest.raises(RuntimeError, match="protected response ended before its last chunk"):
            await _invoke(middleware, wire, send=outer_send)
        assert _events_before_cut(reader, outer) == [b"data: one\n\n"]
    assert log == ["protected response is closed"]


def _app_that_handles_a_failed_send(content_type: bytes) -> ASGIApp:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", content_type)]})
        await send({"type": "http.response.body", "body": b"data: one\n\n", "more_body": True})
        with pytest.raises(TypeError):
            # A body must be bytes.
            await send({"type": "http.response.body", "body": "data: two\n\n", "more_body": True})
        with pytest.raises(OSError, match="protected response is closed"):
            await send({"type": "http.response.body", "body": b"data: three\n\n", "more_body": False})

    return app


@pytest.mark.asyncio
async def test_a_failed_send_that_the_app_handles_breaks_an_sse_reply() -> None:
    outer: list[Message] = []

    async def outer_send(message: Message) -> None:
        outer.append(message)

    with _exchange(_app_that_handles_a_failed_send(b"text/event-stream")) as (middleware, wire, reader):
        with pytest.raises(RuntimeError, match="protected response ended before its last chunk"):
            await _invoke(middleware, wire, send=outer_send)
        assert _events_before_cut(reader, outer) == [b"data: one\n\n"]


@pytest.mark.asyncio
async def test_a_failed_send_that_the_app_handles_gives_no_part_of_a_finite_reply() -> None:
    with _exchange(_app_that_handles_a_failed_send(b"text/plain")) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(status=500, headers=(), body=b"")


@pytest.mark.asyncio
async def test_a_cancel_of_a_send_that_waits_for_the_last_one_keeps_the_whole_reply() -> None:
    # An app stops its ping task at the end. The ping waits while the last part goes out, so the client misses nothing.
    host_waits, release = asyncio.Event(), asyncio.Event()
    outer: list[Message] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        last = asyncio.ensure_future(send({"type": "http.response.body", "body": b"data: one\n\n", "more_body": False}))
        await host_waits.wait()
        ping = asyncio.ensure_future(send({"type": "http.response.body", "body": b": ping\n\n", "more_body": True}))
        await asyncio.sleep(0)
        ping.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ping
        release.set()
        await last

    async def outer_send(message: Message) -> None:
        outer.append(message)
        if message.get("more_body") is False:
            host_waits.set()
            await release.wait()

    with _exchange(app) as (middleware, wire, reader):
        await _invoke(middleware, wire, send=outer_send)
        assert _events(reader, outer) == [b"data: one\n\n"]


@pytest.mark.asyncio
async def test_a_cancel_in_the_host_send_of_the_last_part_sends_no_second_last_part() -> None:
    # The host takes the last part and then waits, as a host that writes before it drains. The cancel comes in that
    # wait. The client has the last chunk, so the call ends with no error, and nothing follows the last part.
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

    with _exchange(app) as (middleware, wire, reader):
        await _invoke(middleware, wire, send=outer_send)
        assert [message.get("more_body") for message in outer[1:]] == [True, True, False]
        assert _events(reader, outer) == [b"data: two\n\n"]


@pytest.mark.asyncio
async def test_a_cancel_between_two_events_of_one_message_breaks_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    # One send holds more events than one turn seals. The cancel comes after the first events reached the host and
    # before the next seal. The rest of the message is lost, so the reply must break: the client must not get a valid
    # end.
    monkeypatch.setattr(_native_async, "_TURN_LEN", 0)
    log: list[str] = []
    outer: list[Message] = []
    deadline: list[asyncio.Timeout] = []

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        try:
            async with asyncio.timeout(None) as timeout:
                deadline.append(timeout)
                await send({"type": "http.response.body", "body": b"data: a\n\n" * 100, "more_body": True})
        except TimeoutError:
            log.append("send timed out")
        try:
            await send({"type": "http.response.body", "body": b"data: c\n\n", "more_body": False})
        except OSError as error:
            log.append(str(error))

    async def outer_send(message: Message) -> None:
        outer.append(message)
        # The outer start, the protected head, then the first events.
        if len(outer) == 3:
            deadline[0].reschedule(asyncio.get_running_loop().time())

    with _exchange(app) as (middleware, wire, _reader):
        with pytest.raises(RuntimeError, match="protected response ended before its last chunk"):
            await _invoke(middleware, wire, send=outer_send)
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

    with _exchange(app) as (middleware, wire, _reader):
        with pytest.raises(RuntimeError, match="the app failed at or after the end of its reply"):
            await _invoke(middleware, wire, send=outer_send)
    assert [message.get("more_body") for message in outer[1:]] == [True, True, False]


@pytest.mark.asyncio
async def test_a_cancel_closes_the_result_of_a_finished_worker_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # The worker call ended, but its result is not delivered yet when the cancel comes. The result holds key
    # material (an authenticated request), and nobody gets it: it must be closed.
    gate = WorkerGate()
    monkeypatch.setattr(Server, "authenticate", gate.hold_after(Server.authenticate))
    monkeypatch.setattr(Authenticated, "close", gate.watch("close", Authenticated.close))

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        raise AssertionError("the cancel comes before the app starts")

    with _exchange(app) as (middleware, wire, _reader):
        task = asyncio.ensure_future(_invoke(middleware, wire))
        try:
            assert await asyncio.to_thread(gate.inside.wait, 5)
            task.cancel()
            for _ in range(200):
                await asyncio.sleep(0)
        finally:
            gate.release.set()
        outcome = await _result_within(task)
    assert isinstance(outcome, asyncio.CancelledError), repr(outcome)
    assert isinstance(gate.results[0], Authenticated)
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
        with _exchange(app) as (middleware, wire, _reader):
            task = asyncio.ensure_future(_invoke(middleware, wire))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            outcome = await _result_within(task)
            del task
        gc.collect()
    finally:
        loop.set_exception_handler(previous)
    assert isinstance(outcome, asyncio.CancelledError), repr(outcome)
    assert [context.get("message") for context in logged] == []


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
    watcher = SlowEnd()

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"done", "more_body": False})

    with _exchange(app) as (middleware, wire, _reader):
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": wire, "more_body": False}
            return await watcher.wait()

        async def call() -> str:
            try:
                raise asyncio.CancelledError("handled by the caller")
            except asyncio.CancelledError:
                return await _outcome_of(_invoke(middleware, wire, receive=receive))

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
    app_end = SlowEnd()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        await app_end.wait()

    with _exchange(app) as (middleware, wire, _reader):
        task = asyncio.ensure_future(_outcome_of(_invoke(middleware, wire)))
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
    app_end = SlowEnd()
    leave = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        await app_end.wait()

    with _exchange(app) as (middleware, wire, _reader):
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": wire, "more_body": False}
            await leave.wait()
            return {"type": "http.disconnect"}

        task = asyncio.ensure_future(_outcome_of(_invoke(middleware, wire, receive=receive)))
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

    with _exchange(app) as (middleware, wire, _reader):
        parts = iter([{"type": "http.request", "body": wire, "more_body": False}])

        async def receive() -> Message:
            if (part := next(parts, None)) is not None:
                return part
            await waiting.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(_invoke(middleware, wire, receive=receive, send=outer_send), 5)
    assert stopped.is_set()
    assert [message["type"] for message in sent] == (["http.response.start", "http.response.body"] if started else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("field", [("content-length", "7"), ("content-type", "text/event-stream")])
async def test_asgi_middleware_discards_head_body_and_preserves_the_fields(field: tuple[str, str]) -> None:
    async def app(scope: Scope, _receive: Receive, send: Send) -> None:
        assert scope["method"] == "HEAD"
        headers = [(field[0].encode(), field[1].encode())]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"ignored", "more_body": False})

    with _exchange(app, RequestHead(Method.HEAD, "api.example.test", "/items")) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(200, (Header(*field),))


@pytest.mark.asyncio
@pytest.mark.parametrize("method", [Method.GET, Method.HEAD])
async def test_a_reply_with_no_end_stops_at_the_body_limit(method: Method) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while True:
            await send({"type": "http.response.body", "body": bytes(1 << 20), "more_body": True})
            await asyncio.sleep(0)

    with _exchange(app, RequestHead(method, "api.example.test", "/items")) as (middleware, wire, reader):
        messages = await asyncio.wait_for(_invoke(middleware, wire), 5)
        assert read_reply(reader, messages[1]["body"]) == Response(500)


@pytest.mark.asyncio
async def test_head_does_not_wait_for_the_end_of_an_event_stream() -> None:
    sent: list[Message] = []
    replied = asyncio.Event()
    stopped = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        try:
            # An app that waits only in send must not stop the event loop.
            while True:
                await send({"type": "http.response.body", "body": b"data: x\n\n", "more_body": True})
        finally:
            stopped.set()

    async def outer_send(message: Message) -> None:
        sent.append(message)
        if message["type"] == "http.response.body" and not message["more_body"]:
            replied.set()

    with _exchange(app, RequestHead(Method.HEAD, "api.example.test", "/events")) as (middleware, wire, reader):
        parts = iter([{"type": "http.request", "body": wire, "more_body": False}])

        async def receive() -> Message:
            if (part := next(parts, None)) is not None:
                return part
            # ASGI: a host gives this event after the end of the reply.
            await replied.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(_invoke(middleware, wire, receive=receive, send=outer_send), 5)
        assert read_reply(reader, sent[1]["body"]) == Response(200, (Header("content-type", "text/event-stream"),))
    assert stopped.is_set()
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_an_app_reply_that_the_engine_refuses_becomes_a_500() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"invalid", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(500)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [5, [1, 2]])
async def test_asgi_middleware_refuses_an_app_body_that_is_not_bytes(body: object) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        # bytes(5) would give the client five zero bytes with status 200.
        await send({"type": "http.response.body", "body": body, "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(500)


@pytest.mark.asyncio
async def test_a_request_in_single_bytes_opens_and_a_bad_start_stops_at_once() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    with _exchange(app) as (middleware, wire, reader):
        reads = 0

        def bytes_of(data: bytes) -> Receive:
            async def receive() -> Message:
                nonlocal reads
                if reads == len(data):
                    await asyncio.Event().wait()  # as a host waits for the peer to leave
                reads += 1
                return {"type": "http.request", "body": data[reads - 1 : reads], "more_body": reads < len(data)}

            return receive

        # A PSK ID has at least one byte, and its length is byte 8: the server does not read on.
        messages = await _invoke(middleware, b"", receive=bytes_of(wire[:7] + bytes(2000)))
        assert (messages[0]["status"], reads) == (400, 8)
        reads = 0
        messages = await _invoke(middleware, b"", receive=bytes_of(wire))
        assert reads == len(wire)
        assert read_reply(reader, messages[1]["body"]).body == b"ok"


@pytest.mark.asyncio
async def test_asgi_middleware_accepts_none_raw_path() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire, raw_path=None)
        assert messages[0]["status"] == 200
        assert read_reply(reader, messages[1]["body"]) == Response(status=200)


@pytest.mark.asyncio
async def test_asgi_middleware_fails_closed_when_replay_store_errors() -> None:
    application_called = False

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        nonlocal application_called
        application_called = True

    async def unavailable_store(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        raise RuntimeError("store unavailable")

    with _exchange(app, admit=unavailable_store) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(503)
        assert not application_called


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [1, "OK", None])
async def test_asgi_middleware_admits_only_true(answer: object) -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("the app must not run")

    async def admit(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        return cast(bool, answer)

    with _exchange(app, admit=admit) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(409)


@pytest.mark.asyncio
async def test_asgi_middleware_rejects_a_duplicate_without_dispatch() -> None:
    application_calls = 0

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal application_calls
        application_calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        first = await _invoke(middleware, wire)
        duplicate = await _invoke(middleware, wire)
        assert first[0]["status"] == 200
        assert read_reply(reader, duplicate[1]["body"]) == Response(409)
        assert application_calls == 1


@pytest.mark.asyncio
async def test_asgi_middleware_hides_unknown_psk_ids() -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive an unresolved request")

    def missing_psk(_psk_id: bytes, _scope: Scope) -> bytes:
        raise KeyError("private credential lookup detail")

    with _exchange(app, resolve=missing_psk) as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire)
        assert (messages[0]["status"], messages[1]["body"]) == (422, b"")


@pytest.mark.asyncio
async def test_asgi_middleware_maps_psk_resolver_outages_to_503() -> None:
    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        pytest.fail("application must not receive a request without credentials")

    async def unavailable_psk(_psk_id: bytes, _scope: Scope) -> bytes:
        raise RuntimeError("private resolver outage detail")

    with _exchange(app, resolve=unavailable_psk) as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire)
        assert (messages[0]["status"], messages[1]["body"]) == (503, b"")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [
        ("duplicate_host", 421),
        ("encoded_response", 500),
        ("invalid_header", 500),
        ("invalid_sequence", 500),
    ],
)
async def test_asgi_middleware_turns_boundary_failures_into_protected_replies(
    failure: str, expected_status: int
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

    with _exchange(app) as (middleware, wire, reader):
        extra_headers = ((b"host", b"other.example.test"),) if failure == "duplicate_host" else ()
        messages = await _invoke(middleware, wire, extra_headers=extra_headers)
        assert messages[0]["status"] == 200
        assert read_reply(reader, messages[1]["body"]) == Response(expected_status)
        assert messages[1]["more_body"] is False
        assert application_called is (failure != "duplicate_host")


def _check_log(
    caplog: pytest.LogCaptureFixture, status: int, level: str, cause: type[BaseException] | None, reason: str
) -> None:
    """Check the one record. ``reason`` is a part of its text that tells this refusal from the others."""
    [found] = logged_refusals(caplog.records)
    assert (found.status, found.level) == (status, level)
    assert found.cause is None if cause is None else found.cause is not None and issubclass(found.cause, cause)
    assert reason in found.reason
    assert not any(clear in found.reason for clear in (PSK_ID.decode(), "api.example.test", "/items"))


def _source_fails(*_: object) -> NoReturn:
    raise ConnectionError("the source is down")


def _unknown_id(*_: object) -> NoReturn:
    raise LookupError


def _gives(answer: object) -> Callable[..., Any]:
    def callback(*_: object) -> object:
        return answer

    return callback


async def _no_app(_scope: Scope, _receive: Receive, _send: Send) -> None:
    pytest.fail("the app must not run")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "status", "level", "cause", "reason"),
    [
        ({"admit": _gives(None)}, 409, "WARNING", None, "replay_rejected"),
        ({"admit": _source_fails}, 503, "ERROR", ConnectionError, "replay callback"),
        ({"expected_authority": "other.example.test"}, 421, "WARNING", None, "host or port"),
        ({"cut": 1}, 400, "WARNING", None, "authentication_failed"),
        ({"tempdir": "/no/such/folder"}, 503, "ERROR", FileNotFoundError, "stored"),
    ],
    ids=["replay", "store", "authority", "body", "storage"],
)
async def test_a_proxy_sees_status_200_and_the_log_has_the_refusal(
    options: dict[str, Any],
    status: int,
    level: str,
    cause: type[BaseException] | None,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    monkeypatch.setattr(tempfile, "tempdir", options.pop("tempdir", None))
    cut = options.pop("cut", 0)
    with _exchange(_no_app, _POST, os.urandom(300 * 1024), **options) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire[: len(wire) - cut])
        assert messages[0]["status"] == 200
        assert read_reply(reader, messages[1]["body"]) == Response(status)
    _check_log(caplog, status, level, cause, reason)


def _reply_of(status: int, name: bytes, value: bytes) -> ASGIApp:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": [(name, value)]})
        await send({"type": "http.response.body", "body": b"x", "more_body": False})

    return app


async def _broken_app(_scope: Scope, _receive: Receive, _send: Send) -> None:
    raise LookupError("a fault of the app")


async def _silent_app(_scope: Scope, _receive: Receive, _send: Send) -> None:
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app", "cause"),
    [
        (_broken_app, LookupError),
        (_silent_app, RuntimeError),
        (_reply_of(404, b"content-type", b"text/event-stream"), ProtocolError),
    ],
    ids=["the app raises", "the app does not reply", "the engine refuses the reply"],
)
async def test_the_log_has_the_cause_of_a_500(
    app: ASGIApp, cause: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert messages[0]["status"] == 200
        assert read_reply(reader, messages[1]["body"]) == Response(500)
    _check_log(caplog, 500, "ERROR", cause, "app")


@pytest.mark.asyncio
async def test_the_outer_fields_do_not_show_a_refusal() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app) as (middleware, wire, _reader):
        accepted, refused = [await _invoke(middleware, wire) for _ in range(2)]
    # The same message, but for the encrypted bytes. No padding hides the size, but the size of these two is the same.
    assert accepted[0] == refused[0]
    assert len(accepted[1].pop("body")) == len(refused[1].pop("body"))
    assert accepted[1:] == refused[1:]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "changes", "status", "level", "cause", "reason"),
    [
        ({"resolve": _source_fails}, {}, 503, "ERROR", ConnectionError, "PSK callback"),
        ({"resolve": _gives(b"short")}, {}, 503, "ERROR", None, "invalid_credential"),
        ({"resolve": _gives(bytes(48))}, {}, 422, "INFO", None, "authentication_failed"),
        ({"resolve": _unknown_id}, {}, 422, "INFO", None, "authentication_failed"),
        ({}, {"query_string": b"a=1"}, 400, "INFO", None, "query"),
        ({}, {"method": "PUT"}, 405, "INFO", None, "method"),
        ({}, {"headers": [(b"content-type", b"a/b")] * 2}, 400, "INFO", None, "header fields"),
        ({}, {"headers": [(b"content-type", b"a/b")]}, 415, "INFO", None, "content type"),
    ],
    ids=["source", "short PSK", "wrong PSK", "unknown PSK ID", "query", "method", "fields", "type"],
)
async def test_a_proxy_and_the_log_have_a_plain_refusal(
    options: dict[str, Any],
    changes: dict[str, object],
    status: int,
    level: str,
    cause: type[BaseException] | None,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    with _exchange(_no_app, **options) as (middleware, wire, _reader):
        messages = await _invoke(middleware, wire, changes=changes)
    assert (messages[0]["status"], messages[1]["body"]) == (status, b"")
    _check_log(caplog, status, level, cause, reason)


@pytest.mark.asyncio
async def test_the_log_has_the_refusal_of_a_closed_middleware(caplog: pytest.LogCaptureFixture) -> None:
    with _exchange(_no_app) as (middleware, wire, _reader):
        middleware.close()
        messages = await _invoke(middleware, wire)
    assert messages[0]["status"] == 503
    _check_log(caplog, 503, "ERROR", None, "closed")


@pytest.mark.asyncio
@pytest.mark.parametrize("moment", ["start", "callback", "callback for an unknown ID"])
async def test_a_close_refuses_an_open_call_whose_psk_has_no_check_yet(
    moment: str, caplog: pytest.LogCaptureFixture
) -> None:
    async def resolve(_psk_id: bytes, _scope: Scope) -> bytes:
        # After the close, the app can have closed its PSK source too.
        assert not middleware.closed
        middleware.close()
        if moment == "callback for an unknown ID":
            raise LookupError
        return PSK

    with _exchange(_no_app, resolve=resolve) as (middleware, wire, _reader):
        parts = iter([wire[:20], wire[20:]])

        async def receive() -> Message:
            part = next(parts)
            more = len(part) == 20
            if moment == "start" and not more:
                middleware.close()
            return {"type": "http.request", "body": part, "more_body": more}

        messages = await _invoke(middleware, wire, receive=receive)
    assert (messages[0]["status"], messages[1]["body"]) == (503, b"")
    _check_log(caplog, 503, "ERROR", None, "closed")


@pytest.mark.asyncio
async def test_a_call_with_a_checked_psk_goes_on_after_a_close() -> None:
    async def admit(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        middleware.close()
        return True

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        size = 0
        while (part := await receive())["more_body"]:
            size += len(part["body"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(size).encode(), "more_body": False})

    # Over 256 KiB, so that a worker thread and a file take a part too.
    with _exchange(app, _POST, os.urandom(300 * 1024), admit=admit) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
    assert read_reply(reader, messages[1]["body"]) == Response(200, body=str(300 * 1024).encode())


@pytest.mark.asyncio
async def test_an_open_sse_reply_goes_on_after_a_close() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        middleware.close()
        await send({"type": "http.response.body", "body": b"data: 2\n\n", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
    parts = [part for message in messages[1:] for part in reader.feed(message["body"])]
    assert parts[1:] == [b"data: 1\n\n", b"data: 2\n\n"]
    assert list(reader.finish()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("app", "options"), [(_no_app, {"admit": _source_fails}), (_broken_app, {})])
async def test_no_frame_of_a_logged_error_holds_the_psk(
    app: ASGIApp, options: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """Some log handlers store the local variables of each frame."""
    with _exchange(app, **options) as (middleware, wire, _reader):
        await _invoke(middleware, wire)
    [record] = [record for record in caplog.records if record.name.startswith("hpke_http.")]
    assert record.exc_info is not None
    kind, error, trace = record.exc_info
    assert kind is not None
    assert error is not None
    text = "".join(traceback.TracebackException(kind, error, trace, capture_locals=True).format())
    assert "scope = " in text
    assert repr(PSK) not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"resolve": _unknown_id},
        {"resolve": _gives(bytes(48))},
        {"resolve": _source_fails},
        {"admit": _gives(None)},
        {"admit": _source_fails},
        {"expected_authority": "other.example.test"},
    ],
    ids=["unknown PSK ID", "wrong PSK", "PSK source", "replay", "replay store", "authority"],
)
async def test_a_refusal_frees_the_receive_of_the_host_at_once(
    options: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    # Granian before 2.8.6 blocks a connection while something holds its receive, if nobody read the whole body.
    # pytest stores each log record, and a record holds its error.
    caplog.set_level(logging.CRITICAL, "hpke_http")
    with _exchange(_no_app, **options) as (middleware, wire, _reader):

        async def receive() -> Message:
            return {"type": "http.request", "body": wire, "more_body": False}

        seen = weakref.ref(receive)
        with without_the_collector():
            await _invoke(middleware, wire, receive=receive)
            del receive
            assert await is_freed(seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "changes", "expected"),
    [
        ({}, {"query_string": b"a=1"}, 0),
        ({}, {"method": "PUT"}, 0),
        ({}, {"headers": [(b"content-type", b"a/b")]}, 0),
        ({"resolve": _gives(bytes(48))}, {}, 1),
        ({"admit": _gives(None)}, {}, 1),
        ({"expected_authority": "other.example.test"}, {}, 1),
    ],
    ids=["query", "method", "type", "wrong PSK", "replay", "authority"],
)
async def test_a_refusal_does_not_read_the_rest_of_the_body(
    options: dict[str, Any], changes: dict[str, object], expected: int
) -> None:
    # The rest is the work of the ASGI server. The NOTE in HPKEMiddleware.__call__ says what such a read breaks.
    reads = 0
    with _exchange(_no_app, _POST, os.urandom(300 * 1024), **options) as (middleware, wire, _reader):

        async def receive() -> Message:
            nonlocal reads
            reads += 1
            if reads > expected:
                return {"type": "http.disconnect"}  # so that a loop that reads the rest ends
            return {"type": "http.request", "body": wire[:200_000], "more_body": True}

        messages = await _invoke(middleware, wire, receive=receive, changes=changes)
    assert messages[-1]["more_body"] is False
    assert reads == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", ["resolve", "admit"])
async def test_the_error_of_a_callback_that_gives_a_task_goes_away_at_once(
    callback: str, caplog: pytest.LogCaptureFixture
) -> None:
    # On Python 3.12, such an error can hold the receive of the host too. The other versions show the fault only in the
    # error itself, so look at the error.
    caplog.set_level(logging.CRITICAL, "hpke_http")
    errors: list[weakref.ref[Exception]] = []

    class UnavailableError(Exception):
        def __init__(self) -> None:
            super().__init__()
            errors.append(weakref.ref(self))

    async def fail() -> NoReturn:
        raise UnavailableError

    def give_a_task(*_: object) -> asyncio.Task[NoReturn]:
        return asyncio.create_task(fail())

    options: dict[str, Any] = {callback: give_a_task}
    with _exchange(_no_app, **options) as (middleware, wire, _reader), without_the_collector():
        await _invoke(middleware, wire)
        [seen] = errors
        assert await is_freed(seen)


@pytest.mark.asyncio
async def test_a_failed_close_of_the_storage_sends_no_second_reply(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def failed_close(_spool: object) -> None:
        raise OSError("a fault of the disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "close", failed_close)
    messages: list[Message] = []

    async def send(message: Message) -> None:
        messages.append(message)

    app = _reply_of(200, b"x-a", b"b")
    with _exchange(app, _POST, os.urandom(300 * 1024)) as (middleware, wire, reader):
        with pytest.raises(OSError, match="a fault of the disk"):
            await _invoke(middleware, wire, send=send)
        assert [message["type"] for message in messages] == ["http.response.start", "http.response.body"]
        assert read_reply(reader, messages[1]["body"]).status == 200
    assert logged_refusals(caplog.records) == []


@pytest.mark.asyncio
async def test_the_log_has_an_error_of_the_host_during_the_upload(caplog: pytest.LogCaptureFixture) -> None:
    with _exchange(_no_app, _POST, os.urandom(300 * 1024)) as (middleware, wire, reader):
        parts: Iterator[Message] = iter([{"type": "http.request", "body": wire[:200_000], "more_body": True}])

        async def receive() -> Message:
            for part in parts:
                return part
            raise TimeoutError("a slow upload")

        messages = await _invoke(middleware, wire, receive=receive)
        assert read_reply(reader, messages[1]["body"]) == Response(503)
    _check_log(caplog, 503, "ERROR", TimeoutError, "received")


@pytest.mark.asyncio
async def test_a_client_that_leaves_gives_no_log(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "hpke_http")
    with _exchange(_no_app, _POST, os.urandom(300 * 1024)) as (middleware, wire, _reader):
        parts: Iterator[Message] = iter(
            [{"type": "http.request", "body": wire[:200_000], "more_body": True}, {"type": "http.disconnect"}]
        )

        async def receive() -> Message:
            return next(parts)

        await _invoke(middleware, wire, receive=receive)
    assert logged_refusals(caplog.records) == []


@pytest.mark.asyncio
async def test_an_app_error_after_the_whole_reply_goes_to_the_host() -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})
        # An OSError must not look like a fault of the temporary storage, which gives a second reply.
        raise OSError("a fault of the app")

    messages: list[Message] = []

    async def outer_send(message: Message) -> None:
        messages.append(message)

    with _exchange(app) as (middleware, wire, reader):
        with pytest.raises(RuntimeError, match="after the end of its reply") as raised:
            await _invoke(middleware, wire, send=outer_send)
        assert isinstance(raised.value.__cause__, OSError)
        assert read_reply(reader, messages[1]["body"]) == Response(200, (), b"ok")
    assert len(messages) == 2


@pytest.mark.asyncio
async def test_the_error_of_a_starlette_route_goes_to_the_host(caplog: pytest.LogCaptureFixture) -> None:
    """Starlette sends its own 500 and then raises the error again. So the middleware refuses nothing."""

    def broken(_request: Request) -> NoReturn:
        raise LookupError("a fault of the route")

    messages: list[Message] = []

    async def outer_send(message: Message) -> None:
        messages.append(message)

    with _exchange(Starlette(routes=[Route("/{path:path}", broken)])) as (middleware, wire, reader):
        with pytest.raises(RuntimeError) as raised:
            await _invoke(middleware, wire, send=outer_send)
        assert isinstance(raised.value.__cause__, LookupError)
        assert read_reply(reader, messages[1]["body"]).status == 500
    assert logged_refusals(caplog.records) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authority", "status", "expected_calls"),
    [
        ("other.example.test", 421, 0),
        ("API.example.test:443", 204, 1),
        ("api.example.test:00443", 204, 1),
        ("api.example.test:0", 421, 0),
        ("api.example.test:8443", 421, 0),
        ("[::1]:8443", 421, 0),
    ],
)
async def test_explicit_authority_checks_the_authenticated_target(
    authority: str, status: int, expected_calls: int
) -> None:
    calls = 0

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal calls
        calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    with _exchange(app, replace(_GET, authority=authority), expected_authority="api.example.test") as (
        middleware,
        wire,
        reader,
    ):
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]) == Response(status)
        assert calls == expected_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("app_fails", [False, True])
async def test_the_middleware_closes_after_the_app_handled_the_shutdown(*, app_fails: bool) -> None:
    during: list[Message] = []
    sent: list[str] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            await _reply_of(200, b"x-logical", b"yes")(scope, receive, send)
            return
        while (await receive())["type"] != "lifespan.shutdown":
            await send({"type": "lifespan.startup.complete"})
        # Calls can be open until the app ends them here, so the middleware must still work.
        during.extend(await _invoke(middleware, wire))
        if app_fails:
            raise ConnectionError("the cleanup of the app failed")
        await send({"type": "lifespan.shutdown.complete"})

    async def send(message: Message) -> None:
        sent.append(message["type"])

    with _exchange(app) as (middleware, wire, reader):
        events: Iterator[Message] = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])

        async def receive() -> Message:
            return next(events)

        with pytest.raises(ConnectionError) if app_fails else contextlib.nullcontext():
            await middleware({"type": "lifespan"}, receive, send)
        after = await _invoke(middleware, wire)
    assert read_reply(reader, during[1]["body"]).body == b"x"
    assert after[0]["status"] == 503
    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"][: 1 if app_fails else 2]


@pytest.mark.asyncio
async def test_the_middleware_closes_after_the_shutdown_of_the_last_worker() -> None:
    # A reload of Granian on free-threaded Python does this: see _run_lifespan.
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            await _reply_of(200, b"x-logical", b"yes")(scope, receive, send)
            return
        while (kind := (await receive())["type"]) != "lifespan.shutdown":
            await send({"type": f"{kind}.complete"})
        await send({"type": f"{kind}.complete"})

    async def start_worker() -> Callable[[], Awaitable[None]]:
        """Start one lifespan, and return the function that stops it."""
        events: asyncio.Queue[Message] = asyncio.Queue()
        replies: asyncio.Queue[Message] = asyncio.Queue()
        lifespan = asyncio.ensure_future(middleware({"type": "lifespan"}, events.get, replies.put))
        events.put_nowait({"type": "lifespan.startup"})
        assert await replies.get() == {"type": "lifespan.startup.complete"}

        async def stop() -> None:
            events.put_nowait({"type": "lifespan.shutdown"})
            await lifespan

        return stop

    with _exchange(app) as (middleware, wire, reader):
        stop_old, stop_new = await start_worker(), await start_worker()
        await stop_old()
        messages = await _invoke(middleware, wire)
        assert messages[0]["status"] == 200
        assert read_reply(reader, messages[1]["body"]).body == b"x"
        await stop_new()
        assert (await _invoke(middleware, wire))[0]["status"] == 503


@pytest.mark.asyncio
async def test_an_app_reply_loses_a_field_that_the_engine_refuses() -> None:
    # The engine gives the list of the names. A reply with one of them must reach the client without it.
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"te", b"x"), (b"x-logical", b"yes")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    with _exchange(app) as (middleware, wire, reader):
        messages = await _invoke(middleware, wire)
        assert messages[0]["status"] == 200
        response = read_reply(reader, messages[1]["body"])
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

    with _exchange(app) as (middleware, wire, reader):
        with contextlib.nullcontext() if ending == "return" else pytest.raises(ValueError, match="no lifespan support"):
            await middleware({"type": "lifespan"}, receive, send)
        messages = await _invoke(middleware, wire)
        assert read_reply(reader, messages[1]["body"]).status == 204


async def _invoke(
    middleware: HPKEMiddleware,
    wire: bytes,
    *,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    raw_path: bytes | None = b"/protected",
    disconnect_after_body: bool = False,
    send: Send | None = None,
    receive: Receive | None = None,
    changes: dict[str, object] | None = None,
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
                (b"content-length", str(len(wire)).encode()),
                *extra_headers,
            ],
            "server": ("api.example.test", 443),
            "client": ("127.0.0.1", 50000),
            **(changes or {}),
        },
    )
    received: asyncio.Queue[Message] = asyncio.Queue()
    received.put_nowait({"type": "http.request", "body": wire, "more_body": False})
    if disconnect_after_body:
        received.put_nowait({"type": "http.disconnect"})

    async def record(message: Message) -> None:
        messages.append(message)

    await middleware(scope, receive or received.get, send or record)
    return messages
