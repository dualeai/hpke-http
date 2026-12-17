"""FastAPI/Starlette middleware coverage at the ASGI boundary."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Literal, NoReturn, cast

import pytest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import (
    CheckedRecord,
    Client,
    Header,
    Method,
    PreparsedStreamRequest,
    ProtectedRequest,
    ProtocolError,
    Request,
    Response,
    ServerKey,
)
from hpke_http.middleware.fastapi import HPKEMiddleware, PSKResolver, ReplayAdmitter
from hpke_http.testing import make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE, RESPONSE_MEDIA_TYPE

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


async def _invoke(
    middleware: HPKEMiddleware,
    envelope: bytes,
    *,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    raw_path: bytes | None = b"/protected",
    disconnect_after_body: bool = False,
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

    async def send(message: Message) -> None:
        messages.append(message)

    await middleware(scope, received.get, send)
    return messages
