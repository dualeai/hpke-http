"""The public Python API must traverse the private PyO3 extension."""

from __future__ import annotations

import importlib.machinery
import os
import runpy
import time
from array import array
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from hpke_http import (
    Client,
    Header,
    Limits,
    Method,
    ProtocolError,
    RefusalError,
    RequestHead,
    Response,
    ResponseHead,
    Server,
    ServerKey,
    SseSplitter,
    StartReader,
    StateError,
    _native,
    generate_key_pair,
    public_key_from_private,
)
from hpke_http.keys import sign_key_record
from hpke_http.testing import make_local_keys
from tests.exchange import admit, open_request, read_reply, read_start
from tests.local_keys import record_body
from tests.worker_gate import NativeCall, during_native_call

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
HEAD = RequestHead(Method.POST, "api.example.test", "/items?limit=2", (Header("content-type", "application/json"),))
SSE = (Header("content-type", "text/event-stream"),)


def _engines(limits: Limits | None = None) -> tuple[Client, Server]:
    keys = make_local_keys(KEY_ID)
    limits = limits or Limits()
    return (
        Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID, limits=limits),
        Server(keys.server_private_key, keys.key_record, limits=limits),
    )


def test_native_bootstrap_identity_and_extension_origin() -> None:
    assert _native.__file__ is not None
    assert any(_native.__file__.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)


def test_engine_of_another_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native, "VERSION", "different")
    with pytest.raises(ImportError, match="engine of version different"):
        runpy.run_module("hpke_http.protocol")


def test_the_method_list_is_the_list_of_the_engine() -> None:
    assert [method.value for method in Method] == _native.METHODS


# Keys


def test_server_gives_its_key_record_until_it_closes() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    record = server.key_record
    assert record is not None
    assert ServerKey.from_record(record, [keys.root_public_key]).key_id == KEY_ID
    server.close()
    with pytest.raises(StateError):
        _ = server.key_record
    with Server(keys.server_private_key, keys.server_public_key) as unsigned:
        assert unsigned.key_record is None


def test_wrong_key_files_have_stable_errors() -> None:
    keys = make_local_keys(KEY_ID)
    other = make_local_keys(KEY_ID)
    for private_key, public_key in (
        (keys.server_private_key, other.key_record),
        (keys.server_private_key, other.server_public_key),
        (keys.server_public_key, keys.server_private_key),
        (keys.server_private_key, "not a key"),
    ):
        with pytest.raises(ProtocolError) as captured:
            Server(private_key, public_key)
        assert captured.value.code == "invalid_configuration"
    for text in ("not a key", keys.key_record, keys.root_public_key):
        with pytest.raises(ProtocolError) as captured:
            ServerKey.pinned(text)
        assert captured.value.code == "invalid_configuration"


@pytest.mark.parametrize("key_id", [-1, 256, 1.0, True, "1", b"\x01", None])
def test_a_key_id_is_a_number_from_0_to_255(key_id: object) -> None:
    for call in (
        lambda: generate_key_pair(cast("int", key_id)),
        lambda: public_key_from_private(make_local_keys().server_private_key, cast("int", key_id)),
    ):
        with pytest.raises(ProtocolError) as captured:
            call()
        assert captured.value.code == "invalid_configuration"


@pytest.mark.parametrize("key_id", [0, 255])
def test_each_end_of_the_key_id_range_works(key_id: int) -> None:
    pair = generate_key_pair(key_id)
    assert ServerKey.pinned(pair.public_key).key_id == key_id
    assert public_key_from_private(pair.private_key, key_id) == pair.public_key


def test_server_key_states_its_trust() -> None:
    keys = make_local_keys(KEY_ID, use_for_s=90)
    checked = ServerKey.from_record(record_body(keys), [keys.root_public_key])
    assert (checked.key_id, checked.use_for_s) == (KEY_ID, 90)
    assert checked.expires_at is not None
    pinned = ServerKey.pinned(keys.server_public_key)
    assert (pinned.key_id, pinned.use_for_s, pinned.expires_at) == (KEY_ID, None, None)
    assert "PRIVATE" not in repr(generate_key_pair(KEY_ID))


def test_a_lone_surrogate_never_reaches_the_error() -> None:
    # os.environ gives a lone surrogate for a byte that is not UTF-8. Its
    # UnicodeEncodeError would hold the whole private key text.
    keys = make_local_keys(KEY_ID)
    private = keys.server_private_key + "\udc80"
    calls: list[Callable[[], object]] = [
        lambda: Server(private, keys.key_record),
        lambda: Server(keys.server_private_key, keys.key_record, accepted_keys=[(private, keys.key_record)]),
        lambda: public_key_from_private(private, KEY_ID),
        lambda: sign_key_record(private, keys.server_public_key, expires_at=1, use_for_s=1),
    ]
    for call in calls:
        with pytest.raises(ProtocolError) as caught:
            call()
        assert caught.value.code == "invalid_configuration"
        assert caught.value.__context__ is None
    # A path is not key text, but its query can hold a token.
    with pytest.raises(ValueError, match="ASCII") as path_error:
        _engines()[0].protect(replace(HEAD, path="/items?token=\udc80"))
    assert path_error.value.__context__ is None


# One exchange


def test_one_whole_exchange() -> None:
    client, server = _engines()
    wire, reader = client.protect(HEAD, b'{"name":"Ada"}')
    start, rest = read_start(wire)
    assert start.psk_id == PSK_ID
    authenticated = server.authenticate(start, PSK)
    assert len(authenticated.replay_id) == 32
    # 300 s of life and 30 s for a clock that is slow.
    assert 0 <= authenticated.retain_until - int(time.time()) - 329 <= 1
    head, body, right = authenticated.admit(accepted=True)
    assert (head.headers[0].name, head.headers[1:]) == ("date", HEAD.headers)
    assert replace(head, headers=HEAD.headers) == HEAD
    assert body.read_to_end(rest) == b'{"name":"Ada"}'
    expected = Response(201, (Header("content-type", "application/json"),), b'{"id":"item-1"}')
    reply = right.protect(expected.status, expected.headers, expected.body)
    assert read_reply(reader, reply) == expected

    # Each stage is for one use.
    for again in (
        lambda: server.authenticate(start, PSK),
        lambda: authenticated.admit(accepted=True),
        lambda: authenticated.refuse(503),
        lambda: body.read_to_end(b""),
        lambda: right.protect(200),
    ):
        with pytest.raises(StateError, match="continuation already consumed"):
            again()
    with pytest.raises(ProtocolError, match="malformed envelope"):
        list(reader.feed(b"x"))


@pytest.mark.parametrize("size", [1, 7, 4096])
def test_an_upload_and_an_sse_reply_in_parts_of_any_size(size: int) -> None:
    client, server = _engines()
    writer, reader, first = client.begin(HEAD)
    parts = [b"one", b"", os.urandom(200_000), b"four" * 1000]
    wire = first + b"".join(writer.push(part) for part in parts) + writer.finish()

    starts, start, at = StartReader(), None, 0
    while start is None:
        used, start = starts.feed(wire[at : at + size])
        at += used
    _, body, right = server.authenticate(start, PSK).admit(accepted=True)
    clear = bytearray()
    for offset in range(at, len(wire), size):
        for part in body.feed(wire[offset : offset + size]):
            clear += part
    for part in body.finish():
        clear += part
    assert clear == b"".join(parts)

    events = [b"data: 1\n\n", b"data: " + b"x" * 200_000 + b"\n\n", b"data: 3\n\n"]
    replies, reply = right.begin(200, SSE)
    reply += b"".join(replies.seal_event(event) for event in events) + replies.finish()
    got = [part for offset in range(0, len(reply), size) for part in reader.feed(reply[offset : offset + size])]
    got += reader.finish()
    assert got[0] == ResponseHead(200, SSE)
    assert b"".join(cast("list[bytes]", got[1:])) == b"".join(events)
    # The end stays the end.
    assert list(reader.finish()) == []


def test_a_cut_message_never_ends_well() -> None:
    client, server = _engines()
    wire, _ = client.protect(HEAD, os.urandom(100_000))
    (_, body, _), rest = admit(server, wire, PSK)
    list(body.feed(rest[:-1]))
    with pytest.raises(ProtocolError):
        list(body.finish())

    wire, reader = client.protect(HEAD)
    writer, reply = open_request(server, wire, PSK).right.begin(200, SSE)
    reply += writer.seal_event(b"data: 1\n\n")
    assert list(reader.feed(reply)) == [ResponseHead(200, SSE), b"data: 1\n\n"]
    with pytest.raises(ProtocolError):
        list(reader.finish())


def test_a_changed_byte_closes_the_reader() -> None:
    client, server = _engines()
    wire, reader = client.protect(HEAD, b"body")
    (_, body, right), rest = admit(server, wire, PSK)
    with pytest.raises(ProtocolError) as captured:
        body.read_to_end(rest + b"x")
    assert captured.value.code == "malformed_envelope"
    reply = bytearray(right.protect(200, (), b"reply"))
    reply[-1] ^= 1
    with pytest.raises(ProtocolError) as captured:
        read_reply(reader, bytes(reply))
    assert captured.value.code == "authentication_failed"
    with pytest.raises(StateError):
        list(reader.finish())


def test_coding_does_not_change_the_app_message() -> None:
    client, server = _engines()
    body = b"request-data-" * 1024
    head = replace(HEAD, headers=(Header("x-app", "1"),))
    wire, reader = client.protect(head, body)
    assert len(wire) < len(body)
    opened = open_request(server, wire, PSK)
    assert (opened.head.headers[1:], opened.body) == (head.headers, body)
    expected = Response(200, (Header("x-app", "2"),), b"response-data-" * 1024)
    reply = opened.right.protect(200, expected.headers, expected.body)
    assert len(reply) < len(expected.body)
    assert read_reply(reader, reply) == expected


# Refusals


def test_a_refusal_before_the_start_opens_has_no_reply() -> None:
    client, server = _engines()
    wire, _ = client.protect(HEAD)
    other = make_local_keys(KEY_ID + 1)
    unknown = Server(other.server_private_key, other.key_record)
    calls: list[tuple[Callable[[], object], int, str]] = [
        (lambda: StartReader().feed(b"\xff" * 5000), 400, "malformed_envelope"),
        (lambda: StartReader().finish(), 400, "malformed_envelope"),
        (lambda: server.authenticate(read_start(wire)[0], None), 422, "authentication_failed"),
        (lambda: server.authenticate(read_start(wire)[0], b"another credential with 32 bytes!!"), 422, ""),
        (lambda: unknown.authenticate(read_start(wire)[0], PSK), 422, "unknown_recipient_key"),
        (lambda: server.authenticate(read_start(wire)[0], b"short"), 503, "invalid_credential"),
    ]
    for call, status, code in calls:
        with pytest.raises(RefusalError) as refused:
            call()
        assert (refused.value.status, refused.value.reply) == (status, None)
        assert not code or refused.value.code == code


def test_a_later_refusal_is_a_reply_for_the_client() -> None:
    client, server = _engines()

    def replay(wire: bytes) -> bytes:
        with pytest.raises(RefusalError) as refused:
            server.authenticate(read_start(wire)[0], PSK).admit(accepted=False)
        assert (refused.value.code, refused.value.status) == ("replay_rejected", 409)
        assert refused.value.reply is not None
        return refused.value.reply

    def store_fails(wire: bytes) -> bytes:
        return server.authenticate(read_start(wire)[0], PSK).refuse(503)

    def wrong_host(wire: bytes) -> bytes:
        # The body did not come yet.
        return admit(server, wire, PSK)[0].right.protect(421)

    for refuse, status in ((replay, 409), (store_fails, 503), (wrong_host, 421)):
        writer, reader, first = client.begin(HEAD)
        assert read_reply(reader, refuse(first)) == Response(status)
        writer.close()


# Arguments


class _Index(bytearray):
    # As numpy.int64: a buffer and __index__. bytes(x) would read __index__ and give zero bytes.
    def __index__(self) -> int:
        return len(self)


@pytest.mark.parametrize("value", [bytearray(b"api"), memoryview(b"api"), array("B", b"api"), _Index(b"api")])
def test_each_bytes_like_object_works(value: object) -> None:
    # The type says bytes. At run time, each bytes-like object still works, as before.
    client = Client(ServerKey.pinned(make_local_keys().server_public_key), PSK, cast("bytes", value))
    assert read_start(client.protect(HEAD)[0])[0].psk_id == b"api"


NOT_BYTES = cast("bytes", 5)


def test_each_bytes_argument_refuses_a_number_and_keeps_the_state() -> None:
    client, server = _engines()

    def refused(call: Callable[[], object]) -> None:
        with pytest.raises(TypeError, match="bytes-like object is required"):
            call()

    server_key = ServerKey.pinned(make_local_keys(KEY_ID).server_public_key)
    # bytes(32) would give an all-zero 32-byte PSK with no error.
    refused(lambda: Client(server_key, cast("bytes", 32), PSK_ID))
    refused(lambda: Client(server_key, PSK, NOT_BYTES))
    refused(lambda: ServerKey.from_record(NOT_BYTES, []))
    refused(lambda: client.protect(HEAD, NOT_BYTES))
    refused(lambda: SseSplitter(64).feed(NOT_BYTES))
    refused(lambda: StartReader().feed(NOT_BYTES))

    writer, reader, first = client.begin(HEAD)
    refused(lambda: writer.push(NOT_BYTES))
    end = writer.finish()
    start, _ = read_start(first)
    refused(lambda: server.authenticate(start, NOT_BYTES))
    _, body, right = server.authenticate(start, PSK).admit(accepted=True)
    refused(lambda: body.feed(NOT_BYTES))
    refused(lambda: body.read_to_end(NOT_BYTES))
    assert body.read_to_end(end) == b""
    refused(lambda: right.protect(200, (), NOT_BYTES))
    events, reply = right.begin(200, SSE)
    refused(lambda: events.seal_event(NOT_BYTES))
    refused(lambda: reader.feed(NOT_BYTES))
    assert list(reader.feed(reply)) == [ResponseHead(200, SSE)]


@pytest.mark.parametrize(
    "name", [None, "max_body_len", "max_header_bytes", "max_header_count", "max_target_len", "max_request_bytes"]
)
def test_each_limit_reaches_the_engine(name: str | None) -> None:
    # The date field of the library counts too: 4 + 29 bytes.
    exact = Limits(max_body_len=2, max_header_bytes=3 + 33, max_header_count=2, max_target_len=5, max_request_bytes=2)
    limits = exact if name is None else replace(exact, **{name: getattr(exact, name) - 1})
    client = Client(ServerKey.pinned(make_local_keys().server_public_key), PSK, PSK_ID, limits=limits)
    head = RequestHead(Method.POST, "a.io", "/", (Header("x", "12"),))
    if name is None:
        client.protect(head, b"ab")
        return
    with pytest.raises(ProtocolError) as captured:
        client.protect(head, b"ab")
    assert captured.value.code == "limit_exceeded"


def test_each_side_limits_the_body_of_the_other_side() -> None:
    keys = make_local_keys(KEY_ID)
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID)
    body = bytes(200_000)  # it compresses to a few bytes
    wire, _ = client.protect(HEAD, body)
    for maximum, code in ((len(body), None), (len(body) - 1, "limit_exceeded")):
        server = Server(keys.server_private_key, keys.key_record, limits=Limits(max_body_len=maximum))
        (_, reader, _), rest = admit(server, wire, PSK)
        if code is None:
            assert reader.read_to_end(rest) == body
            continue
        with pytest.raises(ProtocolError) as raised:
            reader.read_to_end(rest)
        assert raised.value.code == code

    small = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID, limits=Limits(max_body_len=1))
    wire, replies = small.protect(HEAD)
    opened = open_request(Server(keys.server_private_key, keys.key_record), wire, PSK)
    with pytest.raises(ProtocolError) as raised:
        read_reply(replies, opened.right.protect(200, (), b"ab"))
    assert raised.value.code == "limit_exceeded"


@pytest.mark.parametrize("value", [-1, 1.5, True, 64 * 1024 * 1024 + 1])
def test_invalid_python_limit_values_have_stable_errors(value: object) -> None:
    with pytest.raises(ProtocolError) as captured:
        _engines(Limits(max_body_len=cast("int", value)))
    assert captured.value.code == "invalid_configuration"


def test_an_sse_event_limit_over_the_hard_body_limit_is_refused() -> None:
    # A splitter holds an event until its blank line, so a limit over the hard limit lets one event fill memory.
    SseSplitter(64 * 1024 * 1024).close()
    with pytest.raises(ProtocolError) as captured:
        SseSplitter(64 * 1024 * 1024 + 1)
    assert captured.value.code == "invalid_configuration"


def test_a_field_name_with_a_capital_letter_is_refused() -> None:
    with pytest.raises(ProtocolError) as captured:
        _engines()[0].protect(replace(HEAD, headers=(Header("Content-Type", "text/plain"),)))
    assert captured.value.code == "invalid_configuration"


def test_an_invalid_reply_keeps_the_right() -> None:
    client, server = _engines(Limits(max_body_len=4))
    wire, reader = client.protect(HEAD)
    right = open_request(server, wire, PSK).right
    calls: list[tuple[Callable[[], object], str]] = [
        *(
            (lambda status=status: right.protect(cast("int", status)), "")
            for status in (-1, 199, 1.5, True, 600, 70_000)
        ),
        (lambda: right.protect(204, (), b"x"), "invalid_configuration"),
        (lambda: right.protect(200, SSE), "invalid_configuration"),
        (lambda: right.protect(200, (), b"12345"), "limit_exceeded"),
        (lambda: right.begin(404, SSE), "invalid_configuration"),
        (lambda: right.begin(200, ()), "invalid_configuration"),
    ]
    for call, code in calls:
        with pytest.raises(ProtocolError) as captured:
            call()
        assert captured.value.code == (code or "invalid_configuration")
    assert read_reply(reader, right.protect(500)) == Response(500)


# Close and threads


def test_client_and_server_close() -> None:
    client, server = _engines()
    start, _ = read_start(client.protect(HEAD)[0])
    with client as entered_client, server as entered_server:
        assert entered_client is client
        assert entered_server is server
        assert not client.closed
        assert not server.closed
    client.close()
    server.close()
    assert client.closed
    assert server.closed
    for call in (lambda: client.protect(HEAD), lambda: client.begin(HEAD), lambda: server.authenticate(start, PSK)):
        with pytest.raises(StateError, match="is closed"):
            call()


def test_a_closed_server_or_client_does_not_end_an_exchange() -> None:
    client, server = _engines()
    wire, reader = client.protect(HEAD, b"body")
    client.close()
    start, rest = read_start(wire)
    authenticated = server.authenticate(start, PSK)
    server.close()
    _, body, right = authenticated.admit(accepted=True)
    assert body.read_to_end(rest) == b"body"
    assert read_reply(reader, right.protect(200, (), b"done")) == Response(200, (), b"done")


def test_each_object_is_closed_after_its_close() -> None:
    client, server = _engines()
    writer, reader, first = client.begin(HEAD)
    end = writer.finish()
    authenticated = server.authenticate(read_start(first)[0], PSK)
    _, body, right = server.authenticate(read_start(first)[0], PSK).admit(accepted=True)
    events, _ = server.authenticate(read_start(first)[0], PSK).admit(accepted=True).right.begin(200, SSE)
    splitter = SseSplitter(64)
    writer = client.begin(HEAD)[0]
    calls: list[tuple[Any, Callable[[], object]]] = [
        (writer, lambda: writer.push(b"x")),
        (reader, lambda: list(reader.finish())),
        (authenticated, lambda: authenticated.admit(accepted=True)),
        (body, lambda: list(body.feed(end))),
        (right, lambda: right.protect(200)),
        (events, events.finish),
        (splitter, lambda: splitter.feed(b"data: 1\n\n")),
    ]
    for item, call in calls:
        item.close()
        item.close()
        with pytest.raises(StateError):
            call()


def _push() -> NativeCall:
    writer, _, _ = _engines()[0].begin(HEAD)
    part = os.urandom(4 * 1024 * 1024)
    return NativeCall(writer, lambda: writer.push(part), lambda: writer.push(b"x"))


def _read_to_end() -> NativeCall:
    client, server = _engines()
    (_, reader, _), rest = admit(server, client.protect(HEAD, os.urandom(4 * 1024 * 1024))[0], PSK)
    return NativeCall(reader, lambda: reader.read_to_end(rest), lambda: list(reader.finish()))


def _seal_event() -> NativeCall:
    client, server = _engines()
    writer, _ = open_request(server, client.protect(HEAD)[0], PSK).right.begin(200, SSE)
    event = b"data: " + os.urandom(2 * 1024 * 1024).hex().encode() + b"\n\n"
    return NativeCall(writer, lambda: writer.seal_event(event), writer.finish)


def _protect() -> NativeCall:
    client, server = _engines()
    right = open_request(server, client.protect(HEAD)[0], PSK).right
    body = os.urandom(4 * 1024 * 1024)
    return NativeCall(right, lambda: right.protect(200, (), body), lambda: right.protect(500))


def _read_reply() -> NativeCall:
    client, server = _engines()
    wire, reader = client.protect(HEAD)
    reply = open_request(server, wire, PSK).right.protect(200, (), os.urandom(4 * 1024 * 1024))
    return NativeCall(reader, lambda: read_reply(reader, reply), lambda: list(reader.finish()))


CASES = [_push, _read_to_end, _seal_event, _protect, _read_reply]


def _second_call(case: NativeCall) -> str:
    # The error text shows that the first call holds the object now.
    with pytest.raises(StateError) as busy:
        case.again()
    return str(busy.value)


@pytest.mark.parametrize("make", CASES)
def test_a_second_call_at_the_same_time_does_not_harm_the_first(make: Callable[[], NativeCall]) -> None:
    second, first = during_native_call(make, _second_call)
    assert second == "object is in use by another call"
    assert not isinstance(first, BaseException), repr(first)


@pytest.mark.parametrize("make", CASES)
def test_close_from_another_thread_during_a_native_call_does_not_raise(make: Callable[[], NativeCall]) -> None:
    def close(case: NativeCall) -> str:
        busy = _second_call(case)
        case.item.close()
        return busy

    closed, outcome = during_native_call(make, close)
    assert closed == "object is in use by another call"
    # The call in flight ends with the library's own error, and gives no output after close().
    assert isinstance(outcome, StateError), repr(outcome)
