"""The public Python API must traverse the private PyO3 extension."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
import time
import tracemalloc
from array import array
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest

from hpke_http import (
    BINDING_ABI_VERSION,
    PACKAGE_VERSION,
    PROTOCOL_ID,
    Client,
    Header,
    Limits,
    Method,
    OpenedStreamRequest,
    PreparsedRequest,
    PreparsedStreamRequest,
    ProtocolError,
    Request,
    RequestHead,
    Response,
    ResponseOpener,
    ResponseSealer,
    Server,
    ServerKey,
    SseSplitter,
    StateError,
    StreamResponseRight,
    _native,
    generate_key_pair,
    public_key_from_private,
)
from hpke_http.keys import sign_key_record
from hpke_http.protocol import StreamRequestSealer, validate_build_info
from hpke_http.testing import make_local_keys
from tests.local_keys import record_body
from tests.worker_gate import close_before_each_step, during_native_call

KEY_ID = b"primary-2026-09"
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"


def _engines(limits: Limits | None = None) -> tuple[Client, Server]:
    key_pair = make_local_keys(KEY_ID)
    limits = limits or Limits()
    return (
        Client(ServerKey.pinned(key_pair.server_public_key), PSK, PSK_ID, limits=limits),
        Server(key_pair.server_private_key, key_pair.key_record, limits=limits),
    )


def _request(body: bytes = b'{"name":"Ada"}') -> Request:
    return Request(
        method=Method.POST,
        authority="api.example.test",
        path="/items?limit=2",
        headers=(Header("content-type", "application/json"),),
        body=body,
    )


def test_native_bootstrap_identity_and_extension_origin() -> None:
    version, protocol, abi = _native.native_build_info()
    assert version == PACKAGE_VERSION
    assert protocol == PROTOCOL_ID
    assert abi == BINDING_ABI_VERSION
    assert _native.__file__ is not None
    assert any(_native.__file__.endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)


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
    with pytest.raises(ProtocolError) as captured:
        generate_key_pair(b"")
    assert captured.value.code == "invalid_configuration"


@pytest.mark.parametrize("key_id", [5, True, "api", None, [1, 2]])
def test_key_pair_refuses_a_key_id_that_is_not_bytes(key_id: object) -> None:
    # bytes(5) would give the ID b"\x00" * 5 with no error.
    with pytest.raises(TypeError, match="bytes-like object is required"):
        generate_key_pair(key_id)  # pyright: ignore[reportArgumentType]


class _Index(bytearray):
    # As numpy.int64: a buffer and __index__. bytes(x) would read __index__ and give zero bytes.
    def __index__(self) -> int:
        return len(self)


@pytest.mark.parametrize("key_id", [bytearray(b"api"), memoryview(b"api"), array("B", b"api"), _Index(b"api")])
def test_key_pair_takes_each_bytes_type(key_id: object) -> None:
    # The type says bytes. At run time, each bytes-like object still works, as before.
    public_key = generate_key_pair(key_id).public_key  # pyright: ignore[reportArgumentType]
    assert ServerKey.pinned(public_key).key_id == b"api"


def test_a_body_over_the_limit_is_refused_before_any_copy() -> None:
    client, server = _engines(Limits(max_body_len=1 << 20))
    opened = server.preparse(client.protect(_request()).envelope).authenticate(PSK).admit(accepted=True)
    # 4 MiB in 1 Mi items of 4 bytes: the limit must count bytes, not items.
    body = cast("bytes", memoryview(array("I", bytes(4 << 20))))
    calls: list[Callable[[], object]] = [
        lambda: client.protect(replace(_request(), body=body)),
        lambda: opened.protect_response(Response(200, body=body)),
    ]
    # Only a memory trace sees a copy: bytes(memoryview(x)) calls no method of the body.
    # PYTHONTRACEMALLOC can start the trace before the test. Then keep it on.
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        for call in calls:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            with pytest.raises(ProtocolError, match="limit exceeded"):
                call()
            assert tracemalloc.get_traced_memory()[1] - before < 1 << 20
    finally:
        if started:
            tracemalloc.stop()
    client.close()
    server.close()


NOT_BYTES = cast("bytes", 5)


def test_each_bytes_argument_refuses_a_number_and_keeps_the_state() -> None:
    client, server = _engines()

    def refused(call: Callable[[], object]) -> None:
        with pytest.raises(TypeError, match="bytes-like object is required"):
            call()

    keys = make_local_keys(KEY_ID)
    server_key = ServerKey.pinned(keys.server_public_key)
    # bytes(32) would give an all-zero 32-byte PSK with no error.
    refused(lambda: Client(server_key, cast("bytes", 32), PSK_ID))
    refused(lambda: Client(server_key, PSK, NOT_BYTES))
    refused(lambda: public_key_from_private(keys.server_private_key, NOT_BYTES))
    refused(lambda: ServerKey.from_record(NOT_BYTES, []))
    refused(lambda: client.protect(replace(_request(), body=NOT_BYTES)))
    refused(lambda: server.preparse(NOT_BYTES))
    refused(lambda: server.stream_start_length(NOT_BYTES))
    refused(lambda: server.preparse_stream(NOT_BYTES))
    refused(lambda: SseSplitter(64).feed(NOT_BYTES))

    protected = client.protect(_request())
    preparsed = server.preparse(protected.envelope)
    refused(lambda: preparsed.authenticate(NOT_BYTES))
    opened = preparsed.authenticate(PSK).admit(accepted=True)
    refused(lambda: opened.protect_response(Response(200, body=NOT_BYTES)))
    writer, start = opened.into_sealer(200, ())
    refused(lambda: writer.seal_finite_body(NOT_BYTES))
    data = writer.seal_finite_body(b"ok")
    refused(lambda: protected.open_response(NOT_BYTES))
    assert protected.open_response(start + (data or b"") + writer.finish()).body == b"ok"

    sealer, first = client.begin_stream(RequestHead(Method.POST, "api.example.test", "/items"))
    refused(lambda: sealer.push(NOT_BYTES))
    end, request = sealer.finish()
    stream = server.preparse_stream(first)
    refused(lambda: stream.authenticate(NOT_BYTES))
    opened_stream = stream.authenticate(PSK).admit(accepted=True)
    refused(lambda: opened_stream.feed(NOT_BYTES))
    assert opened_stream.feed(end) == (len(end), ("end", b""))
    events, sse_start = opened_stream.finish_eof().into_sealer(200, (Header("content-type", "text/event-stream"),))
    refused(lambda: events.seal_sse_block(NOT_BYTES))
    events.seal_sse_block(b"data: x\n\n")
    reader = request.into_opener()
    refused(lambda: reader.feed(NOT_BYTES))
    assert reader.feed(sse_start)[0] > 0
    client.close()
    server.close()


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
    client, server = _engines()
    with pytest.raises(ValueError, match="ASCII") as path_error:
        client.protect(replace(_request(), path="/items?token=\udc80"))
    assert path_error.value.__context__ is None
    client.close()
    server.close()


def test_server_key_states_its_trust() -> None:
    keys = make_local_keys(KEY_ID, use_for_s=90)
    checked = ServerKey.from_record(record_body(keys), [keys.root_public_key])
    assert (checked.key_id, checked.use_for_s) == (KEY_ID, 90)
    assert checked.expires_at is not None
    pinned = ServerKey.pinned(keys.server_public_key)
    assert (pinned.key_id, pinned.use_for_s, pinned.expires_at) == (KEY_ID, None, None)
    assert "PRIVATE" not in repr(generate_key_pair(KEY_ID))


def test_removed_python_protocol_modules_are_not_importable() -> None:
    for module in (
        "hpke_http.constants",
        "hpke_http.core",
        "hpke_http.exceptions",
        "hpke_http.headers",
        "hpke_http.hpke",
        "hpke_http.primitives.aead",
        "hpke_http.primitives.kem",
        "hpke_http.streaming",
    ):
        with pytest.raises(ModuleNotFoundError) as error:
            importlib.import_module(module)
        missing_module = error.value.name
        assert missing_module is not None
        assert module == missing_module or module.startswith(f"{missing_module}.")


@pytest.mark.parametrize(
    ("version", "protocol", "abi"),
    [
        ("different", PROTOCOL_ID, BINDING_ABI_VERSION),
        (PACKAGE_VERSION, "different", BINDING_ABI_VERSION),
        (PACKAGE_VERSION, PROTOCOL_ID, BINDING_ABI_VERSION + 1),
    ],
)
def test_build_info_skew_is_rejected(version: str, protocol: str, abi: int) -> None:
    with pytest.raises(ImportError, match="native module mismatch"):
        validate_build_info(version, protocol, abi)


def test_complete_python_transaction_and_one_shot_lifecycle() -> None:
    client, server = _engines()
    protected = client.protect(_request())
    preparsed = server.preparse(protected.envelope)
    assert preparsed.psk_id == PSK_ID

    authenticated = preparsed.authenticate(PSK)
    assert len(authenticated.replay_id) == 32
    assert isinstance(authenticated.retain_until_exclusive, int)
    assert authenticated.retain_until_exclusive > int(time.time())
    opened = authenticated.admit(accepted=True)
    assert opened.request == _request()

    expected = Response(
        status=201,
        headers=(Header("content-type", "application/json"),),
        body=b'{"id":"item-1"}',
    )
    encrypted_response = opened.protect_response(expected)
    assert protected.open_response(encrypted_response) == expected

    assert protected.consumed
    assert preparsed.consumed
    assert authenticated.consumed
    assert opened.response_consumed
    with pytest.raises(StateError, match="continuation already consumed"):
        protected.open_response(encrypted_response)


def test_stream_completion_returns_response_right_without_request_body() -> None:
    client, server = _engines()
    writer, first = client.begin_stream(RequestHead(Method.POST, "api.example.test", "/items"))
    end, opener = writer.finish()
    opened = server.preparse_stream(first).authenticate(PSK).admit(accepted=True)
    used, record = opened.feed(end)
    assert used == len(end)
    assert record == ("end", b"")
    response_right = opened.finish_eof()
    assert isinstance(response_right, StreamResponseRight)
    assert not hasattr(response_right, "request")
    expected = Response(status=200, body=b"ok")
    assert opener.open_response(response_right.protect_response(expected)) == expected
    client.close()
    server.close()


@pytest.mark.parametrize("body", [b"", b"finite body"])
def test_low_level_finite_response_sealer(body: bytes) -> None:
    client, server = _engines()
    try:
        protected = client.protect(_request())
        opened = server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
        headers = (Header("content-type", "text/plain"),)
        writer, start = opened.into_sealer(200, headers)
        data = writer.seal_finite_body(body)
        assert (data is None) == (body == b"")
        end = writer.finish()
        assert protected.open_response(start + (data or b"") + end) == Response(200, headers, body)
    finally:
        client.close()
        server.close()


def test_native_body_coding_preserves_logical_http() -> None:
    keys = make_local_keys(KEY_ID)
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID)
    server = Server(keys.server_private_key, keys.key_record)
    body = b"request-data-" * 1024
    expected_request = Request(
        method=Method.POST,
        authority="api.example.test",
        path="/compressed",
        headers=(Header("content-length", str(len(body))),),
        body=body,
    )
    protected = client.protect(expected_request)
    assert len(protected.envelope) < len(body)
    opened = server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
    assert opened.request == expected_request
    response_body = b"response-data-" * 1024
    expected_response = Response(
        status=200,
        headers=(Header("content-length", str(len(response_body))),),
        body=response_body,
    )
    encrypted = opened.protect_response(expected_response)
    assert len(encrypted) < len(response_body)
    assert protected.open_response(encrypted) == expected_response
    client.close()
    server.close()


@pytest.mark.parametrize(
    "name", [None, "max_body_len", "max_header_bytes", "max_header_count", "max_target_len", "max_request_bytes"]
)
def test_each_limit_reaches_the_engine(name: str | None) -> None:
    exact = Limits(max_body_len=2, max_header_bytes=3, max_header_count=1, max_target_len=5, max_request_bytes=2)
    limits = exact if name is None else replace(exact, **{name: getattr(exact, name) - 1})
    client = Client(ServerKey.pinned(make_local_keys().server_public_key), PSK, PSK_ID, limits=limits)
    request = Request(Method.POST, "a.io", "/", (Header("x", "12"),), b"ab")
    if name is None:
        client.protect(request).close()
    else:
        with pytest.raises(ProtocolError) as captured:
            client.protect(request)
        assert captured.value.code == "limit_exceeded"
    client.close()


def test_binding_size_guards_preserve_one_shot_consumption() -> None:
    keys = make_local_keys(KEY_ID)
    limits = Limits(max_body_len=1, max_request_bytes=1)
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID, limits=limits)
    server = Server(keys.server_private_key, keys.key_record, limits=limits)
    with pytest.raises(ProtocolError) as oversized_request:
        client.protect(_request(b"ab"))
    assert oversized_request.value.code == "limit_exceeded"
    with pytest.raises(ProtocolError) as oversized_envelope:
        server.preparse(b"x" * 100_000)
    assert oversized_envelope.value.code == "limit_exceeded"

    protected = client.protect(_request(b""))
    opened = server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
    with pytest.raises(ProtocolError) as oversized_response:
        opened.protect_response(Response(status=200, body=b"ab"))
    assert oversized_response.value.code == "limit_exceeded"
    assert opened.response_consumed
    large_server = Server(keys.server_private_key, keys.key_record)
    large_opened = large_server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
    valid_large_response = large_opened.protect_response(Response(status=200, body=b"ab"))
    with pytest.raises(ProtocolError) as oversized_protected_response:
        protected.open_response(valid_large_response)
    assert oversized_protected_response.value.code == "limit_exceeded"
    assert protected.consumed
    client.close()
    server.close()
    large_server.close()


def test_replay_rejection_never_releases_plaintext() -> None:
    client, server = _engines()
    protected = client.protect(_request(b"secret"))
    authenticated = server.preparse(protected.envelope).authenticate(PSK)
    with pytest.raises(ProtocolError) as captured:
        authenticated.admit(accepted=False)
    assert captured.value.code == "replay_rejected"


def test_wrong_psk_and_invalid_headers_have_stable_errors() -> None:
    client, server = _engines()
    protected = client.protect(_request())
    for psk, code in (
        (b"wrong credential with enough bytes!!", "authentication_failed"),
        (b"short", "invalid_credential"),
    ):
        with pytest.raises(ProtocolError) as wrong_psk:
            server.preparse(protected.envelope).authenticate(psk)
        assert wrong_psk.value.code == code
    other = make_local_keys(b"another-key")
    with pytest.raises(ProtocolError) as unknown_key:
        Server(other.server_private_key, other.key_record).preparse(protected.envelope)
    assert unknown_key.value.code == "unknown_recipient_key"

    invalid = Request(
        method=Method.GET,
        authority="api.example.test",
        path="/",
        headers=(Header("Content-Type", "application/json"),),
    )
    with pytest.raises(ProtocolError) as bad_header:
        client.protect(invalid)
    assert bad_header.value.code == "invalid_configuration"


@pytest.mark.parametrize("value", [-1, 1.5, True, 64 * 1024 * 1024 + 1])
def test_invalid_python_limit_values_have_stable_errors(value: object) -> None:
    key_pair = make_local_keys(KEY_ID)
    with pytest.raises(ProtocolError) as captured:
        Client(
            ServerKey.pinned(key_pair.server_public_key),
            PSK,
            PSK_ID,
            limits=Limits(max_body_len=cast(int, value)),
        )
    assert captured.value.code == "invalid_configuration"


def test_an_sse_block_limit_over_the_hard_body_limit_is_refused() -> None:
    # A splitter holds a block until its blank line, so a block limit over the hard limit lets one block fill memory.
    SseSplitter(64 * 1024 * 1024).close()
    with pytest.raises(ProtocolError) as captured:
        SseSplitter(64 * 1024 * 1024 + 1)
    assert captured.value.code == "invalid_configuration"


@pytest.mark.parametrize("status", [-1, 199, 1.5, True, 600, 70_000])
def test_invalid_python_status_values_have_stable_errors(status: object) -> None:
    client, server = _engines()
    protected = client.protect(_request())
    opened = server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
    with pytest.raises(ProtocolError) as captured:
        opened.protect_response(Response(status=cast(int, status)))
    assert captured.value.code == "invalid_configuration"


def test_explicit_close_discards_each_live_continuation() -> None:
    client, server = _engines()
    protected = client.protect(_request())
    protected.close()
    assert protected.consumed

    protected = client.protect(_request())
    preparsed = server.preparse(protected.envelope)
    preparsed.close()
    assert preparsed.consumed

    protected = client.protect(_request())
    authenticated = server.preparse(protected.envelope).authenticate(PSK)
    authenticated.close()
    assert authenticated.consumed

    protected = client.protect(_request())
    opened = server.preparse(protected.envelope).authenticate(PSK).admit(accepted=True)
    opened.close()
    assert opened.response_consumed


def test_client_and_server_close_release_native_handles() -> None:
    client, server = _engines()
    client.close()
    client.close()
    server.close()
    server.close()
    assert client.closed
    assert server.closed

    with pytest.raises(StateError):
        client.protect(_request())
    with pytest.raises(StateError):
        server.preparse(b"not an envelope")


def test_server_close_revokes_pre_auth_but_not_authenticated_work() -> None:
    client, server = _engines()
    pending = server.preparse(client.protect(_request()).envelope)
    server.close()
    assert pending.consumed
    with pytest.raises(StateError, match="server is closed"):
        pending.authenticate(PSK)

    client, server = _engines()
    protected = client.protect(_request())
    authenticated = server.preparse(protected.envelope).authenticate(PSK)
    server.close()
    opened = authenticated.admit(accepted=True)
    response = Response(status=200, body=b"done")
    assert protected.open_response(opened.protect_response(response)) == response


def test_client_and_server_context_managers_close() -> None:
    client, server = _engines()
    with client as entered_client:
        assert entered_client is client
        assert not client.closed
    with server as entered_server:
        assert entered_server is server
        assert not server.closed
    assert client.closed
    assert server.closed


_STREAM_HEAD = RequestHead(Method.POST, "api.example.test", "/items")


def _opened_after_end() -> OpenedStreamRequest:
    client, server = _engines()
    writer, first = client.begin_stream(_STREAM_HEAD)
    end, opener = writer.finish()
    opener.close()
    opened = server.preparse_stream(first).authenticate(PSK).admit(accepted=True)
    opened.feed(end)
    return opened


def _stream_response_right() -> StreamResponseRight:
    return _opened_after_end().finish_eof()


def _push_case() -> tuple[Callable[[], object], Callable[[], object]]:
    sealer, _first = _engines()[0].begin_stream(_STREAM_HEAD)
    part = os.urandom(64 * 1024)  # fills one record, as a worker push of the adapters does
    return lambda: sealer.push(part), sealer.close


def _seal_finite_body_case() -> tuple[Callable[[], object], Callable[[], object]]:
    sealer, _start = _stream_response_right().into_sealer(200, ())
    body = os.urandom(4 * 1024 * 1024)
    return lambda: sealer.seal_finite_body(body), sealer.close


def _seal_sse_block_case() -> tuple[Callable[[], object], Callable[[], object]]:
    sealer, _start = _stream_response_right().into_sealer(200, (Header("content-type", "text/event-stream"),))
    block = b"data: " + os.urandom(2 * 1024 * 1024).hex().encode() + b"\n\n"
    return lambda: sealer.seal_sse_block(block), sealer.close


def _protect_response_case() -> tuple[Callable[[], object], Callable[[], object], Callable[[], bool]]:
    right = _stream_response_right()
    response = Response(200, (), os.urandom(4 * 1024 * 1024))
    # The facade has no check of its own here, so the native `consumed` state shows that the call has started.
    return lambda: right.protect_response(response), right.close, lambda: right.response_consumed


def _finish_case() -> tuple[Callable[[], object], Callable[[], object]]:
    sealer, _first = _engines()[0].begin_stream(_STREAM_HEAD)
    assert sealer.push(os.urandom(64 * 1024 - 1)) == (64 * 1024 - 1, None)  # finish() then seals 64 KiB - 1
    return sealer.finish, sealer.close


@pytest.mark.parametrize(
    "make", [_push_case, _seal_finite_body_case, _seal_sse_block_case, _protect_response_case, _finish_case]
)
def test_close_from_another_thread_during_a_native_call_does_not_raise(
    make: Callable[[], tuple[Callable[[], object], Callable[[], object]]]
    | Callable[[], tuple[Callable[[], object], Callable[[], object], Callable[[], bool]]],
) -> None:
    closed, outcome = during_native_call(make)
    assert closed is None, f"close() during the call raised {closed!r}"
    # The call in flight ends with the library's own error, and gives no output after close().
    assert isinstance(outcome, StateError), repr(outcome)


def test_a_getter_during_a_native_call_does_not_raise() -> None:
    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        right = _stream_response_right()
        response = Response(200, (), os.urandom(4 * 1024 * 1024))
        return lambda: right.protect_response(response), lambda: right.response_consumed

    consumed, outcome = during_native_call(make)
    assert consumed is True
    assert isinstance(outcome, bytes)


def test_a_second_call_during_a_native_call_is_a_state_error() -> None:
    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        sealer, _first = _engines()[0].begin_stream(_STREAM_HEAD)
        part = os.urandom(64 * 1024)
        return lambda: sealer.push(part), lambda: sealer.push(b"x")

    second, first = during_native_call(make)
    assert isinstance(second, StateError), repr(second)
    assert str(second) == "object is in use by another call"
    # The error closed the writer, so the first push gives no record either.
    assert isinstance(first, StateError), repr(first)


def test_close_during_finish_eof_gives_no_response_right() -> None:
    # The profiler reports the native call just before it runs: close() there, as another thread can.
    opened = _opened_after_end()

    def close_at_the_native_call(_frame: object, event: str, arg: object) -> None:
        if event == "c_call" and getattr(arg, "__name__", "") == "finish_eof":
            sys.setprofile(None)
            opened.close()

    previous = sys.getprofile()
    sys.setprofile(close_at_the_native_call)
    try:
        with pytest.raises(StateError):
            opened.finish_eof()
    finally:
        sys.setprofile(previous)


def _stream_start(client: Client) -> bytes:
    sealer, first = client.begin_stream(_STREAM_HEAD)
    sealer.close()
    return first


def _stage(kind: str) -> PreparsedRequest | PreparsedStreamRequest:
    client, server = _engines()
    if kind == "stream":
        return server.preparse_stream(_stream_start(client))
    return server.preparse(client.protect(_request()).envelope)


def test_a_server_closed_at_each_step_of_open_gives_a_result_or_a_state_error() -> None:
    # The facade must read each field once: a close() from another thread between two reads must not give
    # AttributeError.
    first = _stream_start(_engines()[0])

    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        server = _engines()[1]
        return lambda: server.preparse_stream(first), server.close

    assert close_before_each_step(Server._open, make) >= 2  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("kind", ["complete", "stream"])
def test_a_stage_closed_at_each_step_of_authenticate_gives_a_result_or_a_state_error(kind: str) -> None:
    owner = PreparsedStreamRequest if kind == "stream" else PreparsedRequest

    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        stage = _stage(kind)
        return lambda: stage.authenticate(PSK), stage.close

    assert close_before_each_step(owner.authenticate, make) >= 2


def test_consumed_of_a_stage_closed_at_each_step_is_a_bool() -> None:
    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        client, server = _engines()
        stage = server.preparse(client.protect(_request()).envelope)

        def call() -> None:
            assert isinstance(stage.consumed, bool)

        return call, stage.close

    getter = PreparsedRequest.consumed.fget
    assert getter is not None
    assert close_before_each_step(getter, make) >= 1


@pytest.mark.parametrize(
    ("owner", "method", "factory"),
    [
        (StreamRequestSealer, "close", lambda: _engines()[0].begin_stream(_STREAM_HEAD)[0]),
        (ResponseSealer, "close", lambda: _stream_response_right().into_sealer(200, ())[0]),
        (OpenedStreamRequest, "close", _opened_after_end),
        (ResponseOpener, "close", lambda: _engines()[0].protect(_request()).into_opener()),
        (SseSplitter, "close", lambda: SseSplitter(1024)),
        (SseSplitter, "finish", lambda: SseSplitter(1024)),
    ],
)
def test_a_close_from_another_thread_at_each_step_of_close_does_not_raise(
    owner: type, method: str, factory: Callable[[], Any]
) -> None:
    def make() -> tuple[Callable[[], object], Callable[[], object]]:
        item = factory()
        return getattr(item, method), item.close

    # A close must never raise, not even StateError.
    assert close_before_each_step(getattr(owner, method), make, allowed=()) >= 2
