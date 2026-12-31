"""Complete upload checks before ASGI app dispatch."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from starlette.datastructures import Headers, UploadFile
from starlette.requests import Request as StarletteRequest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import (
    Client,
    Header,
    Limits,
    Method,
    RequestHead,
    RequestReader,
    Response,
    ResponseReader,
    ServerKey,
)
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint
from hpke_http.testing import LocalKeys, make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE
from tests.exchange import read_reply
from tests.test_live_sse import live_host

PSK_ID = b"upload-tenant"
PSK = b"a 32-byte minimum upload credential"


def _scope() -> Scope:
    return cast(
        Scope,
        {
            "type": "http",
            "method": "POST",
            "path": "/protected",
            "raw_path": b"/protected",
            "query_string": b"",
            "scheme": "https",
            "http_version": "1.1",
            "headers": [(b"host", b"api.example.test"), (b"content-type", REQUEST_MEDIA_TYPE.encode())],
        },
    )


async def _resolve(psk_id: bytes, _scope: Scope) -> bytes:
    assert psk_id == PSK_ID
    return PSK


async def _admit(_replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
    return True


@pytest.fixture
def spools(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record each temporary file that the middleware opens."""
    files: list[Any] = []

    class Spool(tempfile.SpooledTemporaryFile[bytes]):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            files.append(self)

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", Spool)
    return files


async def _app_must_not_run(_scope: Scope, _receive: Receive, _send: Send) -> None:
    pytest.fail("app must not run before the full upload passes")


def _upload(keys: LocalKeys, clear: bytes) -> tuple[bytes, bytes, bytes, ResponseReader]:
    """Return the start, the body, and the last bytes of one upload, and the reader of its reply."""
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID)
    writer, reader, first = client.begin(RequestHead(Method.POST, "api.example.test", "/upload"))
    return first, writer.push(clear), writer.finish(), reader


def _part(body: bytes, *, more_body: bool = False) -> Message:
    return {"type": "http.request", "body": body, "more_body": more_body}


async def _host_reply(
    app: ASGIApp, keys: LocalKeys, messages: list[Message], *, limits: Limits | None = None
) -> list[Message]:
    """Send the messages to one middleware and return its outer reply."""
    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        _resolve,
        _admit,
        transport_path="/protected",
        limits=limits or Limits(),
    )
    received: asyncio.Queue[Message] = asyncio.Queue()
    for message in messages:
        received.put_nowait(message)
    events: list[Message] = []

    async def send(message: Message) -> None:
        events.append(message)

    try:
        await asyncio.wait_for(middleware(_scope(), received.get, send), 5)
    finally:
        middleware.close()
    return events


@pytest.mark.asyncio
async def test_app_starts_only_after_the_last_chunk_and_outer_eof() -> None:
    keys = make_local_keys()
    app_started = asyncio.Event()
    seen = asyncio.Event()
    waiting_after_data = asyncio.Event()
    waiting_after_end = asyncio.Event()
    events: list[Message] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        app_started.set()
        assert scope["path"] == "/upload"
        first = await receive()
        assert first == {"type": "http.request", "body": b"onetwo", "more_body": True}
        assert await receive() == {"type": "http.request", "body": b"", "more_body": False}
        seen.set()
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"saved", "more_body": False})

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        _resolve,
        _admit,
        transport_path="/protected",
    )
    client = Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID)
    writer, reader, first = client.begin(RequestHead(Method.POST, "api.example.test", "/upload"))
    part_one = writer.push(b"one")
    part_two = writer.push(b"two")
    end = writer.finish()
    queue: asyncio.Queue[Message] = asyncio.Queue()
    reads = 0

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        if reads == 3:
            waiting_after_data.set()
        elif reads == 4:
            waiting_after_end.set()
        return await queue.get()

    async def send(message: Message) -> None:
        events.append(message)

    task = asyncio.create_task(middleware(_scope(), receive, send))
    await queue.put({"type": "http.request", "body": first[:7], "more_body": True})
    await queue.put({"type": "http.request", "body": first[7:] + part_one, "more_body": True})
    await asyncio.wait_for(waiting_after_data.wait(), 2)
    assert not app_started.is_set()
    assert not seen.is_set()
    assert events == []
    await queue.put({"type": "http.request", "body": part_two + end, "more_body": True})
    await asyncio.wait_for(waiting_after_end.wait(), 2)
    assert not app_started.is_set()
    assert events == []
    await queue.put({"type": "http.request", "body": b"", "more_body": False})
    await asyncio.wait_for(task, 2)
    assert app_started.is_set()
    assert seen.is_set()
    assert events[0]["status"] == 200
    assert read_reply(reader, events[1]["body"]) == Response(201, (), b"saved")
    middleware.close()
    client.close()


@pytest.mark.asyncio
async def test_one_asgi_event_carries_many_upload_chunks() -> None:
    keys = make_local_keys()
    clear = os.urandom(3 * 64 * 1024 + 17)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert await StarletteRequest(scope, receive).body() == clear
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"saved", "more_body": False})

    first, data, end, reader = _upload(keys, clear)
    events = await _host_reply(app, keys, [_part(first + data + end)])
    assert events[0]["status"] == 200
    assert read_reply(reader, events[1]["body"]) == Response(201, (), b"saved")


@pytest.mark.asyncio
@pytest.mark.parametrize("whole", [False, True], ids=["parts", "whole"])
@pytest.mark.parametrize(
    ("method", "size", "sent", "got"),
    [
        (Method.POST, 0, None, []),
        (Method.POST, 0, "0", ["0"]),
        (Method.GET, 1, None, ["1"]),
        # The engine keeps the field of an upload under 64 bytes, and drops it from a larger one. It keeps the field of
        # a whole request that zstd does not make shorter.
        (Method.POST, 63, "63", ["63"]),
        (Method.POST, 64, "64", ["64"]),
        (Method.POST, 700_000, None, ["700000"]),
    ],
)
async def test_the_app_gets_the_size_of_the_clear_body(
    method: Method,
    size: int,
    sent: str | None,
    got: list[str],
    whole: bool,  # noqa: FBT001
) -> None:
    keys = make_local_keys()
    # zstd cannot make random bytes shorter, so the middleware stores the largest body in more than one step.
    clear = os.urandom(size)
    seen: list[str] = []

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.extend(Headers(scope=scope).getlist("content-length"))
        assert await StarletteRequest(scope, receive).body() == clear
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    fields = () if sent is None else (Header("content-length", sent),)
    with Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID) as client:
        head = RequestHead(method, "api.example.test", "/upload", fields)
        if whole:
            wire, reader = client.protect(head, clear)
        else:
            writer, reader, wire = client.begin(head)
            wire += writer.push(clear) + writer.finish()
    parts = [_part(wire[at : at + 64 * 1024], more_body=True) for at in range(0, len(wire), 64 * 1024)]
    events = await _host_reply(app, keys, [*parts, _part(b"")])
    assert read_reply(reader, events[1]["body"]) == Response(204)
    assert seen == got


@pytest.mark.asyncio
async def test_small_upload_parts_go_to_the_reader_together(monkeypatch: pytest.MonkeyPatch, spools: list[Any]) -> None:
    keys = make_local_keys()
    clear = os.urandom(600 * 1024)
    fed: list[int] = []
    got: list[bytes] = []
    feed = RequestReader.feed

    def counted_feed(reader: RequestReader, data: bytes) -> Any:
        fed.append(len(data))
        return feed(reader, data)

    monkeypatch.setattr(RequestReader, "feed", counted_feed)

    async def app(_scope: Scope, receive: Receive, send: Send) -> None:
        while (message := await receive())["more_body"]:
            got.append(message["body"])
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"saved", "more_body": False})

    first, data, end, reader = _upload(keys, clear)
    body = first + data + end
    starts = range(0, len(body), 1000)
    events = await _host_reply(
        app, keys, [_part(body[at : at + 1000], more_body=at + 1000 < len(body)) for at in starts]
    )
    assert read_reply(reader, events[1]["body"]) == Response(201, (), b"saved")
    # More than 600 parts of the host: three jobs for the reader, and three messages for the app.
    assert len(fed) == 3
    assert [len(part) for part in got] == [262_144, 262_144, 90_112]
    assert b"".join(got) == clear
    assert spools and all(file.closed for file in spools)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no_last_chunk", "bad_last_chunk", "disconnect"])
async def test_incomplete_upload_never_calls_app(failure: str, spools: list[Any]) -> None:
    keys = make_local_keys()
    first, data, end, reader = _upload(keys, os.urandom(64 * 1024))
    assert data and end
    messages: dict[str, list[Message]] = {
        "no_last_chunk": [_part(first + data)],
        "bad_last_chunk": [_part(first + data, more_body=True), _part(end[:-1] + bytes([end[-1] ^ 1]))],
        "disconnect": [_part(first + data, more_body=True), {"type": "http.disconnect"}],
    }
    events = await _host_reply(_app_must_not_run, keys, messages[failure])
    assert len(events) == 2
    assert events[0]["status"] == 200
    assert read_reply(reader, events[1]["body"]) == Response(400)
    assert spools and all(file.closed for file in spools)


@pytest.mark.asyncio
async def test_spool_write_error_never_calls_app(monkeypatch: pytest.MonkeyPatch, spools: list[Any]) -> None:
    keys = make_local_keys()

    def fail_write(_file: Any, _part: bytes) -> int:
        raise OSError("storage failed")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "write", fail_write)
    first, data, end, reader = _upload(keys, b"x" * (64 * 1024))
    events = await _host_reply(_app_must_not_run, keys, [_part(first + data + end)])
    assert read_reply(reader, events[1]["body"]) == Response(503)
    assert spools and all(file.closed for file in spools)


@pytest.mark.asyncio
async def test_the_limit_refuses_an_upload_before_its_end() -> None:
    # A client can send without end. No message comes after these, so a middleware that waits for one never answers.
    keys = make_local_keys()
    first, data, _, reader = _upload(keys, os.urandom(512 * 1024))
    parts = [data[at : at + 64 * 1024] for at in range(0, len(data), 64 * 1024)]
    upload = [_part(part, more_body=True) for part in (first, *parts)]
    events = await _host_reply(_app_must_not_run, keys, upload, limits=Limits(max_request_bytes=64 * 1024))
    assert read_reply(reader, events[1]["body"]) == Response(400)


@pytest.mark.asyncio
async def test_cancelled_httpx2_async_source_closes_with_no_last_chunk() -> None:
    keys = make_local_keys()
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        try:
            yield b"one"
            entered.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def transport(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST"
        await request.aread()
        pytest.fail("the cancel must come before the last chunk")

    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=keys.server_public_key,
            transport=httpx2.MockTransport(transport),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):
        task = asyncio.create_task(client.post("https://api.example.test/upload", content=source()))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.asyncio
async def test_file_backed_httpx2_upload_over_64_mib_over_tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_size = 64 * 1024 * 1024 + 1
    path = tmp_path / "large-upload.bin"
    expected_hash = hashlib.sha256()
    # The data only needs to be incompressible and the same in each run.
    source = random.Random(64)  # noqa: S311
    with path.open("wb") as output:
        for _ in range(64):
            chunk = source.randbytes(1024 * 1024)
            output.write(chunk)
            expected_hash.update(chunk)
        last = source.randbytes(1)
        output.write(last)
        expected_hash.update(last)
    keys = make_local_keys()
    seen: list[tuple[str, str, int, bytes]] = []
    checked_bytes = 0
    largest_write = 0
    rolled_to_disk = False
    original_spooled_file = tempfile.SpooledTemporaryFile

    def tracked_file(*args: Any, **kwargs: Any) -> Any:
        spool: Any = original_spooled_file(*args, **kwargs)
        if kwargs.get("max_size") != 256 * 1024:
            return spool
        original_write = spool.write

        def checked_write(part: Any) -> int:
            nonlocal checked_bytes, largest_write, rolled_to_disk
            largest_write = max(largest_write, len(part))
            written = original_write(part)
            checked_bytes += written
            rolled_to_disk |= bool(spool._rolled)  # noqa: SLF001
            return written

        spool.write = checked_write
        return spool

    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", tracked_file)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        request = StarletteRequest(scope, receive)
        async with request.form(max_files=1, max_fields=1) as form:
            upload = form["upload"]
            assert isinstance(upload, UploadFile)
            assert upload.filename == path.name
            total = 0
            digest = hashlib.sha256()
            while part := await upload.read(64 * 1024):
                total += len(part)
                digest.update(part)
            seen.append((request.headers["content-length"], cast(str, form["note"]), total, digest.digest()))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        _resolve,
        _admit,
        transport_path="/protected",
        expected_authority="api.example.test",
    )
    async with live_host(middleware, tmp_path) as (endpoint, tls):
        async with (
            # The wait_for below bounds the call. The 5 s read timeout of HTTPX2 fails on a busy machine.
            HPKEEndpoint(endpoint, pinned_key=keys.server_public_key, verify=tls, timeout=90) as source,
            HPKEAsyncClient(source, PSK, PSK_ID, target_origin="https://api.example.test") as client,
        ):
            with path.open("rb") as upload:
                # The same request without HPKE. It has another boundary, of the same length.
                plain = httpx2.Request("POST", source.endpoint, data={"note": "one"}, files={"upload": upload})
                response = await asyncio.wait_for(
                    client.post("https://api.example.test/upload", data={"note": "one"}, files={"upload": upload}), 90
                )
            assert response.content == b"ok"
            assert seen == [(plain.headers["content-length"], "one", file_size, expected_hash.digest())]
            assert checked_bytes > file_size
            assert 0 < largest_write <= 128 * 1024
            assert rolled_to_disk
