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

import httpx
import pytest
from starlette.datastructures import UploadFile
from starlette.requests import Request as StarletteRequest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import Client, Limits, Method, ProtectedRequest, RequestHead, Response, ServerKey
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint
from hpke_http.testing import LocalKeys, make_local_keys
from hpke_http.transport import REQUEST_MEDIA_TYPE
from tests.test_live_sse import live_host

KEY_ID = b"upload-key"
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


def _push_all(writer: Any, clear: bytes) -> bytes:
    frames: list[bytes] = []
    offset = 0
    while offset < len(clear):
        used, frame = writer.push(clear[offset : offset + 64 * 1024])
        assert used > 0 or frame is not None
        offset += used
        if frame is not None:
            frames.append(frame)
    return b"".join(frames)


def _upload(keys: LocalKeys, clear: bytes) -> tuple[bytes, bytes, bytes, ProtectedRequest]:
    """Return START, DATA, and END of one upload, and its response right."""
    with Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID) as client:
        writer, first = client.begin_stream(RequestHead(Method.POST, "api.example.test", "/upload"))
        data = _push_all(writer, clear)
        end, right = writer.finish()
    return first, data, end, right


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
async def test_app_starts_only_after_end_and_outer_eof() -> None:
    keys = make_local_keys(KEY_ID)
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
    writer, first = client.begin_stream(RequestHead(Method.POST, "api.example.test", "/upload"))
    part_one = _push_all(writer, b"one")
    part_two = _push_all(writer, b"two")
    end, right = writer.finish()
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
    assert right.open_response(cast(bytes, events[1]["body"])) == Response(201, (), b"saved")
    middleware.close()
    client.close()


@pytest.mark.asyncio
async def test_one_asgi_event_carries_many_upload_records() -> None:
    keys = make_local_keys(KEY_ID)
    clear = os.urandom(3 * 64 * 1024 + 17)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert await StarletteRequest(scope, receive).body() == clear
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"saved", "more_body": False})

    first, data, end, right = _upload(keys, clear)
    events = await _host_reply(app, keys, [_part(first + data + end)])
    assert events[0]["status"] == 200
    assert right.open_response(cast(bytes, events[1]["body"])) == Response(201, (), b"saved")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_end", "extra_bytes", "bad_end", "disconnect"])
async def test_incomplete_upload_never_calls_app(failure: str, spools: list[Any]) -> None:
    keys = make_local_keys(KEY_ID)
    first, data, end, right = _upload(keys, b"x" * (64 * 1024))
    right.close()
    assert data and end
    messages: dict[str, list[Message]] = {
        "missing_end": [_part(first + data)],
        "extra_bytes": [_part(first + data + end + b"x")],
        "bad_end": [_part(first + data, more_body=True), _part(end[:-1] + bytes([end[-1] ^ 1]))],
        "disconnect": [_part(first + data, more_body=True), {"type": "http.disconnect"}],
    }
    events = await _host_reply(_app_must_not_run, keys, messages[failure])
    assert len(events) == 2
    assert events[0]["status"] == 400
    assert spools and all(file.closed for file in spools)


@pytest.mark.asyncio
async def test_spool_write_error_never_calls_app(monkeypatch: pytest.MonkeyPatch, spools: list[Any]) -> None:
    keys = make_local_keys(KEY_ID)

    def fail_write(_file: Any, _part: bytes) -> int:
        raise OSError("storage failed")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "write", fail_write)
    first, data, end, right = _upload(keys, b"x" * (64 * 1024))
    right.close()
    events = await _host_reply(_app_must_not_run, keys, [_part(first + data + end)])
    assert events[0]["status"] == 503
    assert spools and all(file.closed for file in spools)


@pytest.mark.asyncio
async def test_stream_host_rejects_upload_limit_before_app() -> None:
    keys = make_local_keys(KEY_ID)
    first, data, end, right = _upload(keys, b"four")
    right.close()
    events = await _host_reply(_app_must_not_run, keys, [_part(first + data + end)], limits=Limits(max_request_bytes=3))
    assert events[0]["status"] == 400


@pytest.mark.asyncio
async def test_cancelled_httpx_async_source_closes_without_end() -> None:
    keys = make_local_keys(KEY_ID)
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def source() -> AsyncIterator[bytes]:
        try:
            yield b"one"
            entered.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def transport(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        await request.aread()
        pytest.fail("source must be cancelled before END")

    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=keys.server_public_key,
            transport=httpx.MockTransport(transport),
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
async def test_file_backed_httpx_upload_over_64_mib_over_tls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    keys = make_local_keys(KEY_ID)
    seen: list[tuple[str, int, bytes]] = []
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
            seen.append((cast(str, form["note"]), total, digest.digest()))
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
            # The wait_for below bounds the call. The 5 s read timeout of HTTPX fails on a busy machine.
            HPKEEndpoint(endpoint, pinned_key=keys.server_public_key, verify=tls, timeout=90) as source,
            HPKEAsyncClient(source, PSK, PSK_ID, target_origin="https://api.example.test") as client,
        ):
            with path.open("rb") as upload:
                response = await asyncio.wait_for(
                    client.post("https://api.example.test/upload", data={"note": "one"}, files={"upload": upload}), 90
                )
            assert response.content == b"ok"
            assert seen == [("one", file_size, expected_hash.digest())]
            assert checked_bytes > file_size
            assert 0 < largest_write <= 64 * 1024
            assert rolled_to_disk
