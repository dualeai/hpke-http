"""CodSpeed benchmarks of the stable Python API, excluding HTTP and fixture setup."""

from __future__ import annotations

import os
from typing import Any

import pytest

from hpke_http import Client, Header, Method, RequestHead, ResponseHead, Server, ServerKey, SseSplitter
from hpke_http.testing import make_local_keys
from tests.exchange import open_request, read_reply

pytestmark = pytest.mark.benchmark


@pytest.mark.parametrize(
    ("size", "data_kind"),
    [
        (0, "repeated"),
        (1024, "repeated"),
        (1024 * 1024, "repeated"),
        (8 * 1024 * 1024, "repeated"),
        (1024 * 1024, "random"),
        (8 * 1024 * 1024, "random"),
    ],
    ids=["empty", "1KiB", "1MiB", "8MiB", "1MiB-random", "8MiB-random"],
)
def test_roundtrip(benchmark: Any, size: int, data_kind: str) -> None:
    keys = make_local_keys()
    psk = b"a 32-byte minimum benchmark credential"
    client = Client(ServerKey.pinned(keys.server_public_key), psk, b"benchmark-tenant")
    server = Server(keys.server_private_key, keys.key_record)
    head = RequestHead(Method.POST, "api.example.test", "/benchmark")
    body = os.urandom(size) if data_kind == "random" else b"B" * size
    reply = os.urandom(size) if data_kind == "random" else b"C" * size

    def roundtrip() -> bytes:
        wire, reader = client.protect(head, body)
        opened = open_request(server, wire, psk)
        return read_reply(reader, opened.right.protect(200, body=reply)).body

    try:
        result = benchmark(roundtrip)
        if len(result) != size:
            raise AssertionError("benchmark roundtrip returned the wrong body length")
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize("data_kind", ["repeated", "random"])
def test_upload_stream_1_mib(benchmark: Any, data_kind: str) -> None:
    keys = make_local_keys()
    client = Client(
        ServerKey.pinned(keys.server_public_key), b"a 32-byte minimum benchmark credential", b"benchmark-tenant"
    )
    head = RequestHead(Method.POST, "api.example.test", "/upload")
    body = os.urandom(1024 * 1024) if data_kind == "random" else b"B" * (1024 * 1024)

    def upload() -> int:
        writer, reader, first = client.begin(head)
        wire_bytes = len(first)
        for offset in range(0, len(body), 64 * 1024):
            wire_bytes += len(writer.push(body[offset : offset + 64 * 1024]))
        reader.close()
        return wire_bytes + len(writer.finish())

    try:
        if benchmark(upload) <= 0:
            raise AssertionError("upload benchmark returned no wire bytes")
    finally:
        client.close()


def test_sse_joined_split(benchmark: Any) -> None:
    block_count = 8192
    joined = b"data:x\n\n" * block_count

    def split() -> int:
        splitter = SseSplitter(8 * 1024 * 1024)
        offset = 0
        count = 0
        while offset < len(joined):
            used, block = splitter.feed(joined, offset, 64 * 1024)
            offset += used
            count += block is not None
        splitter.close()
        return count

    if benchmark(split) != block_count:
        raise AssertionError("benchmark splitter lost a block")


def test_sse_100_small_blocks(benchmark: Any) -> None:
    keys = make_local_keys()
    psk = b"a 32-byte minimum benchmark credential"
    client = Client(ServerKey.pinned(keys.server_public_key), psk, b"benchmark-tenant")
    server = Server(keys.server_private_key, keys.key_record)
    head = RequestHead(Method.GET, "api.example.test", "/events")
    headers = (Header("content-type", "text/event-stream"),)
    block = b"data:x\n\n"

    def roundtrip() -> int:
        wire, reader = client.protect(head)
        writer, first = open_request(server, wire, psk).right.begin(200, headers)
        if list(reader.feed(first)) != [ResponseHead(200, headers)]:
            raise AssertionError("benchmark response head is missing")
        total = 0
        for _ in range(100):
            for part in reader.feed(writer.seal_event(block)):
                if not isinstance(part, bytes):
                    raise AssertionError("benchmark SSE part is not bytes")
                total += len(part)
        if [*reader.feed(writer.finish()), *reader.finish()]:
            raise AssertionError("benchmark response has a part after its last event")
        return total

    try:
        if benchmark(roundtrip) != len(block) * 100:
            raise AssertionError("benchmark SSE roundtrip lost a block")
    finally:
        client.close()
        server.close()
