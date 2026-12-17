"""Fixed one-key discovery checks at the HTTP boundary."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.types import Message, Receive, Scope, Send

from hpke_http import (
    Client,
    Method,
    ProtocolError,
    RequestHead,
    Response,
    Server,
    ServerKey,
    StateError,
    TransportError,
    generate_key_pair,
    public_key_from_private,
)
from hpke_http.keys import generate_root_key_pair, sign_key_record
from hpke_http.middleware import PinnedKey
from hpke_http.middleware._discovery import (
    https_origin,
    start_request,
    validate_endpoint,
    validate_trusted_roots,
)
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx import DiscoveredEndpoint, HPKEAsyncClient
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE
from tests.local_keys import UNUSED_ROOT, record_body
from tests.stream_request import BufferedStreamRequest, open_stream_request

KEY_ID = b"primary-2026-09"
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
ENDPOINT = "https://api.example.test/protected"
FIXTURE = Path(__file__).resolve().parents[2] / "rust/hpke-http/tests/vectors/key-discovery-v3.json"
FIXTURE_ROOT = json.loads(FIXTURE.read_text())["root_public_key_pem"]


def _key_reply(record: bytes | None) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "application/octet-stream"}, content=record)


def _ok_reply(opened: BufferedStreamRequest) -> httpx.Response:
    reply = opened.protect_response(Response(status=200, body=b"ok"))
    return httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=reply)


def test_public_key_from_private_gives_the_frozen_public_file() -> None:
    source = json.loads(FIXTURE.read_text())
    key_id = bytes.fromhex(source["key_id"])
    public_key = public_key_from_private(source["server_private_key_pem"], key_id)
    assert public_key == source["server_public_key_pem"]
    # One refusal proves the error mapping. The Rust key tests own the file and ID rules.
    with pytest.raises(ProtocolError) as captured:
        public_key_from_private(public_key, key_id)
    assert captured.value.code == "invalid_configuration"


def test_shared_key_record_fixture_gives_the_server_key() -> None:
    source = json.loads(FIXTURE.read_text())
    for name, use_for_s in (("record", source["use_for_s"]), ("long_record", source["long_use_for_s"])):
        key = ServerKey.from_record(bytes.fromhex(source[name]), [FIXTURE_ROOT])
        assert key.key_id == bytes.fromhex(source["key_id"])
        assert key.use_for_s == use_for_s
        assert key.expires_at == source["expires_at"]
    with Server(source["server_private_key_pem"], source["key_record_pem"]) as server:
        assert server.key_record == bytes.fromhex(source["record"])


def test_https_origin_normalizes_host_forms_and_rejects_other_sources() -> None:
    assert https_origin("https://API.example.test:443/") == https_origin("https://api.example.test")
    assert https_origin("https://bücher.example/") == https_origin("https://xn--bcher-kva.example")
    assert https_origin("https://faß.example/") == https_origin("https://xn--fa-hia.example/")
    assert https_origin("https://faß.example/") != https_origin("https://fass.example/")
    assert https_origin("https://[2001:0db8::1]:443/") == https_origin("https://[2001:db8::1]/")
    assert https_origin("https://api.example.test:8443") != https_origin("https://api.example.test")
    for invalid in (
        "http://api.example.test/protected",
        "https://user@api.example.test/protected",
        "https://api.example.test/protected?x=1",
        "https://api.example.test/protected#fragment",
        "https://api.example.test:0/protected",
    ):
        with pytest.raises(TransportError) as captured:
            validate_endpoint(invalid)
        assert captured.value.code == "invalid_target"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("verify", False),
        ("cert", "unused.pem"),
        ("http2", True),
        ("http1", False),
        ("mounts", {}),
    ],
)
async def test_httpx_shared_source_owns_transport_options(option: str, value: object) -> None:
    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(lambda _request: httpx.Response(503))
    ) as source:
        with pytest.raises(ValueError, match="shared source owns outer transport options"):
            HPKEAsyncClient(source, PSK, PSK_ID, **cast(Any, {option: value}))


@pytest.mark.asyncio
async def test_httpx_endpoint_has_one_owner() -> None:
    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(lambda _request: httpx.Response(503))
    ) as source:
        with pytest.raises(ValueError, match="shared source owns the endpoint"):
            HPKEAsyncClient(source, PSK, PSK_ID, endpoint=ENDPOINT)
    with pytest.raises(ValueError, match="endpoint is required with PinnedKey"):
        HPKEAsyncClient(PinnedKey("unused"), PSK, PSK_ID)


@pytest.mark.asyncio
async def test_httpx_shared_source_applies_logical_defaults_and_timeout() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(record_body(keys))
        assert request.extensions["timeout"] == httpx.Timeout(2).as_dict()
        opened = open_stream_request(server, await request.aread(), PSK)
        assert opened.request.path == "/items?q=1"
        assert any(field.name == "x-logical" and field.value == "yes" for field in opened.request.headers)
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(
                source, PSK, PSK_ID, headers={"x-logical": "yes"}, params={"q": "1"}, timeout=2
            ) as client:
                assert (await client.get("https://api.example.test/items")).content == b"ok"
        assert methods == ["GET", "POST"]
    finally:
        server.close()


@pytest.mark.asyncio
async def test_httpx_shares_one_key_across_clients_then_posts_to_same_url() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        assert str(request.url) == ENDPOINT
        if request.method == "GET":
            assert request.headers["accept"] == "application/octet-stream"
            assert request.headers["accept-encoding"] == "identity"
            assert "authorization" not in request.headers
            assert "cookie" not in request.headers
            return _key_reply(server.key_record)
        opened = open_stream_request(server, await request.aread(), PSK)
        assert opened.request.path == "/items"
        return _ok_reply(opened)

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            assert (await client.get("https://API.example.test:443/items")).content == b"ok"
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            assert (await client.get("https://api.example.test/items")).content == b"ok"
    assert methods == ["GET", "POST", "POST"]
    server.close()


@pytest.mark.asyncio
async def test_httpx_concurrent_first_calls_share_one_get_after_a_waiter_stops() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    entered = asyncio.Event()
    release = asyncio.Event()
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            entered.set()
            await release.wait()
            return _key_reply(record_body(keys))
        opened = open_stream_request(server, await request.aread(), PSK)
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as first:
                async with HPKEAsyncClient(source, PSK, PSK_ID) as second:
                    stopped = asyncio.create_task(first.get("https://api.example.test/items"))
                    active = asyncio.create_task(second.get("https://api.example.test/items"))
                    await entered.wait()
                    stopped.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await stopped
                    release.set()
                    assert (await active).content == b"ok"
                    assert (await first.get("https://api.example.test/items")).content == b"ok"
        assert methods == ["GET", "POST", "POST"]
    finally:
        release.set()
        server.close()


@pytest.mark.asyncio
async def test_httpx_rotation_keeps_old_key_until_lease_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    old = make_local_keys(KEY_ID)
    new = make_local_keys(b"next-2026-09")
    old_server = Server(old.server_private_key, old.key_record)
    new_server = Server(
        new.server_private_key, new.key_record, accepted_keys=[(old.server_private_key, old.key_record)]
    )
    advertised = old_server
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(advertised.key_record)
        raw = await request.aread()
        opened = open_stream_request(advertised, raw, PSK)
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[old.root_public_key, new.root_public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                assert (await client.get("https://api.example.test/items")).content == b"ok"
                advertised = new_server
                assert (await client.get("https://api.example.test/items")).content == b"ok"
                now[0] += 61
                now[1] += 61
                assert (await client.get("https://api.example.test/items")).content == b"ok"
        assert methods == ["GET", "POST", "POST", "GET", "POST"]
    finally:
        old_server.close()
        new_server.close()


@pytest.mark.asyncio
async def test_httpx_lost_reply_does_not_repeat_an_admitted_post() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    methods: list[str] = []
    lose_reply = True

    async def transport(request: httpx.Request) -> httpx.Response:
        nonlocal lose_reply
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(record_body(keys))
        opened = open_stream_request(server, await request.aread(), PSK)
        if lose_reply:
            lose_reply = False
            raise httpx.ConnectError("reply lost after admission")
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                with pytest.raises(TransportError) as captured:
                    await client.get("https://api.example.test/items")
                assert captured.value.code == "network_error"
                assert methods == ["GET", "POST"]
                assert (await client.get("https://api.example.test/items")).content == b"ok"
        assert methods == ["GET", "POST", "POST"]
    finally:
        server.close()


@pytest.mark.asyncio
async def test_httpx_refreshes_a_lease_spent_before_post(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(record_body(keys))
        opened = open_stream_request(server, await request.aread(), PSK)
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                original = client._discover_client  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                made: list[Client] = []

                async def expire_once() -> tuple[Client, KeyLease]:
                    selected, lease = await original()
                    made.append(selected)
                    if len(made) == 1:
                        now[1] += 61
                    return selected, lease

                monkeypatch.setattr(client, "_discover_client", expire_once)
                assert (await client.get("https://api.example.test/items")).content == b"ok"
        assert methods == ["GET", "GET", "POST"]
        assert [key_client.closed for key_client in made] == [True, True]
    finally:
        server.close()


@pytest.mark.asyncio
async def test_key_that_ends_before_sealing_gets_one_new_key() -> None:
    """The native engine has its own clock, so this test waits for real."""
    keys = make_local_keys(KEY_ID, use_for_s=1)
    head = RequestHead(method=Method.GET, authority="api.example.test", path="/items")

    async def discover() -> tuple[Client, KeyLease]:
        key = ServerKey.from_record(record_body(keys), [keys.root_public_key])
        return Client(key, PSK, PSK_ID), KeyLease(key, time.monotonic(), time.time())

    ended = [await discover() for _ in range(3)]
    # The engine counts whole wall-clock seconds: keys read in second S end at S + 2.
    # The 0.05 s margin covers the drift between the monotonic clock of asyncio.sleep and the wall clock.
    await asyncio.sleep(int(time.time()) + 2.05 - time.time())
    sealer, _, lease = await start_request(*ended[0], discover, head)
    sealer.close()
    assert lease is not None
    assert lease.valid()

    async def discover_ended() -> tuple[Client, KeyLease]:
        return ended[2]

    with pytest.raises(TransportError) as captured:
        await start_request(*ended[1], discover_ended, head)
    assert captured.value.code == "discovery_expired"
    assert all(client.closed for client, _ in ended)


@pytest.mark.asyncio
async def test_httpx_bad_header_keeps_its_discovery_code() -> None:
    keys = make_local_keys(KEY_ID)

    async def transport(_request: httpx.Request) -> httpx.Response:
        return _key_reply(record_body(keys))

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.get("https://api.example.test/items", headers={"content-length": "abc"})
    assert captured.value.code == "discovery_response"


def test_trusted_roots_can_come_from_any_iterable() -> None:
    assert validate_trusted_roots(cast("list[str]", iter([FIXTURE_ROOT]))) == (FIXTURE_ROOT,)
    with pytest.raises(TypeError, match="must be a list"):
        validate_trusted_roots(FIXTURE_ROOT)


def test_client_refuses_raw_key_bytes() -> None:
    with pytest.raises(TypeError, match="from_record"):
        Client(cast("ServerKey", b"k" * 32), PSK, PSK_ID)


@pytest.mark.asyncio
async def test_httpx_expired_lease_stops_before_post_start(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    keys = make_local_keys(KEY_ID)
    methods: list[str] = []
    sent: list[bytes] = []
    body_reads = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal body_reads
        body_reads += 1
        yield b"one-use"

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(record_body(keys))
        now[1] += 61
        async for part in cast(httpx.AsyncByteStream, request.stream):
            sent.append(part)  # noqa: PERF401  # Keep bytes sent before a later stream fault.
        raise AssertionError("expired lease sent a complete protected POST")

    class BeforeBodyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return await transport(request)

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[keys.root_public_key], transport=BeforeBodyTransport()
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.post("https://api.example.test/upload", content=body())
    assert captured.value.code == "discovery_expired"
    assert methods == ["GET", "POST"]
    assert sent == []
    assert body_reads == 0


@pytest.mark.asyncio
async def test_httpx_source_close_during_post_never_resends_it() -> None:
    keys = make_local_keys(KEY_ID)
    server = Server(keys.server_private_key, keys.key_record)
    entered = asyncio.Event()
    release = asyncio.Event()
    methods: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return _key_reply(record_body(keys))
        opened = open_stream_request(server, await request.aread(), PSK)
        entered.set()
        await release.wait()
        return _ok_reply(opened)

    source = DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[keys.root_public_key], transport=httpx.MockTransport(transport)
    )
    client = HPKEAsyncClient(source, PSK, PSK_ID)
    try:
        pending = asyncio.create_task(client.get("https://api.example.test/items"))
        await entered.wait()
        await source.aclose()
        release.set()
        with suppress(TransportError, httpx.HTTPError):
            assert (await pending).content == b"ok"
        assert methods == ["GET", "POST"]
        with pytest.raises(StateError):
            await client.get("https://api.example.test/items")
    finally:
        release.set()
        await client.aclose()
        await source.aclose()
        server.close()


@pytest.mark.asyncio
async def test_httpx_bridge_and_library_keep_distinct_keys_and_protected_bearer() -> None:
    bridge = make_local_keys(b"bridge-key")
    library = make_local_keys(b"library-key")
    token = b"a complete API token with more than 32 bytes"
    psk_id = hashlib.sha512(token).digest()
    bridge_server = Server(bridge.server_private_key, bridge.key_record)
    library_server = Server(library.server_private_key, library.key_record)
    methods: list[tuple[str, str]] = []
    bridge_endpoint = "https://api.example.test/http-bridge/v1/hpke"
    library_endpoint = "https://api.example.test/libraries/v1/hpke"

    async def transport(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        methods.append((path, request.method))
        server = bridge_server if path == "/http-bridge/v1/hpke" else library_server
        if request.method == "GET":
            assert "authorization" not in request.headers
            return _key_reply(server.key_record)
        raw = await request.aread()
        start_length = server.stream_start_length(raw)
        assert start_length is not None
        public = server.preparse_stream(raw[:start_length])
        assert public.psk_id == psk_id
        public.close()
        opened = open_stream_request(server, raw, token)
        if path == "/libraries/v1/hpke":
            assert any(
                h.name.lower() == "authorization" and h.value == "Bearer library" for h in opened.request.headers
            )
        return _ok_reply(opened)

    try:
        async with DiscoveredEndpoint(
            bridge_endpoint, trusted_roots=[bridge.root_public_key], transport=httpx.MockTransport(transport)
        ) as bridge_source:
            async with DiscoveredEndpoint(
                library_endpoint, trusted_roots=[library.root_public_key], transport=httpx.MockTransport(transport)
            ) as library_source:
                for source in (bridge_source, library_source):
                    for _ in range(2):
                        async with HPKEAsyncClient(source, token, psk_id) as client:
                            headers = {"authorization": "Bearer library"} if source is library_source else {}
                            assert (
                                await client.get("https://api.example.test/items", headers=headers)
                            ).content == b"ok"
        assert methods == [
            ("/http-bridge/v1/hpke", "GET"),
            ("/http-bridge/v1/hpke", "POST"),
            ("/http-bridge/v1/hpke", "POST"),
            ("/libraries/v1/hpke", "GET"),
            ("/libraries/v1/hpke", "POST"),
            ("/libraries/v1/hpke", "POST"),
        ]
    finally:
        bridge_server.close()
        library_server.close()


@pytest.mark.asyncio
async def test_httpx_unicode_origin_matches_the_wire_host() -> None:
    calls: list[tuple[str, str]] = []

    def transport(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        return httpx.Response(503)

    async with DiscoveredEndpoint(
        "https://faß.example/protected", trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as wrong:
                await client.get("https://fass.example/items")
            assert wrong.value.code == "invalid_target"
            assert calls == []

            with pytest.raises(TransportError) as right:
                await client.get("https://faß.example/items")
            assert right.value.code == "discovery_status"
            assert calls == [("GET", "https://xn--fa-hia.example/protected")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault", ["status", "type", "coding", "size", "cut", "longer", "signature", "root", "version", "network"]
)
async def test_httpx_bad_key_get_never_sends_post(fault: str) -> None:
    valid_record = bytes.fromhex(json.loads(FIXTURE.read_text())["record"])
    calls: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        assert request.method == "GET"
        if fault == "network":
            raise httpx.ConnectError("key source unavailable")
        record = valid_record
        status = 503 if fault == "status" else 200
        headers = {"content-type": "text/plain" if fault == "type" else "application/octet-stream"}
        if fault == "coding":
            headers["content-encoding"] = "gzip"
        if fault == "size":
            record = b"x" * 6672
        elif fault == "cut":
            record = record[:-1]
        elif fault == "longer":
            record += b"\n"
        elif fault == "signature":
            record = valid_record[:-1] + bytes([valid_record[-1] ^ 1])
        elif fault == "version":
            # The largest size. The code comes from the engine, so the adapter passed the body on.
            record = (b"HHKD\x02" + valid_record[5:]).ljust(6671, b"x")
        if fault == "coding":
            return httpx.Response(status, headers=headers, stream=httpx.ByteStream(record))
        return httpx.Response(status, headers=headers, content=record)

    async with DiscoveredEndpoint(
        ENDPOINT,
        trusted_roots=[UNUSED_ROOT if fault == "root" else FIXTURE_ROOT],
        transport=httpx.MockTransport(transport),
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.get("https://api.example.test/items")
    assert calls == ["GET"]
    assert captured.value.code == {
        "status": "discovery_status",
        "network": "discovery_network",
        "signature": "untrusted_key",
        "root": "untrusted_key",
        "version": "unsupported_key_record",
    }.get(fault, "discovery_response")
    assert captured.value.status_code == (503 if fault == "status" else None)


@pytest.mark.asyncio
async def test_httpx_refuses_a_signed_key_after_its_end_date() -> None:
    root = generate_root_key_pair()
    pair = generate_key_pair(KEY_ID)
    record = sign_key_record(root.private_key, pair.public_key, expires_at=int(time.time()) - 1, use_for_s=60)
    calls: list[str] = []
    with Server(pair.private_key, record) as server:
        # An old record does not stop the server, so one late renewal cannot end a running service at a restart.
        body = server.key_record

        def transport(request: httpx.Request) -> httpx.Response:
            calls.append(request.method)
            return _key_reply(body)

        async with DiscoveredEndpoint(
            ENDPOINT, trusted_roots=[root.public_key], transport=httpx.MockTransport(transport)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                with pytest.raises(TransportError) as captured:
                    await client.get("https://api.example.test/items")
    assert captured.value.code == "expired_key"
    assert calls == ["GET"]


def test_endpoint_needs_a_valid_root_list_before_any_get() -> None:
    for roots in ([], ["not a key"], [make_local_keys().server_public_key]):
        with pytest.raises(ProtocolError) as captured:
            DiscoveredEndpoint(ENDPOINT, trusted_roots=roots)
        assert captured.value.code == "invalid_configuration"
    with pytest.raises(TypeError, match="list of PEM texts"):
        DiscoveredEndpoint(ENDPOINT, trusted_roots=UNUSED_ROOT)


@pytest.mark.asyncio
async def test_httpx_rejects_local_headers_before_key_get() -> None:
    calls: list[str] = []

    def transport(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(503)

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.get("https://api.example.test/items", headers={"content-encoding": "gzip"})
    assert captured.value.code == "inner_content_encoding"
    assert calls == []


@pytest.mark.asyncio
async def test_wrong_logical_origin_fails_before_body_read_or_key_get() -> None:
    touched = False

    async def body() -> AsyncIterator[bytes]:
        nonlocal touched
        touched = True
        yield b"x"

    calls = 0

    def transport(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            with pytest.raises(TransportError) as captured:
                await client.post("https://other.example.test/items", content=body())
    assert captured.value.code == "invalid_target"
    assert not touched
    assert calls == 0


@pytest.mark.asyncio
async def test_httpx_cancellation_during_key_get_sends_no_post() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def transport(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        entered.set()
        await release.wait()
        return httpx.Response(500)

    async with DiscoveredEndpoint(
        ENDPOINT, trusted_roots=[UNUSED_ROOT], transport=httpx.MockTransport(transport)
    ) as source:
        async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
            task = asyncio.create_task(client.get("https://api.example.test/items"))
            await entered.wait()
            task.cancel()
            try:
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
    assert calls == ["GET"]


@pytest.mark.asyncio
async def test_asgi_key_get_is_public_and_uses_current_server_key() -> None:
    keys = make_local_keys(KEY_ID)
    app_calls = 0
    private_calls = 0

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal app_calls
        app_calls += 1
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    def resolver(_id: bytes, _scope: Scope) -> bytes:
        nonlocal private_calls
        private_calls += 1
        return PSK

    def replay(_id: bytes, _deadline: int, _scope: Scope) -> bool:
        nonlocal private_calls
        private_calls += 1
        return True

    middleware = HPKEMiddleware(
        app, keys.server_private_key, keys.key_record, resolver, replay, transport_path="/protected"
    )

    async def invoke(method: str, path: str = "/protected", query: bytes = b"") -> list[Message]:
        sent: list[Message] = []

        async def receive() -> Message:
            raise AssertionError("key GET must not read a request body")

        async def send(message: Message) -> None:
            sent.append(message)

        scope = cast(
            Scope,
            {
                "type": "http",
                "method": method,
                "path": path,
                "query_string": query,
                "headers": [(b"host", b"api.example.test")],
            },
        )
        await middleware(scope, receive, send)
        return sent

    record = await invoke("GET")
    assert record[0]["status"] == 200
    assert (b"cache-control", b"no-store") in record[0]["headers"]
    key_record = cast(bytes, record[1]["body"])
    assert key_record == record_body(keys)
    assert (await invoke("GET", query=b"x=1"))[0]["status"] == 400
    method = await invoke("PUT")
    assert method[0]["status"] == 405
    assert (b"allow", b"GET, POST") in method[0]["headers"]
    assert (await invoke("GET", path="/other"))[0]["status"] == 204
    middleware.close()
    assert (await invoke("GET"))[0]["status"] == 503
    assert app_calls == 1
    assert private_calls == 0


@pytest.mark.asyncio
async def test_asgi_key_route_works_inside_starlette_mount() -> None:
    keys = make_local_keys(KEY_ID)
    app_calls = 0

    async def app(scope: Scope, _receive: Receive, send: Send) -> None:
        nonlocal app_calls
        app_calls += 1
        assert scope["path"] == "/items"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"mounted", "more_body": False})

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        lambda _id, _scope: PSK,
        lambda _id, _deadline, _scope: True,
        transport_path="/api/protected",
    )
    host = Starlette(routes=[Mount("/api", app=middleware)])
    try:
        endpoint = "https://api.example.test/api/protected"
        async with DiscoveredEndpoint(
            endpoint, trusted_roots=[keys.root_public_key], transport=httpx.ASGITransport(app=host)
        ) as source:
            async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                assert (await client.get("https://api.example.test/items")).content == b"mounted"
        assert app_calls == 1
    finally:
        middleware.close()
