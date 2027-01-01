"""Exercise the public Python API from an installed release artifact."""

from __future__ import annotations

import asyncio
import sys
import sysconfig
from importlib.metadata import version as distribution_version

from exchange import open_request, read_reply

from hpke_http import (
    PACKAGE_VERSION,
    Client,
    Header,
    Method,
    RequestHead,
    Response,
    ResponseHead,
    Server,
    ServerKey,
)
from hpke_http.testing import LocalKeys, make_local_keys

KEY_ID = 7
PSK = b"a 32-byte minimum artifact credential"
PSK_ID = b"artifact-tenant"


def main() -> None:
    expected_version = sys.argv[1] if len(sys.argv) > 1 else distribution_version("hpke_http")
    if expected_version != PACKAGE_VERSION or expected_version != distribution_version("hpke_http"):
        raise RuntimeError("installed Python package version does not match the release candidate")
    # Free-threaded Python turns the GIL on if an extension does not say that it can work without it.
    if sysconfig.get_config_var("Py_GIL_DISABLED") and getattr(sys, "_is_gil_enabled", lambda: False)():
        raise RuntimeError("installed Python package turned the GIL on")

    keys = make_local_keys(KEY_ID)
    with (
        Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID) as client,
        Server(keys.server_private_key, keys.key_record) as server,
    ):
        check_key_record(server, keys)
        check_whole_messages(client, server)
        check_events(client, server)
    asyncio.run(check_adapter_discovery(keys))


def check_key_record(server: Server, keys: LocalKeys) -> None:
    if server.key_record is None:
        raise RuntimeError("installed Python server returned no key record")
    if ServerKey.from_record(server.key_record, [keys.root_public_key]).key_id != KEY_ID:
        raise RuntimeError("installed Python server returned another key record")


def check_whole_messages(client: Client, server: Server) -> None:
    wire, reader = client.protect(RequestHead(Method.GET, "artifact.example.test", "/smoke"))
    opened = open_request(server, wire, PSK)
    if read_reply(reader, opened.right.protect(200, body=b"artifact-ok")) != Response(200, body=b"artifact-ok"):
        raise RuntimeError("installed Python artifact failed a public transaction")

    body = b"artifact-compression-" * 1024
    wire, reader = client.protect(RequestHead(Method.POST, "artifact.example.test", "/compressed"), body)
    if len(wire) >= len(body):
        raise RuntimeError("installed Python artifact did not encode a compressed request")
    opened = open_request(server, wire, PSK)
    if opened.body != body:
        raise RuntimeError("installed Python artifact did not restore the compressed request")
    encrypted = opened.right.protect(200, body=body)
    if len(encrypted) >= len(body) or read_reply(reader, encrypted) != Response(200, body=body):
        raise RuntimeError("installed Python artifact failed a compressed transaction")


def check_events(client: Client, server: Server) -> None:
    wire, reader = client.protect(RequestHead(Method.GET, "artifact.example.test", "/events"))
    headers = (Header("content-type", "text/event-stream"),)
    writer, first = open_request(server, wire, PSK).right.begin(200, headers)
    if list(reader.feed(first)) != [ResponseHead(200, headers)]:
        raise RuntimeError("installed Python artifact did not check the SSE head")
    # The writer has not made its last chunk yet. The checked event is already available.
    if list(reader.feed(writer.seal_event(b": ready\n\n"))) != [b": ready\n\n"]:
        raise RuntimeError("installed Python artifact did not release one checked live event")
    if [*reader.feed(writer.finish()), *reader.finish()]:
        raise RuntimeError("installed Python artifact did not check SSE completion")


async def check_adapter_discovery(keys: LocalKeys) -> None:
    """Use the installed host and HTTPX2 adapter through their public APIs."""
    import httpx2
    from starlette.types import Receive, Scope, Send

    from hpke_http.middleware.aiohttp import HPKEClientSession
    from hpke_http.middleware.fastapi import HPKEMiddleware
    from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint

    if not (
        HPKEClientSession.__module__.startswith("hpke_http.") and HPKEMiddleware.__module__.startswith("hpke_http.")
    ):
        raise RuntimeError("installed Python package omitted an adapter")
    calls: list[str] = []
    replay_ids: set[bytes] = set()

    def resolve(credential_id: bytes, _scope: Scope) -> bytes:
        if credential_id != PSK_ID:
            raise LookupError("unknown artifact credential")
        return PSK

    def admit(replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        if replay_id in replay_ids:
            return False
        replay_ids.add(replay_id)
        return True

    async def app(scope: Scope, _receive: Receive, send: Send) -> None:
        if scope["path"] != "/items":
            raise RuntimeError("installed Python host sent the wrong logical path")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"artifact-discovery-ok"})

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        resolve,
        admit,
        transport_path="/protected",
        expected_authority="artifact.example.test",
    )

    async def host(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            calls.append(scope["method"])
        await middleware(scope, receive, send)

    try:
        endpoint = "https://artifact.example.test/protected"
        async with HPKEEndpoint(
            endpoint, trusted_roots=[keys.root_public_key], transport=httpx2.ASGITransport(app=host)
        ) as source:
            for _ in range(2):
                async with HPKEAsyncClient(source, PSK, PSK_ID) as client:
                    response = await client.get("https://artifact.example.test/items")
                    if response.content != b"artifact-discovery-ok":
                        raise RuntimeError("installed Python discovery call failed")
            if calls != ["GET", "POST", "POST"]:
                raise RuntimeError("installed Python shared discovery failed")
    finally:
        middleware.close()


if __name__ == "__main__":
    main()
