"""httpx adapter coverage against the native server binding."""

from __future__ import annotations

import json

import httpx
import pytest

from hpke_http import (
    Header,
    Server,
    StateError,
    TransportError,
)
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint
from hpke_http.protocol import ResponseReader
from hpke_http.testing import make_local_keys
from hpke_http.transport import RESPONSE_MEDIA_TYPE, filter_request_headers, filter_response_headers
from tests.exchange import open_request
from tests.worker_gate import WorkerGate

KEY_ID = 7
PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"


@pytest.mark.asyncio
async def test_httpx_adapter_protects_complete_exchange_without_ambient_headers() -> None:
    key_pair = make_local_keys(KEY_ID)
    server = Server(key_pair.server_private_key, key_pair.key_record)
    request_name = "Ada" * 1024
    response_id = "item-" + "1" * 1024
    response_body = b'{"id":"' + response_id.encode() + b'"}'

    async def transport(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert "authorization" not in request.headers
        assert "cookie" not in request.headers
        assert "x-default" not in request.headers
        assert "x-logical" not in request.headers
        opened = open_request(server, await request.aread(), PSK)
        assert opened.head.path == "/items?limit=2"
        assert json.loads(opened.body) == {"name": request_name}
        assert all(field.name != "accept-encoding" for field in opened.head.headers)
        assert Header("authorization", "Bearer inner-secret") in opened.head.headers
        assert Header("cookie", "session=inner-secret") in opened.head.headers
        assert Header("x-default", "logical-default") in opened.head.headers
        assert Header("x-logical", "yes") in opened.head.headers
        envelope = opened.right.protect(
            status=201,
            headers=(
                Header("content-type", "application/json"),
                Header("content-length", str(len(response_body))),
                Header("set-cookie", "first=1; Path=/"),
                Header("set-cookie", "second=2; Path=/"),
            ),
            body=response_body,
        )
        return httpx.Response(200, headers={"content-type": RESPONSE_MEDIA_TYPE}, content=envelope)

    endpoint = HPKEEndpoint(
        "https://api.example.test/protected",
        pinned_key=key_pair.server_public_key,
        transport=httpx.MockTransport(transport),
    )
    adapter = HPKEAsyncClient(endpoint, PSK, PSK_ID, headers={"x-default": "logical-default"})
    async with endpoint, adapter:
        response = await adapter.post(
            "https://api.example.test/items?limit=2",
            headers={
                "authorization": "Bearer inner-secret",
                "cookie": "session=inner-secret",
                "x-logical": "yes",
            },
            json={"name": request_name},
        )
        assert response.status_code == 201
        assert response.json() == {"id": response_id}
        assert response.headers["content-length"] == str(len(response_body))
        assert response.headers.get_list("set-cookie") == ["first=1; Path=/", "second=2; Path=/"]

    with pytest.raises(StateError):
        await adapter.get("https://api.example.test/after-close")
    server.close()


def test_transport_filters_are_direction_aware_and_honor_connection_nominations() -> None:
    for name in (
        "connection",
        "expect",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authentication-info",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ):
        fields = ((name, "field-value"), ("x-logical", "yes"))
        assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
        assert filter_response_headers(fields) == (Header("x-logical", "yes"),)

    fields = (("accept-encoding", "12"), ("x-logical", "yes"))
    assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
    assert filter_response_headers(fields) == (Header("accept-encoding", "12"), Header("x-logical", "yes"))

    assert filter_request_headers((("content-length", "12"),)) == (Header("content-length", "12"),)

    for filter_headers in (filter_request_headers, filter_response_headers):
        with pytest.raises(TransportError) as captured:
            filter_headers((("content-encoding", "gzip"),))
        assert captured.value.code == "inner_content_encoding"
        # The engine writes this field itself, and refuses it from an adapter.
        assert filter_headers((("content-encoding", "Identity"), ("x-app", "1"))) == (Header("x-app", "1"),)

    fields = (
        ("Connection", "X-Hop, X-Other"),
        ("X-Hop", "remove-me"),
        ("x-other", "remove-me-too"),
        ("content-length", "12"),
        ("expect", "100-continue"),
        ("set-cookie", "first=1"),
        ("set-cookie", "second=2"),
    )
    assert filter_request_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )
    assert filter_response_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )


@pytest.mark.asyncio
async def test_httpx_a_bad_reply_after_the_upload_closes_its_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = WorkerGate()
    monkeypatch.setattr(ResponseReader, "close", gate.watch("close", ResponseReader.close))
    key_pair = make_local_keys(KEY_ID)
    async with (
        HPKEEndpoint(
            "https://api.example.test/protected",
            pinned_key=key_pair.server_public_key,
            transport=httpx.MockTransport(lambda _request: httpx.Response(500)),
        ) as endpoint,
        HPKEAsyncClient(endpoint, PSK, PSK_ID) as client,
    ):
        with pytest.raises(TransportError):
            await client.post("https://api.example.test/upload", content=b"small")
    assert gate.closed
