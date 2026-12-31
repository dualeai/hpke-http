"""Local HTTPS ASGI host for the browser discovery test."""

from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import signal
import sys
from pathlib import Path

import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request as StarletteRequest
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocket

from hpke_http import _native
from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.testing import make_local_keys

KEY_ID = 7
PSK = b"a 32-byte minimum browser credential"
PSK_ID = b"browser-tenant"


class Probe:
    """Count outer GET, preflight, and POST requests, and look for outer credentials, in this test only."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.key_get = 0
        self.preflight = 0
        self.protected_post = 0
        self.bad_get = 0
        self.fetch_had_credentials = False
        # serve_socket refuses a cookie inside. That proves something only if there was one outside.
        self.socket_had_cookie = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        add_identity = (
            scope["type"] == "http" and scope.get("path") == "/protected" and scope.get("method") in {"GET", "POST"}
        )
        names = {name.lower() for name, _value in scope.get("headers", [])}
        if scope["type"] == "websocket":
            self.socket_had_cookie |= b"cookie" in names
        if scope["type"] == "http":
            method = scope.get("method")
            path = scope.get("path")
            if path == "/protected":
                self.fetch_had_credentials |= b"authorization" in names or b"cookie" in names
            if path == "/protected" and method == "GET" and not scope.get("query_string"):
                self.key_get += 1
            elif path == "/protected" and method == "OPTIONS":
                self.preflight += 1
            elif path == "/protected" and method == "POST":
                self.protected_post += 1
            elif path == "/missing" and method == "GET":
                self.bad_get += 1

        async def send_with_coding(message: Message) -> None:
            if add_identity and message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), (b"content-encoding", b"identity")]}
            await send(message)

        await self.app(scope, receive, send_with_coding)


def write_certificate(key_path: Path, cert_path: Path) -> None:
    """Sign a certificate for the TLS key of the test script, because Chrome gets its pin before this host starts."""
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2000, 1, 1, tzinfo=datetime.UTC))
        .not_valid_after(datetime.datetime(3000, 1, 1, tzinfo=datetime.UTC))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


async def serve_socket(websocket: WebSocket) -> None:
    """Send each message back. The outer cookies must not be in the headers of the app."""
    bearer = websocket.headers.get("authorization")
    if websocket.url.path != "/live" or bearer != "Bearer inner-only" or "cookie" in websocket.headers:
        await websocket.close()
        return
    await websocket.accept(subprotocol=websocket.scope["subprotocols"][0])
    while (message := await websocket.receive())["type"] == "websocket.receive":
        await websocket.send({**message, "type": "websocket.send"})


async def main(directory: Path) -> None:
    cert_path = directory / "cert.pem"
    key_path = directory / "key.pem"
    write_certificate(key_path, cert_path)
    probe: Probe

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await serve_socket(WebSocket(scope, receive, send))
            return
        if scope.get("path") == "/stats":
            body = json.dumps(
                {
                    "key_get": probe.key_get,
                    "preflight": probe.preflight,
                    "protected_post": probe.protected_post,
                    "bad_get": probe.bad_get,
                    "fetch_had_credentials": probe.fetch_had_credentials,
                    "socket_had_cookie": probe.socket_had_cookie,
                }
            ).encode()
            status = 200
            headers = [(b"content-type", b"application/json")]
        elif scope.get("path") == "/items":
            if scope.get("method") == "POST":
                request = StarletteRequest(scope, receive)
                async with request.form(max_files=0, max_fields=1) as form:
                    body = b"browser-form-upload-ok" if form.get("note") == "browser-form-upload" else b"invalid form"
                status = 200 if body == b"browser-form-upload-ok" else 422
            else:
                body = b"browser-discovery-ok"
                status = 200
            headers = [(b"content-type", b"text/plain")]
        else:
            body = b"not found"
            status = 404
            headers = [(b"content-type", b"text/plain")]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    keys = make_local_keys(KEY_ID)
    seen: set[bytes] = set()

    def resolve(psk_id: bytes, _scope: Scope) -> bytes:
        if psk_id != PSK_ID:
            raise LookupError
        return PSK

    def admit(replay_id: bytes, _deadline: int, _scope: Scope) -> bool:
        if replay_id in seen:
            return False
        seen.add(replay_id)
        return True

    middleware = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        resolve,
        admit,
        transport_path="/protected",
        expected_authority="api.example.test",
    )
    cors = CORSMiddleware(
        middleware,
        allow_origin_regex=r"https://127\.0\.0\.1:\d+",
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["content-encoding"],
        # Fetch must send no cookie. If it does, the call must still pass CORS, so that the page can report it.
        allow_credentials=True,
    )
    probe = Probe(cors)
    config = uvicorn.Config(
        probe,
        host="127.0.0.1",
        port=0,
        ssl_certfile=str(cert_path),
        ssl_keyfile=str(key_path),
        lifespan="off",
        log_level="error",
        ws_max_size=_native.MAX_CLIENT_MESSAGE,
        ws_per_message_deflate=False,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
            await asyncio.sleep(0.01)
        # Stop at once on SIGTERM. uvicorn waits for its next 0.1 s tick, and this host keeps nothing.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        port = server.servers[0].sockets[0].getsockname()[1]
        sys.stdout.write(
            json.dumps(
                {
                    "endpoint": f"https://127.0.0.1:{port}/protected",
                    "cert": str(cert_path),
                    "root": keys.root_public_key,
                }
            )
            + "\n"
        )
        sys.stdout.flush()
        await task
    finally:
        middleware.close()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
