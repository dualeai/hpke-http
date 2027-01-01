# hpke-http for Python

**Post-quantum encryption for HTTPX2, aiohttp, and ASGI apps: a proxy that decrypts HTTPS still cannot read the calls.**

A CDN or reverse proxy can route your calls, but cannot read the app method, path,
query, headers, body, or reply. Each side refuses a changed message. A post-quantum
method and a classic one work together, so traffic that an attacker saves today stays
secret, even from a future quantum computer.

Use it when you control both the client and the server, can give each client a secret
pre-shared key (PSK), and can run a replay store. All server workers share this store: it
remembers each request, so that the server refuses a copy.

- Call with async HTTPX2 or aiohttp: send JSON, forms, files, or byte streams, and read
  complete replies or live server-sent events (SSE).
- Protect a FastAPI or Starlette app with `HPKEMiddleware`. Your app gets a protected request
  only after the whole request passes its checks. The browser and Node.js clients of the
  [TypeScript package](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md)
  can call it too.
- Open and serve protected WebSockets with aiohttp and `HPKEMiddleware`.
- Make and sign the keys with the included command, `python -m hpke_http.keys`.

For an existing app, go to [HTTPX2](#send-requests-with-httpx2),
[aiohttp](#send-requests-with-aiohttp), [ASGI middleware](#protect-an-asgi-app),
[SSE replies](#read-an-sse-reply), [WebSockets](#open-a-websocket), or
[errors](#errors).

## Install the published package

Install version 6 with the HTTPX2 and aiohttp clients and the FastAPI middleware used
below:

```sh
python -m pip install 'hpke-http[httpx2,aiohttp,fastapi]~=6.0'
```

Keep only the extras you need. The `fastapi` extra installs Starlette and multipart
support, but not FastAPI or an ASGI server.

To move from an older version, read [how to
move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-an-older-version):
version 6 cannot talk to it.

### Runtime support

The package supports CPython 3.11 through 3.14 on Linux and macOS, not Windows or
PyPy. Wheels cover Linux x86-64 and AArch64 with glibc 2.28 or newer
(`manylinux_2_28`), and macOS universal2. Other Linux and macOS targets build from
source, with Rust 1.100 or newer and a C compiler.

The package also supports free-threaded CPython 3.14, but no other free-threaded version.
It has wheels for the same targets.

The clients and the middleware run on asyncio only, not on trio.

## App URLs and the endpoint

```text
client.get("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

Your app gets the original request, and your client gets the original reply. Before the
first call, the client gets the signed server key with a GET at the endpoint URL: the
**key GET**. [App URLs and the
endpoint](https://github.com/dualeai/hpke-http/blob/main/README.md#app-urls-and-the-endpoint)
explains the terms. See also [what observers can
see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see) and
the [protection
limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits) that
your app must still handle.

## Run a local round trip

Save this as `demo.py` and run `python demo.py`. It sends JSON to a local app
and prints the checked reply. HTTPX2 connects to the app in the same process, so
you need no server and no TLS certificate.

```python
import asyncio
import secrets

import httpx2
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint
from hpke_http.testing import make_local_keys


async def main():
    keys = make_local_keys()
    psk = secrets.token_bytes(48)
    psk_id = b"local-demo"
    seen = set()

    def resolve_psk(public_id, scope):
        if public_id != psk_id:
            raise LookupError("unknown PSK ID")
        return psk

    def admit_replay(replay_id, deadline, scope):
        # One-process demo: retain every ID until this program exits.
        if replay_id in seen:
            return False
        seen.add(replay_id)
        return True

    async def echo(request):
        return JSONResponse(await request.json(), status_code=201)

    app = Starlette(routes=[Route("/echo", echo, methods=["POST"])])
    protected_app = HPKEMiddleware(
        app,
        keys.server_private_key,
        keys.key_record,
        resolve_psk,
        admit_replay,
        transport_path="/protected",
    )
    try:
        transport = httpx2.ASGITransport(app=protected_app)
        async with HPKEEndpoint(
            "https://api.example.test/protected",
            trusted_roots=[keys.root_public_key],
            transport=transport,
        ) as endpoint:
            async with HPKEAsyncClient(endpoint, psk, psk_id) as client:
                reply = await client.post(
                    "https://api.example.test/echo",
                    json={"message": "hello"},
                )
                reply.raise_for_status()
                print(reply.status_code, reply.json())
    finally:
        protected_app.close()


asyncio.run(main())
```

Expected output: `201 {'message': 'hello'}`. You can also use `make_local_keys()` in
tests: its record ends after one hour. Never use it, or the in-memory replay set, in
a service.

The other snippets use the config and callbacks of your app. Run the client code in
an `async def` function.

## Protect an ASGI app

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#what-a-real-service-needs):
it shows how to make the keys, and lists the server duties. Make each pre-shared key
(PSK) with `secrets.token_bytes(48)`, and give it a PSK ID. Load the same keys and
PSKs in each worker. Pass each key file as text, and each PSK as raw bytes: decode
hex or Base64 first.

```python
from hpke_http.middleware.fastapi import HPKEMiddleware

protected_app = HPKEMiddleware(
    app,
    server_private_key,  # text of server-7.private.pem
    key_record,  # text of server-7.record.pem
    resolve_psk,
    admit_replay,
    transport_path="/protected",
)
```

Start `protected_app`, not `app`, in your ASGI server. Clients accept only HTTPS
URLs: use TLS in the ASGI server or in a proxy in front of it. `HPKEMiddleware`
raises `ProtocolError` if the private key and the record do not belong together.
From your monitoring, run `python -m hpke_http.keys show` on the live record, as in
[change or replace a key](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key):
the middleware does not check the signature or the end date of the record.

If a middleware around `protected_app` runs it in a task of its own, start that task in
`anyio.create_task_group()`, and not with `asyncio.create_task()` or `asyncio.TaskGroup`. If not,
a time limit from anyio around it, such as `anyio.fail_after()`, can keep one processor busy
until your route ends. The group raises an error of your app inside an `ExceptionGroup`, so an
exception handler around it does not see the error itself.

Calls and WebSockets on paths other than `transport_path` reach your app **without**
HPKE. Your app cannot tell them from protected ones: it gets no PSK ID and no mark of
HPKE. So if your routes must use HPKE, refuse both before `protected_app`. Do this in an ASGI
middleware that looks at the scope types `http` and `websocket`: `BaseHTTPMiddleware` does not
see WebSockets.

The PSK authenticates the client; your app still decides which actions to allow.

### Callbacks

You supply two functions. Both can be async:

- `resolve_psk(psk_id, scope)`: return the PSK for this ID, or raise `LookupError`.
  The ID is untrusted at this point. `scope` is the ASGI scope of the outer request.
- `admit_replay(replay_id, deadline, scope)`: reserve the ID in one atomic step, in a
  store that all workers and all endpoints with the same server keys and PSKs
  share. Return `True` only for its first use. Keep the ID until `deadline`, a Unix
  time in seconds, plus the largest clock difference between your workers and the
  store, even across restarts. If the store fails, raise an error. Each result other than
  `True` also refuses the request.

If `resolve_psk` raises another error, or `admit_replay` raises any error, the middleware
refuses the call with 503, and the logger `hpke_http` gets the error. A proxy sees only a
failed `resolve_psk`, as this 503 or as the close code 1011 of a WebSocket: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).

A `KeyError` and an `IndexError` are kinds of `LookupError`. So if a fault in your
`resolve_psk` raises one, the client gets a 422, and the log does not have your error.

### Routing and server setup

Options of `HPKEMiddleware`:

| Option | Default | Meaning |
| --- | --- | --- |
| `transport_path` | Required | The path of the endpoint URL that your clients use. Give the full ASGI path, with any mount prefix. |
| `expected_authority` | The outer `Host` header | The host and port in the app URLs of your clients, with no scheme or path. Set it when a proxy changes `Host`, or when the clients set `target_origin`: `target_origin="https://service.example.test:8443"` needs `expected_authority="service.example.test:8443"`. |
| `accepted_keys` | No other key | Other pairs of a private key and its record or public key, for a [key change](https://github.com/dualeai/hpke-http/blob/main/README.md#new-server-key) |
| `limits` | `Limits()` | See [limits and storage](#limits-and-upload-storage) |

Rules for your app:

- Compression: use no HTTP compression in the app or around the middleware. The
  middleware answers 500 to an app reply with a `Content-Encoding`, and the clients
  refuse an outer reply with one.
- Sessions and authentication: put their middleware in `app`, not around `protected_app`.
  There, it reads the outer request, which a proxy can change, and your app gets its result,
  such as `scope["session"]`, for a protected call too. The clients [keep no
  cookies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior):
  use a bearer token in place of a session cookie.
- Shutdown: the middleware closes itself after your app handled the lifespan shutdown. If the
  workers of your server are threads that share `protected_app`, as with Granian on
  free-threaded Python, it closes after the shutdown of the last one. Call
  `protected_app.close()` after the last call if your server or your app does not use lifespan
  events, or if you mount `protected_app` in another app. The endpoint then refuses each new
  call, and each open call whose PSK it did not check yet. The other open calls go on.

### Serve SSE

Add the route to `app`, not to `protected_app`. Return status 200 and
`Content-Type: text/event-stream`. End each event with a blank line: the middleware drops
an incomplete last event.

Do not cancel a `send`, for example with a timeout or when you stop a ping task: its events
can be lost. After a cancelled or failed `send`, each later one raises `OSError`. Let this
error end your route: the client gets an error only when the route ends. The middleware cannot
see a cancel that comes before the `send` starts.

Put no `BaseHTTPMiddleware` around an SSE route, and no `@app.middleware("http")` of FastAPI,
which uses it. It hides a cancelled `send` and an error of your route from `HPKEMiddleware`,
so the client can miss events and still get a valid end.

```python
from starlette.responses import StreamingResponse


async def events(request):
    async def parts():
        yield b": ready\n\n"
        yield b"data: hello\n\n"

    return StreamingResponse(parts(), media_type="text/event-stream")
```

### Serve a WebSocket

Write a normal WebSocket route in `app`. The client opens a WebSocket on
`transport_path`, and the middleware gives your route the protected one inside it:

```python
from starlette.routing import WebSocketRoute


async def live(websocket):
    await websocket.accept()
    async for text in websocket.iter_text():
        await websocket.send_text(text)


routes = [WebSocketRoute("/live", live)]
```

Set the message limit of your ASGI server to the largest **outer** message of a client, the
value below. It is enough for longer app messages too, because they go out in parts. Turn
its compression off, because encrypted bytes do not get smaller. For uvicorn, which needs
the `websockets` package:

```sh
uvicorn service:protected_app --ws-max-size 67485 --ws-per-message-deflate false
```

- Refuse a socket before `accept()`: `close()` gives the client a 403, and
  `send_denial_response()` gives it your whole reply.
- When your route returns, the socket ends with code 1000. When it raises an error, the
  code is 1011, or the client gets a 500 if you did not call `accept()` yet. The ASGI server
  logs the error.
- If the connection is lost, the ASGI server stops, or the client breaks the protocol, your
  route gets code 1006, and the middleware writes no log. It does not cancel the route. But
  some ASGI servers end the route at their stop with no event.
- The middleware ends a socket with code 1001 before it is one hour old, so that no key
  is in use for longer. Your client must then open a new one. If a client does not read, your
  route gets code 1006, and the ASGI server can keep the connection until the client leaves.
- `max_body_len` limits each message of the client. A longer one ends the socket with
  code 1009.
- If many messages wait, your route can take a lot of them before another task runs. If it
  computes for each one, call `await asyncio.sleep(0)` after each. Without this, the replies
  of the route, the other calls, and a cancel must wait.
- The two callbacks run once for each socket, with its outer WebSocket scope.
- A proxy must pass WebSockets on `transport_path`. Set its idle timeout to more than 20
  seconds: each side sends a ping after 20 quiet seconds.
- CORS does not cover WebSockets. Only a client with a PSK can open a protected one. Anybody
  can open a clear one on another path, also a page of any web site in the browser of your
  user. [Before `protected_app`](#protect-an-asgi-app), refuse it, or check the user and the
  `Origin`.

### Browser CORS

For browser calls from another origin, put CORS (cross-origin resource sharing)
middleware around `HPKEMiddleware`. It must answer OPTIONS and add headers to
GET, POST, and error replies:

```python
from starlette.middleware.cors import CORSMiddleware

browser_app = CORSMiddleware(
    protected_app,
    allow_origins=["https://app.example.test"],
    allow_methods=["GET", "POST"],
    allow_headers=["cache-control", "content-type", "incremental"],
    expose_headers=["content-encoding"],
)
```

Expose `Content-Encoding`: the client must see a coding that a proxy adds.

## Send requests with HTTPX2

[HTTPX2](https://github.com/pydantic/httpx2) is a fork of HTTPX with almost the same API. Its
import name is `httpx2`.

You need three values. [What a real service
needs](https://github.com/dualeai/hpke-http/blob/main/README.md#what-a-real-service-needs)
explains them:

- `root`: the text of the root public key file. Ship it with your code.
- `psk`: the PSK, as `bytes`. Decode hex or Base64 first.
- `psk_id`: the PSK ID, as `bytes`, for example `b"tenant-42"`.

```python
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint

url = "https://api.example.test/protected"
async with HPKEEndpoint(url, trusted_roots=[root]) as endpoint:
    async with HPKEAsyncClient(endpoint, psk, psk_id) as client:
        response = await client.post("https://api.example.test/items", json={"name": "Ada"})
        response.raise_for_status()
        with open("large.bin", "rb") as file:
            response = await client.post(
                "https://api.example.test/upload",
                files={"upload": file},
            )
```

`post()` and the other request methods wait for a **finite reply** (any reply that
is not SSE) and return a checked `httpx2.Response`. Use HTTPX2 `content`, `data`,
`json`, or `files`. Give a binary `content` as `bytes` or as an async iterable of `bytes`.

For an SSE reply, call `client.stream()` while the client is open. Supply
`handle_event` to decode and process each event:

```python
async with client.stream("GET", "https://api.example.test/events", timeout=30.0) as response:
    if response.mode != "sse":
        raise RuntimeError(f"expected SSE; received status {response.status_code}")
    async for event in response.iter_sse():
        handle_event(event)
```

The reply of `stream()` has its own type, not `httpx2.Response`: see its [API and reader
rules](#read-an-sse-reply).

## Send requests with aiohttp

This example uses the `url`, `root`, `psk`, and `psk_id` of the [HTTPX2
example](#send-requests-with-httpx2).

```python
import aiohttp
from hpke_http.middleware.aiohttp import HPKEClientSession, HPKEEndpoint

async with HPKEEndpoint(url, trusted_roots=[root]) as endpoint:
    async with HPKEClientSession(endpoint, psk, psk_id) as session:
        with open("large.bin", "rb") as file:
            form = aiohttp.FormData()
            form.add_field("upload", file, filename="large.bin")
            async with session.post("https://api.example.test/upload", data=form) as response:
                result = await response.read()
```

The session returns an `HPKEResponse`: it has no live `.content` reader. As in aiohttp,
`asyncio.create_task()` and `asyncio.TaskGroup` take a call of the session directly.

For SSE, call `session.stream()` while the session is open:

```python
timeout = aiohttp.ClientTimeout(total=None, sock_read=30)
async with session.stream("GET", "https://api.example.test/events", timeout=timeout) as response:
    if response.mode != "sse":
        raise RuntimeError(f"expected SSE; received status {response.status}")
    async for event in response.iter_sse():
        handle_event(event)
```

### Open a WebSocket

`ws_connect()` opens a protected WebSocket, with the main methods of the aiohttp one:

```python
async with session.ws_connect("wss://api.example.test/live") as socket:
    await socket.send_str("hello")
    async for message in socket:
        print(message.data)
if socket.close_code == 1006:
    raise ConnectionError("the socket was lost")
```

- The loop ends for a normal close and for a lost socket, so compare `close_code`.
- `protocols`, `headers`, and `params` go to the app inside. `receive()` takes a `timeout`
  that loses no message.
- If the app refuses the socket, you get an `HPKEWebSocketRefusedError` with the `status`,
  `headers`, and `body` of its reply. It is an `aiohttp.WSServerHandshakeError`.
- Receive also if your app only sends. When about 1 MiB of messages from the server wait, the
  library stops reading. `send_str()` can then wait, and not see the end of the socket.
- The library sends pings, but does not connect again. A server ends each socket with
  code 1001 before it is one hour old: then open a new one. After a lost socket, first wait
  a random time, and longer after each new failure (RFC 6455, section 7.2.3).

The HTTPX2 client of this library has no WebSocket.

## Read an SSE reply

In both libraries, the reply of `stream()` has `headers`, `mode`, `read()`, and `iter_sse()`.
HTTPX2 uses `status_code`; aiohttp uses `status`.

- Check `mode`, then read the body once: `iter_sse()` for SSE, or
  `await response.read()` for a finite reply. A finite reply is whole and checked
  when `stream()` gives it.
- Each event passes its checks before you receive it, and its lines end with a line feed
  (LF). Parse it under the [SSE
  rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation).
- A later read can fail after earlier events reached your app. Only a read to the
  end proves that the reply is complete.
- If you leave the context early, the stream stops. To continue, send a new request:
  the clients do not reconnect.
- `request()`, `get()`, and the other request methods raise `StateError` for an SSE reply:
  use `stream()`.

## Pinned keys

Use a pin when you already have the server public key file (`server-7.public.pem`):

```python
from hpke_http.middleware.httpx2 import HPKEAsyncClient, HPKEEndpoint

async with HPKEEndpoint(url, pinned_key=server_public_key) as endpoint:
    async with HPKEAsyncClient(endpoint, psk, psk_id) as client:
        response = await client.get("https://api.example.test/items")
        response.raise_for_status()
```

The aiohttp `HPKEEndpoint` takes `pinned_key` in the same way. A pin needs no key GET
and no root. It has no end date and no automatic refresh: update it when the key changes.
Give `HPKEEndpoint` either `trusted_roots` or `pinned_key`, not both.

To make a server key pair from code, call `hpke_http.generate_key_pair(key_id)` with a key ID
from 0 to 255. For the root, use `generate_root_key_pair()` and `sign_key_record()`
from `hpke_http.keys`.

## Client behavior

Both clients support the [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior)
of the protocol. Use absolute HTTPS app URLs with the same origin (scheme, host, and
port) as the endpoint. If the app has another origin, such as behind a gateway, set
`target_origin` on the client and `expected_authority` on the server: see
[routing](#routing-and-server-setup). The clients do not send a URL fragment.

- HTTPX2 requests accept the usual body options, and `headers`, `params`, and
  `timeout`.
- aiohttp requests accept `params`, `headers`, `data`, `json`, and `timeout`. The
  session has only part of the `ClientSession` API.
- Credentials: put bearer tokens in `headers`: the client encrypts them. A proxy can read
  the outer request, so `HPKEEndpoint` refuses each option that can add credentials to it:
  `auth`, `headers`, cookies, `trust_env`, for HTTPX2 also `event_hooks`, and for aiohttp also
  `middlewares`, `trace_configs`, and `request_class`.
- Redirects: you get an app redirect as its 3xx reply; the clients do not follow it.
- Headers: the clients remove transport fields, such as `Connection` and `Host`. Do not
  set `Date`: the library writes it, and refuses yours. The clients also refuse a
  `Content-Encoding` other than identity. Other headers must obey the [field
  rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#method-target-and-field-rules).

### Keys and transport

Make one `HPKEEndpoint` for each endpoint URL, and keep it open across calls. Use it
on one event loop only. It holds the HTTP connections, and gives its clients the same
server key until the key's **lease** ends (one hour by default; the key record sets
it).

Set the options of the HTTP library on `HPKEEndpoint`: TLS, pool, and timeout for HTTPX2, or
connector and session for aiohttp. Set default `headers` and `params` of the app requests
on `HPKEAsyncClient`.

HTTPX2 uses the root certificates of the system. A small container image can have none: install
its `ca-certificates` package, or pass your own `ssl.SSLContext` as `verify`.

For your own transport, `await endpoint.get_key()` returns a `hpke_http.middleware.KeyLease` with
`server_key` and `valid()`. Check `valid()` just before you start a POST.

### Timeouts

| Limit of | Set it with | Default | Error |
| --- | --- | --- | --- |
| Key GET | `get_timeout_s` of `HPKEEndpoint` | 10 seconds | `TimeoutError` |
| POST and its reply | `timeout` of the request, or else of `HPKEEndpoint` | HTTPX2: 5 seconds without data. aiohttp: 5 minutes in total. | `TransportError` with `network_error` |
| Live reply of `stream()` | `timeout` of the call, as in the SSE examples | No read timeout, and with aiohttp no total timeout | `TransportError` with `network_error` |
| Opening of a WebSocket | `open_timeout_s` of `ws_connect()` | 30 seconds, from the end of the key GET to the answer of the app | `TimeoutError` |
| Whole call | Your own deadline, such as `asyncio.wait_for()` | None | The error of your deadline |

Do not put a time limit from anyio, such as `anyio.fail_after()`, around `asyncio.gather()`,
`asyncio.TaskGroup`, or an `await` of a task. It can keep one processor busy until all the
calls inside end. With `asyncio.gather()`, a `CancelledError` can also get past the limit and
end your task. Use `anyio.create_task_group()`, or put the limit inside each call.

Keep HTTP/1.1, the default. HTTPX2 also has HTTP/2, with its option `http2=True` and the package
`httpx2[http2]`. All calls then share one connection. If one call ends at its `timeout`, or if
you cancel it while it sends, the other calls and live replies can fail with `network_error`.
A `timeout` can also have no effect while a live reply is open.

### Cleanup and retries

Use `async with` to close clients, endpoints, and live replies. For manual cleanup:

- HTTPX2: call `await client.aclose()`, then `await endpoint.aclose()`.
- aiohttp: call `await session.close()`, then `await endpoint.close()`. This also closes
  the connector that you gave to the endpoint, so do not share a connector.
- If you close a client or an endpoint, each of its open calls and live replies raises
  `StateError`, or `TransportError` with `network_error`. A call that waits for your body
  source or for the server can raise it only after that wait.
- An open WebSocket: `await socket.close()` ends it well. A close of its client or its
  endpoint cuts it, and both sides get code 1006.
- Async body sources: put the cleanup of an async generator in a `finally` block inside
  it. The HTTPX2 client closes the generator, but the call can end before this cleanup does.
  The aiohttp client closes a generator that it began to read, and `await endpoint.close()`
  waits up to 10 seconds for the cleanup. That wait can miss a source in a form: if your
  program ends just after the upload, first wait for the end of that cleanup yourself. Do
  not call `aclose()` just after a cancel, a timeout, or an early reply: with aiohttp and
  some HTTPX2 transports, another task can still read the source, and `aclose()` raises
  `RuntimeError`.

Keep few copies of secrets: Python cannot erase `bytes` in place.

The clients never retry protected POSTs. See [retry
safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

## Limits and upload storage

Give the client and the server the same `Limits`: they do not exchange them. The
[limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits)
gives the defaults and the hard maxima. Pass `limits=limits` to the client and to
`HPKEMiddleware`:

```python
from hpke_http import Limits

limits = Limits(max_request_bytes=64 * 1024 * 1024, max_body_len=4 * 1024 * 1024)
```

`max_request_bytes` is for each request body. `max_body_len` is for what the library holds
whole: a finite reply, an SSE event, a received WebSocket message, or the request body of
`Client.protect()` and `read_to_end()`. Both count clear bytes, before compression.

The middleware keeps a checked upload in memory up to 256 KiB. A larger upload goes
to a temporary file, which holds clear bytes. While an upload arrives, the middleware
also holds up to 256 KiB of its encrypted bytes. A large ASGI body chunk can still use
more memory. Your app gets the upload in messages of up to 256 KiB. If the body is not
empty, your app gets its clear size in `Content-Length`, also if the client sent none.

The limits of your app for forms, files, and replies still apply, but your app runs only
after the whole upload arrived. To refuse a large upload before its end, set
`max_request_bytes` on the server. The middleware then stores no more, and refuses the call
with a 400. A client with the same limit raises `limit_exceeded` itself. Over HTTP/1.1, HTTPX2
sends the whole upload before it reads the 400. If your ASGI server closes the connection
before a client reads the 400, this client can raise `network_error`. Then only the [log of
the middleware](https://github.com/dualeai/hpke-http/blob/main/README.md#log-of-the-refusals)
has the reason.

## Low-level API

The clients and the middleware call the low-level API for you. Use it only for your
own HTTP transport. Call `close()` on each low-level object when you finish. Threads
can share a `Client` or a `Server`. Use each other object from one thread at a time.

For a WebSocket of your own, start with `Client.connect()` and
`Server.authenticate_socket()`. The docstring of the module `hpke_http.protocol` gives the
steps, and the [socket rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket)
give the timers and the close codes.

### Low-level client

Send the POST with the content type `hpke_http.REQUEST_MEDIA_TYPE` and the other
[fields of the POST](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding).

The example has a pinned key. With a key GET, pass its body to
`ServerKey.from_record(body, trusted_roots)` in place of `ServerKey.pinned()`. Make a new
`Client` when the lease ends: `use_for_s` seconds after the start of the GET.

For a whole body, `client.protect(head, body)` returns the bytes of the POST body and a
`ResponseReader` for the one reply. For an upload in parts, use `begin()`. In the
example, `send_part` sends bytes of the POST body, `end_outer_body` ends that body, and
`source` gives the body parts:

```python
from hpke_http import Client, Method, RequestHead, ServerKey

with Client(ServerKey.pinned(server_public_key), psk, psk_id) as client:
    head = RequestHead(method=Method.POST, authority="api.example.test", path="/upload")
    writer, reader, first = client.begin(head)
    try:
        await send_part(first)
        async for part in source:
            await send_part(writer.push(part))
        await send_part(writer.finish())
        await end_outer_body()
    finally:
        writer.close()
```

Read the reply also while you send: the server can refuse an upload before its end.
Pass each part of an outer 200 reply to `reader.feed()`, and call `reader.finish()` after
the end of the body. Both give parts, so loop to their end:

- For SSE, the first part is a `ResponseHead`, and each later part is `bytes` of the
  event stream. `SseSplitter` cuts them into events.
- For each other reply, `finish()` gives one `Response`.

Only a loop over `finish()` that ends with no error proves that the reply is complete.

### Low-level server

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#what-a-real-service-needs):
it lists the server duties that your code must do.

Return `Server.key_record` for GET, as `application/octet-stream`, with
`Cache-Control: no-store`. The steps are the same for each POST, small or large. This
example reads a small one: `body` is the complete body of the outer request, within your
size limit. You supply the functions that it calls. `target_is_allowed` checks the app
host, port, and path. `run_app` returns the status, a list of `Header`, and the body as
`bytes`:

```python
from hpke_http import ProtocolError, RefusalError, Server, StartReader

server = Server(server_private_key, key_record)  # one for the service


async def handle_post(body):
    start_reader = StartReader()
    try:
        used, start = start_reader.feed(body)
        if start is None:
            start = start_reader.finish()  # a short request ends only here
        authenticated = server.authenticate(start, await find_psk(start.psk_id))
        accepted = await reserve(authenticated.replay_id, authenticated.retain_until)
        head, reader, right = authenticated.admit(accepted=accepted)
    except RefusalError as refusal:
        return await send_refusal(refusal.status, refusal.reply)
    if not target_is_allowed(head):
        return await send_reply(right.protect(421))
    try:
        content = reader.read_to_end(body[used:])
    except ProtocolError:
        return await send_reply(right.protect(400))
    status, headers, reply = await run_app(head, content)
    await send_reply(right.protect(status, headers, reply))
```

- **Server:** call `server.close()` after the last call. After it, `authenticate()` and
  `key_record` raise `StateError`.
- **PSK:** give `authenticate()` `None` for an ID that you do not know. The client then
  gets the same refusal as for a wrong PSK.
- **Replay ID:** keep it until `retain_until` plus the largest clock difference between
  your workers and the store. If the store fails, send `authenticated.refuse(503)`.
- **Body size:** if `head` has no `content-length` and the clear body is not empty, give your
  app its size. The engine drops the field of a compressed body, and some clients send none.
- **Refusal:** if `reply` is `None`, send a plain reply with `status` and no body. If
  not, send `reply` as a protected reply.
- **Log:** write the `status` and the `code` of each `RefusalError` to your log, and also
  your own 400, 421, and 503. A proxy sees status 200 for each protected refusal. Do not
  send the `code`.
- **Protected reply:** send status 200, the content type `hpke_http.RESPONSE_MEDIA_TYPE`,
  `Cache-Control: no-store, no-transform`, and `Incremental: ?1`.

#### Receive a large body

1. Pass each part of the HTTP body to `StartReader.feed()` until it gives the start. If the
   body ends before that, call `StartReader.finish()`: a short request gives it only there.
2. Call `authenticate()` and `admit()`, and check the target, as in the example. You can
   refuse the request now, before the end of the upload.
3. Loop over `reader.feed()` with the bytes that are left, and then with each later part.
   Put the clear bytes in temporary storage. Your code limits the memory that it uses.
4. After the end of the HTTP body, loop over `reader.finish()`. Only then call the app.

If you reply before the end of the HTTP body, your server must then read the rest and drop
it [for a limited time](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties),
or close the connection. aiohttp.web reads the rest for 10 seconds after your handler
returns, so do not read it yourself. An ASGI app cannot read it: after its reply,
`receive()` gives `http.disconnect`. If your ASGI server sets no time limit, use a proxy that
reads the whole request first.

#### Write an SSE reply

1. Call `right.begin(200, headers)`. It returns a writer and the first bytes to send.
   `headers` is a list of `Header(name, value)` with lowercase names. It needs
   `Header("content-type", "text/event-stream")`, and no `content-length`.
2. Cut the app output into events with `SseSplitter(max_body_len)`, and send
   `writer.seal_event()` of each event.
3. Send `writer.finish()`, then end the outer HTTP body.

## Errors

A 4xx or 5xx reply of your app is a normal reply: call `raise_for_status()` to raise
on it. That exception can hold the clear app URL: keep it out of logs. The middleware
can also send such a reply: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).

A failed call raises one of these:

| Error | Meaning |
| --- | --- |
| `TransportError` | The key GET, its key record, the POST, the outer WebSocket, a URL that you gave, or the `Content-Encoding` of the app is wrong. See its `code`. `status_code` is set for `discovery_status` and `outer_status`, `close_code` for `outer_closed`. |
| `ProtocolError` | The engine (the Rust core that encrypts and checks) refused a message or a value. See its `code`. |
| `StateError` (`state_consumed`) | A kind of `ProtocolError`: the object is closed or used, another call uses it, or the body reader does not fit the reply |
| `RefusalError` | A kind of `ProtocolError`, for low-level servers: `status` and `reply` are what you send. For a WebSocket, `close_code` is the code of the outer WebSocket. |
| `SocketFaultError` | A kind of `ProtocolError`, for low-level sockets: the peer sent a bad message. Send a Close with its `close_code`. |
| `HPKEWebSocketRefusedError` | aiohttp: the app or the server refused a WebSocket |
| `aiohttp.ClientConnectionResetError` | You sent a message on a WebSocket that ended |
| `TypeError`, `ValueError` | An argument is not valid |
| `TimeoutError` | The key GET, the `open_timeout_s` of a WebSocket, or your own deadline. See [timeouts](#timeouts). |
| `CancelledError` | Your own cancel |
| Each other error | An error of your body source comes out unchanged |

The [table of error codes](https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes) gives the cause and the check for each `code`.

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md).

## License

The library uses the [Apache 2.0
license](https://github.com/dualeai/hpke-http/blob/main/LICENSE). The wheels also hold
compiled code of other projects: see the [third-party
licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
