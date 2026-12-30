# hpke-http for Python

**Post-quantum encryption for HTTPX, aiohttp, and ASGI apps: a proxy that decrypts HTTPS still cannot read the calls.**

A CDN or reverse proxy can route your calls, but cannot read the app method, path,
query, headers, body, or reply. Each side refuses a changed message. Each key
exchange and each key signature uses a post-quantum method together with a classic
one. So traffic that an attacker saves today stays secret, even from a future
quantum computer. One Rust engine does all the cryptography in the Python,
TypeScript, and Rust packages.

Use it when you control both the client and the server, and can give each client a
secret pre-shared key (PSK).

- Send JSON, forms, files, or byte streams with async HTTPX or aiohttp.
- Protect a FastAPI or Starlette app with `HPKEMiddleware`. Your app gets a request
  only after the whole request passes its checks.
- Read complete replies after all checks pass, or live server-sent events (SSE)
  one checked event at a time.
- Open and serve protected WebSockets with aiohttp and `HPKEMiddleware`.
- Trust only server keys that your root key signed, and refuse a copy of an earlier
  request.
- Make and sign the keys with the included command, `python -m hpke_http.keys`.
- Serve the browser and Node.js clients of the
  [TypeScript package](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md) too.

For an existing app, go to [HTTPX](#send-requests-with-httpx),
[aiohttp](#send-requests-with-aiohttp), [ASGI middleware](#protect-an-asgi-app), or
[troubleshooting](#troubleshooting).

## Install the published package

Install version 6 with the HTTPX and aiohttp clients and the FastAPI middleware used
below:

```sh
python -m pip install 'hpke-http[httpx,aiohttp,fastapi]~=6.0'
```

Keep only the extras you need. The `fastapi` extra installs Starlette and multipart
support, but not FastAPI or an ASGI server.

To move from an older version, read
[how to move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-an-older-version):
version 6 cannot talk to it.

### Runtime support

The package supports CPython 3.11 through 3.14 on Linux and macOS, not Windows or
PyPy. Wheels cover Linux x86-64 and AArch64 with glibc 2.28 or newer
(`manylinux_2_28`), and macOS universal2. Other Linux and macOS targets build from
source, with Rust 1.100 or newer and a C compiler.

The clients and the middleware run on asyncio only. They fail under trio, even
though Starlette and FastAPI can run on trio.

## App URLs and the endpoint

```text
client.get("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

Your app gets the original request, and your client gets the original reply.
[App URLs and the endpoint](https://github.com/dualeai/hpke-http/blob/main/README.md#app-urls-and-the-endpoint)
explains the terms. See also [what observers can see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see)
and the [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits)
that your app must still handle.

## Run a local round trip

Save this as `demo.py` and run `python demo.py`. It sends JSON to a local app
and prints the checked reply. HTTPX connects to the app in the same process, so
you need no server and no TLS certificate.

```python
import asyncio
import secrets

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint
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
        transport = httpx.ASGITransport(app=protected_app)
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

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library):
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
From your monitoring, run `show` on the live record, as in
[change or replace a key](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key):
the middleware does not check the signature or the end date of the record.

Calls and WebSockets on paths other than `transport_path` reach your app **without**
HPKE. Your app cannot tell them from protected ones: it gets no PSK ID and no mark of
HPKE. So if your routes must use HPKE, refuse those calls before `protected_app`.
The PSK authenticates the client; your app still decides which actions to allow.

### Callbacks

You supply two functions. Both can be async:

- `resolve_psk(psk_id, scope)`: return the PSK for this ID, or raise `LookupError`.
  The ID is untrusted at this point. `scope` is the ASGI scope of the outer request.
- `admit_replay(replay_id, deadline, scope)`: reserve the ID in one atomic step, in a
  store that all workers and all endpoints with the same server keys and PSKs
  share. Return `True` only for its first use. Keep the ID until `deadline`, a Unix
  time in seconds, plus the largest clock difference between your workers and the
  store, even across restarts. If the store fails or gives no clear answer, raise an
  error.

If a callback raises another error than `LookupError`, the client gets a 503: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).

### Routing and server setup

Options of `HPKEMiddleware`:

- `transport_path`: the path of the endpoint URL that your clients use. Give the
  full ASGI path, including any mount prefix.
- `expected_authority`: the host and port in the app URLs of your clients. Set it when a
  proxy changes the `Host` header, or when the clients set `target_origin`. For
  example, `target_origin="https://service.example.test:8443"` in the client needs
  `expected_authority="service.example.test:8443"` here (no scheme or path).
- `accepted_keys`: other pairs of a private key and its record or public key, for a
  [key change](https://github.com/dualeai/hpke-http/blob/main/README.md#new-server-key).
- `limits`: see [limits and storage](#limits-and-upload-storage).

Rules for your app:

- Compression: use no HTTP compression in the app or around the middleware. The
  middleware answers 500 to an app reply with a `Content-Encoding`, and the clients
  refuse an outer reply with one.
- Shutdown: if your server or your app does not use lifespan events, call
  `protected_app.close()`.
- Cancel: if the ASGI server cancels the outer request, the middleware cancels the
  task of your app and waits until it ends.
- App tasks: a task that your app starts must not use `send` or `receive` after the
  outer request ends. A late `send` raises `OSError`, and a late `receive` gives
  `http.disconnect`.

### Serve SSE

Return status 200 and `Content-Type: text/event-stream`. End each event with a blank
line; the middleware drops an incomplete last event. If your app cancels a `send`, for
example with a timeout, before the middleware starts to seal it, the reply goes on
without that message. A cancel at a later point ends the reply with no last chunk, so
the client gets an error and the next `send` raises `OSError`. The one exception is a
cancel after the server took the last part: the client then has the whole reply. Add
the route to `app`, not to `protected_app`:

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

Set the message limit of your ASGI server to the largest message of a client, and turn
its compression off, because encrypted bytes do not get smaller. For uvicorn, which
needs the `websockets` package:

```sh
uvicorn service:protected_app --ws-max-size 67485 --ws-per-message-deflate false
```

- Refuse a socket before `accept()`: `close()` gives the client a 403, and
  `send_denial_response()` gives it your whole reply.
- When your route returns, the socket ends with code 1000. When it raises an error, the
  code is 1011, and the ASGI server logs the error.
- If the connection is lost, your route gets code 1006. The middleware does not cancel
  the route.
- The middleware ends a socket with code 1001 before it is one hour old, so that no key
  is in use for longer. Your client must then open a new one.
- `max_body_len` limits each message of the client. A longer one ends the socket with
  code 1009.
- The two callbacks run once for each socket, with its outer WebSocket scope.
- A proxy must pass WebSockets on `transport_path`. Set its idle timeout to more than 20
  seconds: each side sends a ping after 20 quiet seconds.
- CORS does not cover WebSockets. Only a client with a PSK can open one.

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

## Send requests with HTTPX

You need three values.
[Use the library](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library)
explains them:

- `root`: the text of the root public key file. Ship it with your code.
- `psk`: the PSK, as `bytes`. Decode hex or Base64 first.
- `psk_id`: the PSK ID, as `bytes`, for example `b"tenant-42"`.

```python
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint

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
is not SSE) and return a checked `httpx.Response`. Use HTTPX `content`, `data`,
`json`, or `files`. Give a binary `content` as `bytes` or as an async body source.

For an SSE reply, call `client.stream()` while the client is open. Supply
`handle_event` to decode and process each event:

```python
async with client.stream("GET", "https://api.example.test/events", timeout=30.0) as response:
    if response.mode != "sse":
        raise RuntimeError(f"expected SSE; received status {response.status_code}")
    async for event in response.iter_sse():
        handle_event(event)
```

The live reply has its own type, not `httpx.Response`: see its
[API and reader rules](#read-an-sse-reply).

## Send requests with aiohttp

This example uses the `url`, `root`, `psk`, and `psk_id` of the
[HTTPX example](#send-requests-with-httpx).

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

The session returns an `HPKEResponse`: it has no live `.content` reader.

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
- The library sends pings, but does not connect again. A server ends each socket with
  code 1001 before it is one hour old: then open a new one.

HTTPX has no WebSocket.

## Read an SSE reply

Both live replies have `headers`, `mode`, `read()`, and `iter_sse()`.
HTTPX uses `status_code`; aiohttp uses `status`.

- Check `mode`, then read the body once: `iter_sse()` for SSE, or
  `await response.read()` for a finite reply. A finite reply is whole and checked
  when `stream()` gives it.
- Each event passes its checks before you receive it, and its lines end with a line
  feed (LF). Parse it under the
  [SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#interpreting-an-event-stream).
- A later read can fail after earlier events reached your app. Only a read to the
  end proves that the reply is complete.
- If you leave the context early, the stream stops. To continue, send a new request:
  the clients do not reconnect.
- `request()`, `get()`, and the other finite methods raise `StateError` for SSE.

## Pinned keys

Use a pin when you already have the server public key file (`server-7.public.pem`):

```python
from hpke_http.middleware.httpx import HPKEAsyncClient, HPKEEndpoint

async with HPKEEndpoint(url, pinned_key=server_public_key) as endpoint:
    async with HPKEAsyncClient(endpoint, psk, psk_id) as client:
        response = await client.get("https://api.example.test/items")
        response.raise_for_status()
```

The aiohttp `HPKEEndpoint` takes `pinned_key` in the same way. A pin needs no GET and
no root. It has no end date and no automatic refresh: update it when the key changes.
Give `HPKEEndpoint` either `trusted_roots` or `pinned_key`, not both.

To make a server key pair from code, call `generate_key_pair(key_id)` with a key ID
from 0 to 255. For the root,
use `generate_root_key_pair()` and `sign_key_record()` from `hpke_http.keys`.

## Client behavior

Both clients support the [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior)
of the protocol. Use absolute HTTPS app URLs with the same origin (scheme, host, and
port) as the endpoint. If the app has another origin, such as behind a gateway, set
`target_origin` on the client and `expected_authority` on the server: see
[routing](#routing-and-server-setup). The clients do not send a URL fragment.

- HTTPX requests accept the usual body options, and `headers`, `params`, and
  `timeout`.
- aiohttp requests accept `params`, `headers`, `data`, `json`, and `timeout`. The
  session has only part of the `ClientSession` API.
- Credentials: put bearer tokens in `headers`. The client encrypts them. A proxy can
  read the outer request, so the clients keep default credentials out of it: they
  turn off or refuse default `auth`, cookie settings, and proxy credentials from the
  environment. The aiohttp `HPKEEndpoint` also refuses `middlewares`, `trace_configs`,
  and `request_class`: each can add credentials.
- Redirects: you get an app redirect as its 3xx reply; the clients do not follow it.
- Headers: the clients remove transport fields, such as `Connection` and `Host`.
  Other headers must obey the
  [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#method-target-and-field-rules).

### Keys and transport

Make one `HPKEEndpoint` for each endpoint URL, and keep it open across calls. Use it
on one event loop only. It holds the HTTP connections, and gives its clients the same
server key until the key's **lease** ends (one hour by default; the key record sets
it). The key GET sends no bearer token, cookies, or PSK ID.

Set HTTPX TLS, pool, and timeout options, and aiohttp connector and session options,
on `HPKEEndpoint`, for a [pinned key](#pinned-keys) too. Set HTTPX default `headers`
and `params` on `HPKEAsyncClient`.

For your own transport, `get_key()` returns a `hpke_http.middleware.KeyLease` with
`server_key` and `valid()`. Check `valid()` just before you start a POST.

### Timeouts

- Key GET: only the `get_timeout_s` of `HPKEEndpoint` (10 seconds by default). A GET
  that takes longer raises `TimeoutError`.
- POST: the `timeout` of the request, or else the `timeout` option of `HPKEEndpoint`.
  Without both, the default of the HTTP library applies: 5 seconds without data for
  HTTPX, and 5 minutes in total for aiohttp. A POST that takes longer raises
  `TransportError` with `network_error`.
- `stream()`: give `timeout=`, as the SSE examples do. Without it, a live reply has
  no read timeout, and with aiohttp no total timeout.
- `ws_connect()`: `open_timeout_s` (30 seconds by default) limits the time from the end of
  the key GET to the answer of the app. After it, `TimeoutError`.
- Whole call: use your own deadline, such as `asyncio.wait_for()`.

### Cleanup and retries

Use `async with` to close clients, endpoints, and live replies. For manual cleanup:

- HTTPX: call `await client.aclose()`, then `await endpoint.aclose()`.
- aiohttp: call `await session.close()`, then `await endpoint.close()`.
- A closed client gives no reply: its open calls and live replies raise `StateError`.
  A call that waits for your body source or for the server raises it after that wait.
- A closed endpoint stops all its clients. A call that has not sent its POST raises
  `StateError`. A call that waits for its reply, and an open live reply, raise
  `TransportError` with `network_error`. A call that still connects, or that waits for
  your body source, can end later, with one of these two errors.
- An open WebSocket: `await socket.close()` ends it well. A close of its client or its
  endpoint cuts it, and both sides get code 1006.
- Async body sources: the client does not close your async iterable. Put the cleanup
  of an async generator in a `finally` block inside it. Do not call `aclose()` just
  after a cancel, a timeout, or an early reply: with aiohttp and some HTTPX transports,
  another task can still read the source, and `aclose()` raises `RuntimeError`.

Keep few copies of secrets: Python cannot erase `bytes` in place.

The clients never retry protected POSTs. See
[retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

## Limits and upload storage

Give the client and the server the same `Limits`: they do not exchange them. The
[limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits)
gives the defaults and the hard maxima. Pass `limits=limits` to the client and to
`HPKEMiddleware`:

```python
from hpke_http import Limits

limits = Limits(max_request_bytes=64 * 1024 * 1024, max_body_len=4 * 1024 * 1024)
```

`max_request_bytes` is for each request body. `max_body_len` is for finite replies,
for each SSE event that a server writes, for each received WebSocket message, and for a
request body that the library holds whole: `Client.protect()` and `read_to_end()`. The
limits count clear bytes, before compression.

The middleware keeps a checked upload in memory up to 256 KiB. A larger upload goes
to a temporary file, which holds clear bytes. While an upload arrives, the middleware
also holds up to 256 KiB of its encrypted bytes. A large ASGI body chunk can still use
more memory. Your app gets the upload in messages of up to 256 KiB. The limits of your
app for forms, files, and replies still apply.

## Low-level requests

The clients and the middleware call the low-level API for you. Use it only for your
own HTTP transport. Call `close()` on each low-level object when you finish. Threads
can share a `Client` or a `Server`. Use each other object from one thread at a time.

For a WebSocket of your own, start with `Client.connect()` and
`Server.authenticate_socket()`. The text of the module `hpke_http.protocol` gives the
steps, and the [socket rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket)
give the timers and the close codes.

### Send a request

Send the POST with the content type `hpke_http.REQUEST_MEDIA_TYPE`. With a key GET,
pass its body to `ServerKey.from_record(body, trusted_roots)` in place of
`ServerKey.pinned()`, and make a new `Client` when the lease ends.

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

### Receive a request

Return `Server.key_record` for GET, as `application/octet-stream`, with
`Cache-Control: no-store`. The server has one path for each POST, small or large. This
example reads a small one: `body` is the complete body of the outer request, within your
size limit. You supply the functions that it calls:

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

- **PSK:** give `authenticate()` `None` for an ID that you do not know, so that the
  client cannot learn which check failed.
- **Replay ID:** keep it until `retain_until` plus the largest clock difference between
  your workers and the store. If the store fails, send `authenticated.refuse(503)`.
- **Refusal:** if `reply` is `None`, send a plain reply with `status` and no body. If
  not, send `reply` as a protected reply.
- **Protected reply:** send status 200, the content type `hpke_http.RESPONSE_MEDIA_TYPE`,
  and `Cache-Control: no-store, no-transform`.
- **Large body:** pass each part of the HTTP body to `StartReader.feed()` until it gives
  the start. Pass the other bytes to `reader.feed()`. After the end of the HTTP body,
  loop over `reader.finish()`. Store the clear bytes, and call the app only after that
  loop ends. Your code limits the memory that it uses.
- **SSE:** `right.begin(200, headers)` returns a writer and the first bytes to send. Cut
  the app output into events with `SseSplitter(max_body_len)`, and send
  `writer.seal_event()` of each event. Then send `writer.finish()`, and end the outer
  HTTP body.

## Troubleshooting

A 4xx or 5xx reply of your app is a normal reply: call `raise_for_status()` to raise
on it. That exception can hold the clear app URL: keep it out of logs. The middleware
can also send such a reply: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).

A failed call raises one of these:

| Error | Meaning |
| --- | --- |
| `TransportError` | The key GET, the POST, the outer WebSocket, or the app URL is wrong. See its `code`. `status_code` is set for `discovery_status` and `outer_status`, `close_code` for `outer_closed`. |
| `ProtocolError` | A check of the engine failed. See its `code`. |
| `StateError` (`state_consumed`) | A kind of `ProtocolError`: the object is closed or used, another call uses it, or the body reader does not fit the reply |
| `RefusalError` | A kind of `ProtocolError`, for low-level servers: `status` and `reply` are what you send. For a WebSocket, `close_code` is the code of the outer socket. |
| `HPKEWebSocketRefusedError` | aiohttp: the app or the server refused a WebSocket |
| `TypeError`, `ValueError` | An argument is not valid |
| `TimeoutError` | The key GET, the `open_timeout_s` of a WebSocket, or your own deadline. See [timeouts](#timeouts). |
| `CancelledError` | Your own cancel |
| Each other error | An error of your body source comes out unchanged |

The [table of error codes](https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes) gives the cause and the check for each `code`.

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md). It
also lists the supported releases.

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).
The wheels also hold compiled code of other projects: see the
[third-party licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
