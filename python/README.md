# hpke-http for Python

Send encrypted requests with HTTPX or aiohttp. Add `HPKEMiddleware` to check
requests before your FastAPI or Starlette app runs, then encrypt its replies.
Send JSON, forms, files, or byte streams. Read complete replies or live
server-sent events (SSE).

Start with [installation](#install-the-published-package) and the
[local demo](#run-a-local-round-trip). For an existing app, go to
[HTTPX](#send-requests-with-httpx), [aiohttp](#send-requests-with-aiohttp),
[server setup](#protect-an-asgi-app), or [troubleshooting](#troubleshooting).

## App URLs and the protected endpoint

```text
client.get("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

You choose the endpoint path. It takes one POST for each app call (the **outer
request**) and a GET for the server key. Your app gets the original request, and
your client gets the original reply.

See [what observers can see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see)
and the [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits).

## Install the published package

Install the v5 release with the HTTPX, aiohttp, and FastAPI adapters used below:

```sh
python -m pip install 'hpke-http[httpx,aiohttp,fastapi]~=5.0'
```

Select only the extras you need. The `fastapi` extra installs Starlette and
multipart support. Install FastAPI and an ASGI server separately if you use
them. Most systems need no compiler: see [runtime support](#runtime-support).

Version 5 cannot talk to version 4. For an existing service, read
[how to move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-version-4).

## Run a local round trip

Save this as `demo.py` and run `python demo.py`. It sends JSON to a local app
and prints the checked reply. HTTPX connects to the app in the same process,
so you do not need to start a server or create a TLS certificate.

```python
import asyncio
import secrets

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from hpke_http.middleware.fastapi import HPKEMiddleware
from hpke_http.middleware.httpx import DiscoveredEndpoint, HPKEAsyncClient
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
        async with DiscoveredEndpoint(
            "https://api.example.test/protected",
            trusted_roots=[keys.root_public_key],
            transport=transport,
        ) as key_source:
            async with HPKEAsyncClient(key_source, psk, psk_id) as client:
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

Expected output: `201 {'message': 'hello'}`. `make_local_keys()` and the in-memory
replay set are only for this demo. For a real service, follow
[server setup](#protect-an-asgi-app).

The remaining snippets use your app's config and callbacks. The clients and the
middleware run on asyncio only, not on trio. Run async client code inside an
`async def` function, called with `asyncio.run()`.
The upload examples read `large.bin`; replace it with a file on your machine.

## Protect an ASGI app

First [make the keys](https://github.com/dualeai/hpke-http/blob/main/README.md#make-the-keys).
Put the private key and the pre-shared keys (PSKs) in the secret store of your app.
Load the same server keys in each worker. Pass a key file as its text, and a PSK as
raw bytes: decode hex or Base64 first.

```python
from hpke_http.middleware.fastapi import HPKEMiddleware

protected_app = HPKEMiddleware(
    app,
    server_private_key,  # text of api-2026.private.pem
    key_record,  # text of api-2026.record.pem
    resolve_psk,
    admit_replay,
    transport_path="/protected",
)
```

Start `protected_app`, not `app`, in your ASGI server. It stops at start if the two
files do not belong together. Clients accept only HTTPS URLs: use TLS in that server
or in a proxy in front of it.

A protected call reaches your app only after the whole request passed its checks.
Calls to all other paths reach your app **without** HPKE: block them if your routes
must require it. The PSK authenticates the client; your app still decides which
actions to allow. Before production, read the [server duties](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties).

To make keys from code, use `generate_key_pair(key_id)` and the module `hpke_http.keys`.
`public_key_from_private(private_key, key_id)` returns the public key file of a
server private key file. The private key file holds no key ID, so give the ID of
this key. Another ID does not make a new key.

### Callbacks

You supply two functions. Both can be async:

- `resolve_psk(psk_id, scope)`: return the PSK for this ID, or raise `LookupError`.
  The ID is untrusted at this point.
- `admit_replay(replay_id, deadline, scope)`: reserve the ID in one atomic step, and
  return `True` only for its first use. Keep it until `deadline`, a Unix time in
  seconds. If the store fails, raise an error.

### Routing and server setup

- `transport_path`: the full ASGI path, including any mount prefix.
- `expected_authority`: the host and port in the app URLs of your clients. Set it when a
  proxy changes the `Host` header, or when the clients set `target_origin`. For
  example, `target_origin="https://service.example.test:8443"` in the client needs
  `expected_authority="service.example.test:8443"` here (no scheme or path).
- `accepted_keys`: other pairs of a private key and its record or public key, for a
  [key change](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key).
- `limits`: see [limits and storage](#limits-and-payload-coding).
- Shutdown: if your server sends no lifespan events, call `protected_app.close()`.
- Event loop: asyncio only. Protected calls fail under trio, also when Starlette or
  FastAPI run on trio.
- Cancel: when the server cancels a protected call, the middleware cancels the task of
  your app and waits until it ends.
- Tasks of your app: a task that your app starts must not use `send` or `receive` after
  the call ends, also after a normal reply. Nothing more goes out. A `send` that starts
  after the end raises `OSError`, and a `receive` gives `http.disconnect`. A call that
  runs when the call ends can fail with another error.
- Compression: use no HTTP compression in the app or around the wrapper. The clients
  refuse a reply with a `Content-Encoding` other than identity.

### Serve SSE

Return status 200 and `Content-Type: text/event-stream`. End each block with
a blank line; the wrapper drops an incomplete last block. Create the route before
you wrap the app:

```python
from starlette.applications import Starlette
from starlette.responses import StreamingResponse
from starlette.routing import Route


async def events(request):
    async def blocks():
        yield b": ready\n\n"
        yield b"data: hello\n\n"

    return StreamingResponse(blocks(), media_type="text/event-stream")


app = Starlette(routes=[Route("/events", events)])
```

### Browser CORS

For browser calls from another origin, put CORS (cross-origin resource sharing)
middleware around the HPKE wrapper. It must answer OPTIONS and add headers to
GET, POST, and error replies:

```python
from starlette.middleware.cors import CORSMiddleware

browser_app = CORSMiddleware(
    protected_app,
    allow_origins=["https://app.example.test"],
    allow_methods=["GET", "POST"],
    allow_headers=["cache-control", "content-type"],
    expose_headers=["content-encoding"],
)
```

Expose outer `Content-Encoding` so the browser can check it, including when
a proxy adds the field.

## Send requests with HTTPX

Set `psk` to your app's shared secret bytes and `root` to the text of the root
public key file. This example uses `b"tenant-42"` as its public PSK ID.

```python
from hpke_http.middleware.httpx import DiscoveredEndpoint, HPKEAsyncClient

endpoint = "https://api.example.test/protected"
async with DiscoveredEndpoint(endpoint, trusted_roots=[root]) as key_source:
    async with HPKEAsyncClient(key_source, psk, b"tenant-42") as client:
        response = await client.post("https://api.example.test/items", json={"name": "Ada"})
        response.raise_for_status()
    async with HPKEAsyncClient(key_source, psk, b"tenant-42") as client:
        with open("large.bin", "rb") as file:
            response = await client.post(
                "https://api.example.test/upload",
                files={"upload": file},
            )
```

`request()` waits for the full reply and returns a checked `httpx.Response`.
Use HTTPX `content`, `data`, `json`, or `files`; `content` also accepts async
byte sources. Both clients above share one [key source](#keys-and-transport), so
the second one needs no new GET.

For an SSE reply, use `stream()` with an open client. Supply
`handle_sse_block` to decode and process each block:

```python
async with DiscoveredEndpoint(endpoint, trusted_roots=[root]) as key_source:
    async with HPKEAsyncClient(key_source, psk, b"tenant-42") as client:
        async with client.stream(
            "GET",
            "https://api.example.test/events",
            timeout=30.0,
        ) as response:
            if response.mode != "sse":
                await response.read()
                raise RuntimeError(f"expected SSE; received status {response.status_code}")
            async for block in response.iter_sse():
                handle_sse_block(block)
```

The live reply is not an `httpx.Response`. See the
[shared stream API and reader rules](#sse-reader-rules).

## Send requests with aiohttp

Set `endpoint`, `root`, `logical_url`, `psk`, and `psk_id` from your app config.

```python
import aiohttp
from hpke_http.middleware.aiohttp import DiscoveredEndpoint, HPKEClientSession

form = aiohttp.FormData()
with open("large.bin", "rb") as source:
    form.add_field("upload", source, filename="large.bin")
    async with DiscoveredEndpoint(endpoint, trusted_roots=[root]) as key_source:
        async with HPKEClientSession(key_source, psk, psk_id) as session:
            async with session.post(logical_url, data=form) as response:
                result = await response.read()
```

`HPKEClientSession` accepts bytes, text, forms, `FormData`, async byte sources,
and JSON. Its finite `HPKEResponse` has `status`, `headers`, `read()`, `text()`,
`json()`, and `raise_for_status()`. It is not an `aiohttp.ClientResponse` and
has no live `.content` reader.

Use a live context for SSE; supply `handle_sse_block` as above:

```python
async with DiscoveredEndpoint(endpoint, trusted_roots=[root]) as key_source:
    async with HPKEClientSession(key_source, psk, psk_id) as session:
        async with session.stream(
            "GET",
            "https://api.example.test/events",
            timeout=aiohttp.ClientTimeout(total=None, sock_read=30),
        ) as response:
            if response.mode != "sse":
                await response.read()
                raise RuntimeError(f"expected SSE; received status {response.status}")
            async for block in response.iter_sse():
                handle_sse_block(block)
```

### SSE reader rules

Both live replies have `headers`, `mode`, `read()`, and `iter_sse()`.
HTTPX uses `status_code`; aiohttp uses `status`.

- Check `mode`, then read the body once: `iter_sse()` for SSE, or
  `await response.read()` for a **finite reply** (any other reply).
- Each block passed its checks before you receive it, and its lines end with a line
  feed (LF). Parse it under the
  [SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#interpreting-an-event-stream).
- A later read can fail after earlier blocks reached your app. Only a read to the
  end proves that the reply is complete.
- If you leave the context early, the stream stops. The clients do not reconnect:
  send a new request.
- `request()`, `get()`, and the other finite methods raise `StateError` for SSE.

## Supported client options

Both adapters support the [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior)
of the protocol. Use absolute HTTPS app URLs on the configured origin (scheme, host,
and port). A URL fragment is not sent.

HTTPX accepts normal body options and per-request `headers`, `params`, and
`timeout`. aiohttp's request options are `params`, `headers`, `data`,
`json`, and `timeout`; its adapter exposes a subset of `ClientSession`.
Pass bearer tokens in the app's protected `headers`. Default `auth`, cookie settings,
and environment proxy credentials are disabled or rejected. The aiohttp adapter also
rejects client `middlewares`: a middleware can add credentials or send the one-use
body again.
Transport-only fields are removed before protection. The other headers must obey the
[field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#data-coding-and-logical-http-checks).

## Technical details

### Keys and transport

Keep one `DiscoveredEndpoint` for each endpoint URL, open across calls, on one event
loop. It owns the HTTP connections. It also shares the server key between clients
until the key's **lease** ends: the time that a client uses a key before a new GET,
one hour by default.

| Option | Where to set it |
| --- | --- |
| HTTPX TLS and pool options, aiohttp connector and session options | `DiscoveredEndpoint` |
| HTTPX default `headers`, `params`, and `timeout` | `HPKEAsyncClient` |
| All of them, with a [pinned key](#pinned-keys) | The client |

GET sends no bearer token, cookies, or PSK ID. If one caller cancels, the shared GET
continues for other callers.

For your own transport, `get_key()` returns a `hpke_http.middleware.KeyLease` with
`server_key` and `valid()`. Check `valid()` just before you start a POST; see the
[lease rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#hhkd-v3-key-record).

#### Timeouts

| Limits | Setting |
| --- | --- |
| The key GET | `get_timeout_s` of `DiscoveredEndpoint`; 10 seconds by default. With HTTPX, the `timeout` of this source also applies: 5 seconds without data by default. |
| The POST | `timeout` of the HTTPX client or request, or of the aiohttp source session or request |
| The whole call | A deadline in your app, such as `asyncio.wait_for()` |

`stream()` has no read timeout, and with aiohttp no total timeout, unless you give
`timeout=` in the call, as the SSE examples do.

A timeout of HTTPX or aiohttp, or of `get_timeout_s`, raises `TransportError`:
`discovery_network` for the key GET, and `network_error` for the POST and its reply.
Your own deadline or cancel raises `TimeoutError` (`asyncio.TimeoutError` on Python
3.10) or `CancelledError`. If a native step runs in the task of the call, the call waits
until that step ends, then raises. aiohttp sends the body in another task, and an HTTPX
transport other than the default can do the same. The call does not wait for a native
step of that task.
On Python 3.10, HTTPX can lose your deadline or cancel when it comes while HTTPX opens
the connection. The call then waits for the reply, or raises `ValueError`. The cause is
in anyio, which HTTPX uses. Python 3.11 and later do not have this problem.

#### Pinned keys

Use a pin when you already have the server public key file (`api-2026.public.pem`).
It also holds the key ID:

```python
from hpke_http.middleware import PinnedKey
from hpke_http.middleware.httpx import HPKEAsyncClient

pin = PinnedKey(server_public_key)
async with HPKEAsyncClient(pin, psk, psk_id, endpoint=endpoint) as client:
    response = await client.get("https://api.example.test/items")
    response.raise_for_status()
```

`HPKEClientSession` accepts the same pin and `endpoint=`. A pin needs no GET and no
root. It has no end date and no automatic refresh: update it when the key changes.

#### Cleanup and retries

Use `async with` to close clients, sources, and live replies. For manual cleanup:

- HTTPX: call `await client.aclose()`, then `await key_source.aclose()`.
- aiohttp: call `await session.close()`, then `await key_source.close()`.
- Low-level engine objects: call synchronous `close()`. Threads can share a `Client` or
  a `Server`. Use each other object from one thread at a time. Any thread can call its
  `close()`, also during a call: that call then raises `StateError` and gives no output.
- Async body sources: the client reads your async iterable, but does not close it,
  also when the request fails. With the default HTTPX transport, you can close it after
  the call, for example with `contextlib.aclosing()`. aiohttp sends the body in another
  task, and an HTTPX transport other than the default can do the same. That task can
  still read the source for a short time after a cancel, a timeout, or an early reply.
  An `aclose()` in that time raises `RuntimeError`. Put the cleanup of an async
  generator in its own `finally`.

Keep secret copies to a minimum: Python cannot erase `bytes` in place.

The clients never retry protected POSTs. See
[retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

### Troubleshooting

Errors of the protected call have a stable `code`:

- `TransportError`: the key GET, the POST, or the app URL is wrong. `status_code` is set
  for `discovery_status` and `outer_status`.
- `ProtocolError`: a check of the engine failed. `StateError` is a `ProtocolError` for a
  closed or used object, for a call while another call uses the object, or for the
  wrong body reader.

Bad arguments raise `TypeError` or `ValueError`. A PSK, an ID, or a bytes argument of
a low-level object can be `bytes`, `bytearray`, `memoryview`, or another bytes-like
object. A number or a list raises `TypeError`. Give a complete binary body in `content`
or `data` as `bytes`.

A 4xx or 5xx reply of your app is a normal reply: call `raise_for_status()` to raise
on it. That exception can hold the clear app URL.

| `code` | Cause and check |
| --- | --- |
| `invalid_target` | The app URL is not HTTPS, or is on another origin. Check `target_origin`. |
| `discovery_network` | The key GET failed or timed out. |
| `discovery_status` | The key GET returned a status other than 200. Check the endpoint path and the GET route. |
| `discovery_response` | The key record or its HTTP fields are not valid. Check the media type and outer compression. A field of the app request can also give this code, such as a path with `%2F`. |
| `discovery_expired` | The lease ended before the POST started. Make a new call; do not send a saved message again. |
| `untrusted_key` | No root of the client signed the record. Run `python -m hpke_http.keys show FILE --roots root-2026.public.pem` on the installed record and on the [saved body of GET](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key). Both pass: the client has another root. Only the saved body fails: a proxy changes or caches it. Both fail: the server has the wrong record. |
| `expired_key` | The end date of the record passed. Check the client clock, then sign and install a new record. |
| `unsupported_key_record` | The record has another version or key type. Check that the endpoint runs version 5. |
| `network_error` | The POST or its reply failed or timed out. The app may have run: read [retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety) before a new call. |
| `outer_status` 400 | The server does not say which check failed, and writes no log. Check the PSK and its ID, that the server still accepts the key, and the limits. |
| `outer_status` 409 | The clock of the client or the server is wrong, or `admit_replay` did not return `True`. |
| `outer_status` 415 | The POST lost its `Content-Type`, or a proxy added a content coding. |
| `outer_status` 421 | The host and port of the app URL differ from `expected_authority`, or without it from the `Host` header that reaches the server. Check if a proxy changes `Host`. |
| `outer_status` 500 | The app sent no valid reply. For example, the reply is over `max_body_len`, has a `Content-Encoding`, or is SSE with a status other than 200. |
| `outer_status` 503 | A callback or the temporary storage failed, or the wrapper is closed. Log errors in your callbacks: the wrapper does not. |
| `outer_content_type` | A proxy or another app answered the POST. Check the endpoint path. |
| `inner_content_encoding` | The app request or reply has a `Content-Encoding`. Send the body without one. |
| `outer_content_encoding` | Disable HTTP compression in the proxy. |
| `invalid_configuration` | Pass the text of a key file, not its path. The two server files must belong together. Check the PSK, its ID, and the limits. With a pinned key, a field of the app request that is not valid also gives this code. |
| `limit_exceeded` | Set compatible limits on both sides. |
| `state_consumed` | The object is closed or already used, another call uses it now, or the reader does not fit the reply. Use each low-level object other than `Client` and `Server` from one thread at a time. |

The status values are those of the Python server; a proxy can return its own.

### Limits and payload coding

The client and the server do not agree on limits automatically: give both the same
`Limits`. The fields have the names of the
[limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits), which gives the defaults and the hard
maxima. For example, pass `limits=limits` to the client and to `HPKEMiddleware`:

```python
from hpke_http import Limits

limits = Limits(max_request_bytes=64 * 1024 * 1024, max_body_len=4 * 1024 * 1024)
```

HTTPX and aiohttp uploads use `max_request_bytes`. `max_body_len` is for finite replies,
for each SSE block, and for one-shot requests (`Client.protect()` and
`Server.preparse()`). The limits count clear bytes, before zstd and encryption. A short
zstd record can hold a body up to the limit.

The wrapper keeps checked upload bytes in memory, then moves them to a temporary
file above 256 KiB. One large ASGI event can use more memory than that. The limits of
your app for forms, files, and replies still apply.

### Low-level streamed requests

The HTTPX and aiohttp clients send records on their own. For a custom HTTP
transport, use the low-level writer. Send the POST with the content type
`hpke_http.REQUEST_MEDIA_TYPE`. `send_part` writes one outer POST body part,
`end_outer_body` closes that body, and `source` supplies byte chunks:

```python
from contextlib import closing
from hpke_http import Client, Method, RequestHead, ServerKey

with closing(Client(ServerKey.pinned(server_public_key), psk, psk_id)) as client:
    head = RequestHead(method=Method.POST, authority="api.example.test", path="/upload")
    writer, start = client.begin_stream(head)
    response_right = None
    try:
        await send_part(start)
        async for chunk in source:
            offset = 0
            while offset < len(chunk):
                used, record = writer.push(chunk[offset:])
                if used == 0 and record is None:
                    raise RuntimeError("request writer made no progress")
                offset += used
                if record is not None:
                    await send_part(record)
        end, response_right = writer.finish()
        await send_part(end)
        await end_outer_body()
    except BaseException:
        if response_right is not None:
            response_right.close()
        raise
    finally:
        writer.close()
```

Pass the complete reply body to `response_right.open_response()`, or use
`into_opener()` for SSE. Then close it. The
[protocol terms](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#terms-used-below)
describe the records and response rights used by this API.

For the server side of a custom transport:

1. Return `Server.key_record` for GET, as `application/octet-stream`.
2. For POST, collect bytes until `Server.stream_start_length(data)` returns a length and
   not `None`. Pass exactly that many bytes to `preparse_stream()`, then call
   `authenticate()` with the PSK.
   Reserve the replay ID, then call `admit()`.
3. Feed the other bytes to `OpenedStreamRequest.feed()` and store the checked DATA parts.
4. Wait for END and the actual end of the HTTP body, then call `finish_eof()`.
5. Check the app's host, port, and path before calling it with the stored body
   and `OpenedStreamRequest.head`.
6. Encrypt one reply with `protect_response()` of the returned `StreamResponseRight`,
   or with `into_sealer()` for SSE. Send it with status 200 and the content type
   `hpke_http.RESPONSE_MEDIA_TYPE`.

### Runtime support

The package supports CPython 3.10 through 3.14. Release wheels target Linux
x86-64 and AArch64 with glibc 2.28 or newer (`manylinux_2_28`), and macOS
universal2. The [wheel platform tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/#manylinux)
define Linux compatibility. Other Linux and macOS CPython targets need a source
build, with Rust 1.100 or newer and a C compiler. Windows and PyPy are not supported.

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).
The wheels also hold compiled code of other projects: see the
[third-party licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
