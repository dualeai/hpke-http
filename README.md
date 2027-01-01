# hpke-http

**Post-quantum encryption for HTTP requests and replies: a proxy that decrypts HTTPS still
cannot read them.**

`hpke-http` adds Hybrid Public Key Encryption (HPKE) inside HTTPS. It encrypts
the app method, path, query, headers, and body, plus the reply status, headers,
and body. A CDN or reverse proxy can route the traffic, but cannot read those
fields. Each side refuses a changed message.

Each key exchange and each key signature uses two methods together: a post-quantum
method at NIST security category 5 (the highest), and a classic P-384 method. An
attacker must break both. So traffic that an attacker saves today stays secret,
even from a future quantum computer.

Use it when you control both the client and the server, can give each client a
secret pre-shared key (PSK), and can run a replay store that all server workers
share. You also change the server key at least each 24 hours. A small call costs
about 2 KB, and 0.2 ms on each side: see [size and CPU cost](#size-and-cpu-cost).
As with HTTPS, message sizes, timing, and IP addresses stay visible: see
[what observers can see](#what-observers-can-see).

## What you get

- A proxy cannot replace the server key: clients trust only keys that your root key
  signed, or a key that you ship in the client (a **pinned key**).
- A proxy cannot give one call the reply of another, and your replay store refuses a
  copy of an earlier request.
- Your app gets a protected request only after the whole request passes its checks.
- Send JSON, forms, files, and byte streams. Read complete replies, or live
  server-sent events (SSE) as they arrive, each part checked. Open WebSockets.

| Language | Client | Server | Key tools |
| --- | --- | --- | --- |
| [Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md) | Async HTTPX2 and aiohttp adapters | ASGI middleware for Starlette and FastAPI | Make, sign, and check keys |
| [TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md) | Fetch function and WebSocket class for Node.js, Bun, and browsers | `Server` API for your own HTTP server | Make server key pairs |
| [Rust](https://docs.rs/hpke-http/6/hpke_http/) | `Client` API for your own HTTP client | `Server` API for your own HTTP server | Make, sign, and check keys |

Each package also has the low-level `Client` and `Server` API for your own HTTP stack.

### Supported HTTP behavior

- Methods: GET, POST, PUT, PATCH, DELETE, HEAD, and OPTIONS.
- Replies: live SSE, or any other reply (a **finite reply**), which the client
  checks in full before you read it. CONNECT tunnels and other live reply formats are
  not supported.
- WebSockets: text and binary messages, subprotocols, and close codes, with no extension
  such as compression. A socket lives at most one hour.
- App fields: the path cannot hold an encoded slash (`%2F`), or a `.` or `..`
  segment. Header values use only printable ASCII and tab. Trailers, a `Content-Encoding`
  of your app, and a `Date` in a request are not supported. See the
  [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#method-target-and-field-rules).
- Limits: each side refuses a request, a reply or a field that is too large. See the
  [limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits).
- Credentials and redirects: send app authorization, such as a bearer token, in the
  app headers. The adapters keep no cookies and do not follow redirects: you get the
  3xx reply. But the outer WebSocket of a browser can send and store cookies: see [what
  observers can see](#what-observers-can-see).

### Size and CPU cost

- Size: HPKE adds about 1.8 KB to a small request, about 90 bytes to a small finite
  reply, and about 30 bytes to each SSE event. The signed server key that clients fetch
  is about 6.4 KB.
- CPU: a small call takes about 0.2 ms on each side, measured on an Apple Silicon Mac.

## What observers can see

This table assumes that HTTPS is secure, and that the proxy has no server private
key and no PSK. Neither observer controls the client or the server that decrypts
the request.

Each app call travels inside one HTTPS POST, the **outer** request, to one URL of your
server, the **endpoint**: see [app URLs and the endpoint](#app-urls-and-the-endpoint). The
key ID and the PSK ID are public names of a server key and of a PSK.

| Data | Proxy that terminates HTTPS | Passive network observer |
| --- | --- | --- |
| App method, path, query, headers, and body | Encrypted | Encrypted |
| App reply status, headers, and body | Encrypted | Encrypted |
| Outer HTTP path, method, headers, and status | Visible | Encrypted by HTTPS |
| Key ID, PSK ID, other public protocol fields, and the signed server key | Visible | Encrypted by HTTPS |
| Lengths and count of encrypted message parts | Visible | Inside HTTPS encryption |
| Connection IP addresses, byte volume, and timing | Visible | Visible |

Observers can also learn this:

- DNS or TLS settings can show the hostname.
- Browsers add outer headers of their own, such as `Origin` and `User-Agent`. The
  Fetch function sends no outer credentials and no referrer. But the outer WebSocket of a
  browser can carry the cookies of the endpoint host, also `HttpOnly` ones, and the browser
  can store those that the outer reply sets. No option turns this off: to prevent it, use an
  endpoint host that gets no cookies.
- A PSK ID that never changes lets a proxy link the calls of one client.

## Protection limits

- **Review:** no outside reviewer has checked hpke-http, and it uses no FIPS-validated
  module.
- **Size and timing:** the format adds no padding. Message sizes and timing can
  help an observer guess the operation. The time of a 422 can show if the server knows
  a PSK ID, which is a public name.
- **Compression:** each side compresses bodies and SSE events with zstd, but not
  headers. No option turns this off. A whole request body or finite reply is one
  unit; each SSE event is a unit of its own. If one unit holds a secret and text
  from an attacker, its encrypted size can help the attacker guess the secret. Keep
  the two in different requests, replies, or SSE events.
- **Clear data:** the client and the server hold clear data and secrets. Keep
  credentials, decrypted URLs, and bodies out of logs. Protect temporary upload
  storage.
- **Client code:** a proxy that delivers the client code, such as a web page, can
  change it and read every call. Deliver the code, the root public key, and the PSK
  over a connection that the proxy cannot read or change.
- **Saved messages:** to decrypt them, a thief needs both the server private key and
  the PSK.
- **WebSockets and long SSE replies:** the draft of chunked Oblivious HTTP, which the format
  uses, advises against interactive use and long sessions. Read [our
  analysis](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#deviation-d1), and check
  that it is also true for your app.
- **Copies of a process:** two copies of one process can use the same secret values.
  So do not run two copies of a virtual machine snapshot that holds a client or a
  server. After a fork, do not continue an open request or reply in both processes.

## Install and make the first call

| Task | Install | Guide |
| --- | --- | --- |
| Try client and server on one computer | `python -m pip install 'hpke-http[httpx2,fastapi]~=6.0'` | [Python demo](https://github.com/dualeai/hpke-http/blob/main/python/README.md#run-a-local-round-trip) |
| Call from Python | `python -m pip install 'hpke-http[httpx2]~=6.0'`, or `[aiohttp]` | [HTTPX2](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-httpx2), [aiohttp](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-aiohttp) |
| Serve from Python | `python -m pip install 'hpke-http[fastapi]~=6.0'` | [ASGI app](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app) |
| Call from Node.js, Bun, or a browser, or serve from Node.js or Bun | `npm install '@dualeai/hpke-http@^6.0.0'` | [First call](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#send-a-request-and-read-its-reply), [upload](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#upload-a-file-or-body-stream), [SSE](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#read-an-sse-reply), [low-level server](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#low-level-server) |
| Use your own HTTP stack in Rust | `cargo add hpke-http@6.0` | [Examples](https://docs.rs/hpke-http/6/hpke_http/), [key signing](https://docs.rs/hpke-http/6/hpke_http/signing/), [HTTP fields](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding) |

To move from an older version, read [how to move](#move-from-an-older-version):
version 6 cannot talk to it.

### Build and runtime support

| Package | Supported runtime |
| --- | --- |
| Rust | Rust 1.100 or newer, and a C compiler. For `wasm32`, follow the [build notes](https://docs.rs/hpke-http/6/hpke_http/#c-code-and-aws-lc). Do not build a client with the `fips` feature of `aws-lc-rs`. |
| Python | CPython 3.11–3.14 on Linux and macOS, also free-threaded 3.14; see [platform and wheel support](https://github.com/dualeai/hpke-http/blob/main/python/README.md#runtime-support) |
| TypeScript | Node.js 24 and 26 on Linux and macOS, Bun 1.5 on Linux (glibc) and macOS, and browsers; see [browser requirements and entry points](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#runtime-support) |

## App URLs and the endpoint

The **app URL** is the URL that your code calls, the same as without HPKE. The
**endpoint** is the one HTTPS URL that carries all encrypted calls. The client sends
each app call, of any method, as one POST to the endpoint (the **outer request**):

```text
App call:         GET /users/42?full=true
Outer request:    POST /protected
Encrypted inside: GET /users/42?full=true, app headers, and body
```

You choose the endpoint path, such as `/protected`. The client gets the signed server key
with a GET at the same URL (the **key GET**). Browsers from another origin also send
OPTIONS: see the [CORS
rules](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#browser-cors).

The client returns the app status: an app 404 arrives inside an outer 200 reply.
If the outer status is not 200, the client raises an error. The server library can
also refuse a call with an encrypted reply: see [refusals](#refusals-of-the-server).

## What a real service needs

You need five things:

- **Root key:** signs your server keys. Clients hold its public part.
- **Server key:** clients encrypt to it. The signed public part is the **key record**;
  the server gives it to clients. Each server key has a **key ID**, a public number
  from 0 to 255.
- **PSK** (pre-shared key): a secret that a client and the server share. It
  authenticates the client. It needs at least 32 bytes of entropy; use 48 random
  bytes, for example from `openssl rand -base64 48`, and decode the text before use. Give
  each client its own PSK: then you can remove one client and keep the others.
- **PSK ID:** the public name of a PSK, 1 to 255 bytes. It must differ from the PSK.
- **Replay store:** remembers the **replay ID** of each request, so that the server
  refuses a copy. All workers share it.

Never send a PSK through the proxy that HPKE must protect against. Keep the clocks
correct: the server refuses calls from a clock that is more than 30 seconds fast
or 330 seconds slow.

### Make the keys

Install the Python package to get the key command: `python -m pip install
'hpke-http~=6.0'`. The command needs no network. Use it for services in all three
languages, or use the [`signing` module](https://docs.rs/hpke-http/6/hpke_http/signing/)
in Rust code. Run `root` and `sign` on an offline computer, and `server` where you keep
server secrets. The number after `server` is the key ID:

```sh
python -m hpke_http.keys root root-2026
python -m hpke_http.keys server 7
python -m hpke_http.keys sign --root root-2026.private.pem \
    --server server-7.public.pem --expires 2030-01-01
python -m hpke_http.keys show server-7.record.pem --roots root-2026.public.pem
```

| File | Secret | Where it goes |
| --- | --- | --- |
| `root-2026.private.pem` | Yes | Offline, encrypted, with a second copy. Never on a server. |
| `root-2026.public.pem` | No | In each client, as part of its code. Never fetch it at run time. |
| `server-7.private.pem` | Yes | Secret store of the server |
| `server-7.public.pem` | No | Offline computer, for `sign`. Also in clients that pin the key. |
| `server-7.record.pem` | No | Server, next to its private key |

The command writes clear text files. Then:

- Encrypt the root private key with your own tool, and delete the clear file. To
  sign, pipe the key into `sign --root -`.
- Carry only public files to the offline computer.
- Check that `server` and `sign` print the same `server key` line.
- Use one root for each service and each environment. Clients accept every key that
  their roots signed.

To make a lost server public key file again, call `public_key_from_private` (Python
and Rust) or `publicKeyFromPrivate` (TypeScript) with the private key file and the
ID of that key. This needs no root key.

### Server duties

These rules are for each server, in any language:

- **Replay store:** reserve each replay ID in one atomic step, for all workers and
  endpoints that accept the same server keys and PSKs. Only the first caller
  succeeds. Keep the ID until the Unix time that the library gives with it
  (`retain_until`, or `retainUntil` in TypeScript), plus the largest clock difference
  between the workers and the store, even across restarts. Refuse the request if the store
  fails or gives no clear answer. If the store loses IDs, refuse all requests for 360
  seconds plus this clock difference: before that, a copy of an earlier request can pass.
- **Whole request first:** call the app only after the whole encrypted request
  passes its checks and the HTTP body ends. Check the app's host, port, and path
  before the call. The Python middleware does all of this except the path check:
  the routes of your app decide on the path.
- **Clear calls and WebSockets:** decide which routes accept them without HPKE. Enforce
  HTTPS and the permissions of each route. The Python middleware gives your app no mark of
  HPKE, so refuse the others [before the
  middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app).
- **Shared keys:** if two endpoints share keys or PSKs, add your own routing rules.
  The encryption does not cover the endpoint URL, so a request for one endpoint can
  pass the checks of the other.
- **Key change:** change the server key at least each 24 hours: see [new server
  key](#new-server-key). [Watch the end date](#watch-the-end-date) of the live record.
- **Proxies:** do not cache outer GET and POST replies, keep their content types, and
  disable HTTP compression.
  - For live SSE, disable buffering and set idle timeouts. Both sides send
    `Incremental: ?1`, which asks a proxy not to buffer. Not every proxy obeys it, and one
    can refuse the call with 429 or 501.
  - For WebSockets, pass the upgrade, and set an idle timeout of more than 20 seconds.
  - A proxy sees status 200 for each encrypted reply, also for a 4xx or 5xx of your app or a
    [refusal](#refusals-of-the-server). So count these errors on the server or in the client.
- **App checks:** a proxy cannot check the encrypted path, headers, or body: check them
  in the app.
- **Resources:** limit open connections, concurrent uploads, time, and temporary disk use. A
  client with no PSK can hold an outer WebSocket for 10 seconds, plus the close timeout of
  your server. The library sets no time limit for an outer POST. An open POST, a live SSE
  reply, or a WebSocket route that does not end can keep your server from stopping: set a
  stop time limit in the server. In the Rust
  engine of the library, an open upload from a client of this library holds about 0.6 MB
  of server memory, but a client with other code can make it hold about 9 MB. An open SSE
  reply with small events holds about 1 KB. See the [upload storage of the Python
  middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#limits-and-upload-storage).
  - The outer POST can have no `Content-Length`, and the app body in it can be compressed:
    5 KB can hold 64 MiB of clear data. So a limit on the outer body does not limit the
    clear body. Set the [request body
    limit](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits)
    of the library on the server: it is 1 GiB by default.
  - Set a time limit for each request body, longer than your longest upload. Do not count the
    time of the reply: a live SSE reply can be long.
  - If your server replies before the end of a request body, it must then read the rest and
    drop it, or close the connection. If it does neither, the next call on this connection
    can wait, and then fail. If it closes while a client still sends, this client can lose
    your reply. So read the rest, but set a time limit for it, for example 10 seconds: a
    client with no PSK can send without end. If the body did not end by then, close the
    connection, or on HTTP/2 and HTTP/3 only the stream. A size limit for the rest is
    optional: with one, HTTPX2, and browsers over HTTP/1.1, can lose the reply to a larger
    upload.
  - On ASGI, also with the Python middleware, only your ASGI server can do this. Some set no
    time limit, for the rest or for the whole body: then use a proxy that reads the whole
    request first, and limits its size.
  - Hypercorn up to 0.19.2 can [block the
    connection](https://github.com/pgjones/hypercorn/issues/431) after a reply before the end
    of a request body, and over HTTP/3 all clients. The Python middleware sends such a reply
    when it refuses an upload.

### Retry safety

Each call runs your app at most once: the adapters never retry a protected POST, and
your replay store refuses copies. But after a lost reply, the app may have run. A
retry is a new call with a new replay ID, so the app can then run twice. Retry only
an operation that is safe to run twice.

## Change or replace a key

### Watch the end date

Run `show` on the live record from your monitoring: the server checks neither the
signature nor the end date of its own record, and clients refuse it on and after that
date. `show` exits with an error only when clients already refuse the record, so also
watch the days on its `expires` line:

```sh
curl -fsS -o live.record https://api.example.test/protected
python -m hpke_http.keys show live.record --roots root-2026.public.pem
```

`show` prints the **lease** as `clients keep`: the time that a client uses a key
before a new GET. The key record sets it: one hour by default, or the `--use-for-s`
value of `sign`.

### New server key

Change the server key at least each 24 hours: a thief who comes after you delete the old
private key cannot decrypt its saved calls. You can make and sign the keys of many days at
once. End each record soon after the last day of its key: clients accept a stolen key
until that date.

Make a new key pair with a new ID and sign it, with `server` and `sign` as in
[make the keys](#make-the-keys). Use an ID again only after you deleted the old private
key with this ID.

Finish each step on **all** workers before the next one. To accept a second key, pass it
in `accepted_keys` in Python, as the last argument of `Server` in TypeScript, or with
`Server::with_accepted_keys` in Rust.

1. Return the old record, and also accept the new key.
2. Return the new record, and also accept the old key.
3. Wait ten minutes plus the lease of the old record. If clients pin the old key, give
   them the new one now, and wait until none uses the old one.
4. Remove the old key, and delete its private key.

### New end date

Use this to correct a date, not in place of a new server key: move the old record file
away, sign the same server public key again, and install the new record.

### New root

1. Give the clients both root public keys in `trusted_roots` (`trustedRoots` in
   TypeScript, `TrustedRoots` in Rust). Put both in the `--roots` file of your
   monitoring.
2. When no older client is in use, sign the server key with the new root. Install
   the record on all workers.
3. Remove the old root public key from the clients.

### New PSK

Add the new PSK with a new ID to your servers, and give both to the client. When it no
longer uses the old PSK, remove that PSK and its ID.

### Stolen or lost secrets

- **Stolen server key:** install another signed key at once, do not accept the old one,
  and change the PSKs. Do not take a key that you made before in the same place: the thief
  can have it too. Then restart all workers, with a short time limit for the stop. If not,
  each open call and WebSocket goes on, and a thief who also has its PSK can read and
  change it. Keep the old PSKs secret: with one, the thief can read the saved calls of its
  client. Clients accept the old record until its end date, but the thief also needs a PSK
  to read or answer calls. Clients that hold the old key fail until their lease ends, and
  clients that pin it fail until you give them the new one.
- **Stolen root key:** [change the root](#new-root) at once, to the last step: a client is
  safe only when it no longer holds the old root. Until then, a thief can sign keys that
  this client accepts, but also needs a PSK to read or answer its calls.
- **Lost key:** for a server key, install another signed key. For a root key,
  change the root before the end date of the live record.
- **Stolen PSK:** at once, remove the PSK and its ID from your servers. Then restart all
  workers, with a short time limit for the stop. The server checks a PSK only at the start
  of a call: with no restart, an open SSE reply goes on, and an open WebSocket can go on
  for one hour. Until the restart, a thief can send calls as this client, but cannot read
  its calls. Then add a [new PSK](#new-psk).

## Error codes

These codes are the same in each language. An error of this library has one in `code`. Other
errors have none, such as a `TimeoutError` or the error of a wrong argument. The guides list
all error types of
[Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md#errors) and
[TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#errors).

| `code` | Cause and check |
| --- | --- |
| `invalid_target` | The URL of the app or of the endpoint, or the target origin, is not a valid HTTPS URL, or the app URL is on another origin. The endpoint URL has no query and no fragment. |
| `discovery_network` | The key GET failed. In TypeScript, a redirect also gives this code. In a browser, missing [CORS headers](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#browser-cors) do too. A key GET that takes too long raises `TimeoutError` with no code. |
| `discovery_status` | The key GET returned a status other than 200. Check the endpoint path and the GET route. |
| `discovery_response` | The key record or its HTTP fields are not valid, or its lease ended during the GET. Check the media type and outer compression. |
| `discovery_expired` | The lease ended before the POST or the WebSocket started. Make a new call; do not send a saved message again. |
| `untrusted_key` | No root of the client signed the record. See [find the wrong record](#find-the-wrong-record). |
| `expired_key` | The end date of the record passed: check the client clock, then sign and install a new record. A low-level client from a record also gives it when its lease ends: make a new client from a new GET. |
| `unsupported_key_record` | The record has another record format or key type. Check that the endpoint runs the same major version. |
| `network_error` | The POST or its reply failed or timed out, or a WebSocket failed. Or the server refused an upload, and closed the connection before the client read the reply: see the [log of the server](#log-of-the-refusals). In TypeScript, a redirect and each refused outer WebSocket also give this code. The app may have run: read [retry safety](#retry-safety) before a new call. A WebSocket that takes too long to open raises `TimeoutError` with no code. |
| `outer_status` | The outer status is not 200, or in Python not 101 for a WebSocket, so the reply is not encrypted. See [refusals](#refusals-of-the-server). |
| `socket_refused` | TypeScript only: the app or the server refused the WebSocket. `response` has the whole reply. |
| `outer_subprotocol` | Another WebSocket server replied. Check the endpoint path and the version of the server. |
| `outer_closed` | The server closed the WebSocket before its answer. See the [close codes](#refusals-of-the-server). |
| `outer_content_type` | A proxy or another app answered the POST. Check the endpoint path. |
| `outer_content_encoding` | The outer reply has a content coding. Disable HTTP compression in the proxy. |
| `inner_content_encoding` | The app request has a `Content-Encoding` other than `identity`. Send the body without one. |
| `invalid_inner_response`, `request_too_large` | TypeScript only: Fetch cannot hold the reply, or the body is too large to send from memory. |
| `malformed_envelope` | The message cannot be read, or was cut before its end. A proxy can cut a long reply: check its time limits. |
| `authentication_failed` | The message changed on the way, or the PSK or the server key is wrong. |
| `unknown_recipient_key`, `unsupported_suite` | Low-level servers: the request names a key ID or a cipher suite that the server does not have. |
| `invalid_credential` | Low-level servers: the PSK that your code found has less than 32 bytes, or equals its ID. |
| `replay_rejected`, `invalid_request_time` | Low-level servers: the replay or time check failed. |
| `unsupported_method` | The app method is not one of the [supported methods](#supported-http-behavior). Write it in capitals. |
| `invalid_configuration` | A setting, a key file, or a field of the app request is not valid, such as a path with `%2F`. Pass the text of a key file, not its path. The private key and its record or public key must belong together. Check the PSK, its ID, and the limits. |
| `limit_exceeded` | A message, a field, or an app URL is over a limit: set compatible limits on both sides. Or a request body is longer than its `Content-Length`. |
| `state_consumed` | The object is closed or used, another call uses it, or the reader does not fit the reply. |
| `clock_unavailable`, `entropy_unavailable`, `crypto_failure`, `native_error` | The platform or the native module failed. |
| `initialization_failed` | TypeScript only: `initialize()` did not complete, or the native module is of another version. Check the WASM asset URL and the CSP. |

### Find the wrong record

For `untrusted_key`, run `python -m hpke_http.keys show FILE --roots root-2026.public.pem`
on the installed record and on the [saved body of GET](#watch-the-end-date):

| Installed record | Saved body | Cause |
| --- | --- | --- |
| Passes | Passes | The client has another root. |
| Passes | Fails | A proxy changes or caches the record. |
| Fails | Fails | The server has the wrong record. |

### Refusals of the server

The tables below are for the Python middleware, which also [logs its
refusals](#log-of-the-refusals). A proxy can return its own outer status. A client can miss
the refusal of an upload: it then raises `network_error`.

A server cannot encrypt a reply before it has decrypted the start of the request. So these
refusals have a plain outer status and no body, and the client raises `outer_status`:

| Outer status | Cause and check |
| --- | --- |
| 400 | The server cannot read the start of the message. Check that both sides run the same major version, that a proxy does not change the body, and that the endpoint URL reaches the server with no query. |
| 405 | The endpoint takes only GET and POST. For browsers from another origin, put [CORS middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#browser-cors) around it. |
| 415 | The POST lost its `Content-Type`, or a proxy added a content coding. |
| 422 | The server cannot decrypt the start. The server gives the same 422 for an unknown PSK ID, a wrong PSK, a wrong or unknown server key, and changed bytes: the reply does not say which check failed. Check the PSK and its ID, and that the server still accepts the key. |
| 503 | The PSK callback failed, or gave a PSK that has less than 32 bytes or equals its ID. Or the clock or the random source of the server failed, or the middleware is closed. |

Each later refusal is an encrypted reply with no app fields, inside an outer reply with
status 200. So a proxy and the access log of your ASGI server do not show it: only the
[log of the middleware](#log-of-the-refusals) and the client do. Your code gets it as a
normal reply, so it looks like a reply of your app with the same status:

| Status of the reply | Cause and check |
| --- | --- |
| 400 | The request is over a limit, was cut, or has a field that is not valid. Check the limits of both sides. |
| 400 with an `application/problem+json` body | The clock of the client or the server is wrong, or somebody sent an old request again. |
| 409 | The replay callback did not accept the request, or answered too late. |
| 421 | The host and port of the app URL are not those of `expected_authority`. If you did not set it, the middleware compares them with the `Host` header that it gets: check if a proxy changes it. |
| 500 | The app sent no valid reply. For example, the reply is over `max_body_len`, has a `Content-Encoding`, is SSE with a status other than 200, or refuses a WebSocket with more than 64 KiB. |
| 503 | The replay callback, the temporary storage, or the clock of the server failed. |

A WebSocket has the same encrypted refusals. A proxy sees the outer status 101 (200 on
HTTP/2 and HTTP/3) for each open WebSocket, also for one that the server or your app then
refuses. After an encrypted refusal, the outer close code is 1000, as after a normal end.
If the server cannot read or decrypt the start, it closes the outer WebSocket with another
code, and the client raises `outer_closed`:

| Close code | Cause and check |
| --- | --- |
| 4400 | As the outer status 400 |
| 4408 | The first message did not come within 10 seconds. |
| 4422 | As the outer status 422 |
| 1011 | As the outer status 503 |

The middleware refuses the outer WebSocket itself with status 400 if the URL has a query
or the subprotocol is lost, and with 503 if the middleware is closed. Some ASGI servers
send 403 in place of both.

#### Log of the refusals

The Python logger `hpke_http` gets a record for each refusal of the middleware, with its
reason. The text of the record has no URL and no ID:

| Level | Refusal |
| --- | --- |
| `ERROR` | 500 and 503. If an error of your app, your callback, or the storage is the cause, the record has it. This error can hold clear data, a URL, or an ID. |
| `WARNING` | Each other encrypted refusal. A proxy can cause many of them: it can send an old request again. |
| `INFO` | Each other refusal that is not encrypted, also the close codes 4400, 4408, and 4422. A client with no PSK can cause many of them. |

Python shows only `WARNING` and `ERROR` by default. To see `INFO` too, call
`logging.basicConfig()` and `logging.getLogger("hpke_http").setLevel(logging.INFO)`.

This logger gets no record in these cases:

- The error goes to your ASGI server, which logs it. Examples: a WebSocket route raises an
  error, your app or callback raises `CancelledError`, or an HTTP route of Starlette or
  FastAPI fails, because they send their own 500 and then raise the error again.
- The client left, or it sent a WebSocket message before the answer of your route.

## Technical details

The [specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
defines the exact message bytes, key records, checks, limits, and test vectors.

| Use | Method |
| --- | --- |
| Key exchange | MLKEM1024-P384: ML-KEM-1024 and ECDH P-384 |
| Key derivation and encryption | HKDF-SHA384 and AES-256-GCM |
| Root signature | `id-MLDSA87-ECDSA-P384-SHA512`: ML-DSA-87 and ECDSA P-384 (RFC 10073) |

### Native engine

One Rust engine does the cryptography and the message checks for the three languages.
Rust, Python, and Node.js use [AWS-LC](https://github.com/aws/aws-lc), and
[RustCrypto](https://github.com/RustCrypto) for three steps: to expand the server key
seed, to check the server public key, and to hash the key exchange. Browsers use
RustCrypto for all steps.

## Move from an older version

Version 6 cannot talk to an older version, and its key files and key records are new.
Version 4 also has two weak points: a proxy can replace the server key when the client
fetches it, and a quantum computer could break its key exchange.

1. [Make the keys](#make-the-keys), the root key too.
2. Run version 6 in a second process on a new path, for example `/protected6`.
   Keep the older version on its path.
3. Update the clients to version 6. Give them the new path, a new PSK, and the new
   root public key.
4. When the old path gets no more calls, stop the older version and delete its private
   key. Keep the old PSKs secret.

## Development

You need:

- A C compiler, `uv`, Node.js 24 or 26, and `yq` (mikefarah, version 4).
- Chrome or Chromium. Set `CHROME_BIN` if it is not in a standard path.
- Rust from `rustup`, ahead of other Rust tools on your `PATH`.
- For the WASM build of zstd: a clang with the `wasm32` target, and the `llvm-ar`
  next to it. Apple clang has no `llvm-ar`, so on macOS install LLVM
  (`brew install llvm`) and use its clang:

```sh
rustup toolchain install  # the version and the target of rust-toolchain.toml
export PATH="$(dirname "$(rustup which cargo)"):$PATH"
export CC_wasm32_unknown_unknown="$(brew --prefix llvm)/bin/clang"  # macOS only
make install install-wasm-bindgen
make test
```

| Target | Use |
| --- | --- |
| `build-rust`, `build-python`, `build-typescript` | Build one language |
| `test-rust`, `test-python`, `test-typescript` | Check one language |
| `package` | Write the crate to `target/package/`, and the other packages to `artifacts/` |
| `smoke-python-wheel`, `smoke-python-sdist`, `smoke-typescript` | Check a package |

To use another Python, set `UV_PYTHON`: for example, `UV_PYTHON=3.14t make test-python`.

CI sets up each tool with an action in `.github/actions/`. The versions stand in the matrix or
the `env` of each workflow, and the one of Rust in `rust-toolchain.toml`. Without a version,
Python and Node.js get the lowest one that we support.

The guides, `PROTOCOL.md`, and the TypeScript code repeat some values of the engine, such as
limits, times, and error codes. If you change one, search for it in all of them.

### Repository layout

```text
rust/hpke-http/      protocol engine, tests, and test vectors
python/              Python API, PyO3 binding, and HTTP and WebSocket adapters
typescript/          TypeScript API, Node.js add-on, WASM binding, and Fetch and WebSocket adapters
.github/actions/     setup of each tool in CI
```

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md).

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).

### Third-party licenses

The packages hold compiled code from these projects:

| License | Projects |
| --- | --- |
| MIT or Apache-2.0 | Most Rust crates: [RustCrypto](https://github.com/RustCrypto), [PyO3](https://github.com/pyo3/pyo3), [wasm-bindgen](https://github.com/wasm-bindgen/wasm-bindgen), [serde_json](https://github.com/serde-rs/json) |
| MIT | [napi-rs](https://github.com/napi-rs/napi-rs), [slab](https://github.com/tokio-rs/slab), [zmij](https://github.com/dtolnay/zmij) |
| BSD-3-Clause | [zstd](https://github.com/facebook/zstd) through [zstd-rs](https://github.com/gyscos/zstd-rs), [subtle](https://github.com/dalek-cryptography/subtle) |
| ISC, Apache-2.0, MIT, BSD-3-Clause | [AWS-LC](https://github.com/aws/aws-lc) through [aws-lc-rs](https://github.com/aws/aws-lc-rs), native builds only |
| ISC | [libloading](https://github.com/nagisa/rust_libloading) |
| Unicode-3.0 | [unicode-ident](https://github.com/dtolnay/unicode-ident) |
| Unlicense or MIT | [memchr](https://github.com/BurntSushi/memchr) |

For the full list, run `cargo tree --target all -e normal,no-proc-macro --format '{p} {l}'`.
It also shows BSD-2-Clause for zstd-sys: that license covers only the old zstd formats,
which the build leaves out.
