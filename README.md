# hpke-http

**Post-quantum encryption for HTTP requests and replies: a proxy that decrypts HTTPS still cannot read them.**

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
share. As with HTTPS, message sizes, timing, and IP addresses stay visible: see
[what observers can see](#what-observers-can-see).

## What you get

- Refuse changed or incomplete requests before your app runs.
- Trust only server keys that your root key signed, so a proxy cannot replace
  the key. You can also ship the server key in the client (a **pinned key**).
- Bind each reply to its request: a proxy cannot give one call the reply of
  another.
- Refuse a copy of an earlier request with your replay store.
- Send JSON, forms, files, and byte streams through one HTTPS endpoint. Each side
  compresses bodies with zstd when that makes them smaller.
- Read complete replies after all checks pass, or live server-sent events (SSE)
  as they arrive, each part checked.
- Open protected WebSockets: each message is encrypted and checked too.
- Use the same Rust engine from Python, TypeScript, and Rust. All three use the
  same message format and run the same checks.

| Language | Client | Server | Key tools |
| --- | --- | --- | --- |
| [Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md) | Async HTTPX and aiohttp adapters | ASGI middleware for Starlette and FastAPI | Make, sign, and check keys |
| [TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md) | Fetch function and WebSocket class for Node.js and browsers | `Server` API for your own HTTP server | Make server key pairs |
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
  segment. Header values use only printable ASCII and tab. Trailers, and a
  `Content-Encoding` of your app, are not supported. See the [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#logical-http-checks).
- Limits: each side refuses a request, a reply or a field that is too large. See the
  [limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits).
- Size: HPKE adds about 1.8 KB to a small request, about 90 bytes to a small finite
  reply, and about 30 bytes to each SSE event. The signed server key that clients fetch
  is about 6.4 KB.
- CPU: a small call takes about 0.2 ms on each side, measured on an Apple Silicon Mac.
- Credentials and redirects: send app authorization, such as a bearer token, in the
  app headers. The adapters keep no cookies and do not follow redirects: you get the
  3xx reply.

## Install and make the first call

| Task | Install | Guide |
| --- | --- | --- |
| Try client and server on one computer | `python -m pip install 'hpke-http[httpx,fastapi]~=6.0'` | [Python demo](https://github.com/dualeai/hpke-http/blob/main/python/README.md#run-a-local-round-trip) |
| Call from Python | `python -m pip install 'hpke-http[httpx]~=6.0'`, or `[aiohttp]` | [HTTPX](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-httpx), [aiohttp](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-aiohttp) |
| Serve from Python | `python -m pip install 'hpke-http[fastapi]~=6.0'` | [ASGI app](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app) |
| Call from Node.js or a browser, or serve from Node.js | `npm install '@dualeai/hpke-http@^6.0.0'` | [First call](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#send-a-request-and-read-its-reply), [upload](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#upload-a-file-or-body-stream), [SSE](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#read-an-sse-reply), [low-level server](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#low-level-server) |
| Use your own HTTP stack in Rust | `cargo add hpke-http@6.0` | [Examples](https://docs.rs/hpke-http/6/hpke_http/), [key signing](https://docs.rs/hpke-http/6/hpke_http/signing/), [HTTP fields](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding) |

To move from an older version, read [how to move](#move-from-an-older-version):
version 6 cannot talk to it.

### Build and runtime support

| Package | Supported runtime |
| --- | --- |
| Rust | Rust 1.100 or newer, and a C compiler. On `wasm32`, there is no `signing` module. In a browser, the clock does not work: use the calls that end with `_at`, and give the time. The [build notes](https://docs.rs/hpke-http/6/hpke_http/#c-code-and-aws-lc) give the tools for `wasm32`, and tell why a client must not use the `fips` feature of `aws-lc-rs`. |
| Python | CPython 3.11–3.14 on Linux and macOS; see [platform and wheel support](https://github.com/dualeai/hpke-http/blob/main/python/README.md#runtime-support) |
| TypeScript | Node.js 24 and 26 on Linux and macOS, and browsers; see [browser requirements and entry points](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#runtime-support) |

## App URLs and the endpoint

The **app URL** is the URL that your code calls, the same as without HPKE. The
**endpoint** is the one HTTPS URL that carries all encrypted calls. The client sends
each app call, of any method, as one POST to the endpoint (the **outer request**):

```text
App call:         GET /users/42?full=true
Outer request:    POST /protected
Encrypted inside: GET /users/42?full=true, app headers, and body
```

You choose the endpoint path, such as `/protected`. The client gets the signed
server key with GET at the same URL. Browsers from another origin also send
OPTIONS: see the [CORS rules](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#browser-cors).

The client returns the app status: an app 404 arrives inside an outer 200 reply.
If the outer status is not 200, the client raises an error. The server library can
also refuse a call with an encrypted reply: see [refusals](#refusals-of-the-server).

## Use the library

For a real service, you need five things:

- **Root key:** signs your server keys. Clients hold its public part.
- **Server key:** clients encrypt to it. The signed public part is the **key record**;
  the server gives it to clients. Each server key has a **key ID**, a public number
  from 0 to 255.
- **PSK** (pre-shared key): a secret that a client and the server share. It
  authenticates the client. It needs at least 32 bytes of entropy; use 48 random
  bytes. Give each client its own PSK: then you can remove one client and keep the
  others.
- **PSK ID:** the public name of a PSK, 1 to 255 bytes. It must differ from the PSK.
- **Replay store:** remembers the **replay ID** of each request, so that the server
  refuses a copy. All workers share it.

Never send a PSK through the proxy that HPKE must protect against. Keep the clocks
correct: the server refuses calls from a clock that is more than 30 seconds fast
or 330 seconds slow.

### Make the keys

Install the Python package to get the key command:
`python -m pip install 'hpke-http~=6.0'`. The command needs no network. Use it for
services in all three languages, or use the
[`signing` module](https://docs.rs/hpke-http/6/hpke_http/signing/) in Rust code. Run
`root` and `sign` on an offline computer, and `server` where you keep server secrets.
The number after `server` is the key ID:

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
ID of that key. This needs no root key. For a key change, make a new pair: a new ID
alone does not make a new key. Use an ID again only after you deleted the old private
key with this ID.

### Server duties

These rules are for each server, in any language:

- **Replay store:** reserve each replay ID in one atomic step, for all workers and
  endpoints that accept the same server keys and PSKs. Only the first caller
  succeeds. Keep the ID until its deadline plus the largest clock difference between
  the workers and the store, even across restarts. Refuse the request if the store
  fails or gives no clear answer.
- **Whole request first:** call the app only after the whole encrypted request
  passes its checks and the HTTP body ends. Check the app's host, port, and path
  before the call. The Python middleware does all of this except the path check:
  the routes of your app decide on the path.
- **Clear calls:** decide which routes accept calls without HPKE. Enforce HTTPS and
  the permissions of each route. The Python middleware gives your app no mark of
  HPKE, so refuse clear calls before the middleware.
- **Shared keys:** if two endpoints share keys or PSKs, add your own routing rules.
  The encryption does not cover the endpoint URL, so a request for one endpoint can
  pass the checks of the other.
- **Proxies:** do not cache outer GET and POST replies, keep their content types, and
  disable HTTP compression. For live SSE, disable buffering and set idle timeouts.
  Both sides send `Incremental: ?1`, which asks a proxy not to buffer, but not every
  proxy obeys it. For WebSockets, pass the upgrade, and set an idle timeout of more than
  20 seconds. A proxy cannot check the encrypted path, headers, or body: check them in the app.
- **Resources:** limit concurrent uploads, time, and temporary disk use. In the engine,
  an open upload from a client of this library holds about 0.6 MB of memory on the server
  and 1.2 MB on the client, or less than 0.1 MB for a small body with a `content-length`.
  A client with other code can make the server hold about 9 MB. An open SSE reply with
  small events holds about 1 KB on the server and 60 KB on the client. See the
  [upload storage of the Python middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#limits-and-upload-storage).

### Retry safety

Each call runs your app at most once: the adapters never retry a protected POST, and
your replay store refuses copies. But after a lost reply, the app may have run. A
retry is a new call with a new replay ID, so the app can then run twice. Retry only
an operation that is safe to run twice.

## Change or replace a key

From your monitoring, run `show` on the live record: clients refuse a record on and
after its end date, and the server does not check the signature or the end date of
its own record. `show` exits with an error when clients would refuse the record:

```sh
curl -fsS -o live.record https://api.example.test/protected
python -m hpke_http.keys show live.record --roots root-2026.public.pem
```

`show` prints the **lease** as `clients keep`: the time that a client uses a key
before a new GET. The key record sets it: one hour by default, or the `--use-for-s`
value of `sign`.

### New end date

Move the old record file away, sign the same server public key again, and install
the new record.

### New server key

Make a key with a new ID and sign it, with `server` and `sign` as in
[make the keys](#make-the-keys). Finish each step on **all** workers before the
next one. To accept a second key, pass it in `accepted_keys` in Python, as the last
argument of `Server` in TypeScript, or with `Server::with_accepted_keys` in Rust.

1. Return the old record, and also accept the new key.
2. Return the new record, and also accept the old key.
3. Wait ten minutes plus the lease of the old record. If clients pin the old key, give
   them the new one now, and wait until none uses the old one.
4. Remove the old key, and delete its private key.

### New root

1. Give the clients both root public keys in `trusted_roots` (`trustedRoots` in
   TypeScript, `TrustedRoots` in Rust). Put both in the `--roots` file of your
   monitoring.
2. When no older client is in use, sign the server key with the new root. Install
   the record on all workers.
3. Remove the old root public key from the clients.

### New PSK

Add the new PSK with a new ID to your servers, give both to the client, then remove
the old ID.

### Stolen or lost secrets

- **Stolen server key:** install another signed key at once, do not accept the
  old one, and change the PSKs. Clients accept the old record until its end date,
  but the thief also needs a PSK to read or answer calls. Clients that hold the old
  key fail until their lease ends.
- **Stolen root key:** change the root at once. Until then, a thief can sign keys
  that your clients accept.
- **Lost key:** for a server key, install another signed key. For a root key,
  change the root before the end date of the live record.
- **Stolen PSK:** remove the PSK and its ID from your servers at once. Until then, a
  thief can send calls as this client, but cannot read its calls. Then add a new PSK
  with a new ID to your servers, and give both to the client.

## Error codes

These codes are the same in each language. A failed call gives one in `code`. The guides name the
error types of [Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md#troubleshooting) and
[TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#errors-and-lifecycle).

| `code` | Cause and check |
| --- | --- |
| `invalid_target` | The app URL is not HTTPS, or is on another origin. |
| `discovery_network` | The key GET failed. A key GET that takes too long raises `TimeoutError` with no code. In a browser, also missing [CORS headers](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#browser-cors). |
| `discovery_status` | The key GET returned a status other than 200. Check the endpoint path and the GET route. |
| `discovery_response` | The key record or its HTTP fields are not valid. Check the media type and outer compression. |
| `discovery_expired` | The lease ended before the POST or the WebSocket started. Make a new call; do not send a saved message again. |
| `untrusted_key` | No root of the client signed the record. Run `python -m hpke_http.keys show FILE --roots root-2026.public.pem` on the installed record and on the [saved body of GET](#change-or-replace-a-key). Both pass: the client has another root. Only the saved body fails: a proxy changes or caches it. Both fail: the server has the wrong record. |
| `expired_key` | The end date of the record passed: check the client clock, then sign and install a new record. A low-level client from a record also gives it when its lease ends: make a new client from a new GET. |
| `unsupported_key_record` | The record has another record format or key type. Check that the endpoint runs the same major version. |
| `network_error` | The POST, its reply, or a WebSocket failed or timed out. A browser gives this code also for each refused outer WebSocket. The app may have run: read [retry safety](#retry-safety) before a new call. |
| `outer_status` | The outer status is not 200, or not 101 for a WebSocket, so the reply is not encrypted. See [refusals](#refusals-of-the-server). |
| `socket_refused` | TypeScript only: the app or the server refused the WebSocket. `response` has the whole reply. |
| `outer_subprotocol` | Another WebSocket server replied. Check the endpoint path and the version of the server. |
| `outer_closed` | The server closed the WebSocket before its answer. See the [close codes](#refusals-of-the-server). |
| `outer_content_type` | A proxy or another app answered the POST. Check the endpoint path. |
| `outer_content_encoding` | Disable HTTP compression in the proxy. |
| `inner_content_encoding` | The app request has a `Content-Encoding`. Send the body without one. |
| `invalid_inner_response`, `request_too_large` | TypeScript only: Fetch cannot hold the reply, or the body is too large to send from memory. |
| `malformed_envelope` | The message cannot be read, or ended before its last chunk. A proxy can cut a long reply: check its time limits. |
| `authentication_failed` | The message changed on the way, or the PSK or the server key is wrong. |
| `unknown_recipient_key`, `unsupported_suite` | Low-level servers: the request names a key ID or a cipher suite that the server does not have. |
| `invalid_credential` | Low-level servers: the PSK that your code found has less than 32 bytes, or equals its ID. |
| `replay_rejected`, `invalid_request_time` | Low-level servers: the replay or time check failed. |
| `unsupported_method` | The app method is not one of the [supported methods](#supported-http-behavior). Write it in capitals. |
| `invalid_configuration` | Pass the text of a key file, not its path. The two server files must belong together. Check the PSK, its ID, and the limits. A field of the app request that is not valid also gives this code, such as a path with `%2F`. |
| `limit_exceeded` | Set compatible limits on both sides. |
| `state_consumed` | The object is closed or used, another call uses it, or the reader does not fit the reply. |
| `clock_unavailable`, `entropy_unavailable`, `crypto_failure`, `native_error` | The platform or the native module failed. |
| `initialization_failed` | TypeScript only: `initialize()` did not complete, or the native module is of another version. Check the WASM asset URL and the CSP. |

### Refusals of the server

A server cannot encrypt a reply before it opened the start of the request. So these
refusals have a plain outer status and no body, and the client raises `outer_status`:

| Outer status | Cause and check |
| --- | --- |
| 400 | The server cannot read the start of the message. Check that both sides run the same major version, that a proxy does not change the body, and that the endpoint URL reaches the server with no query. |
| 415 | The POST lost its `Content-Type`, or a proxy added a content coding. |
| 422 | The start does not open. The server gives the same 422 for an unknown PSK ID, a wrong PSK, a wrong or unknown server key, and changed bytes, so a caller cannot learn which check failed. Check the PSK and its ID, and that the server still accepts the key. |
| 503 | The PSK callback, the clock, or the random source of the server failed, or the middleware is closed. |

Each later refusal is an encrypted reply with no app fields. Your code gets it as a
normal reply, so it looks like a reply of your app with the same status:

| Status of the reply | Cause and check |
| --- | --- |
| 400 | The request is over a limit, was cut, or has a field that is not valid. Check the limits of both sides. |
| 400 with an `application/problem+json` body | The clock of the client or the server is wrong. |
| 409 | The replay callback did not accept the request, or answered too late. |
| 421 | The host and port of the app URL differ from `expected_authority`, or without it from the `Host` header that reaches the server. Check if a proxy changes `Host`. |
| 500 | The app sent no valid reply. For example, the reply is over `max_body_len`, has a `Content-Encoding`, or is SSE with a status other than 200. |
| 503 | The replay callback or the temporary storage failed. |

A WebSocket has the same encrypted refusals. Before the start opens, the server closes the
outer WebSocket with a code, and the client raises `outer_closed`:

| Close code | Cause and check |
| --- | --- |
| 4400 | As the outer status 400 |
| 4408 | The first message did not come within 10 seconds. |
| 4422 | As the outer status 422 |
| 1011 | As the outer status 503 |

The tables are for the Python middleware; a proxy can return its own outer status.
The middleware writes no log for a refusal: log errors in your callbacks.

## What observers can see

This table assumes that HTTPS is secure, and that the proxy has no server private
key and no PSK. Neither observer controls the client or the server that decrypts
the request.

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
  Fetch adapter sends no outer credentials and no referrer.
- A PSK ID that never changes lets a proxy link the calls of one client.

## Protection limits

- **Size and timing:** the format adds no padding. Message sizes and timing can
  help an observer guess the operation.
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
  on a path that the proxy cannot read or change.
- **Saved messages:** to decrypt them, a thief needs both the server private key and
  the PSK.
- **Copies of a process:** two copies of one process can use the same secret values.
  So do not run two copies of a virtual machine snapshot that holds a client or a
  server. After a fork, do not continue an open request or reply in both processes.

## Technical details

### Protocol specification

The [specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
defines the exact message bytes, key records, checks, limits, and test vectors.

| Use | Method |
| --- | --- |
| Key exchange | MLKEM1024-P384: ML-KEM-1024 and ECDH P-384 |
| Key derivation and encryption | HKDF-SHA384 and AES-256-GCM |
| Root signature | `id-MLDSA87-ECDSA-P384-SHA512`: ML-DSA-87 and ECDSA P-384 (RFC 10073) |

### Native engine

Python and TypeScript call the Rust engine for all cryptography and message checks.
The engine does no network I/O: the adapters or your own HTTP code do that.

| Runtime | Binding | Cryptography |
| --- | --- | --- |
| Rust | None | [AWS-LC](https://github.com/aws/aws-lc) |
| Python | PyO3 | AWS-LC |
| Node.js | Native add-on | AWS-LC |
| Browser | WebAssembly | [RustCrypto](https://github.com/RustCrypto) |

Builds with AWS-LC still use RustCrypto for two steps: to expand the server key
seed, and to hash the key exchange. Tests check the engine with vectors from the
drafts and RFC 10073, and with a second cryptography library: see the
[test data](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#failure-and-test-data).

**Review status:** no outside reviewer has checked hpke-http, and it uses no
FIPS-validated module.

## Move from an older version

Version 6 replaces the own message format of the older versions with Oblivious HTTP
(RFC 9458) in its chunked form, and Binary HTTP (RFC 9292). It cannot talk to an older
version, and its key files and key records are new. Version 4 also has two weak points:
a proxy can replace the server key when the client fetches it, and a quantum computer
could break its key exchange.

1. [Make the keys](#make-the-keys), the root key too.
2. Run version 6 in a second process on a new path, for example `/protected6`.
   Keep the older version on its path.
3. Update the clients to version 6. Give them the new path, a new PSK, and the new
   root public key.
4. When the old path gets no more calls, stop the older version and delete its private
   key. Keep the old PSKs secret.

## Development

You need:

- A C compiler, `uv`, and Node.js 24.
- Chrome or Chromium. Set `CHROME_BIN` if it is not in a standard path.
- Rust from `rustup`, ahead of other Rust tools on your `PATH`.
- For the WASM build of zstd: a clang with the `wasm32` target, and the `llvm-ar`
  next to it. Apple clang has no `llvm-ar`, so on macOS install LLVM
  (`brew install llvm`) and use its clang:

```sh
rustup update stable
export PATH="$(dirname "$(rustup which cargo --toolchain stable)"):$PATH"
rustup target add --toolchain stable wasm32-unknown-unknown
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

### Repository layout

```text
rust/hpke-http/      protocol engine, tests, and test vectors
python/              Python API, PyO3 binding, and HTTP and WebSocket adapters
typescript/          TypeScript API, Node.js add-on, WASM binding, and Fetch and WebSocket adapters
```

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md). It
also lists the supported releases.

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
