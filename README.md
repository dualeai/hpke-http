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
  one checked block at a time.
- Use the same Rust engine from Python, TypeScript, and Rust. All three use the
  same message format and run the same checks.

| Language | Client | Server | Key tools |
| --- | --- | --- | --- |
| [Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md) | Async HTTPX and aiohttp adapters | ASGI middleware for Starlette and FastAPI | Make, sign, and check keys |
| [TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md) | Fetch function for Node.js and browsers | `Server` API for your own HTTP server | Make server key pairs |
| [Rust](https://docs.rs/hpke-http/5/hpke_http/) | `Client` API for your own HTTP client | `Server` API for your own HTTP server | Make, sign, and check keys |

Each package also has the low-level `Client` and `Server` API for your own HTTP stack.

### Supported HTTP behavior

- Methods: GET, POST, PUT, PATCH, DELETE, HEAD, and OPTIONS.
- Replies: live SSE, or any other reply (a **finite reply**), which the client
  checks in full before you read it. WebSockets, CONNECT tunnels, and other live
  reply formats are not supported.
- App fields: the path cannot hold an encoded slash (`%2F`), or a `.` or `..`
  segment. Header values use only printable ASCII and tab. Trailers are not
  supported. See the [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#data-coding-and-logical-http-checks).
- Default limits: 1 GiB per streamed request; 8 MiB per finite reply or SSE block.
  One SSE reply stops at 64 GiB. See the [limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits).
- Size: HPKE adds about 1.8 KB to a small request, and about 120 bytes to a finite
  reply. The signed server key that clients fetch is about 6.4 KB.
- Credentials and redirects: send app authorization, such as a bearer token, in the
  app headers. The adapters keep no cookies and do not follow redirects: you get the
  3xx reply.

## Install and make the first call

| Task | Install | Guide |
| --- | --- | --- |
| Try client and server on one computer | `python -m pip install 'hpke-http[httpx,fastapi]~=5.1'` | [Python demo](https://github.com/dualeai/hpke-http/blob/main/python/README.md#run-a-local-round-trip) |
| Call from Python | `python -m pip install 'hpke-http[httpx]~=5.1'`, or `[aiohttp]` | [HTTPX](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-httpx), [aiohttp](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-aiohttp) |
| Serve from Python | `python -m pip install 'hpke-http[fastapi]~=5.1'` | [ASGI app](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app) |
| Call from Node.js or a browser, or serve from Node.js | `npm install '@dualeai/hpke-http@^5.1.0'` | [First call](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#send-a-request-and-read-its-reply), [upload](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#upload-a-file-or-body-stream), [SSE](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#read-an-sse-reply), [low-level server](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#low-level-server) |
| Use your own HTTP stack in Rust | `cargo add hpke-http@5.1` | [Full call](https://docs.rs/hpke-http/5/hpke_http/#complete-transaction), [streamed upload](https://docs.rs/hpke-http/5/hpke_http/#streamed-upload), [key signing](https://docs.rs/hpke-http/5/hpke_http/signing/), [HTTP fields](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding) |

To move from version 4, read [how to move](#move-from-version-4): version 5 cannot
talk to version 4.

### Build and runtime support

| Package | Supported runtime |
| --- | --- |
| Rust | Rust 1.100 or newer, and a C compiler. On `wasm32`, there is no `signing` module. In a browser, the clock does not work: use the calls that end with `_at`, and give the time. The [build notes](https://docs.rs/hpke-http/5/hpke_http/#c-code-and-aws-lc) give the tools for `wasm32`, and tell why a client must not use the `fips` feature of `aws-lc-rs`. |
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
If the outer status is not 200, the client raises an error.

## Use the library

For a real service, you need five things:

- **Root key:** signs your server keys. Clients hold its public part.
- **Server key:** clients encrypt to it. The signed public part is the **key record**;
  the server gives it to clients.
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
`python -m pip install 'hpke-http~=5.1'`. The command needs no network. Use it for
services in all three languages, or use the
[`signing` module](https://docs.rs/hpke-http/5/hpke_http/signing/) in Rust code. Run
`root` and `sign` on an offline computer, and `server` where you keep server secrets:

```sh
python -m hpke_http.keys root root-2026
python -m hpke_http.keys server api-2026
python -m hpke_http.keys sign --root root-2026.private.pem \
    --server api-2026.public.pem --expires 2030-01-01
python -m hpke_http.keys show api-2026.record.pem --roots root-2026.public.pem
```

| File | Secret | Where it goes |
| --- | --- | --- |
| `root-2026.private.pem` | Yes | Offline, encrypted, with a second copy. Never on a server. |
| `root-2026.public.pem` | No | In each client, as part of its code. Never fetch it at run time. |
| `api-2026.private.pem` | Yes | Secret store of the server |
| `api-2026.public.pem` | No | Offline computer, for `sign`. Also in clients that pin the key. |
| `api-2026.record.pem` | No | Server, next to its private key |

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
alone does not make a new key.

### Server duties

These rules are for each server, in any language:

- **Replay store:** reserve each replay ID in one atomic step, for all workers and
  endpoints that accept the same server keys and PSKs. Only the first caller
  succeeds. Keep the ID until its deadline, even across restarts. Refuse the request
  if the store fails or gives no clear answer.
- **Whole request first:** call the app only after the whole encrypted request
  passes its checks and the HTTP body ends. Check the app's host, port, and path
  before the call. The Python middleware does all of this except the path check:
  the routes of your app decide on the path.
- **Content coding** (low-level API): the engine keeps an app `Content-Encoding`
  field and does not decode the body. Refuse a coding other than identity, or
  decode the body yourself.
- **Clear calls:** decide which routes accept calls without HPKE. Enforce HTTPS and
  the permissions of each route. The Python middleware gives your app no mark of
  HPKE, so refuse clear calls before the middleware.
- **Shared keys:** if two endpoints share keys or PSKs, add your own routing rules.
  The encryption does not cover the endpoint URL, so a request for one endpoint can
  pass the checks of the other.
- **Proxies:** do not cache outer GET and POST replies, keep their content types, and
  disable HTTP compression. For live SSE, disable buffering and set idle timeouts.
  A proxy cannot check the encrypted path, headers, or body: check them in the app.
- **Resources:** limit concurrent uploads, time, and temporary disk use. See the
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

These codes are the same in each language. A failed call gives one in `code`. TypeScript has one
error class, `HpkeError`; Python names its error types in its guide.

| `code` | Cause and check |
| --- | --- |
| `invalid_target` | The app URL is not HTTPS, or is on another origin. |
| `discovery_network` | The key GET failed. A key GET that takes too long raises `TimeoutError` with no code. In a browser, also missing [CORS headers](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#browser-cors). |
| `discovery_status` | The key GET returned a status other than 200. Check the endpoint path and the GET route. |
| `discovery_response` | The key record or its HTTP fields are not valid. Check the media type and outer compression. |
| `discovery_expired` | The lease ended before the POST started. Make a new call; do not send a saved message again. |
| `untrusted_key` | No root of the client signed the record. Run `python -m hpke_http.keys show FILE --roots root-2026.public.pem` on the installed record and on the [saved body of GET](#change-or-replace-a-key). Both pass: the client has another root. Only the saved body fails: a proxy changes or caches it. Both fail: the server has the wrong record. |
| `expired_key` | The end date of the record passed: check the client clock, then sign and install a new record. A low-level client from a record also gives it when its lease ends: make a new client from a new GET. |
| `unsupported_key_record` | The record has another record format or key type. Check that the endpoint runs the same major version. |
| `network_error` | The POST or its reply failed or timed out. The app may have run: read [retry safety](#retry-safety) before a new call. |
| `outer_status` 400 | The server gives the same 400 for a wrong PSK, key, or message, and for a broken limit, so a caller cannot learn which check failed. It writes no log. Check the PSK and its ID, that the server still accepts the key, and the limits. |
| `outer_status` 409 | The clock of the client or the server is wrong, or the replay callback did not accept the request or answered too late. |
| `outer_status` 415 | The POST lost its `Content-Type`, or a proxy added a content coding. |
| `outer_status` 421 | The host and port of the app URL differ from `expected_authority`, or without it from the `Host` header that reaches the server. Check if a proxy changes `Host`. |
| `outer_status` 500 | The app sent no valid reply. For example, the reply is over `max_body_len`, has a `Content-Encoding`, or is SSE with a status other than 200. |
| `outer_status` 503 | A callback, the server clock, or the temporary storage failed, or the middleware is closed. Log errors in your callbacks: the middleware does not. |
| `outer_content_type` | A proxy or another app answered the POST. Check the endpoint path. |
| `outer_content_encoding` | Disable HTTP compression in the proxy. |
| `inner_content_encoding` | The app request or reply has a `Content-Encoding`. Send the body without one. |
| `invalid_inner_response`, `request_too_large` | TypeScript only: Fetch cannot hold the reply, or the body is too large to send from memory. |
| `malformed_envelope`, `unsupported_version`, `unsupported_suite` | The message cannot be read, or ended before its last record. A proxy can cut a long reply: check its time limits. |
| `authentication_failed`, `invalid_credential`, `unknown_recipient_key` | The message changed on the way, or the PSK or the server key is wrong. |
| `replay_rejected`, `invalid_request_time`, `replay_decision_mismatch` | Low-level servers: the replay or time check failed. |
| `unsupported_method` | The app method is not one of the [supported methods](#supported-http-behavior). Write it in capitals. |
| `invalid_configuration` | Pass the text of a key file, not its path. The two server files must belong together. Check the PSK, its ID, and the limits. A field of the app request that is not valid also gives this code, such as a path with `%2F`. |
| `limit_exceeded` | Set compatible limits on both sides. |
| `state_consumed` | The object is closed or used, another call uses it, or the reader does not fit the reply. |
| `clock_unavailable`, `entropy_unavailable`, `crypto_failure`, `native_error` | The platform or the native module failed. |
| `initialization_failed` | TypeScript only: `initialize()` did not complete, or the native module is of another version. Check the WASM asset URL and the CSP. |

The status values are those of the Python middleware; a proxy can return its own.

## What observers can see

This table assumes that HTTPS is secure, and that the proxy has no server private
key and no PSK. Neither observer controls the client or the server that decrypts
the request.

| Data | Proxy that terminates HTTPS | Passive network observer |
| --- | --- | --- |
| App method, path, query, headers, and body | Encrypted | Encrypted |
| App reply status, headers, and body | Encrypted | Encrypted |
| Outer HTTP path, method, headers, and status | Visible | Encrypted by HTTPS |
| Key ID, PSK ID, request time, other public protocol fields, and the signed server key | Visible | Encrypted by HTTPS |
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
- **Compression:** each side compresses bodies and SSE blocks with zstd, but not
  headers. No option turns this off. If one body or block holds a secret and text
  from an attacker, its encrypted size can help the attacker guess the secret. Keep
  the two in different requests, replies, or SSE blocks.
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

## Move from version 4

Version 4 has two weak points. A proxy can replace the server key when the client
fetches it, and a quantum computer could break its key exchange. In both cases, only
the PSK protects saved requests. Version 5 fixes both weak points. It cannot talk to
version 4, and version 4 keys do not work in it.

Version 5 packages use the message format hpke-http/4 and HHKD v3 key records. These
format names are not package versions.

1. [Make the keys](#make-the-keys).
2. Run version 5 in a second process on a new path, for example `/protected5`.
   Keep version 4 on its path.
3. Update the clients to version 5. Give them the new path, a new PSK, and the
   root public key.
4. When the old path gets no more calls, stop version 4 and delete its private key.
   Keep the version 4 PSKs secret.

The [5.0.0 release notes](https://github.com/dualeai/hpke-http/releases/tag/v5.0.0)
list each API change, the new error codes, and the install rules for Node.js.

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
python/              Python API, PyO3 binding, and HTTP adapters
typescript/          TypeScript API, Node.js add-on, WASM binding, and Fetch adapter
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
