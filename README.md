# hpke-http

**Keep app requests and replies encrypted through your HTTPS proxies.**

`hpke-http` adds Hybrid Public Key Encryption (HPKE) inside HTTPS. It encrypts
the app method, path, query, headers, and body, plus the reply status, headers,
and body. A CDN or reverse proxy can route the traffic but cannot read those
fields.
The keys resist an attack by a quantum computer: each key exchange and each key
signature joins a post-quantum method with a classic one.
Use it when you control both the client and the service.

## What you get

- Send JSON, forms, files, and byte streams through one HTTPS endpoint.
- Reject altered or incomplete requests before your app runs.
- Read complete replies after all checks pass.
- Receive live server-sent events (SSE), one checked block at a time.
- Reject a copy of an earlier request.
- Fetch signed server keys, or ship the server key in the client (a **pinned key**).

| Language | Client | Server |
| --- | --- | --- |
| [Python](https://github.com/dualeai/hpke-http/blob/main/python/README.md) | HTTPX and aiohttp adapters | ASGI middleware for Starlette and FastAPI |
| [TypeScript](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md) | Fetch for Node.js and browsers | Low-level engine; supply your HTTP server |
| [Rust](https://docs.rs/hpke-http/5.0.0/hpke_http/) | Low-level engine; supply your HTTP client | Low-level engine; supply your HTTP server |

## One endpoint, private app routes

The **app URL** names the route you want to call. The **outer endpoint**
is the HTTPS URL that carries the encrypted request:

```text
App call:         GET /users/42?full=true
HTTPS transport:  POST /protected
Encrypted inside: GET /users/42?full=true, app headers, and body
```

You choose the endpoint path. `/protected` and `/v1/hpke` are examples.
Every protected app call uses POST at that endpoint, including app GET and DELETE calls.
The client gets the signed server key with GET at the same URL. Browsers can also send
OPTIONS.

The client returns the decrypted app status. For example, an app 404 arrives
inside a protected reply whose outer HTTP status is 200. Transport and
protocol errors can use ordinary HTTP error responses.

## What observers can see

This table assumes that HTTPS is secure, and that the proxy has no server private
key and no pre-shared key (PSK). Neither observer controls the client or the
service that decrypts the request.

| Data | Proxy that terminates HTTPS | Passive network observer |
| --- | --- | --- |
| App method, path, query, headers, and body | Encrypted | Encrypted |
| App reply status, headers, and body | Encrypted | Encrypted |
| Outer HTTP path, method, headers, and status | Visible | Encrypted by HTTPS |
| Public server key ID, public PSK ID, and request timestamp | Visible | Encrypted by HTTPS |
| Other public protocol fields, and the signed server key | Visible | Encrypted by HTTPS |
| HPKE record lengths and count | Visible | Inside HTTPS encryption |
| Connection IP addresses, byte volume, and timing | Visible | Visible |

DNS or TLS settings can also reveal the hostname. Browsers can add outer
`Origin`, `User-Agent`, and request-context headers. The Fetch adapter omits
outer credentials and the referrer. A stable public PSK ID can link calls.

There is no padding. Size and timing can help an observer guess an operation.
See [protection limits](#protection-limits) for compression and secret handling.

## Use the library

The [Python demo](https://github.com/dualeai/hpke-http/blob/main/python/README.md#run-a-local-round-trip)
makes its own keys. For a real service, you need five things:

- **Root key:** signs your server keys. Clients hold its public part.
- **Server key:** clients encrypt to it. The signed public part is the **key record**;
  the server gives it to clients.
- **PSK** (pre-shared key): a secret that a client and the server share. It
  authenticates the client. It needs at least 32 bytes of entropy; use 48 random
  bytes. Give each client its own PSK if you can.
- **PSK ID:** the public name of a PSK, 1 to 255 bytes. It must differ from the PSK.
- **Replay store:** remembers the ID of each request, so that the server refuses a
  copy. All server processes share it.

Never send a PSK through the proxy that HPKE must protect against. Keep the clocks
correct: the server refuses calls from a clock that is more than 30 seconds fast
or 330 seconds slow.

### Make the keys

Clients accept only a server key that the root key signed, so a proxy cannot
replace it. The command is in the Python package, also for TypeScript and Rust
services. Install it with `python -m pip install 'hpke-http~=5.0'`; it then needs
no network.
Run `root` and `sign` on an offline computer, and `server` where you store
server secrets:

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

The command writes clear text. Encrypt the root private key with your own tool,
delete the clear file, and pipe the key into `sign --root -`.
Carry only public files to the offline computer. Check that `server` and `sign`
print the same `server key` line. Use one root for each service and each
environment: clients accept all keys of their roots.
`public_key_from_private(private_key, key_id)` (`publicKeyFromPrivate` in TypeScript)
returns the public key file of a server private key file. The private key file holds
no key ID, so give the ID of this key. Another ID does not make a new key. The call
needs no root key.
See [key changes](#change-or-replace-a-key) before the end date.

### Install and make the first call

| Task | Install | Guide |
| --- | --- | --- |
| Try client and server on one computer | `python -m pip install 'hpke-http[httpx,fastapi]~=5.0'` | [Python demo](https://github.com/dualeai/hpke-http/blob/main/python/README.md#run-a-local-round-trip) |
| Call from Python | `python -m pip install 'hpke-http[httpx]~=5.0'`, or `[aiohttp]` | [HTTPX](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-httpx), [aiohttp](https://github.com/dualeai/hpke-http/blob/main/python/README.md#send-requests-with-aiohttp) |
| Serve from Python | `python -m pip install 'hpke-http[fastapi]~=5.0'` | [ASGI app](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app) |
| Call from Node.js or a browser | `npm install '@dualeai/hpke-http@^5.0.0'` | [First call](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#send-a-request-and-read-its-reply), [upload](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#upload-a-file-or-body-stream), [SSE](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#read-an-sse-reply) |
| Use your own HTTP stack in Rust | `cargo add hpke-http@5.0.0` | [Crate docs](https://docs.rs/hpke-http/5.0.0/hpke_http/) |

### Supported HTTP behavior

- Methods: GET, POST, PUT, PATCH, DELETE, HEAD, and OPTIONS.
- Replies: complete bodies (called **finite replies**) or live SSE. WebSockets,
  CONNECT tunnels, and other live reply formats are not supported.
- Default limits: 1 GiB per streamed request; 8 MiB per finite reply or SSE block.
  One SSE reply stops at 64 GiB. See the [limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits).

The adapters do not follow app redirects or manage login sessions. Send app
authorization in protected headers.

### Retry safety

The adapters do not retry protected POSTs. After a lost reply, the app may
have run. A new call creates a new replay ID, so replay checks cannot prevent
the operation from running again. Before retrying, make repeated calls for the
same operation have the same effect as one call (**idempotency**).

## Build and runtime support

| Package | Supported runtime |
| --- | --- |
| Rust | Rust 1.100 or newer, and a C compiler |
| Python | CPython 3.10–3.14; see [platform and wheel support](https://github.com/dualeai/hpke-http/blob/main/python/README.md#runtime-support) |
| TypeScript | Node.js 24 and 26 on Linux and macOS, and browsers; see [browser requirements and entry points](https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#build-and-runtime-support) |

Version 5 cannot talk to version 4. See [how to move](#move-from-version-4).
Use [published packages](https://github.com/dualeai/hpke-http/releases) or
[build this checkout](#development).

## Technical details

### Protocol specification

The [specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
defines the exact message bytes, key records, checks, limits, and test vectors.

| Use | Method |
| --- | --- |
| Key exchange | MLKEM1024-P384: ML-KEM-1024 and ECDH P-384 |
| Key derivation and encryption | HKDF-SHA384 and AES-256-GCM |
| Root signature | `id-MLDSA87-ECDSA-P384-SHA512`: ML-DSA-87 and ECDSA P-384 (RFC 10073) |

### Server duties

These rules are for each server, in any language:

- **Replay store:** reserve each request ID in one atomic step, for all workers and
  endpoints that accept the same credentials. Only the first caller succeeds. Keep
  the ID until its deadline, also across restarts. Reject the request if the store
  fails or its answer is uncertain.
- **Whole request first** (the Python wrapper does this): call the app only after the
  last record (**END**) and the end of the HTTP body (**EOF**). Check the app's host,
  port, and path before the call.
- **Clear calls:** enforce HTTPS and route permissions. Decide which routes accept
  calls without HPKE.
- **Shared keys:** the checks do not bind the endpoint URL. If two endpoints share keys
  or PSKs, add your own routing rules.
- **Proxies:** do not cache outer GET and POST replies, keep their content types, and
  disable HTTP compression. For live SSE, disable buffering and set idle timeouts.
  A proxy cannot check the encrypted path, headers, or body: check them in the app.
- **Resources:** limit concurrent uploads, time, and temporary disk use. See the
  [storage of the Python server](https://github.com/dualeai/hpke-http/blob/main/python/README.md#limits-and-payload-coding).

### Change or replace a key

Put the end date of each key record in your calendar. Clients refuse the key
from that day. Run `show` on the live record from your monitoring; it exits with
an error when clients refuse the record:

```sh
curl -fsS -o live.record https://api.example.test/protected
python -m hpke_http.keys show live.record --roots root-2026.public.pem
```

`show` prints the **lease** as `clients keep`: the time that a client uses a key before
it fetches the record again. It is one hour, or your `sign --use-for-s`.

**New date:** move the old record file away, sign the same server public key again,
and install the new record.

**New server key:** sign a key with a new ID. Finish each step on **all** workers
before the next one. The servers take the other key as `accepted_keys`:

1. Return the old record, and also accept the new key.
2. Return the new record, and also accept the old key.
3. Wait ten minutes plus the lease of the old record. If clients pin the old key, give
   them the new one now, and wait until none uses the old one.
4. Remove the old key.

**New root:**

1. Release clients that hold both root public keys. Put both in the `--roots` file
   of your monitoring.
2. When no older client is in use, sign the server key with the new root. Install
   the record on all workers.
3. Release clients that hold only the new root.

**Stolen or lost secrets, and a new PSK:**

- **Stolen server key:** install another signed key at once, do not accept the
  old one, and change the PSKs. Clients accept the old record until its end date,
  but a thief with no PSK cannot read or answer calls. Clients that hold the old
  key fail until their lease ends.
- **Stolen root key:** change the root at once. Until then, a thief can sign keys
  that your clients accept.
- **Lost key:** for a server key, install another signed key. For a root key,
  change the root before the end date of the live record.
- **Stolen PSK:** remove its ID from your PSK lookup at once. Until then, a thief can
  send calls as this client, but cannot read its calls. Then give the client a new PSK
  with a new ID.
- **Planned change of a PSK:** add the new PSK with a new ID to your PSK lookup, give
  both to the client, then remove the old ID.

### Protection limits

- **Compression:** the writer compresses body data with zstd when that makes it
  smaller. This includes each SSE block of 64 bytes or more. If one body or one
  block holds a secret and text from an attacker, its encrypted size can help the
  attacker guess the secret. Keep the two apart, or add defenses in your app. No
  option turns compression off. Headers are not compressed.
- **Clear data:** the client and the server hold clear data and secrets. Keep
  credentials, decrypted URLs, and bodies out of logs. Protect temporary upload
  storage.
- **Saved messages:** a thief with both the server private key and the PSK can
  decrypt them.
- **Copies of a process:** do not run two copies of a virtual machine snapshot that
  holds a client or a server. Do not continue an open request or reply in two
  processes after a fork. Both can use the same secret values again.

### Native engine

Rust owns the message format, HPKE, the replay ID, and the record checks. It does no
network I/O. Python and TypeScript have no cryptography of their own. Each build, the
browser build too, decodes DATA with the C zstd library, after the DATA tag passes.

| Runtime | Binding | Cryptography |
| --- | --- | --- |
| Rust | None | [AWS-LC](https://github.com/aws/aws-lc) |
| Python | PyO3 | AWS-LC |
| Node.js | Native add-on | AWS-LC |
| Browser | WebAssembly | [RustCrypto](https://github.com/RustCrypto) |

With AWS-LC, RustCrypto still expands the server key seed and makes the hash of the
key exchange. No outside reviewer has checked this library, and it uses no
FIPS-validated module.

### Repository layout

```text
rust/hpke-http/       protocol engine and executable API examples
python/              Python API, PyO3 binding, and HTTP adapters
typescript/          TypeScript API, Node add-on, WASM binding, and Fetch adapter
cicd/                coordinated release tooling
```

Generated binding APIs are private.

## Move from version 4

Version 5 has new keys and a new message format, so run both versions for a time on two
endpoint paths.

In version 4, a proxy could replace the server key during discovery. The PSK
alone then opened the saved requests. A quantum computer would give the same
result. Keep version 4 PSKs secret after the move, and use new PSKs for version 5.

1. [Make the keys](#make-the-keys). Version 4 keys do not work.
2. Run version 5 in a second process on a new path, for example `/protected5`.
   Keep version 4 on its path.
3. Update the clients to version 5. Give them the new path, the new PSK, and the
   root public key.
4. When the old path gets no more calls, stop version 4 and delete its private key.

| Version 4 | Version 5 |
| --- | --- |
| Python: `HPKEMiddleware(app, private_key, key_id, …, key_use_for_s=…)` | `HPKEMiddleware(app, private_key, key_record, …)`; the record holds the ID and the time |
| Python: `DiscoveredEndpoint(url)` | `DiscoveredEndpoint(url, trusted_roots=[root])` |
| Python: `PinnedKey(public_key, key_id)` | `PinnedKey(public_key)`; the file holds the ID |
| TypeScript: `new DiscoveredEndpoint(url)` | `new DiscoveredEndpoint(url, { trustedRoots: [root] })` |
| TypeScript: `{ kind: "pin", publicKey, keyId }` | `{ kind: "pin", publicKey }` |
| Low-level `Client(public_key, key_id, …)` | `Client(server_key, …)`, with `ServerKey.from_record(body, roots)` or `ServerKey.pinned(public_key)` |
| Low-level `Server(private_key, key_id, …)` | `Server(private_key, key_record, …)`; return the bytes of its key record for GET |
| `accepted_keys`: `(private_key, key_id)` | `(private_key, key_record)` |
| `generate_key_pair()` | `generate_key_pair(key_id)` |

All keys are PEM text and no longer raw bytes. Node.js on Windows has no
version 5 package.

## Development

You need a C compiler, `uv`, Node.js 24, Chrome or Chromium, and Rust from `rustup`.
Put this Rust ahead of any Rust tools from another package manager. The WASM build
compiles zstd with a clang that has the `wasm32` target, and takes the `llvm-ar` next
to it. Apple clang has no `llvm-ar`, so on macOS install LLVM (`brew install llvm`) and
use its clang:

```sh
rustup update stable
export PATH="$(dirname "$(rustup which cargo --toolchain stable)"):$PATH"
rustup target add --toolchain stable wasm32-unknown-unknown
export CC_wasm32_unknown_unknown="$(brew --prefix llvm)/bin/clang"  # macOS only
make install
make install-wasm-bindgen
make build
make test
```

| Target | Use |
| --- | --- |
| `build-rust`, `build-python`, `build-typescript` | Build one language |
| `test-rust`, `test-python`, `test-typescript` | Check one language |
| `package` | Write the crate to `target/package/`, and the other packages to `artifacts/` |
| `smoke-python-wheel`, `smoke-python-sdist`, `smoke-typescript` | Check a package |

Set `CHROME_BIN` if the browser is not in a standard path. The npm archive has no
Node add-on: a release publishes one npm package for each system. Local Python
targets can update `uv.lock` when dependencies change; CI uses the locked versions.

## Security

See the [security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md)
for supported releases and private reporting.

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
