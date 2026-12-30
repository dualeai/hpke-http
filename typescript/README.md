# hpke-http for TypeScript

**Post-quantum encryption for Fetch calls in Node.js and browsers: a proxy that decrypts HTTPS still cannot read them.**

A CDN or reverse proxy can route your calls, but cannot read the app method, path,
query, headers, body, or reply. Each side refuses a changed message. Each key
exchange and each key signature uses a post-quantum method together with a classic
one. So traffic that an attacker saves today stays secret, even from a future
quantum computer. A Rust engine does all the cryptography. It runs as a native
add-on in Node.js and as WebAssembly (WASM) in browsers. You need no Rust tools.

Use it when you control both the client and the server, and can give each client a
secret pre-shared key (PSK).

- Make a Fetch function with `createHpkeFetch`, and call it as you call `fetch`.
  Each call returns a standard `Response`.
- Upload a `Blob`, `FormData`, or a body stream.
- Read complete replies after all checks pass, or live server-sent events (SSE)
  one checked block at a time.
- Trust only server keys that your root key signed, or pin the server key.
- Serve the calls with the
  [Python ASGI middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app),
  or with the [low-level `Server` API](#low-level-server) in your own HTTP server.

## Install the published package

Install version 5:

```sh
npm install '@dualeai/hpke-http@^5.1.0'
```

To move from version 4, read
[how to move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-version-4):
version 5 cannot talk to version 4.

### Runtime support

| Runtime | Import from |
| --- | --- |
| Node.js 24 and 26 on Linux (glibc or musl) and macOS, x64 and arm64 | `@dualeai/hpke-http/node` |
| Browser with WebAssembly, Fetch, Web Crypto, and Web Streams | `@dualeai/hpke-http/browser` |

- Import from one of these two paths: the package has no root export.
- Use `import`, not `require()`: the package is an ES module only.
- In `tsconfig.json`, add `DOM` to `lib`, or set `skipLibCheck`.
- Call `initialize()` before you make keys, clients, or servers.

Browsers use the WASM file in the package: for custom assets, see
[browser WASM setup](#browser-wasm-setup). In Node.js, npm also installs a native
add-on for your system, such as `@dualeai/hpke-http-linux-x64-gnu`. For Node.js:

- Do not install with `--omit=optional`, or the add-on is missing.
- A server bundler must keep `@dualeai/hpke-http` as an external package.
- With `node --permission`, also give `--allow-addons`.

## App URLs and the endpoint

```text
hpkeFetch("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

The **app URL** is the URL that your code calls, the same as without HPKE. The
**endpoint** is the one HTTPS URL that carries all encrypted calls. You choose its
path. It takes one POST for each app call (the **outer request**) and a GET for the
server key. The returned `Response` holds the status, headers, and body of your app.

See [what observers can see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see),
and the [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits)
that your app must still handle.

## Send a request and read its reply

You need three values. [Use the library](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library) explains them:

- `root`: the text of the root public key file. Ship it with your code.
- `psk`: the pre-shared key (PSK), as a `Uint8Array`. Decode hex or Base64 first.
- `pskId`: the PSK ID, as a `Uint8Array`.

In a browser app, give each user a PSK over a connection that the proxy cannot read,
never in the public bundle. Deliver the page on a path that the proxy cannot read or
change: a proxy that delivers it can change the code and the root key.

This example uses the browser entry point. If the page and the endpoint have
different origins, set up [CORS](#browser-cors) first. In Node.js, change
the import to `@dualeai/hpke-http/node`.

```ts
import { DiscoveredEndpoint, createHpkeFetch, initialize } from "@dualeai/hpke-http/browser";

await initialize();
const keySource = new DiscoveredEndpoint("https://api.example.test/protected", {
  trustedRoots: [root],
});
const hpkeFetch = createHpkeFetch({ key: keySource, psk, pskId });

try {
  const reply = await hpkeFetch("https://api.example.test/items", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ name: "Ada" }),
  });
  if (!reply.ok) throw new Error(`request failed: ${reply.status}`);
  const item = await reply.json();
} finally {
  hpkeFetch.close();
  keySource.close();
}
```

For a **finite reply** (any reply that is not SSE), the call waits for the end of the
HTTP body and checks the reply in full.

## Upload a file or body stream

Run this snippet and the SSE snippet inside the `try` block of the
[first call](#send-a-request-and-read-its-reply):

```ts
const form = new FormData();
form.set("file", file); // A browser File from an input element.
const uploadReply = await hpkeFetch("https://api.example.test/upload", {
  method: "POST",
  body: form,
});
```

Use `Blob`, `FormData`, or a body stream. The adapter reads the source once.

| Runtime | Body | How the adapter sends it |
| --- | --- | --- |
| Browser | Up to `maxBodyLength` (8 MiB by default) | From memory. Works over HTTP/1.1. |
| Browser | Larger, up to `maxRequestBytes` (1 GiB by default) | As a stream. Needs Fetch stream support and HTTP/2 or HTTP/3: [Chrome refuses request streams over HTTP/1.1](https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests). |
| Node.js | Up to `maxRequestBytes` (1 GiB by default) | As a stream |

For a `ReadableStream` body, pass `duplex: "half"`. If your DOM `RequestInit` type
does not declare that field, extend it:

```ts
const uploadOptions: RequestInit & { duplex: "half" } = {
  method: "POST",
  body: file.stream(),
  duplex: "half",
};
const streamedReply = await hpkeFetch("https://api.example.test/upload", uploadOptions);
```

## Read an SSE reply

```ts
const eventReply = await hpkeFetch("https://api.example.test/events");
const mediaType = eventReply.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase();
if (!eventReply.ok || mediaType !== "text/event-stream" || eventReply.body === null) {
  await eventReply.body?.cancel();
  throw new Error(`expected SSE; received status ${eventReply.status}`);
}
const reader = eventReply.body.getReader();
try {
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    handleSseBlock(value);
  }
} finally {
  await reader.cancel().catch(() => undefined);
  reader.releaseLock();
}
```

You supply `handleSseBlock`. It gets one checked block of bytes at a time, and parses it
under the
[SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#interpreting-an-event-stream).

- A later read can fail after earlier blocks reached your app. Only a read to the
  end proves that the reply is complete.
- To continue after the stream ends or fails, send a new request: the package does
  not reconnect. The browser's `EventSource` cannot use this adapter.

## Pinned keys

To skip the GET, give the text of the server public key file. Call
`pinnedFetch.close()` when you finish, as in the first call:

```ts
const pinnedFetch = createHpkeFetch({
  key: { kind: "pin", publicKey: serverPublicKey },
  endpoint: "https://api.example.test/protected",
  psk,
  pskId,
});
const reply = await pinnedFetch("https://api.example.test/items", {
  signal: AbortSignal.timeout(10_000),
});
```

A pinned key has no root, no end date, and no automatic refresh: update it when the
server key changes. With a pin, `createHpkeFetch` takes `endpoint` and the optional
`fetch`. Without one, `DiscoveredEndpoint` takes them.

Make the root key and sign key records with the
[key command](https://github.com/dualeai/hpke-http/blob/main/README.md#make-the-keys)
of the Python package. For tests and pinned keys, `generateKeyPair(keyId)` returns
`privateKey` and `publicKey`. To make a lost public key file again, call
`publicKeyFromPrivate(privateKey, keyId)` with the ID of that key. For a key change,
make a new pair: a new ID alone does not make a new key.

## Fetch behavior

The adapter supports these [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior).
It uses the URL, method, headers, body, and signal of your call. It sets the
credentials, redirect, cache, and referrer options itself, so the outer request
sends no credentials and no referrer. You get an app redirect as its 3xx `Response`.

- Put bearer tokens in the app headers: the adapter encrypts them.
- The adapter removes transport fields from the request, such as `Connection`,
  `Host`, `Content-Length`, and `Accept-Encoding`. Other headers must obey the
  [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#data-coding-and-logical-http-checks).
- The adapter refuses an app `Content-Encoding` other than identity.
- The returned `Response` has no URL history, redirect history, or timing. It hides
  `Set-Cookie`, and no cookie jar changes. `Headers` can join repeated fields; the
  low-level API keeps them apart.
- An abort, a body cancel, or `hpkeFetch.close()` stops a live reply.

### Keys and transport

Keep one `DiscoveredEndpoint` for each endpoint URL. Clients that share it also share
the server key until the key's **lease** ends (one hour by default; the key record
sets it).

- `endpoint`: a full HTTPS URL with no query, fragment, or credentials.
- `targetOrigin`, for `createHpkeFetch`: set it when the app origin differs from the
  endpoint origin. For a gateway, pair `targetOrigin: "https://service.example.test:8443"`
  with `expected_authority="service.example.test:8443"` in the Python middleware.
- `fetch`: your own function must obey `signal` and return decoded bytes, as native
  Fetch does.
- `getTimeoutMs`, for `DiscoveredEndpoint`: the limit of the key GET only, 10 seconds
  by default.

For your own transport, `getKey(signal)` returns a `DiscoveredKeyLease` with
`serverKey` and `valid()`. Check `valid()` just before you start a POST.

### Timeouts

Pass a `signal` to set a deadline, as in the [pinned key example](#pinned-keys). It
works with both kinds of key. It covers the wait for the key, the upload, the reply,
and each later read of an SSE reply. Without it, the POST has no timeout.

The adapter never retries a protected POST. See
[retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

### Browser CORS

For calls across origins, set up cross-origin resource sharing (CORS) on the
endpoint: in your server before the HPKE code runs, or in the proxy. The
[Python example](https://github.com/dualeai/hpke-http/blob/main/python/README.md#browser-cors) does this:

- Allow GET, POST, and the preflight OPTIONS, and add the CORS headers to error
  replies too.
- Allow the request headers `Content-Type` and `Cache-Control`.
- Expose `Content-Encoding`; it is
  [not CORS-safelisted](https://fetch.spec.whatwg.org/#cors-safelisted-response-header-name).

## Browser WASM setup

If your bundler omits the WASM asset, serve
`_wasm/browser/hpke_http_wasm_bg.wasm` from the package and pass its URL to
the first `initialize()` call:

```ts
import { initialize } from "@dualeai/hpke-http/browser";

await initialize(new URL("/assets/hpke_http_wasm_bg.wasm", location.origin));
```

Serve it as `application/wasm` and keep the package's JavaScript modules available.
Your Content Security Policy (CSP) must allow the JS module and any WASM download.
Use `'wasm-unsafe-eval'` in `script-src` to allow WASM without JavaScript
`eval`; see the
[CSP rules](https://www.w3.org/TR/CSP3/#can-compile-wasm-bytes).

## Limits

Give the client and the server the same limits: they do not exchange them. Pass one
object to `Client` or `Server`, or as the option `limits` to `createHpkeFetch`. The
`Limits` type gives each field, with its default and hard maximum:

```ts
const limits = { maxRequestBytes: 64 * 1024 * 1024, maxBodyLength: 4 * 1024 * 1024 };
```

`maxRequestBytes` limits each request body. `maxBodyLength` limits finite replies,
each SSE block, and a request body that the library holds whole: `Client.protect()`
and `readToEnd()`. It also sets the
[browser upload choice](#upload-a-file-or-body-stream).

## Low-level client

You supply `serverPublicKey` (PEM text) and `sendEnvelope`. `sendEnvelope` sends
the encrypted request bytes (the `envelope`) in an HTTPS POST with the content type
`REQUEST_MEDIA_TYPE`, and returns the complete reply body. With a key GET, pass its
body to `ServerKey.fromRecord(body, trustedRoots)` in place of `ServerKey.pinned`.

```ts
import { Client, ServerKey, initialize } from "@dualeai/hpke-http/node";

await initialize();
const client = new Client(ServerKey.pinned(serverPublicKey), psk, pskId); // Reuse for many calls

const transaction = client.protect({
  method: "POST",
  authority: "api.example.test",
  path: "/items",
  headers: [{ name: "content-type", value: "application/json" }],
  body: new TextEncoder().encode('{"name":"Ada"}'),
});
try {
  const responseEnvelope = await sendEnvelope(transaction.envelope);
  const response = transaction.openResponse(responseEnvelope);
  console.log(response.status);
} finally {
  transaction.close();
}
```

`openResponse` uses the transaction's **response right**: an object that can open the
one reply to this request. After a transport failure, make a new transaction; never
send the old envelope again. The [protocol](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
defines the records START, DATA, and END.

### Send a streamed request

To send a large body or a source you can read only once:

1. Call `const writer = client.beginStream(head)` and send `writer.start`.
2. Pass each source chunk to `writer.push(bytes)`. Send the returned `record`, if
   present. It returns `consumed`: push the rest of the chunk again.
3. When the source ends, call `const finished = writer.finish()`. Send all
   `finished.end` bytes; they contain any final DATA record and END.
4. End the outer HTTP body. Then [read the reply](#read-a-reply-in-chunks).

### Read a reply in chunks

To read records as they arrive, use `transaction.intoOpener()` instead of
`openResponse()`. For a streamed upload, use `finished.intoOpener()`.

1. Pass each network chunk to the reader's `feed()`, at most 64 KiB per call: in a
   browser, each call copies its input. Process any returned record. Then pass the
   rest of the chunk, after `consumed` bytes, again. One chunk can hold several records.
2. After the HTTP body ends, call `finishEof()`. It checks END, and returns the
   finite reply if there is one.

Each `sse_data` record holds one complete SSE block. Close the reader if you stop
early or a read fails.

## Low-level server

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library):
it shows how to make the keys and the PSKs, and lists the server duties that your
code must do. The server has one path for each request, small or large. This example
reads a small one: `body` is the complete body of the outer request, within your size
limit. You supply the other values and functions. `enforceTargetPolicy` checks the app
host, port, and path. `dispatch` runs the app and returns `{ status, headers, body }`,
not a Fetch `Response`:

```ts
import { Server, initialize } from "@dualeai/hpke-http/node";

await initialize();
const server = new Server(serverPrivateKey, keyRecord); // PEM text; one for the service
let preparsed, authenticated, opened, right;
try {
  const start = server.streamStartLength(body);
  if (start === undefined || start > body.byteLength) throw new Error("cut request");
  preparsed = server.preparseStream(body.subarray(0, start));
  authenticated = preparsed.authenticate(await resolvePsk(preparsed.pskId));
  const accepted = await replayStore.reserveIfAbsent(
    authenticated.replayId,
    authenticated.retainUntilExclusive,
  );
  opened = authenticated.admit({ accepted });
  enforceTargetPolicy(opened.head);
  // Checks the end of the request, and refuses a clear body over maxBodyLength.
  const request = opened.readToEnd(body.subarray(start));
  right = request.right;
  const appResponse = await dispatch(opened.head, request.body);
  await sendProtectedResponse(right.protectResponse(appResponse));
} finally {
  // close() has no effect on an object that is already closed or used.
  right?.close();
  opened?.close();
  authenticated?.close();
  preparsed?.close();
}
```

- **Server:** call `server.close()` when the service stops.
- **GET:** return the bytes of `server.keyRecord` as `application/octet-stream`, with
  `Cache-Control: no-store`. The record stays readable after `server.close()`.
- **Protected reply:** send status 200, the content type `RESPONSE_MEDIA_TYPE`, and
  `Cache-Control: no-store, no-transform`.
- **Replay ID:** keep it until `retainUntilExclusive`, a Unix time in seconds.
- **Browsers:** set up [CORS](#browser-cors).
- **Key change:** watch the end date of the record, and follow the [steps](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key).
  The last argument holds the other accepted keys, each with its record or public key:

```ts
const server = new Server(bPrivateKey, bKeyRecord, {}, [[aPrivateKey, aKeyRecord]]);
```

### Receive a large body

1. Call `server.streamStartLength(bytes)` until it returns a length, then collect at
   least that many bytes. Pass exactly that many to `server.preparseStream()`.
2. Call `authenticate` and `admit` as in the example.
3. Pass the other bytes to `opened.feed()`. It returns `consumed`: pass the rest of
   the chunk again. Store each checked `data` block in temporary storage. Your code
   limits the memory that it uses.
4. After the `end` record and the end of the HTTP body, call `opened.finishEof()`. It
   returns the response right, an object that can encrypt the one reply.
5. Check the app's host, port, and path. Then call the app with `opened.head` and
   the stored body.

### Write a reply

For a complete reply, call `protectResponse` of the response right, as in the example.
For SSE, or to send a finite reply in parts, call `startResponse(status, headers)` to
get `sealer`, then send `sealer.start`.

- For SSE, use status 200, one `text/event-stream` `Content-Type`, and no app
  `Content-Length` or `Content-Encoding`. Send `sealer.sealSseBlock(block)`
  for each complete block with line-feed (LF) line endings.
- For a finite reply, call `sealer.sealFiniteBody(body)` once, even for an empty
  body. Send its result if present; an empty body gives no DATA record.

Send the END bytes from `sealer.finish()`, then end the outer HTTP body.
Close the response right and sealer on an early end.

## Errors and lifecycle

An app 4xx or 5xx is a normal `Response`: check `ok` or `status`. A failed call rejects
with one of these:

| Error | Meaning |
| --- | --- |
| `FetchTransportError` | The key GET, the POST, or the app URL is wrong. See its `code` below. |
| `ProtocolError` | A check of the engine failed. See its `code` below. |
| `StateError` (`state_consumed`) | The object is closed or already used, or `openResponse` got an SSE reply |
| `InitializationError` | The add-on or WASM file is missing or has another version, or `initialize()` did not finish |
| `TypeError` | An argument has the wrong type, or native Fetch refused the input |
| The reason of your `signal` | Often `AbortError` or `TimeoutError`. See [timeouts](#timeouts). |
| `Error` with no `code` | The key GET reached `getTimeoutMs` |

The [Python table](https://github.com/dualeai/hpke-http/blob/main/python/README.md#troubleshooting)
gives the checks for the shared codes and for each `outer_status` of the Python
middleware. Codes of `FetchTransportError`:

| `code` | Cause |
| --- | --- |
| `invalid_target` | The app URL is not HTTPS, or is on another origin |
| `discovery_network`, `discovery_status`, `discovery_response` | The key GET failed. In a browser, missing [CORS](#browser-cors) headers give `discovery_network`. `discovery_status` sets `statusCode`. `discovery_response` can also mean that a field of the app request is not valid, such as a path with `%2F`. |
| `discovery_expired` | The lease ended before the POST started. Make a new call. |
| `untrusted_key`, `expired_key`, `unsupported_key_record` | The client refused the key record |
| `request_too_large` | The body is too large to send from memory |
| `network_error` | The POST or its reply failed. The app may have run: read [retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety) before a new call. |
| `outer_status`, `outer_content_type`, `outer_content_encoding` | The endpoint or a proxy did not send a protected reply. The message gives the status. |
| `inner_content_encoding`, `invalid_inner_response` | The app request or reply has a content coding, or the reply is not a valid Fetch response |

Codes of `ProtocolError`:

| `code` | Cause |
| --- | --- |
| `invalid_configuration` | A key, PSK, PSK ID, limit, or message field is not valid |
| `limit_exceeded` | A request or reply is over a limit |
| `malformed_envelope`, `unsupported_version`, `unsupported_suite` | The message cannot be read |
| `unsupported_method` | The method is not supported. Write it in capitals: Fetch does not change `patch`. |
| `untrusted_key`, `expired_key`, `unsupported_key_record` | `ServerKey.fromRecord` refused the record. `protect` and `beginStream` also give `expired_key` when the lease ends: get a new record and make a new `Client`. |
| `unknown_recipient_key`, `invalid_credential`, `authentication_failed` | The key, the PSK, or the message is wrong |
| `replay_rejected`, `invalid_request_time`, `replay_decision_mismatch`, `clock_unavailable` | The replay or time check failed |
| `entropy_unavailable`, `crypto_failure`, `native_error` | The platform or the native module failed |

Call `close()` on each client, server, endpoint, writer, reader, request stage, response
right, and `HpkeFetch` when you finish. A second call has no effect. Do not rely on
garbage collection. `close()` releases only the secret copies that the library
holds, so clear your secret `Uint8Array` values after use. JavaScript cannot erase
text, such as a private key file: keep few copies of it.

## Development

Set up the tools as in the
[repository README](https://github.com/dualeai/hpke-http/blob/main/README.md#development),
then run `make install-deps-typescript install-wasm-bindgen test-typescript` from the
repository root.

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md). It
also lists the supported releases.

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).
The packages also hold compiled code of other projects: see the
[third-party licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
