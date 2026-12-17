# hpke-http for TypeScript

Use Fetch in Node.js or a browser to send encrypted requests. Read complete
replies or live server-sent events (SSE), with checks before each body or block
reaches your code. Connect to the
[Python ASGI server](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app)
or build a server with the low-level `Server` API. This package has no web-framework
server adapter.

Start with [installation](#build-and-runtime-support) and the
[first call](#send-a-request-and-read-its-reply). Then see
[uploads](#upload-a-file-or-body-stream), [SSE](#read-an-sse-reply),
[pinned keys](#pinned-keys-and-call-deadlines), or [errors](#errors-and-lifecycle).

## App URLs and the protected endpoint

```text
hpkeFetch("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

You choose the endpoint path. It takes one POST for each app call (the **outer
request**) and a GET for the server key. The returned `Response` holds the status,
headers, and body of your app.

See [what observers can see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see)
and the [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits).

## Build and runtime support

Install the published v5 package:

```sh
npm install '@dualeai/hpke-http@^5.0.0'
```

Choose the import for your runtime:

| Runtime | Import from |
| --- | --- |
| Node.js 24 and 26 on Linux (glibc or musl) and macOS, x64 and arm64 | `@dualeai/hpke-http/node` |
| Browser with WebAssembly, Fetch, Web Crypto, and Web Streams | `@dualeai/hpke-http/browser` |

There is no root export. Call `initialize()` before creating keys, clients,
or servers, as shown below. Browsers use the WebAssembly (WASM) module in the
package. Node.js uses a native add-on: npm installs the package for your system,
such as `@dualeai/hpke-http-linux-x64-gnu`. You need no Rust or `wasm-bindgen`.

- Do not install with `--omit=optional`, or the add-on is missing.
- A server bundler must keep `@dualeai/hpke-http` as an external package.
- With `node --permission`, also give `--allow-addons`.

Version 5 cannot talk to version 4. For an existing server, read
[how to move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-version-4).
For custom assets, see [browser WASM setup](#browser-wasm-setup);
to build the package, see [Development](#development).

## Send a request and read its reply

You need three values. [Use the library](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library) explains them:

- `root`: the text of the root public key file. Ship it with your code.
- `psk`: the pre-shared key, as a `Uint8Array`. Decode hex or Base64 first.
- `pskId`: the public ID of the PSK, as a `Uint8Array`.

In a browser app, do not put the PSK in the public bundle. Give each user a PSK over a
connection that the proxy cannot read. Do not serve the page through that proxy: it
could change the code and the root key.

This example uses the browser entry point. If the page and the endpoint have
different origins, set up [CORS](#browser-cors-and-proxies) first. In Node.js, change
the import to `@dualeai/hpke-http/node`.

```ts
import { DiscoveredEndpoint, createHpkeFetch, initialize } from "@dualeai/hpke-http/browser";

await initialize();
const keySource = new DiscoveredEndpoint("https://api.example.test/protected", {
  trustedRoots: [root],
});
const hpkeFetch = createHpkeFetch({
  key: keySource,
  psk,
  pskId,
});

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

The call returns a Fetch `Response`. For a **finite reply** (a response other
than SSE), it waits for the HTTP body to end and checks the reply in full.

Put the upload and SSE snippets inside this `try` block, before the client
closes. They use the same `hpkeFetch` and config.

## Upload a file or body stream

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
| Browser | Larger | As a stream. Needs Fetch stream support and HTTP/2 or HTTP/3: [Chrome refuses request streams over HTTP/1.1](https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests). |
| Node.js | Any size | As a stream |

For a direct `ReadableStream` body in a browser or Node.js, pass
`duplex: "half"` in the request options. Extend the DOM type if its
`RequestInit` does not declare that field:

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
if (!eventReply.ok || mediaType !== "text/event-stream") {
  await eventReply.body?.cancel();
  throw new Error(`expected SSE; received status ${eventReply.status}`);
}
if (eventReply.body === null) throw new Error("missing SSE body");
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
- The package does not reconnect: send a new request. The browser's `EventSource`
  cannot use this adapter.

## Pinned keys and call deadlines

To skip the GET, give the text of the server public key file:

```ts
import { createHpkeFetch, initialize } from "@dualeai/hpke-http/browser";

await initialize();
const pinnedFetch = createHpkeFetch({
  key: { kind: "pin", publicKey: serverPublicKey },
  endpoint: "https://api.example.test/protected",
  psk,
  pskId,
});
try {
  const reply = await pinnedFetch("https://api.example.test/items", {
    signal: AbortSignal.timeout(10_000),
  });
  if (!reply.ok) throw new Error(`request failed: ${reply.status}`);
} finally {
  pinnedFetch.close();
}
```

A pinned key has no root, no end date, and no automatic refresh: update it when the
server key changes. With a pin, `createHpkeFetch` takes `endpoint` and the optional
`fetch`. Without one, `DiscoveredEndpoint` takes them.

`signal` works with both kinds of key. It covers the wait for the key, the upload, and
the reply, also the later reads of an SSE reply. Without it, the POST has no
timeout.

## Technical details

### Browser WASM setup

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

`initialize(input)` also accepts a `Request`, `Response`, byte buffer, or
compiled module. Calls share the first result. After failure, retry with a
new input; after success, later inputs do not replace the module.

### Credentials and limits

This package cannot make a root key or sign a key record: use the
[key command](https://github.com/dualeai/hpke-http/blob/main/README.md#make-the-keys). For tests and pinned keys,
`generateKeyPair(keyId)` returns `privateKey` and `publicKey`.
`publicKeyFromPrivate(privateKey, keyId)` returns the public key file of a server
private key file. The private key file holds no key ID, so give the ID of this key.
Another ID does not make a new key.

`close()` cannot clear your own text or `Uint8Array` values. Clear secret arrays after
use.

The client and the server do not agree on limits automatically: give both the same
values. The [limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits)
gives the defaults and the hard maxima. Give one object to `Client` or `Server`, or
as the option `limits` to `createHpkeFetch`:

```ts
const limits = { maxRequestBytes: 64 * 1024 * 1024, maxBodyLength: 4 * 1024 * 1024 };
```

| Setting | Applies to |
| --- | --- |
| `maxRequestBytes` | Every request body |
| `maxBodyLength` | Finite replies, each SSE block, request bodies of `Client.protect()` and `Server.preparse()`, and the [browser upload choice](#upload-a-file-or-body-stream) |
| `maxHeaderBytes` | Sum of header name and value bytes |
| `maxHeaderCount` | Header pairs |
| `maxTargetLength` | Authority plus path bytes |

### Fetch behavior

The adapter supports these [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior).
It uses the URL, method, headers, body, and signal of your call. It sets the
credentials, redirect, cache, and referrer options itself. Put bearer tokens in the
app's headers: they are protected.

#### Endpoints and key sources

Keep one `DiscoveredEndpoint` for each endpoint URL. Clients that share it also share
the server key until the key's **lease** ends: the time that a client uses a key before
a new GET, one hour by default.

- `endpoint`: a full HTTPS URL with no query, fragment, or credentials.
- `targetOrigin`, for `createHpkeFetch`: set it when the app has another origin than the endpoint. For a
  gateway, pair `targetOrigin: "https://service.example.test:8443"` with the
  Python server's `expected_authority="service.example.test:8443"`.
- `fetch`: your own function must obey `signal` and return decoded bytes, as native
  Fetch does.
- `getTimeoutMs`, for `DiscoveredEndpoint`: the limit of the key GET only, 10 seconds by default. If one caller
  aborts, the shared GET continues for other callers.

For your own transport, `getKey(signal)` returns a `DiscoveredKeyLease` with
`serverKey` and `valid()`. Check `valid()` just before you start a POST; see the
[lease rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#hhkd-v3-key-record).

The adapter never retries a protected POST. See
[retry safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

#### Browser CORS and proxies

For calls across origins, set up cross-origin resource sharing (CORS) on the endpoint,
before the HPKE handler or in the proxy. The
[Python example](https://github.com/dualeai/hpke-http/blob/main/python/README.md#browser-cors) does this:

- Allow GET, POST, and the preflight OPTIONS, also on error replies.
- Allow the request headers `Content-Type` and `Cache-Control`.
- Expose `Content-Encoding`; it is
  [not CORS-safelisted](https://fetch.spec.whatwg.org/#cors-safelisted-response-header-name).

#### Response view

The returned `Response` has no URL history, redirect history, or timing. It hides
`Set-Cookie` and `Set-Cookie2`, and no cookie jar changes. `Headers` can join repeated
fields; the low-level API keeps their order and values.

`Response.clone()` and `ReadableStream.tee()` can hold unread data in memory: read or
cancel each branch. An abort, a body cancel, or `hpkeFetch.close()` stops a live
reply.

### Low-level client transaction

Your app supplies `serverPublicKey` (PEM text) and `sendEnvelope`. With a key
record, use `ServerKey.fromRecord(body, trustedRoots)`.
The transport must use HTTPS, send a POST with the content type `REQUEST_MEDIA_TYPE`,
and read the complete HTTP response body.

```ts
import { Client, ServerKey, initialize } from "@dualeai/hpke-http/node";

await initialize();
const client = new Client(ServerKey.pinned(serverPublicKey), psk, pskId);
try {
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
} finally {
  client.close();
}
```

`openResponse` uses the transaction's **response right**: it can check one matching
reply. After a transport failure, make a new transaction; never send the old envelope
again. The sections below use three record names: START holds the method or status and
the headers, DATA holds body bytes, and END is the last record. See the
[protocol terms](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#terms-used-below).

#### Send a streamed request

To send a large body or a source you can read only once:

1. Call `const writer = client.beginStream(head)` and send `writer.start`.
2. Pass source chunks to `writer.push(bytes)`. Send each returned `record`,
   if present. Advance by `consumed` bytes and push any remaining bytes again.
3. When the source ends, call `const finished = writer.finish()`. Send all
   `finished.end` bytes; they contain any final DATA record and END.
4. End the outer HTTP body. Then [read the reply](#read-a-reply-in-chunks).

Close the writer, finished response right, and reader when you no longer need them.

#### Read a reply in chunks

To read records as they arrive, use `transaction.intoOpener()` instead of
`openResponse()`. For a streamed upload, use `finished.intoOpener()`.

1. For each network chunk, start with `offset = 0`.
2. Call the reader's `feed(chunk.subarray(offset, offset + 65536))`. The 64 KiB
   slice limits the copy into the engine.
3. Process any returned record and add `consumed` to `offset`. Repeat until
   the whole chunk is used; one chunk can hold several records.
4. After the HTTP body ends, call `finishEof()` to check END and complete the reply.

Each `sse_data` record holds one complete decrypted SSE block. The reader
holds finite DATA internally and returns the finite reply from `finishEof()`.
Close the reader if you stop early or a read fails.

### Low-level server and replay admission

First read the [server duties](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties): they are
yours here. Read the complete outer POST body, within your size limit, before this
call. You supply `resolvePsk`, `replayStore`, `enforceTargetPolicy` (check the app host,
port, and path), `dispatch` (run the app), and `sendProtectedResponse`:

```ts
import { Server, initialize } from "@dualeai/hpke-http/node";

await initialize();
const server = new Server(serverPrivateKey, keyRecord);
try {
  const preparsed = server.preparse(requestEnvelope);
  try {
    const requestPsk = await resolvePsk(preparsed.pskId);
    const authenticated = preparsed.authenticate(requestPsk);
    try {
      const accepted = await replayStore.reserveIfAbsent(
        authenticated.replayId,
        authenticated.retainUntilExclusive,
      );
      const opened = authenticated.admit({ accepted });
      try {
        enforceTargetPolicy(opened.request);
        const logicalResponse = await dispatch(opened.request);
        const responseEnvelope = opened.protectResponse(logicalResponse);
        await sendProtectedResponse(responseEnvelope);
      } finally {
        opened.close();
      }
    } finally {
      authenticated.close();
    }
  } finally {
    preparsed.close();
  }
} finally {
  server.close();
}
```

- **GET:** return the bytes of `server.keyRecord` as `application/octet-stream`.
- **Protected reply:** send status 200 and the content type `RESPONSE_MEDIA_TYPE`.
- **Replay ID:** keep it until `retainUntilExclusive`, a Unix time in seconds.
- **Key change:** follow the [steps](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key).
  The last argument holds the other accepted keys, each with its record or public key:

```ts
const server = new Server(bPrivateKey, bKeyRecord, {}, [[aPrivateKey, aKeyRecord]]);
```

#### Receive a streamed request

For a large upload, use the staged server reader:

1. Collect the public prefix until `server.streamStartLength(prefix)` returns
   the total prefix and START length. Collect that many bytes, then pass them
   to `server.preparseStream(first)`.
2. Look up the PSK using `pskId`, then call `authenticate(psk)`.
3. Atomically reserve `replayId` and call `admit({ accepted })` with the result.
4. Pass the remaining bytes to `opened.feed(bytes)`, at most 64 KiB per call.
   Use `consumed` to advance through each chunk. Store each checked `data`
   block in temporary storage.
5. After `end` and the actual end of the HTTP body, call `opened.finishEof()`.
6. Check the app's host, port, and path before calling it with `opened.head`
   and the stored body.

The returned response right can call `protectResponse` or `startResponse`.
Close each stage on failure.

#### Write a reply

Use the response right from one-shot admission or the streamed `finishEof()`.
Call its `startResponse(status, headers)` method to get `sealer`, then send `sealer.start`.

- For SSE, use status 200, one `text/event-stream` `Content-Type`, and no logical
  `Content-Length` or `Content-Encoding`. Send `sealer.sealSseBlock(block)`
  for each complete block with line-feed (LF) line endings.
- For a finite reply, call `sealer.sealFiniteBody(body)` once, even for an empty
  body. Send its result if present; an empty body gives no DATA record.

Send the END bytes from `sealer.finish()`, then end the outer HTTP body.
Close the response right and sealer on an early end.

### HTTP boundary rules

The [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#data-coding-and-logical-http-checks)
define the allowed app headers and targets.

The Fetch adapter removes these request fields, because they belong to the transport:
`Connection` and every field it names, `Content-Length`, `Expect`, `Host`,
`Keep-Alive`, proxy authentication fields, `Proxy-Connection`, `TE`, `Trailer`,
`Transfer-Encoding`, `Upgrade`, and `Accept-Encoding`.

It refuses an app `Content-Encoding` other than identity. The low-level API passes this
field on and does not decode the body; an SSE reply cannot have it.

### Errors and lifecycle

An app 4xx or 5xx is a normal `Response`: check `ok` or `status`. A failed call rejects
with one of these:

| Error | Meaning |
| --- | --- |
| `FetchTransportError` | The key GET, the POST, or the app URL is wrong. See its `code` below. |
| `ProtocolError` | A check of the engine failed. See its `code` below. |
| `StateError` (`state_consumed`) | The object is closed or already used, or `openResponse` got an SSE reply |
| `InitializationError` | The add-on or WASM file is missing or has another version, or `initialize()` did not finish |
| `TypeError` | An argument has the wrong type, or native Fetch refused the input |
| The reason of your `signal` | Often `AbortError` or `TimeoutError` |
| `Error` with no `code` | The key GET reached `getTimeoutMs` |

Codes of `FetchTransportError`. The
[Python table](https://github.com/dualeai/hpke-http/blob/main/python/README.md#troubleshooting) gives the checks for the
shared codes and for each `outer_status` of the Python server:

| `code` | Cause |
| --- | --- |
| `invalid_target` | The app URL is not HTTPS, or is on another origin |
| `discovery_network`, `discovery_status`, `discovery_response` | The key GET failed. In a browser, missing [CORS](#browser-cors-and-proxies) headers give `discovery_network`. `discovery_status` sets `statusCode`. `discovery_response` can also mean that a field of the app request is not valid, such as a path with `%2F`. |
| `discovery_expired` | The lease ended before the POST started. Make a new call. |
| `untrusted_key`, `expired_key`, `unsupported_key_record` | The client refused the key record |
| `request_too_large` | The body is too large to send from memory |
| `network_error` | The POST or its reply failed. The app may have run. |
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
garbage collection.

## Development

Set up the tools as shown in the
[repository README](https://github.com/dualeai/hpke-http/blob/main/README.md#development). Then run
`make install-deps-typescript install-wasm-bindgen test-typescript` from the repository
root. This builds the WASM module and the add-on, runs the Node.js tests, and runs the
browser tests over local HTTPS.

`make package-typescript smoke-typescript` checks the npm archive in Node.js, and in
Chrome with Vite.

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).
The packages also hold compiled code of other projects: see the
[third-party licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
