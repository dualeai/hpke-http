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
- Open protected WebSockets with `createHpkeWebSocket`, a class with the shape of the
  platform's `WebSocket`.
- Read complete replies after all checks pass, or live server-sent events (SSE)
  as they arrive, each part checked.
- Trust only server keys that your root key signed, or pin the server key.
- Serve the calls with the
  [Python ASGI middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app),
  or with the [low-level `Server` API](#low-level-server) in your own HTTP server.

## Install the published package

Install version 6:

```sh
npm install '@dualeai/hpke-http@^6.0.0'
```

To move from an older version, read
[how to move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-an-older-version):
version 6 cannot talk to it.

### Runtime support

| Runtime | Import from |
| --- | --- |
| Node.js 24 and 26 on Linux (glibc or musl) and macOS, x64 and arm64 | `@dualeai/hpke-http/node` |
| Browser with WebAssembly, Fetch, Web Crypto, Web Streams, and WebSocket | `@dualeai/hpke-http/browser` |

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

The returned `Response` holds the status, headers, and body of your app.
[App URLs and the endpoint](https://github.com/dualeai/hpke-http/blob/main/README.md#app-urls-and-the-endpoint)
explains the terms. See also [what observers can see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see)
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
import { HpkeEndpoint, createHpkeFetch, initialize } from "@dualeai/hpke-http/browser";

await initialize();
const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
  trustedRoots: [root],
});
const hpkeFetch = createHpkeFetch({ endpoint, psk, pskId });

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
  endpoint.close();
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
| Browser | Up to `maxBodyLength` | From memory. Works over HTTP/1.1. |
| Browser | Larger, up to `maxRequestBytes` | As a stream. Needs Fetch stream support and HTTP/2 or HTTP/3: [Chrome refuses request streams over HTTP/1.1](https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests). |
| Node.js | Up to `maxRequestBytes` | As a stream |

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
    handleSsePart(value);
  }
} finally {
  await reader.cancel().catch(() => undefined);
  reader.releaseLock();
}
```

You supply `handleSsePart`. It gets one checked part of the event stream at a time, and
parses it under the
[SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#interpreting-an-event-stream).

- A part is not always one event: a long event comes in many parts. So keep the bytes
  after the last blank line for the next part.
- A later read can fail after earlier parts reached your app. Only a read to the
  end proves that the reply is complete.
- To continue after the stream ends or fails, send a new request: the package does
  not reconnect. The browser's `EventSource` cannot use this adapter.

## Open a WebSocket

`createHpkeWebSocket` makes a class that you use as the platform's `WebSocket`. It takes
the same options as `createHpkeFetch`, so both can share one `HpkeEndpoint`:

```ts
import { HpkeErrorEvent, createHpkeWebSocket } from "@dualeai/hpke-http/browser";

const HpkeWebSocket = createHpkeWebSocket({ endpoint, psk, pskId });
const socket = new HpkeWebSocket("wss://api.example.test/live", {
  protocols: ["chat"],
  headers: { authorization: `Bearer ${token}` }, // Encrypted, also in a browser
});
socket.onopen = () => socket.send("hello");
socket.onmessage = (event) => console.log(event.data);
socket.onerror = (event) => {
  if (event instanceof HpkeErrorEvent) console.error(event.error);
};
socket.onclose = (event) => console.log(event.code, event.wasClean);
```

You can also give the class to a library that takes a WebSocket class. The differences from
the platform:

- The second argument can have `headers` next to `protocols`.
- The `error` event says what failed. If the app refuses the socket, `error.code` is
  `socket_refused`, and `error.response` is a `Response` with its reply.
- `send` takes text, an `ArrayBuffer`, or a view, but no `Blob`.
- `bufferedAmount` counts the encrypted bytes.
- The constructor and `close` throw an `HpkeError` for a wrong URL, subprotocol, code, or
  reason.
- A lost socket gives an `error` event, and then a `close` event with the code 1006.

`maxBodyLength` limits each received message. The class answers and sends pings itself, but
does not connect again: a server ends each socket with the code 1001 before it is one hour
old. `openTimeoutMs` limits the time from the end of the key GET to the answer of the app
(30 seconds by default). `HpkeWebSocket.close()` cuts all its sockets.

## Pinned keys

To skip the GET, give the text of the server public key file. Close both objects
when you finish, as in the first call:

```ts
const pinned = new HpkeEndpoint("https://api.example.test/protected", {
  pinnedKey: serverPublicKey,
});
const pinnedFetch = createHpkeFetch({ endpoint: pinned, psk, pskId });
try {
  const reply = await pinnedFetch("https://api.example.test/items", {
    signal: AbortSignal.timeout(10_000),
  });
} finally {
  pinnedFetch.close();
  pinned.close();
}
```

A pinned key has no root, no end date, and no automatic refresh: update it when the
server key changes. Give `HpkeEndpoint` either `trustedRoots` or `pinnedKey`, not both.

Make the root key and sign key records with the
[key command](https://github.com/dualeai/hpke-http/blob/main/README.md#make-the-keys)
of the Python package. For tests and pinned keys, `generateKeyPair(keyId)` returns
`privateKey` and `publicKey`. The key ID is a number from 0 to 255.

## Fetch behavior

The adapter supports these [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior).
It uses the URL, method, headers, body, and signal of your call. It sets the
credentials, redirect, cache, and referrer options itself, so the outer request
sends no credentials and no referrer. You get an app redirect as its 3xx `Response`.

- Put bearer tokens in the app headers: the adapter encrypts them.
- The adapter removes transport fields from the request, such as `Connection`,
  `Host`, `Content-Length`, and `Accept-Encoding`. Other headers must obey the
  [field rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#method-target-and-field-rules).
- The adapter refuses an app `Content-Encoding` other than identity.
- The returned `Response` has no URL history, redirect history, or timing. It hides
  `Set-Cookie`, and no cookie jar changes. `Headers` can join repeated fields; the
  low-level API keeps them apart.
- An abort or `hpkeFetch.close()` stops a call at each step: the key wait, the upload,
  the POST, and the live reply. A body cancel stops a live reply.
- The server can refuse an upload before its end. Then you get the reply, and the
  upload stops. A browser can wait for the end of the upload first.

### Keys and transport

Keep one `HpkeEndpoint` for each endpoint URL. Clients that share it also share
the server key until the key's **lease** ends (one hour by default; the key record
sets it).

- The URL of `HpkeEndpoint`: a full HTTPS URL with no query, fragment, or credentials.
- `targetOrigin`, for both clients: set it when the app origin differs from the
  endpoint origin. For a gateway, pair `targetOrigin: "https://service.example.test:8443"`
  with `expected_authority="service.example.test:8443"` in the Python middleware.
- `fetch`: your own function must obey `signal` and return decoded bytes, as native
  Fetch does.
- `webSocket`: your own class for the outer WebSocket.
- `getTimeoutMs`, for `HpkeEndpoint`: the limit of the key GET only, above 0 and at
  most 2,147,483,647, 10 seconds by default. After it, the call rejects with a
  `DOMException` named `TimeoutError`.

For your own transport, `getKey(signal)` returns a `HpkeKeyLease` with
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
- Allow the request headers `Content-Type`, `Cache-Control`, and `Incremental`.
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
object to `Client` or `Server`, or as the option `limits` to `createHpkeFetch` or
`createHpkeWebSocket`. The `Limits` type gives each field, with its default and hard maximum:

```ts
const limits = { maxRequestBytes: 64 * 1024 * 1024, maxBodyLength: 4 * 1024 * 1024 };
```

`maxRequestBytes` limits each request body. `maxBodyLength` limits finite replies,
each SSE event that a server writes, each received WebSocket message, and a request body
that the library holds whole: `Client.protect()` and `readToEnd()`. It also sets the
[browser upload choice](#upload-a-file-or-body-stream).

## Low-level client

You supply `serverPublicKey` (PEM text), `send`, and `useReply`. `send` sends the
encrypted bytes in an HTTPS POST with the content type `REQUEST_MEDIA_TYPE`, and returns
the body of an outer 200 reply as a stream. With a key GET, pass its body to
`ServerKey.fromRecord(body, trustedRoots)` in place of `ServerKey.pinned`.

```ts
import { Client, ServerKey, initialize } from "@dualeai/hpke-http/node";

await initialize();
const client = new Client(ServerKey.pinned(serverPublicKey), psk, pskId); // Reuse for many calls

const { bytes, reader } = client.protect({
  method: "POST",
  authority: "api.example.test",
  path: "/items",
  headers: [{ name: "content-type", value: "application/json" }],
}, new TextEncoder().encode('{"name":"Ada"}'));
try {
  for await (const chunk of await send(bytes)) {
    for (const part of reader.feed(chunk)) useReply(part);
  }
  for (const part of reader.finish()) useReply(part);
} finally {
  reader.close();
}
```

`useReply` gets the parts of the one reply:

- For SSE, first a part of the kind `head` with `status` and `headers`, then parts of the
  kind `sse` with `bytes` of the event stream.
- For each other reply, one part of the kind `finite` with `status`, `headers`, and
  `body`. It comes from `finish()`.

Only a loop over `finish()` that ends with no error proves that the reply is complete.
After a transport failure, call `protect` again; never send the old bytes again.

### Send a streamed request

To send a large body or a source you can read only once:

1. Call `const { first, writer, reader } = client.begin(head)` and send `first`.
2. Pass each source chunk to `writer.push(bytes)`, and send the bytes that it returns.
3. When the source ends, send the bytes of `writer.finish()`, and end the outer HTTP
   body.

Read the reply with `reader`, also while you send: the server can refuse an upload
before its end. If you stop early, close `writer` and `reader`.

## Low-level server

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#use-the-library):
it shows how to make the keys and the PSKs, and lists the server duties that your
code must do. The server has one path for each request, small or large. This example
reads a small one: `body` is the complete body of the outer request, within your size
limit. You supply the other values and functions. `targetIsAllowed` checks the app host,
port, and path. `runApp` returns `{ status, headers, body }`, not a Fetch `Response`:

```ts
import { HpkeError, RefusalError, Server, StartReader, initialize } from "@dualeai/hpke-http/node";

await initialize();
const server = new Server(serverPrivateKey, keyRecord); // PEM text; one for the service

async function handlePost(body: Uint8Array): Promise<void> {
  let request, rest;
  try {
    const startReader = new StartReader();
    const found = startReader.feed(body);
    const start = found?.start ?? startReader.finish(); // A short request ends only here.
    rest = found?.rest ?? new Uint8Array();
    const authenticated = server.authenticate(start, await findPsk(start.pskId));
    const accepted = await replayStore.reserveIfAbsent(authenticated.replayId, authenticated.retainUntil);
    request = authenticated.admit({ accepted });
  } catch (error) {
    if (!(error instanceof RefusalError)) throw error;
    return await sendRefusal(error.status, error.reply);
  }
  const { head, reader, right } = request;
  if (!targetIsAllowed(head)) return await sendReply(right.protect(421));
  let content;
  try {
    // Checks the end of the request, and refuses a clear body over maxBodyLength.
    content = reader.readToEnd(rest);
  } catch (error) {
    if (!(error instanceof HpkeError)) throw error;
    return await sendReply(right.protect(400));
  }
  const reply = await runApp(head, content);
  await sendReply(right.protect(reply.status, reply.headers, reply.body));
}
```

- **Server:** call `server.close()` when the service stops.
- **GET:** return the bytes of `server.keyRecord` as `application/octet-stream`, with
  `Cache-Control: no-store`. The record stays readable after `server.close()`.
- **PSK:** give `authenticate` `undefined` for an ID that you do not know, so that the
  client cannot learn which check failed.
- **Replay ID:** keep it until `retainUntil`, a Unix time in seconds, plus the largest
  clock difference between your workers and the store. If the store fails, send
  `authenticated.refuse(503)`.
- **Refusal:** if `reply` is `undefined`, send a plain reply with `status` and no body.
  If not, send `reply` as a protected reply.
- **Protected reply:** send status 200, the content type `RESPONSE_MEDIA_TYPE`, and
  `Cache-Control: no-store, no-transform`.
- **Browsers:** set up [CORS](#browser-cors).
- **Key change:** watch the end date of the record, and follow the [steps](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key).
  The last argument holds the other accepted keys, each with its record or public key:

```ts
const server = new Server(bPrivateKey, bKeyRecord, {}, [[aPrivateKey, aKeyRecord]]);
```

### Receive a large body

1. Pass each part of the HTTP body to `startReader.feed()` until it returns the start.
2. Call `authenticate` and `admit`, and check the target, as in the example. You can
   refuse the request now, before the end of the upload.
3. Loop over `reader.feed(rest)`, then over `reader.feed(part)` for each later part. Put
   the clear bytes in temporary storage. Your code limits the memory that it uses.
4. After the end of the HTTP body, loop over `reader.finish()`. Only then call the app
   with `head` and the stored body.

### Write a reply

For a complete reply, call `right.protect(status, headers, body)`, as in the example. If
the reply is not valid, the call throws and keeps the right, so you can send another one.

For SSE, call `const { first, writer } = right.begin(200, headers)`, and send `first`:

1. Give one `text/event-stream` `Content-Type`, and no `Content-Length`.
2. Send `writer.sealEvent(event)` for each complete event, with line-feed (LF) line
   endings.
3. Send `writer.finish()`, then end the outer HTTP body. On an early end, close `writer`.

### Serve a WebSocket

Use the WebSocket server of your choice for the outer socket. Accept the subprotocol
`SOCKET_PROTOCOL`, set the message limit to `MAX_CLIENT_MESSAGE` bytes, turn compression
off, and check the outer path. All messages are binary. `outer` is the outer socket, and
`runApp` gets the messages:

```ts
async function onFirstMessage(message: Uint8Array): Promise<void> {
  try {
    const start = RequestStart.fromMessage(message);
    const authenticated = server.authenticateSocket(start, await findPsk(start.pskId));
    const accepted = await replayStore.reserveIfAbsent(authenticated.replayId, authenticated.retainUntil);
    const socket = authenticated.admit({ accepted });
    if (!targetIsAllowed(socket.head)) {
      outer.send(socket.refuse(421));
      return outer.close(1000);
    }
    const { first, reader, writer } = socket.accept();
    outer.send(first);
    runApp(reader, writer);
  } catch (error) {
    if (!(error instanceof RefusalError)) throw error;
    if (error.reply) outer.send(error.reply);
    outer.close(error.closeCode);
  }
}
```

- **Receive:** `reader.read(message)` gives a `SocketEvent`, or `undefined` while a message
  goes on. Reply to `ping` with `writer.pong(bytes)`, to `too-long` with `writer.end(1009)`,
  and to `close` with `writer.end(code)`. Send one Close only: after your own, do not reply.
- **Send:** `writer.send(message)` gives a list of outer messages. Send them in this order.
- **End:** send `writer.end(code, reason)`. Close the outer socket with 1000 when both sides
  sent a Close.
- **Fault:** if `reader.read` throws, send `writer.end(error.closeCode)` if you sent no Close,
  and close the outer socket with 4400.
- **Timers:** you own the time limits, the pings, and the one-hour limit of the
  [socket rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket). Also end
  a socket with the code 1001 when `reader.nearLimit` or `writer.nearLimit` is `true`.

## Errors and lifecycle

An app 4xx or 5xx is a normal `Response`: check `ok` or `status`. The server library can
also send one: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).
A failed call rejects with one of these:

| Error | Meaning |
| --- | --- |
| `HpkeError` | An error of the package. Its `code` is one of the [error codes](https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes), and the type `HpkeErrorCode` lists them. `statusCode` is set for `discovery_status`, `outer_status`, and `socket_refused`, and `closeCode` for `outer_closed`. |
| `RefusalError` | A kind of `HpkeError`, for low-level servers: `status` and `reply` are what you send. For a WebSocket, `closeCode` is the code of the outer socket. |
| `TypeError` | An argument has the wrong type, or native Fetch refused the input |
| The reason of your `signal` | Often `AbortError` or `TimeoutError`. See [timeouts](#timeouts). |
| `DOMException` named `TimeoutError` | The key GET reached `getTimeoutMs`, or a WebSocket reached `openTimeoutMs` |

The [table of error codes](https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes) gives the cause and the check for each `code`.

Call `close()` on each client, server, endpoint, writer, reader, request stage, response
right, Fetch function, and WebSocket class when you finish. A second call has no effect. Do not rely on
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
