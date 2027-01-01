# hpke-http for TypeScript

**Post-quantum encryption for Fetch calls in Node.js, Bun, and browsers: a proxy that
decrypts HTTPS still cannot read them.**

A CDN or reverse proxy can route your calls, but cannot read the app method, path,
query, headers, body, or reply. Each side refuses a changed message. A post-quantum
method and a classic one work together, so traffic that an attacker saves today stays
secret, even from a future quantum computer.

Use it when you control both the client and the server, can give each client a secret
pre-shared key (PSK), and can run a replay store. All server workers share this store: it
remembers each request, so that the server refuses a copy.

- Make a Fetch function with `createHpkeFetch`, and call it as you call `fetch`.
  Each call returns a standard `Response`.
- Upload a `Blob`, `FormData`, or a body stream. Read complete replies, or live
  server-sent events (SSE) as they arrive, each part checked.
- Open protected WebSockets with `createHpkeWebSocket`, a class with the shape of the
  platform's `WebSocket`.
- Serve the calls with the [Python ASGI
  middleware](https://github.com/dualeai/hpke-http/blob/main/python/README.md#protect-an-asgi-app),
  or with the [low-level `Server` API](#low-level-server) in your own HTTP server.

Go to the [first call](#send-a-request-and-read-its-reply),
[uploads](#upload-a-file-or-body-stream), [SSE](#read-an-sse-reply),
[WebSockets](#open-a-websocket), the [low-level server](#low-level-server), or
[errors](#errors).

## Install the published package

Install version 6:

```sh
npm install '@dualeai/hpke-http@^6.0.0'
```

To move from an older version, read [how to
move](https://github.com/dualeai/hpke-http/blob/main/README.md#move-from-an-older-version):
version 6 cannot talk to it.

### Runtime support

| Runtime | Import from |
| --- | --- |
| Node.js 24 and 26 on Linux (glibc or musl) and macOS, x64 and arm64 | `@dualeai/hpke-http/node` |
| Bun 1.5 on Linux (glibc) and macOS, x64 and arm64, with version 6.0.2 or later of this package | `@dualeai/hpke-http/node` |
| Browsers: Chrome 100, Edge 100, Firefox 97, Safari 15.4, or later | `@dualeai/hpke-http/browser` |

- Import from one of these two paths: the package has no root export.
- Use `import`, not `require()`: the package is an ES module only.
- To compile code that imports `/browser`, add `DOM` to `lib` in `tsconfig.json`.
- Call `initialize()` before you make keys, endpoints, clients, or servers.

Browsers use the WebAssembly (WASM) file in the package: for custom assets, see
[browser WASM setup](#browser-wasm-setup). For Node.js and Bun, your package manager also
installs a native add-on for your system, such as `@dualeai/hpke-http-linux-x64-gnu`:

- Do not install with `--omit=optional`, or the add-on is missing.
- A server bundler must keep `@dualeai/hpke-http` as an external package.
- With `node --permission`, also give `--allow-addons`.

## App URLs and the endpoint

```text
hpkeFetch("https://api.example.test/items?limit=2")
    -> POST https://api.example.test/protected
       with the app method, path, query, headers, and body encrypted inside
```

The returned `Response` holds the status, headers, and body of your app. Before the first
call, the client gets the signed server key with a GET at the endpoint URL: the **key
GET**. [App URLs and the
endpoint](https://github.com/dualeai/hpke-http/blob/main/README.md#app-urls-and-the-endpoint)
explains the terms. See also [what observers can
see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see) and
the [protection
limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits) that
your app must still handle.

## Send a request and read its reply

You need three values. [What a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#what-a-real-service-needs) explains them:

- `root`: the text of the root public key file. Ship it with your code.
- `psk`: the pre-shared key (PSK), as a `Uint8Array`. Decode hex or Base64 first.
- `pskId`: the PSK ID, as a `Uint8Array`.

In a browser app, give each user a PSK over a connection that the proxy cannot read,
never in the public bundle. Deliver the page over a connection that the proxy cannot read or
change: a proxy that delivers it can change the code and the root key.

This example uses the browser entry point. If the page and the endpoint have
different origins, set up [CORS](#browser-cors) first. In Node.js and Bun, change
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

Run this snippet inside the `try` block of the [first
call](#send-a-request-and-read-its-reply):

```ts
const form = new FormData();
form.set("file", file); // A browser File from an input element.
const uploadReply = await hpkeFetch("https://api.example.test/upload", {
  method: "POST",
  body: form,
});
```

Use `Blob`, `FormData`, or a body stream. `maxBodyLength` and `maxRequestBytes` are
[limits](#limits) that you can set:

| Runtime | Body | How it goes out |
| --- | --- | --- |
| Browser | Up to `maxBodyLength` | From memory. Works over HTTP/1.1. |
| Browser | Larger, up to `maxRequestBytes` | As a stream. Needs Fetch stream support, as in Chrome 105 or Firefox 162: without it, the call fails with `request_too_large`. Needs HTTP/2 or HTTP/3 too: [Chrome refuses request streams over HTTP/1.1](https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests). |
| Node.js, Bun | Up to `maxRequestBytes` | As a stream |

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

Run this snippet inside the `try` block of the [first
call](#send-a-request-and-read-its-reply). You supply `handleSsePart`. It gets one checked
part of the event stream at a time, and parses it under the [SSE
rules](https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation):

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

- A part is not always one event: a long event comes in many parts. So keep the bytes
  after the last blank line for the next part.
- A later read can fail after earlier parts reached your app. Only a read to the
  end proves that the reply is complete.
- Read the body to its end, or cancel it, as here. A reply that you drop stays in memory
  until an abort of its `signal` or `hpkeFetch.close()`.
- To continue after the stream ends or fails, send a new request: the package does
  not reconnect. The `EventSource` of the browser cannot send a protected call.

## Open a WebSocket

`createHpkeWebSocket` makes a class that you use as the platform's `WebSocket`. It takes
the same options as `createHpkeFetch`, so both can share one `HpkeEndpoint`. Keep the
endpoint open while a socket opens: the `finally` block of the first call closes it.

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
- The class adds no `Origin` and no cookies to the request that your app gets. If your app
  checks `Origin`, give `headers: { origin: location.origin }`. In a browser, the outer
  WebSocket can still carry both, and a proxy can read them: see [what observers can
  see](https://github.com/dualeai/hpke-http/blob/main/README.md#what-observers-can-see).
- If the app chooses none of your subprotocols, the socket still opens, with an empty
  `protocol`.
- The `error` event says what failed. If the app refuses the socket, `error.code` is
  `socket_refused`, and `error.response` is a `Response` with its reply.
- `send` takes text, an `ArrayBuffer`, or a view, but no `Blob`.
- `bufferedAmount` counts the encrypted bytes.
- The constructor and `close` throw an `HpkeError` for a wrong URL, subprotocol, code, or
  reason.

As on the platform, a lost socket gives an `error` event, and then a `close` event with
the code 1006.

`maxBodyLength` limits each received message. The class answers and sends pings itself, but
does not connect again: a server ends each socket with the code 1001 before it is one hour
old. After a lost socket, first wait a random time, and longer after each new failure (RFC
6455, section 7.2.3). `HpkeWebSocket.close()` cuts all its sockets. For the time limits,
see [timeouts](#timeouts).

## Pinned keys

To skip the key GET, give the text of the server public key file. Close both objects
when you finish, as in the first call. The `signal` sets a [time limit](#timeouts) for
this call:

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

Make the root key and sign key records with the [key
command](https://github.com/dualeai/hpke-http/blob/main/README.md#make-the-keys) of the
Python package. For tests and pinned keys, `generateKeyPair(keyId)` returns `privateKey`
and `publicKey`. The key ID is a number from 0 to 255.

## Client behavior

The Fetch function supports these [methods and replies](https://github.com/dualeai/hpke-http/blob/main/README.md#supported-http-behavior).
It uses the URL, method, headers, body, and signal of your call. It sets the
credentials, redirect, cache, and referrer options itself, so the outer request
sends no credentials and no referrer. You get an app redirect as its 3xx `Response`.

- Put bearer tokens in the app headers: they go out encrypted.
- The Fetch function removes transport fields from the request, such as `Connection`,
  `Host`, `Content-Length`, and `Accept-Encoding`. Do not set `Date`: the library writes
  it, and refuses yours. Other headers must obey the [field
  rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#method-target-and-field-rules).
- It refuses an app `Content-Encoding` other than identity.
- The returned `Response` has no URL history, redirect history, or timing. It hides
  `Set-Cookie`, and no cookie jar changes. `Headers` can join repeated fields; the
  low-level API keeps them apart.
- An abort or `hpkeFetch.close()` stops a call at each step: the key wait, the upload, the
  POST, and the live reply. If you cancel the body of a live reply, the reply stops.
  `endpoint.close()` stops only the calls and WebSockets that still need the key.
- The server can refuse an upload before its end. Then the upload stops, and you get the
  reply. If the server closes the connection before you get it, the call fails with
  `network_error`. A browser can send the whole upload before it gives you the reply.

### Keys and transport

Keep one `HpkeEndpoint` for each endpoint URL. Clients that share it also share
the server key until the key's **lease** ends (one hour by default; the key record
sets it).

The first argument of `HpkeEndpoint` is a full HTTPS URL with no query, fragment, or
credentials. For the time limits, see [timeouts](#timeouts). The table gives the other
options. The two clients are the Fetch function and the WebSocket class:

| Option | Of | Default | Meaning |
| --- | --- | --- | --- |
| `trustedRoots` or `pinnedKey` | `HpkeEndpoint` | None: give one | The root public keys, or the [server public key](#pinned-keys), as PEM text |
| `fetch` | `HpkeEndpoint` | `globalThis.fetch` | Your own function for the key GET and the POST. It must obey `signal`, and return decoded bytes, as native Fetch does. |
| `webSocket` | `HpkeEndpoint` | `globalThis.WebSocket` | Your own class for the outer WebSocket |
| `targetOrigin` | Both clients | The origin of the endpoint | The origin of the app URLs. For a gateway, pair `targetOrigin: "https://service.example.test:8443"` with `expected_authority="service.example.test:8443"` in the Python middleware. |
| `limits` | Both clients | Those of the engine | See [limits](#limits) |

For your own transport, `await endpoint.getKey(signal)` returns an `HpkeKeyLease` with
`serverKey` and `valid()`. Check `valid()` just before you start a POST.

### Timeouts

| Limit of | Set it with | Default | Error |
| --- | --- | --- | --- |
| Key GET | `getTimeoutMs` of `HpkeEndpoint` | 10 seconds | `DOMException` named `TimeoutError` |
| Whole Fetch call, with each later read of an SSE reply | `signal`, as in the [pinned key example](#pinned-keys) | Only the limits of the platform: Node.js and Bun end a call after 5 minutes with no reply data, also in an SSE reply. | The reason of your `signal`, or `network_error` for a limit of the platform |
| Opening of a WebSocket | `openTimeoutMs` of `createHpkeWebSocket` | 30 seconds, from the end of the key GET to the answer of the app | `error` event with a `DOMException` named `TimeoutError` |

`AbortSignal.timeout()` is newer than some browsers that this package supports: it needs
Chrome 103, Firefox 100, or Safari 16, and before Chrome 124 its error is an `AbortError`.
For an older browser, use an `AbortController` with `setTimeout`.

### Cleanup and retries

Call `close()` on each object that has it when you finish, also on the Fetch function and
the WebSocket class. A second call has no effect. Do not rely on garbage collection.

If a call ends during its upload, your body stream gets a cancel. A stream from an async
generator then runs its `finally` block only after its current `await` ends. If that can
take long, make a `ReadableStream` with a `cancel()` method. If the key GET fails, the call
neither reads nor cancels your stream.

`close()` clears only the copies of secrets that the library holds: clear your own secret
`Uint8Array` values after use. JavaScript cannot erase text, such as a private key file:
keep few copies of it.

The clients never retry a protected POST. See [retry
safety](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).

### Browser CORS

For calls across origins, set up cross-origin resource sharing (CORS) on the
endpoint: in your server before the HPKE code runs, or in the proxy. The
[Python example](https://github.com/dualeai/hpke-http/blob/main/python/README.md#browser-cors) does this:

- Allow GET, POST, and the preflight OPTIONS, and add the CORS headers to error
  replies too.
- Allow the request headers `Content-Type`, `Cache-Control`, and `Incremental`.
- Expose `Content-Encoding`; it is [not
  CORS-safelisted](https://fetch.spec.whatwg.org/#cors-safelisted-response-header-name).

## Browser WASM setup

If your bundler omits the WASM asset, serve `_wasm/browser/hpke_http_wasm_bg.wasm` from
the package and pass its URL to the first `initialize()` call:

```ts
import { initialize } from "@dualeai/hpke-http/browser";

await initialize(new URL("/assets/hpke_http_wasm_bg.wasm", location.origin));
```

Serve it as `application/wasm` and keep the package's JavaScript modules available. Your
Content Security Policy (CSP) must allow the JS module and any WASM download. Use
`'wasm-unsafe-eval'` in `script-src` to allow WASM without JavaScript `eval`; see the [CSP
rules](https://www.w3.org/TR/CSP3/#can-compile-wasm-bytes).

## Limits

Give the client and the server the same limits: they do not exchange them. The
[limit table](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits)
gives the defaults and the hard maxima. Pass one object to `Client` or `Server`, or as the
option `limits` to `createHpkeFetch` or `createHpkeWebSocket`:

```ts
const limits = { maxRequestBytes: 64 * 1024 * 1024, maxBodyLength: 4 * 1024 * 1024 };
```

`maxRequestBytes` limits each request body. `maxBodyLength` limits what the library holds
whole: a finite reply, an SSE event of a server, a received WebSocket message, or the request
body of `Client.protect()` and `readToEnd()`. It also sets the
[browser upload choice](#upload-a-file-or-body-stream). Both count clear bytes, before
compression.

## Low-level client

You supply `serverPublicKey` (PEM text), `send`, and `useReply`. `send` sends the
encrypted bytes in an HTTPS POST with the content type `REQUEST_MEDIA_TYPE` and the other
[fields of the POST](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding), and returns
the body of an outer 200 reply as a stream.

The example has a pinned key. With a key GET, pass its body to
`ServerKey.fromRecord(body, trustedRoots)` in place of `ServerKey.pinned`. Make a new
`Client` when the lease ends: `useForSeconds` seconds after the start of the GET.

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
For a [safe retry](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety),
call `protect` again: never send the old bytes again.

### Send an upload in parts

To send a large body or a source you can read only once:

1. Call `const { first, writer, reader } = client.begin(head)` and send `first`.
2. Pass each source chunk to `writer.push(bytes)`, and send the bytes that it returns.
3. When the source ends, send the bytes of `writer.finish()`, and end the outer HTTP
   body.

Read the reply with `reader`, also while you send: the server can refuse an upload
before its end. If you stop early, close `writer` and `reader`.

## Low-level server

First read [what a real service needs](https://github.com/dualeai/hpke-http/blob/main/README.md#what-a-real-service-needs):
it shows how to make the keys and the PSKs, and lists the server duties that your
code must do. The steps are the same for each request, small or large. This example
reads a small one: `body` is the complete body of the outer request, within your size
limit. You supply the other values and functions. `targetIsAllowed` checks the app host,
port, and path. `runApp` returns `{ status, headers, body }`, not a Fetch `Response`:
`headers` is a list of `{ name, value }` with lowercase names, and `body` is a
`Uint8Array`:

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

- **Server:** call `server.close()` after the last call. After it, `authenticate` throws
  `state_consumed`.
- **GET:** return the bytes of `server.keyRecord` as `application/octet-stream`, with
  `Cache-Control: no-store`. The record stays readable after `server.close()`.
- **PSK:** give `authenticate` `undefined` for an ID that you do not know. The client then
  gets the same refusal as for a wrong PSK.
- **Replay ID:** keep it until `retainUntil`, a Unix time in seconds, plus the largest
  clock difference between your workers and the store. If the store fails, send
  `authenticated.refuse(503)`.
- **Body size:** if `head` has no `content-length` and the clear body is not empty, give your
  app its size. The engine drops the field of a compressed body, and some clients send none.
- **Refusal:** if `reply` is `undefined`, send a plain reply with `status` and no body.
  If not, send `reply` as a protected reply.
- **Log:** write the `status` and the `code` of each `RefusalError` to your log, and also
  your own 400, 421, and 503. A proxy sees status 200 for each protected refusal, and only
  the close code for a WebSocket. Do not send the `code`.
- **Protected reply:** send status 200, the content type `RESPONSE_MEDIA_TYPE`,
  `Cache-Control: no-store, no-transform`, and `Incremental: ?1`.
- **Browsers:** set up [CORS](#browser-cors).
- **Key change:** watch the end date of the record, and follow the
  [steps](https://github.com/dualeai/hpke-http/blob/main/README.md#change-or-replace-a-key).
  The last argument of `Server` holds the other accepted keys, each with its record or
  public key:

```ts
const server = new Server(bPrivateKey, bKeyRecord, {}, [[aPrivateKey, aKeyRecord]]);
```

### Receive a large body

1. Pass each part of the HTTP body to `startReader.feed()` until it returns the start. If the
   body ends before that, call `startReader.finish()`: a short request gives it only there.
2. Call `authenticate` and `admit`, and check the target, as in the example. You can
   refuse the request now, before the end of the upload.
3. Loop over `reader.feed(rest)`, then over `reader.feed(part)` for each later part. Put
   the clear bytes in temporary storage. Your code limits the memory that it uses.
4. After the end of the HTTP body, loop over `reader.finish()`. Only then call the app
   with `head` and the stored body.

If you reply before the end of the HTTP body, send the reply first. Then read the rest and
drop it, [for a limited
time](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties).
In Node.js, you cannot read the rest after a `break`, a `return`, or an error leaves the loop
`for await (const part of request)`. So from the first part on, loop over
`request.iterator({ destroyOnReturn: false })` instead. On Bun, do not read the rest:
`Bun.serve` drops it after you return the reply, and closes the connection after its
`idleTimeout`.

### Write a reply

For a finite reply, call `right.protect(status, headers, body)`, as in the example. If
the reply is not valid, the call throws and keeps the right, so you can send another one.

For SSE:

1. Call `const { first, writer } = right.begin(200, headers)`, and send `first`. `headers`
   needs one `content-type` of `text/event-stream`, and no `content-length`.
2. Send `writer.sealEvent(event)` for each event. `event` is a `Uint8Array` with line-feed
   (LF) line endings and one blank line, at its end, such as the bytes of
   `data: hello\n\n`. Other bytes give `malformed_envelope` and close the writer.
3. Send `writer.finish()`, then end the outer HTTP body. On an early end, close `writer`.

### Serve a WebSocket

Use the WebSocket server of your choice for the outer WebSocket. Accept the subprotocol
`SOCKET_PROTOCOL`, set the message limit to `MAX_CLIENT_MESSAGE` bytes, turn compression
off, and check the outer path. All messages are binary. `outer` is the outer WebSocket.
`runSocket` is your code: it reads and writes the messages. The other names are those of
the example above:

```ts
import { RefusalError, RequestStart } from "@dualeai/hpke-http/node";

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
    runSocket(reader, writer);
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
- **End:** send `writer.end(code, reason)`. Close the outer WebSocket with 1000 when both
  sides sent a Close.
- **Fault:** if `reader.read` throws, send `writer.end(error.closeCode)` if you sent no
  Close, and close the outer WebSocket with 4400.
- **Timers:** you own the time limits, the pings, and the one-hour limit of the
  [socket rules](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket). Also end
  a socket with the code 1001 when `reader.nearLimit` or `writer.nearLimit` is `true`.

## Errors

An app 4xx or 5xx is a normal `Response`: check `ok` or `status`. The server library can
also send one: see
[refusals](https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server).
A failed call rejects with one of these:

| Error | Meaning |
| --- | --- |
| `HpkeError` | An error of the package. Its `code` is one of the [error codes](https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes), and the type `HpkeErrorCode` lists them. `statusCode` is set for `discovery_status`, `outer_status`, and `socket_refused`, and `closeCode` for `outer_closed`. |
| `RefusalError` | A kind of `HpkeError`, for low-level servers: `status` and `reply` are what you send. For a WebSocket, `closeCode` is the code of the outer WebSocket. |
| `TypeError`, `RangeError` | An argument has the wrong type, or a time limit is out of range. Native Fetch can also refuse the input with a `TypeError`. A `Request` whose body was already read gives one too: to call again, make a `clone()` before the first call. |
| The reason of your `signal` | Often `AbortError` or `TimeoutError`. See [timeouts](#timeouts). |
| `DOMException` named `TimeoutError` | The key GET reached `getTimeoutMs`, or a WebSocket reached `openTimeoutMs` |
| Each other error | An error of your body stream comes out unchanged |

## Security

Report a vulnerability privately, not in a public issue: see the
[security policy](https://github.com/dualeai/hpke-http/blob/main/SECURITY.md).

## License

The library uses the [Apache 2.0 license](https://github.com/dualeai/hpke-http/blob/main/LICENSE).
The packages also hold compiled code of other projects: see the
[third-party licenses](https://github.com/dualeai/hpke-http/blob/main/README.md#third-party-licenses).
