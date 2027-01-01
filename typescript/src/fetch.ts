import { Client, HpkeError, ServerKey, checkTrustedRoots, checkedBytes, maximumBodyLength, normalizeLimits, ownedBytes, requireFacts, stateError } from "./index.js";
import type { Header, Limits, Method, RequestHead, Response, ResponsePart, ResponseReader } from "./index.js";

// Copies of the engine, because `createHpkeFetch` works before `initialize()`. The browser test calls the Python server,
// so it fails if a copy is wrong. The same is true for `SOCKET_PROTOCOL` in websocket.ts.

/** Media type of the outer POST. */
export const REQUEST_MEDIA_TYPE = "message/vnd.dualeai.hpke-http-req";

/** Media type of the outer reply. */
export const RESPONSE_MEDIA_TYPE = "message/vnd.dualeai.hpke-http-res";

const MAX_BUFFER_CHUNK = 64 * 1024;
const KEY_MEDIA_TYPE = "application/octet-stream";
const BODY_TOO_LARGE = "the body is over maxBodyLength, and this runtime cannot send it as a stream";

const FETCH_HIDDEN_RESPONSE_HEADERS = new Set(["set-cookie", "set-cookie2"]);

const BODYLESS_RESPONSE_STATUSES = new Set([204, 205, 304]);

/** The type of your own Fetch function for the key GET and the POST. `globalThis.fetch` has this type too. */
// Not `typeof globalThis.fetch`: the types of Bun add `preconnect` to it, so a function of the app would not compile.
export type FetchTransport = (input: URL, init: RequestInit) => Promise<globalThis.Response>;

/** The type of your own class for the outer WebSocket. */
export type WebSocketTransport = new (url: string, protocols: string) => WebSocket;

/** One checked server key and its lease, which the key record sets. The lease starts before the key GET. */
export interface HpkeKeyLease {
  /** The checked server key. */
  readonly serverKey: ServerKey;
  /** Whether the lease has time left and the key has not reached its end date at this call. */
  valid(): boolean;
}

class KeyLease implements HpkeKeyLease {
  public readonly serverKey: ServerKey;
  readonly #startedMonotonic: number;
  readonly #startedWall: number;
  #expired = false;

  public constructor(serverKey: ServerKey, startedMonotonic: number, startedWall: number) {
    this.serverKey = serverKey;
    this.#startedMonotonic = startedMonotonic;
    this.#startedWall = startedWall;
  }

  /** Two clocks, so that a clock change cannot make the lease longer. An ended lease stays ended. */
  public valid(): boolean {
    const { useForSeconds, expiresAt } = this.serverKey;
    // A pinned key has no record, so its lease does not end.
    if (useForSeconds === undefined || expiresAt === undefined) { return true; }
    const useForMs = useForSeconds * 1000;
    const wall = Date.now();
    this.#expired ||= performance.now() - this.#startedMonotonic >= useForMs
      || wall - this.#startedWall >= useForMs
      || wall >= expiresAt * 1000;
    return !this.#expired;
  }
}

/** Options of one endpoint for each key source. */
interface HpkeEndpointTransportOptions {
  /** Function for the key GET and the POST. It must obey `signal`. The default is `globalThis.fetch`. */
  readonly fetch?: FetchTransport;
  /** Class of the outer WebSocket. The default is `globalThis.WebSocket`. */
  readonly webSocket?: WebSocketTransport;
  /**
   * Time limit of one key GET in milliseconds, above 0 and at most 2,147,483,647.
   * The default is 10,000. After this time the call rejects with a `DOMException`
   * named `TimeoutError`.
   */
  readonly getTimeoutMs?: number;
}

/** Options of an endpoint that gets its server key with a key GET. */
interface HpkeEndpointRootOptions extends HpkeEndpointTransportOptions {
  /**
   * Root public keys of the service as PEM text, written in the client code.
   * The client gets the server key from the endpoint, and uses it only if one of them signed it.
   */
  readonly trustedRoots: readonly string[];
  readonly pinnedKey?: never;
}

/** Options of an endpoint with a pinned server key. */
interface HpkeEndpointPinnedOptions extends HpkeEndpointTransportOptions {
  /**
   * The public key file of the server as PEM text. Then there is no key GET, no signature check, and no end date.
   * This needs `initialize()` first.
   */
  readonly pinnedKey: string;
  readonly trustedRoots?: never;
}

/** Options of one endpoint. Give `trustedRoots` or `pinnedKey`, not both. */
export type HpkeEndpointOptions = HpkeEndpointRootOptions | HpkeEndpointPinnedOptions;

/**
 * One HTTPS endpoint, its server key, and the Fetch function and WebSocket class that reach it.
 *
 * Keep one object for each endpoint URL and share it between clients. Close it
 * when no client uses it.
 */
export class HpkeEndpoint {
  private readonly endpointUrl: URL;
  /** Fetch function for the key GET and the POST. */
  public readonly transport: FetchTransport;
  /** Class of the outer WebSocket. */
  public readonly webSocket: WebSocketTransport;
  private readonly getTimeoutMs: number;
  private readonly trustedRoots: readonly string[];
  private key: KeyLease | undefined;
  private pending: Promise<KeyLease> | undefined;
  private controller: AbortController | undefined;
  private closed = false;

  /**
   * @param endpoint - Full HTTPS URL with no query, fragment, or credentials.
   * @throws `HpkeError` with `invalid_target` for a wrong URL, `network_error` if
   * there is no Fetch function, or `invalid_configuration` for a wrong pinned key.
   * A wrong root list, or both or neither of `trustedRoots` and `pinnedKey`,
   * throws `TypeError`. A `getTimeoutMs` that is not above 0 and at most
   * 2,147,483,647 throws `RangeError`.
   */
  public constructor(endpoint: string, options: HpkeEndpointOptions) {
    this.endpointUrl = parseKeyEndpoint(endpoint);
    // JavaScript callers can leave the options out, or give both keys.
    const { trustedRoots, pinnedKey } = (options as { trustedRoots?: readonly string[]; pinnedKey?: string } | undefined) ?? {};
    if ((trustedRoots === undefined) === (pinnedKey === undefined)) {
      throw new TypeError("give one of trustedRoots and pinnedKey");
    }
    if (pinnedKey === undefined) {
      const roots: unknown = trustedRoots;
      if (!Array.isArray(roots) || roots.length === 0 || !roots.every((root) => typeof root === "string")) {
        throw new TypeError("trustedRoots must be a list of root public keys as PEM text");
      }
      this.trustedRoots = [...(roots as string[])];
    } else {
      this.trustedRoots = [];
      this.key = new KeyLease(ServerKey.pinned(pinnedKey), 0, 0);
    }
    this.transport = options.fetch ?? globalThis.fetch;
    if (typeof this.transport !== "function") {
      throw new HpkeError("network_error", "native Fetch is unavailable; provide options.fetch");
    }
    this.webSocket = options.webSocket ?? globalThis.WebSocket;
    this.getTimeoutMs = options.getTimeoutMs ?? 10_000;
    // setTimeout runs at once for a delay above 2^31 - 1 ms (HTML, timer initialization steps).
    if (!Number.isFinite(this.getTimeoutMs) || this.getTimeoutMs <= 0 || this.getTimeoutMs > 2_147_483_647) {
      throw new RangeError("getTimeoutMs must be above 0 and at most 2,147,483,647");
    }
  }

  /** Return a copy of the full HTTPS endpoint URL. */
  public get endpoint(): URL { return new URL(this.endpointUrl.href); }

  /**
   * Return the server key with its lease. Callers that need it at the same time share one key GET.
   *
   * Aborting `signal` stops this caller's wait. Other callers can still use
   * the GET. The lease can end before this caller starts a POST.
   *
   * A failed GET rejects with `HpkeError`, and a timeout with a `DOMException`
   * named `TimeoutError`. An invalid root key rejects with `HpkeError`
   * (`invalid_configuration`) before the GET. A closed endpoint rejects with
   * `HpkeError` (`state_consumed`). A pinned key needs no GET: its lease does not end.
   */
  public async getKey(signal: AbortSignal): Promise<HpkeKeyLease> {
    if (this.closed) { throw stateError(); }
    signal.throwIfAborted();
    if (this.key !== undefined && this.key.valid()) { return this.key; }
    if (this.pending === undefined) {
      checkTrustedRoots(this.trustedRoots);
      const controller = new AbortController();
      this.controller = controller;
      const startedMonotonic = performance.now();
      const startedWall = Date.now();
      const timeout = setTimeout(() => controller.abort(new DOMException("key GET timed out", "TimeoutError")), this.getTimeoutMs);
      this.pending = fetchKey(this.transport, this.endpointUrl, this.trustedRoots, controller.signal).then((serverKey): KeyLease => {
        if (this.closed) { throw stateError(); }
        const key = new KeyLease(serverKey, startedMonotonic, startedWall);
        if (!key.valid()) {
          throw new HpkeError("discovery_response", "the lease of the server key ended during the key GET");
        }
        this.key = key;
        return key;
      }).finally(() => {
        clearTimeout(timeout);
        this.pending = undefined;
        this.controller = undefined;
      });
      void this.pending.catch(() => undefined);
    }
    return await waitForCaller(this.pending, signal);
  }

  /**
   * Stop new key lookups, clear the stored key, and abort a pending GET.
   *
   * Calls and sockets of its clients that still need the key then fail with
   * `state_consumed`, for a pinned key too. The others go on. A second call has no
   * effect. Close the clients of this endpoint too.
   */
  public close(): void {
    if (this.closed) { return; }
    this.closed = true;
    this.key = undefined;
    this.controller?.abort(stateError());
  }
}

/** Wait for `pending`, but not longer than the caller. */
function waitForCaller<T>(pending: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(signal.reason);
    if (signal.aborted) { onAbort(); }
    signal.addEventListener("abort", onAbort, { once: true });
    void pending.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
  });
}

/** One signal for a whole call. */
interface JoinedSignal {
  readonly signal: AbortSignal;
  /** Take the listeners off the sources. The signal then follows them no more. */
  release(): void;
}

/**
 * Give one signal that aborts with the first of `sources`. Release it at the end of the call, because a source can
 * live longer.
 *
 * `AbortSignal.any` needs no release, but Chrome before 116, Firefox before 124, and Safari before 17.4 do not have it.
 * `throwIfAborted` is the newest function that this module needs: it sets the browser versions in README.md.
 * Source: https://github.com/mdn/browser-compat-data/blob/main/api/AbortSignal.json
 */
function joinSignals(sources: readonly AbortSignal[]): JoinedSignal {
  const joined = new AbortController();
  const release = (): void => {
    for (const source of sources) { source.removeEventListener("abort", follow); }
  };
  const follow = (): void => {
    const ended = sources.find((source) => source.aborted);
    if (ended !== undefined) {
      release();
      joined.abort(ended.reason);
    }
  };
  for (const source of sources) { source.addEventListener("abort", follow); }
  // A source that aborted before gives no event.
  follow();
  return { signal: joined.signal, release };
}

/** The configuration of `createHpkeFetch`, and a part of that of `createHpkeWebSocket`. */
export interface HpkeClientConfiguration {
  /** The endpoint, its outer transports, and its server key. Clients can share it. */
  readonly endpoint: HpkeEndpoint;

  /**
   * HTTPS origin of the app URLs, with no path, query, fragment, or credentials.
   * The default is the origin of the endpoint.
   */
  readonly targetOrigin?: string;

  /**
   * Secret with at least 32 random bytes. Use 48.
   * The client copies this array. It cannot clear yours.
   */
  readonly psk: Uint8Array;

  /** Public ID of the PSK, with 1 to 255 bytes and not equal to `psk`. */
  readonly pskId: Uint8Array;

  /** Optional limits. A field that you leave out has the default of the engine. */
  readonly limits?: Limits;
}

/**
 * What the Fetch function and the WebSocket class share: the checked configuration, and the start of each call.
 *
 * @internal
 */
export class ClientCore {
  public readonly endpoint: HpkeEndpoint;
  public readonly limits: Limits;
  /** One stop signal: `close` aborts each step of each call. */
  public readonly stop = new AbortController();
  readonly #targetOrigin: string;
  readonly #psk: Uint8Array;
  readonly #pskId: Uint8Array;

  public constructor(configuration: HpkeClientConfiguration) {
    this.limits = normalizeLimits(configuration.limits ?? {});
    const endpoint: unknown = configuration.endpoint;
    if (!(endpoint instanceof HpkeEndpoint)) {
      throw new TypeError("endpoint must be an HpkeEndpoint");
    }
    this.endpoint = endpoint;
    this.#targetOrigin = configuration.targetOrigin === undefined
      ? endpoint.endpoint.origin
      : parseTargetOrigin(configuration.targetOrigin);
    this.#psk = ownedBytes(configuration.psk, "psk");
    this.#pskId = ownedBytes(configuration.pskId, "pskId");
    const [psk, pskId] = [this.#psk, this.#pskId];
    if (psk.byteLength < 32 || pskId.byteLength < 1 || pskId.byteLength > 255 || bytesEqual(psk, pskId)) {
      throw new HpkeError("invalid_configuration", "invalid PSK or PSK ID");
    }
  }

  /** Check the origin of an app URL. */
  public target(input: string | URL): URL {
    const target = parseHttpsUrl(input);
    if (target.origin !== this.#targetOrigin) {
      throw new HpkeError("invalid_target", "the app URL has the wrong HTTPS origin");
    }
    return target;
  }

  /**
   * Seal the start of a call with a key that is valid after it. A key can reach its end during the seal, or while a
   * body or a connection arrives, so this gets a new key one time.
   *
   * `drop` closes a start that came too late.
   */
  public async start<T>(
    seal: (client: Client) => T, drop: (started: T) => void, signal: AbortSignal,
  ): Promise<{ readonly started: T; readonly lease: HpkeKeyLease }> {
    for (let tries = 0; tries < 2; tries += 1) {
      const lease = await this.endpoint.getKey(signal);
      signal.throwIfAborted();
      const client = new Client(lease.serverKey, this.#psk, this.#pskId, this.limits);
      try {
        const started = seal(client);
        if (lease.valid()) { return { started, lease }; }
        drop(started);
      } catch (error: unknown) {
        if (!(error instanceof HpkeError && error.code === "expired_key")) { throw error; }
      } finally {
        client.close();
      }
    }
    throw new HpkeError("discovery_expired", "the lease of the server key ended before the call started");
  }

  /** Abort each call and each socket, refuse new ones, and clear the PSK. */
  public close(): void {
    if (!this.stop.signal.aborted) {
      this.stop.abort(stateError());
      this.#psk.fill(0);
    }
  }
}

/** The function that `createHpkeFetch` makes. Call it as you call `fetch`. */
export interface HpkeFetch {
  /**
   * Protect one app request. A finite reply is whole and checked before
   * return. An SSE reply returns after its checked head. Each part of its body is
   * checked before delivery, and an event can come in many parts. A changed part,
   * a transport failure, or a cut body makes a later body read fail. The body ends
   * normally only after its checked end.
   *
   * Read the body of an SSE reply to its end, or cancel it. A reply that you drop stays in memory until an abort of
   * your `signal` or `close()`.
   *
   * The server can refuse an upload before its end. The upload then stops, and you get the reply. But a browser can send
   * the whole upload before it gives you the reply. If the server closes the connection before you get the reply, the
   * call fails with `network_error`.
   *
   * A failed call rejects with an `HpkeError`, except in these cases:
   *
   * - A call that `fetch` would refuse too: a `TypeError`.
   * - A `Request` whose body other code read, before the call or while it waits for its key: a `TypeError`. A call reads
   *   the body, so to call again, make a `clone()` before the first call.
   * - A key GET over its time limit: a `DOMException` named `TimeoutError`.
   * - An abort: the reason of your `signal`.
   * - A body stream that fails: its own error.
   */
  // Not `RequestInfo`: only the DOM and WebWorker libs declare it. In a project without them it becomes `any`, or an error
  // in fetch.d.ts. This build cannot see that, because tsconfig.json adds DOM: test/types/consumer.ts checks it.
  // Source: https://github.com/microsoft/TypeScript-DOM-lib-generator/blob/main/baselines/dom.generated.d.ts
  (input: string | URL | Request, init?: RequestInit): Promise<globalThis.Response>;

  /**
   * Stop new calls and clear the copy of the PSK. Each call that waits for
   * its key, its body bytes, or the server, and each live reply, ends with `HpkeError`
   * (`state_consumed`). This does not close a shared `HpkeEndpoint`. A second call has no effect.
   */
  close(): void;
}

/**
 * Create a function that you call as `fetch`, and that encrypts each call.
 *
 * It takes the URL, method, headers, body, and signal of a Fetch call, and the
 * server key of the endpoint. Then it sends one protected POST. The runtime and
 * the size of the body decide if the POST has bytes or a stream. An SSE reply
 * gives a live `Response`.
 *
 * The `Headers` of the platform can join repeated fields, and the function hides
 * the fields that set cookies. To get each field of a reply, use the low-level
 * `Client`.
 *
 * The function sets the credentials, redirect, cache, referrer, and method of the
 * outer request itself. It never sends a call again. The app may have run the
 * request even if the call fails.
 *
 * @throws `HpkeError` with `invalid_target`, or with `invalid_configuration` for
 * an invalid PSK, ID, or limit, or `TypeError` for an `endpoint`, a PSK, or an ID
 * of the wrong type.
 */
export function createHpkeFetch(configuration: HpkeClientConfiguration): HpkeFetch {
  const core = new ClientCore(configuration);
  const { stop } = core;
  const { transport, endpoint } = core.endpoint;

  const hpkeFetch = async (
    input: string | URL | Request,
    init?: RequestInit,
  ): Promise<globalThis.Response> => {
    if (stop.signal.aborted) {
      throw stateError();
    }

    // Chrome before 105 and Firefox before 162 have no `Request.body`, and take no stream in a Request: they make the
    // text "[object ReadableStream]" of it. So the Request gets an empty body for the checks, and this call reads the
    // stream.
    // Source: https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests
    const stream = init?.body instanceof ReadableStream && !("body" in globalThis.Request.prototype)
      ? init.body
      : undefined;
    const request = input instanceof globalThis.Request && init === undefined
      ? input
      : new globalThis.Request(input, stream === undefined ? init : { ...init, body: new Uint8Array() });
    const joined = joinSignals([request.signal, stop.signal]);
    try {
      return await send(request, stream, joined);
    } catch (error: unknown) {
      joined.release();
      throw error;
    }
  };

  /** Send one call. The end of the reply releases `joined`, and the caller does it after an error. */
  const send = async (
    request: globalThis.Request,
    stream: ReadableStream<Uint8Array> | undefined,
    joined: JoinedSignal,
  ): Promise<globalThis.Response> => {
    const { signal } = joined;
    const maxRequestLength = maximumBodyLength(core.limits);
    const target = core.target(request.url);
    const method = parseMethod(request.method);
    const headers = copyEndToEndHeaders(request.headers);
    const head: RequestHead = {
      method,
      authority: target.host,
      path: `${target.pathname}${target.search}`,
      headers,
    };
    // Without a key, the call must not read the body.
    await core.endpoint.getKey(signal);
    checkUnread(request);
    const inspected: InspectedBody = request.body !== null && isNodeRuntime()
      ? { kind: "stream", source: request.body }
      : await inspectBody(stream === undefined ? request : new globalThis.Response(stream), maxRequestLength, signal);
    let envelope: RequestEnvelope;
    if (inspected.kind === "complete") {
      const { body } = inspected;
      const { started } = await core.start((client) => client.protect(head, body), ({ reader }) => reader.close(), signal);
      envelope = makeFiniteEnvelope(started);
    } else {
      const { source, read } = inspected;
      try {
        // Bun and Deno send a stream, but do not read `duplex`.
        if (!isNodeRuntime() && !supportsRequestStreaming()) { throw new HpkeError("request_too_large", BODY_TOO_LARGE); }
        const { started, lease } = await core.start((client) => client.begin(head), ({ writer, reader }) => {
          writer.close();
          reader.close();
        }, signal);
        envelope = makeStreamEnvelope(started, request, source, signal, lease, read);
      } catch (error: unknown) {
        // Only a browser body has parts that are read. For a wrong head, a body that nothing read stays usable.
        if ("releaseLock" in source) {
          cancelReader(source, error);
        } else if (error instanceof HpkeError && error.code === "discovery_expired") {
          requestCancel(source, error);
        }
        throw error;
      }
    }

    try {
      let outerResponse: globalThis.Response;
      try {
        outerResponse = await sendEnvelope(transport, endpoint, envelope.body, signal);
      } catch (error: unknown) {
        throw envelope.failure() ?? error;
      }
      validateOuterResponse(outerResponse);
      if (outerResponse.body === null) {
        throw new HpkeError("malformed_envelope", "the reply has no body");
      }
      const pump = new ReplyPump(outerResponse.body, envelope, joined);
      try {
        const first = await pump.next();
        if (first === undefined || first.kind === "sse") {
          throw new HpkeError("malformed_envelope", "the reply has no head");
        }
        if (first.kind === "finite") {
          const reply = responseToWeb(method, first);
          pump.close();
          return reply;
        }
        const clear = new ReadableStream<Uint8Array>({
          start(controller) {
            pump.onAbort = (reason) => controller.error(reason);
          },
          async pull(controller) {
            try {
              const part = await pump.next();
              if (part === undefined) {
                controller.close();
                pump.close();
              } else if (part.kind === "sse") {
                controller.enqueue(part.bytes);
              } else {
                throw new HpkeError("malformed_envelope", "the reply has two heads");
              }
            } catch (error: unknown) {
              pump.close(error);
            }
          },
          cancel(reason) {
            pump.close(reason);
          },
        });
        return new globalThis.Response(clear, { status: first.status, headers: headersToWeb(first.headers) });
      } catch (error: unknown) {
        pump.close(error);
        throw error;
      }
    } catch (error: unknown) {
      envelope.close(error);
      throw error;
    }
  };

  hpkeFetch.close = (): void => core.close();
  return hpkeFetch;
}

function parseKeyEndpoint(input: string): URL {
  if (typeof input !== "string" || input.includes("?") || input.includes("#")) {
    throw new HpkeError("invalid_target", "the endpoint must be one HTTPS URL without query or fragment");
  }
  return parseHttpsUrl(input);
}

function parseTargetOrigin(input: string): string {
  if (typeof input !== "string" || input.includes("?") || input.includes("#")) {
    throw new HpkeError("invalid_target", "targetOrigin must be one HTTPS origin");
  }
  const url = parseHttpsUrl(input);
  if (url.pathname !== "/") {
    throw new HpkeError("invalid_target", "targetOrigin must have no path");
  }
  return url.origin;
}

async function fetchKey(
  transport: FetchTransport,
  endpoint: URL,
  trustedRoots: readonly string[],
  signal: AbortSignal,
): Promise<ServerKey> {
  signal.throwIfAborted();
  let response: globalThis.Response;
  try {
    response = await transport(endpoint, {
      method: "GET",
      headers: { accept: KEY_MEDIA_TYPE },
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      referrerPolicy: "no-referrer",
      signal,
    });
  } catch (error: unknown) {
    signal.throwIfAborted();
    throw new HpkeError("discovery_network", "key GET failed", { cause: error });
  }
  if (response.status !== 200) {
    refuse(response.body, new HpkeError(
      "discovery_status", `the key GET returned status ${String(response.status)}, not 200`, { statusCode: response.status },
    ));
  }
  const type = response.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase();
  const coding = response.headers.get("content-encoding");
  if (type !== KEY_MEDIA_TYPE || (coding !== null && coding.trim().toLowerCase() !== "identity")) {
    refuse(response.body, new HpkeError("discovery_response", `the key GET must return ${KEY_MEDIA_TYPE} without a Content-Encoding`));
  }
  const maximum = requireFacts().maxKeyRecordLength;
  let record: InspectedBody;
  try {
    record = await inspectBody(response, maximum, signal);
  } catch (error: unknown) {
    signal.throwIfAborted();
    throw new HpkeError("discovery_network", "key GET body failed", { cause: error });
  }
  if (record.kind === "stream") {
    refuse(record.source, new HpkeError("discovery_response", `key record exceeds ${String(maximum)} bytes`));
  }
  try {
    return ServerKey.fromRecord(record.body, trustedRoots);
  } catch (error: unknown) {
    if (error instanceof HpkeError && error.code === "malformed_envelope") {
      throw new HpkeError("discovery_response", "the key GET returned an invalid key record");
    }
    throw error;
  }
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) { return false; }
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) { return false; }
  }
  return true;
}

/** One protected request and the reader of its reply. */
interface RequestEnvelope {
  readonly body: Uint8Array | ReadableStream<Uint8Array>;
  readonly reply: ResponseReader;
  /** The error that ended the body, if there is one. */
  failure(): unknown;
  /** Stop the upload, if it still runs, and close the reader of the reply. */
  close(reason?: unknown): void;
}

function makeFiniteEnvelope({ bytes, reader }: ReturnType<Client["protect"]>): RequestEnvelope {
  return { body: bytes, reply: reader, failure: () => undefined, close: () => reader.close() };
}

function makeStreamEnvelope(
  { first, writer, reader: reply }: ReturnType<Client["begin"]>,
  request: globalThis.Request,
  /** The body of `request`, or the reader of a browser body that the adapter already holds. */
  source: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
  lease: HpkeKeyLease,
  /** The parts that the adapter already read of a browser body. It gives such a body back without a lock. */
  read?: Uint8Array[],
): RequestEnvelope {
  let reader: ReadableStreamDefaultReader<Uint8Array>;
  try {
    if ("getReader" in source) {
      checkUnread(request);
      reader = source.getReader();
    } else {
      reader = source;
    }
  } catch (error: unknown) {
    writer.close();
    reply.close();
    throw error;
  }
  let part: Uint8Array<ArrayBufferLike> = new Uint8Array();
  let offset = 0;
  let stopped = false;
  let firstSent = false;
  let failed: unknown;
  let controllerRef: ReadableStreamDefaultController<Uint8Array> | undefined;
  // The reply can come before the end of the upload, so a stop of the upload does not close its reader.
  const stop = (reason?: unknown): void => {
    if (stopped) { return; }
    stopped = true;
    signal.removeEventListener("abort", onAbort);
    writer.close();
    requestCancel(reader, reason);
    if (read !== undefined) { reader.releaseLock(); }
    // This has no effect after the end of the body.
    controllerRef?.error(reason ?? stateError());
  };
  const onAbort = (): void => stop(signal.reason);
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controllerRef = controller;
    },
    async pull(controller) {
      try {
        if (!firstSent) {
          if (!lease.valid()) {
            throw new HpkeError("discovery_expired", "the lease of the server key ended before the POST");
          }
          firstSent = true;
          controller.enqueue(first);
          return;
        }
        while (offset >= part.byteLength) {
          const queued = read?.shift();
          if (queued !== undefined) {
            part = queued;
            offset = 0;
            continue;
          }
          const next = await reader.read();
          // The cause of the stop is the error of the call, not this read.
          if (stopped) { return; }
          if (next.done) {
            controller.enqueue(writer.finish());
            controller.close();
            reader.releaseLock();
            return;
          }
          part = checkedBytes(next.value, "each part of a body stream");
          offset = 0;
        }
        const cut = part.subarray(offset, offset + MAX_BUFFER_CHUNK);
        offset += cut.byteLength;
        controller.enqueue(writer.push(cut));
      } catch (error: unknown) {
        failed = error;
        stop(error);
      }
    },
    cancel: stop,
    // With 0, pull and its lease check run only when the transport asks for the first bytes.
  }, { highWaterMark: 0 });
  signal.addEventListener("abort", onAbort, { once: true });
  if (signal.aborted) { onAbort(); }
  return {
    body,
    reply,
    failure: () => failed,
    close(reason) {
      stop(reason);
      reply.close();
    },
  };
}

/**
 * Refuse a body that other code read. It would go out empty, or without the part that was read, and no side would see an
 * error.
 *
 * Call this just before each lock of a request body, with no `await` between the two. The Request constructor makes this
 * check too, but only at the start of the call, and a Request with no `init` does not go through it. Native Fetch takes
 * the body at the start. This module waits for the key first, and other code can read the body in that time.
 *
 * Source: https://fetch.spec.whatwg.org/#dom-request
 */
function checkUnread(request: globalThis.Request): void {
  if (request.bodyUsed) { throw new TypeError("the body of this Request was already read"); }
}

/**
 * A browser that cannot send a stream does not read `duplex`, or makes a text of the stream and adds a `Content-Type`.
 * Source: https://developer.chrome.com/docs/capabilities/web-apis/fetch-streaming-requests
 */
function supportsRequestStreaming(): boolean {
  try {
    let duplexRead = false;
    const options: RequestInit & { duplex: "half" } = {
      method: "POST",
      body: new ReadableStream<Uint8Array>(),
      get duplex(): "half" {
        duplexRead = true;
        return "half";
      },
    };
    const request = new globalThis.Request("https://hpke-http.invalid/", options);
    return duplexRead && !request.headers.has("content-type");
  } catch {
    return false;
  }
}

/** Also true on Bun and Deno: they name a Node.js version too. */
function isNodeRuntime(): boolean {
  return typeof process !== "undefined" && typeof process.versions?.node === "string";
}

/** A body in memory, or a source to send in parts. `read` has the parts that came out of it before. */
type InspectedBody =
  | { readonly kind: "complete"; readonly body: Uint8Array }
  | {
    readonly kind: "stream";
    readonly source: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array>;
    readonly read?: Uint8Array[];
  };

/**
 * Read a body into one buffer. After more than `maximum` bytes, give its reader and the parts that came out of it. The
 * reader keeps its lock then, so that no other reader can take the body before the upload.
 */
async function inspectBody(
  message: Body,
  maximum: number,
  signal: AbortSignal,
): Promise<InspectedBody> {
  signal.throwIfAborted();
  const { body } = message;
  // Chrome before 105 and Firefox before 162 have no `Request.body`: it is `undefined` for each request, also for one
  // with no body.
  // Source: https://github.com/mdn/browser-compat-data/blob/main/api/Request.json
  if (body === undefined) {
    const whole = new Uint8Array(await waitForCaller(message.arrayBuffer(), signal));
    if (whole.byteLength > maximum) { throw new HpkeError("request_too_large", BODY_TOO_LARGE); }
    return { kind: "complete", body: whole };
  }
  let buffer = new Uint8Array();
  if (body === null) { return { kind: "complete", body: buffer }; }
  const reader = body.getReader();
  let length = 0;
  try {
    while (true) {
      const next = await waitForCaller(reader.read(), signal);
      if (next.done) { break; }
      // As native Fetch. The set() below would copy an ArrayBuffer as zero bytes.
      const part = checkedBytes(next.value, "each part of a body stream");
      const total = length + part.byteLength;
      if (total > maximum) {
        return { kind: "stream", source: reader, read: [buffer.subarray(0, length), part] };
      }
      if (total > buffer.byteLength) {
        const larger = new Uint8Array(Math.min(maximum, Math.max(total, 2 * buffer.byteLength)));
        larger.set(buffer);
        buffer = larger;
      }
      buffer.set(part, length);
      length = total;
    }
  } catch (error: unknown) {
    cancelReader(reader, error);
    throw error;
  }
  reader.releaseLock();
  return { kind: "complete", body: buffer.subarray(0, length) };
}

async function sendEnvelope(
  transport: FetchTransport,
  endpoint: URL,
  envelope: Uint8Array | ReadableStream<Uint8Array>,
  signal: AbortSignal,
): Promise<globalThis.Response> {
  signal.throwIfAborted();
  try {
    const options: RequestInit & { duplex?: "half" } = {
      method: "POST",
      headers: {
        accept: RESPONSE_MEDIA_TYPE,
        "cache-control": "no-store",
        "content-type": REQUEST_MEDIA_TYPE,
        // Asks a proxy to pass each part on at once. Source: https://www.rfc-editor.org/rfc/rfc10036.html
        incremental: "?1",
      },
      body: envelope as BodyInit,
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      referrerPolicy: "no-referrer",
      signal,
    };
    if (envelope instanceof ReadableStream) { options.duplex = "half"; }
    return await transport(endpoint, options);
  } catch (error: unknown) {
    signal.throwIfAborted();
    throw new HpkeError("network_error", "protected Fetch request failed", { cause: error });
  }
}

function validateOuterResponse(response: globalThis.Response): void {
  if (response.status !== 200) {
    refuse(response.body, new HpkeError(
      "outer_status",
      `protected endpoint returned outer status ${String(response.status)}`,
      { statusCode: response.status },
    ));
  }
  const contentType = response.headers.get("content-type")?.trim().toLowerCase();
  if (contentType !== RESPONSE_MEDIA_TYPE) {
    refuse(response.body, new HpkeError(
      "outer_content_type",
      `protected endpoint must return ${RESPONSE_MEDIA_TYPE}`,
    ));
  }
  const contentEncoding = response.headers.get("content-encoding");
  if (contentEncoding !== null && contentEncoding.trim().toLowerCase() !== "identity") {
    refuse(response.body, new HpkeError("outer_content_encoding", "the outer reply has a Content-Encoding: disable HTTP compression in the proxy"));
  }
}

/** Reads the outer reply and gives its checked parts. It owns the envelope and the signal: both end with the reply. */
class ReplyPump {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #envelope: RequestEnvelope;
  readonly #signal: AbortSignal;
  readonly #release: () => void;
  #parts: Generator<ResponsePart, void, undefined> | undefined;
  #ended = false;
  #closed = false;
  /** Gets the reason when `close` has one, so that a live body can fail with it. */
  public onAbort: ((reason: unknown) => void) | undefined;

  public constructor(
    body: ReadableStream<Uint8Array>, envelope: RequestEnvelope, { signal, release }: JoinedSignal,
  ) {
    this.#reader = body.getReader();
    this.#envelope = envelope;
    this.#signal = signal;
    this.#release = release;
    signal.addEventListener("abort", this.#abort, { once: true });
    if (signal.aborted) { this.#abort(); }
  }

  readonly #abort = (): void => this.close(this.#signal.reason);

  /** Give the next checked part, or `undefined` after the checked end of the reply. */
  public async next(): Promise<ResponsePart | undefined> {
    while (true) {
      this.#signal.throwIfAborted();
      if (this.#closed) { throw stateError(); }
      const part = this.#parts?.next();
      if (part?.done === false) { return part.value; }
      if (this.#ended) { return undefined; }
      let result: ReadableStreamReadResult<Uint8Array>;
      try {
        result = await this.#reader.read();
      } catch (error: unknown) {
        this.#signal.throwIfAborted();
        throw this.#envelope.failure()
          ?? new HpkeError("network_error", "protected Fetch response body failed", { cause: error });
      }
      this.#ended = result.done;
      this.#parts = result.done ? this.#envelope.reply.finish() : this.#envelope.reply.feed(result.value);
    }
  }

  /** End the reply and its upload. A second call has no effect. */
  public close(reason?: unknown): void {
    if (this.#closed) { return; }
    this.#closed = true;
    this.#signal.removeEventListener("abort", this.#abort);
    this.#release();
    if (reason !== undefined) { this.onAbort?.(reason); }
    requestCancel(this.#reader, reason);
    this.#reader.releaseLock();
    this.#envelope.close(reason);
  }
}

/** @internal */
export function responseToWeb(method: Method, { status, headers, body }: Response): globalThis.Response {
  const hasBody = method !== "HEAD" && !BODYLESS_RESPONSE_STATUSES.has(status);
  return new globalThis.Response(hasBody ? body as BodyInit : null, { status, headers: headersToWeb(headers) });
}

/** @internal */
export function copyEndToEndHeaders(headers: Headers): readonly Header[] {
  const coding = headers.get("content-encoding");
  if (coding !== null && coding.split(",").some((name) => name.trim().toLowerCase() !== "identity")) {
    throw new HpkeError("inner_content_encoding", "the app request supports only the identity content coding");
  }
  // The engine writes content-encoding itself. It would refuse a call with a wrong content-length, which a caller can
  // set outside a browser.
  const excluded = new Set(["accept-encoding", "content-encoding", "content-length", ...requireFacts().connectionFields]);
  for (const option of headers.get("connection")?.split(",") ?? []) {
    const name = option.trim().toLowerCase();
    if (name !== "") {
      excluded.add(name);
    }
  }

  const output: Header[] = [];
  for (const [name, value] of headers) {
    if (!excluded.has(name)) {
      output.push({ name, value });
    }
  }
  return output;
}

function headersToWeb(fields: readonly Header[]): Headers {
  try {
    const headers = new globalThis.Headers();
    for (const field of fields) {
      if (!FETCH_HIDDEN_RESPONSE_HEADERS.has(field.name)) {
        headers.append(field.name, field.value);
      }
    }
    return headers;
  } catch (error: unknown) {
    throw new HpkeError(
      "invalid_inner_response",
      "the reply has a field that Fetch cannot hold",
      { cause: error },
    );
  }
}

function parseMethod(value: string): Method {
  if (requireFacts().methods.includes(value)) {
    return value as Method;
  }
  throw new HpkeError("unsupported_method", "request method is not supported by hpke-http");
}

function parseHttpsUrl(input: string | URL): URL {
  let url: URL;
  try {
    url = new URL(input);
  } catch (error: unknown) {
    throw new HpkeError("invalid_target", "protected requests require an absolute URL", {
      cause: error,
    });
  }
  if (url.protocol !== "https:" || url.username !== "" || url.password !== "") {
    throw new HpkeError(
      "invalid_target",
      "protected requests require an HTTPS URL without embedded credentials",
    );
  }
  url.hash = "";
  return url;
}

/** Cancel the body of a reader that this module holds, then give the lock back. */
function cancelReader(reader: ReadableStreamDefaultReader<Uint8Array>, reason: unknown): void {
  requestCancel(reader, reason);
  reader.releaseLock();
}

function refuse(body: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array> | null, error: HpkeError): never {
  requestCancel(body, error);
  throw error;
}

function requestCancel(
  body: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array> | null,
  reason: unknown,
): void {
  if (body !== null) {
    // A custom stream can leave its cancel promise pending; cleanup must not wait.
    void body.cancel(reason).catch(() => undefined);
  }
}
