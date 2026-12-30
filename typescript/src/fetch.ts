import { Client, HpkeError, ServerKey, checkTrustedRoots, maximumBodyLength, normalizeLimits, ownedBytes, requireFacts, stateError } from "./index.js";
import type { Header, Limits, Method, RequestHead, Response, ResponsePart, ResponseReader } from "./index.js";

/** Media type of the outer POST. */
export const REQUEST_MEDIA_TYPE = "message/vnd.dualeai.hpke-http-req";

/** Media type of the outer reply. */
export const RESPONSE_MEDIA_TYPE = "message/vnd.dualeai.hpke-http-res";

const MAX_BUFFER_CHUNK = 64 * 1024;
const KEY_MEDIA_TYPE = "application/octet-stream";

const FETCH_HIDDEN_RESPONSE_HEADERS = new Set(["set-cookie", "set-cookie2"]);

const BODYLESS_RESPONSE_STATUSES = new Set([204, 205, 304]);

/** The type of your own Fetch function for the key GET and the POST. */
export type FetchTransport = typeof globalThis.fetch;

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
    const useForMs = (this.serverKey.useForSeconds ?? 0) * 1000;
    const wall = Date.now();
    this.#expired ||= performance.now() - this.#startedMonotonic >= useForMs
      || wall - this.#startedWall >= useForMs
      || wall >= (this.serverKey.expiresAt ?? 0) * 1000;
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
   * named `TimeoutError`, as `AbortSignal.timeout` gives.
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
  private readonly fetchTransport: FetchTransport;
  /** Class of the outer WebSocket. */
  public readonly webSocket: WebSocketTransport;
  private readonly getTimeoutMs: number;
  private readonly trustedRoots: readonly string[];
  /** The lease of a pinned server key, or `undefined` for a key that the endpoint gives. */
  private readonly pinned: HpkeKeyLease | undefined;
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
      this.pinned = undefined;
    } else {
      this.trustedRoots = [];
      this.pinned = { serverKey: ServerKey.pinned(pinnedKey), valid: () => true };
    }
    this.fetchTransport = options.fetch ?? globalThis.fetch;
    if (typeof this.fetchTransport !== "function") {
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

  /** Return the Fetch function for the key GET and the POST. */
  public get transport(): FetchTransport { return this.fetchTransport; }

  /**
   * Get a lease and share a needed GET with other callers.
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
    throwIfAborted(signal);
    if (this.pinned !== undefined) { return this.pinned; }
    if (this.key !== undefined && this.key.valid()) { return this.key; }
    if (this.pending === undefined) {
      checkTrustedRoots(this.trustedRoots);
      const controller = new AbortController();
      this.controller = controller;
      const startedMonotonic = performance.now();
      const startedWall = Date.now();
      const timeout = setTimeout(() => controller.abort(new DOMException("key GET timed out", "TimeoutError")), this.getTimeoutMs);
      const pending = fetchKey(this.fetchTransport, this.endpointUrl, this.trustedRoots, controller.signal).then((serverKey): KeyLease => {
        if (this.closed) { throw stateError(); }
        const key = new KeyLease(serverKey, startedMonotonic, startedWall);
        if (!key.valid()) {
          throw new HpkeError("discovery_response", "key GET consumed its lifetime");
        }
        this.key = key;
        return key;
      }).finally(() => {
        clearTimeout(timeout);
        if (this.pending === pending) {
          this.pending = undefined;
          this.controller = undefined;
        }
      });
      this.pending = pending;
      void pending.catch(() => undefined);
    }
    return await waitForCaller(this.pending, signal);
  }

  /**
   * Stop new key lookups, clear the stored key, and abort a pending GET.
   *
   * New calls and sockets of its clients then fail with `state_consumed`, for a
   * pinned key too. Calls and sockets that started go on. A second call has no
   * effect. Close the clients of this endpoint too.
   */
  public close(): void {
    if (this.closed) { return; }
    this.closed = true;
    this.key = undefined;
    this.controller?.abort(stateError());
  }
}

function waitForCaller<T>(pending: Promise<T>, signal: AbortSignal): Promise<T> {
  throwIfAborted(signal);
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => { signal.removeEventListener("abort", onAbort); reject(abortReason(signal)); };
    signal.addEventListener("abort", onAbort, { once: true });
    void pending.then(
      (value) => { signal.removeEventListener("abort", onAbort); resolve(value); },
      (error: unknown) => { signal.removeEventListener("abort", onAbort); reject(error); },
    );
  });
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
   * PSK of at least 32 bytes with at least 32 bytes of entropy.
   * The adapter copies but cannot clear this array.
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
      throw new HpkeError("invalid_configuration", "invalid PSK or PSK identity");
    }
  }

  /** Check the origin of an app URL. */
  public target(input: string | URL): URL {
    const target = parseHttpsUrl(input);
    if (target.origin !== this.#targetOrigin) {
      throw new HpkeError("invalid_target", "logical target has the wrong HTTPS origin");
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
      throwIfAborted(signal);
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
    throw new HpkeError("discovery_expired", "key lifetime ended before the call started");
  }

  /** Abort each call and each socket, refuse new ones, and clear the PSK. */
  public close(): void {
    if (!this.stop.signal.aborted) {
      this.stop.abort(stateError());
      this.#psk.fill(0);
    }
  }
}

/** A Fetch-shaped client with checked live SSE and finite replies. */
export interface HpkeFetch {
  /**
   * Protect one logical request. A finite reply is whole and checked before
   * return. An SSE reply returns after its checked head. Each part of its body is
   * checked before delivery, and an event can come in many parts. A changed part,
   * a transport failure, or a cut body makes a later body read fail. The body ends
   * normally only after its checked end.
   *
   * The server can reply before the end of an upload, for example to refuse the request. The upload then stops.
   *
   * `HpkeError` reports each failure: a wrong target, a failed key GET or
   * exchange, a body above a limit, a protocol failure, and, with
   * `state_consumed`, a closed function or endpoint. Before return it rejects
   * the call; after return it fails a body read.
   */
  // TODO: A project without the DOM lib gets a type error from RequestInfo in fetch.d.ts. Only the DOM and
  // WebWorker libs declare RequestInfo, and tsconfig.json adds DOM, so the build shows no error. Write
  // `string | URL | Request`, the input type of fetch in @types/node.
  // Source: https://github.com/microsoft/TypeScript-DOM-lib-generator/blob/main/baselines/dom.generated.d.ts
  (input: RequestInfo | URL, init?: RequestInit): Promise<globalThis.Response>;

  /**
   * Stop new calls and release native credential copies. Each call that waits for
   * its key, its body bytes, or the server, and each live reply, ends with `HpkeError`
   * (`state_consumed`). This does not close a shared `HpkeEndpoint`. This operation is idempotent.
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
 * outer request itself. It never sends a call again. To try again, call it again:
 * the engine then makes a new message.
 *
 * @throws `HpkeError` with `invalid_target`, or with `invalid_configuration` for
 * an invalid PSK, ID, or limit, or `TypeError` if `endpoint` is not an
 * `HpkeEndpoint`.
 */
export function createHpkeFetch(configuration: HpkeClientConfiguration): HpkeFetch {
  const core = new ClientCore(configuration);
  const { stop } = core;
  const { transport, endpoint } = core.endpoint;

  const hpkeFetch = async (
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<globalThis.Response> => {
    if (stop.signal.aborted) {
      throw stateError();
    }

    // TODO: A Request with a used body goes out with an empty body, but fetch() throws a TypeError for it.
    // This shortcut skips the Request constructor and its check for a used body, and a used body with no
    // lock reads as empty below. Throw a TypeError when request.bodyUsed is true.
    // Source: https://fetch.spec.whatwg.org/#dom-request
    const maxRequestLength = maximumBodyLength(core.limits);
    const request = input instanceof globalThis.Request && init === undefined
      ? input
      : new globalThis.Request(input, init);
    const signal = AbortSignal.any([request.signal, stop.signal]);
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
    const canStream = supportsRequestStreaming();
    let inspected: InspectedBody;
    if (request.body === null) {
      inspected = { kind: "complete", body: new Uint8Array() };
    } else if (isNodeRuntime() && canStream) {
      inspected = { kind: "stream", source: request.body };
    } else {
      inspected = await inspectBody(request.body, maxRequestLength, signal);
    }
    let envelope: RequestEnvelope;
    if (inspected.kind === "complete") {
      const { body } = inspected;
      const { started } = await core.start((client) => client.protect(head, body), ({ reader }) => reader.close(), signal);
      envelope = makeFiniteEnvelope(started);
    } else {
      const { source, read } = inspected;
      try {
        if (!canStream) { throw new HpkeError("request_too_large", "body exceeds the byte POST limit"); }
        const { started, lease } = await core.start((client) => client.begin(head), ({ writer, reader }) => {
          writer.close();
          reader.close();
        }, signal);
        envelope = makeStreamEnvelope(started, source, signal, lease, read);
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
      const pump = new ReplyPump(outerResponse.body, envelope, signal);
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
    throw new HpkeError("invalid_target", "key endpoint must be one HTTPS URL without query or fragment");
  }
  return parseHttpsUrl(input);
}

function parseTargetOrigin(input: string): string {
  if (typeof input !== "string" || input.includes("?") || input.includes("#")) {
    throw new HpkeError("invalid_target", "logical origin must be one HTTPS origin");
  }
  const url = parseHttpsUrl(input);
  if (url.pathname !== "/") {
    throw new HpkeError("invalid_target", "logical origin must have no path");
  }
  return url.origin;
}

async function fetchKey(
  transport: FetchTransport,
  endpoint: URL,
  trustedRoots: readonly string[],
  signal: AbortSignal,
): Promise<ServerKey> {
  throwIfAborted(signal);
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
    if (signal.aborted) { throw abortReason(signal); }
    throw new HpkeError("discovery_network", "key GET failed", { cause: error });
  }
  if (response.status !== 200) {
    refuse(response.body, new HpkeError(
      "discovery_status", "key endpoint returned an invalid status", { statusCode: response.status },
    ));
  }
  const type = response.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase();
  const coding = response.headers.get("content-encoding");
  if (type !== KEY_MEDIA_TYPE || (coding !== null && coding.trim().toLowerCase() !== "identity")) {
    refuse(response.body, new HpkeError("discovery_response", "key endpoint returned invalid key bytes"));
  }
  const maximum = requireFacts().maxKeyRecordLength;
  let record: Uint8Array;
  try {
    record = await readBodyBounded(response.body, maximum, signal);
  } catch (error: unknown) {
    if (signal.aborted) { throw abortReason(signal); }
    if (error instanceof HpkeError && error.code === "request_too_large") {
      throw new HpkeError("discovery_response", `key record exceeds ${String(maximum)} bytes`);
    }
    throw new HpkeError("discovery_network", "key GET body failed", { cause: error });
  }
  try {
    return ServerKey.fromRecord(record, trustedRoots);
  } catch (error: unknown) {
    if (error instanceof HpkeError && error.code === "malformed_envelope") {
      throw new HpkeError("discovery_response", "key endpoint returned an invalid key record");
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
  /** A body, or the reader of a browser body that the adapter already holds. */
  source: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
  lease: HpkeKeyLease,
  /** The parts that the adapter already read of a browser body. It gives such a body back without a lock. */
  read?: Uint8Array[],
): RequestEnvelope {
  let reader: ReadableStreamDefaultReader<Uint8Array>;
  try {
    reader = "getReader" in source ? source.getReader() : source;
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
  const onAbort = (): void => stop(abortReason(signal));
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controllerRef = controller;
    },
    async pull(controller) {
      try {
        if (!firstSent) {
          if (!lease.valid()) {
            throw new HpkeError("discovery_expired", "key lifetime ended before protected POST");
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
          throwIfAborted(signal);
          if (stopped) { throw stateError(); }
          if (next.done) {
            controller.enqueue(writer.finish());
            controller.close();
            reader.releaseLock();
            return;
          }
          part = next.value;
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

function supportsRequestStreaming(): boolean {
  try {
    const body = new ReadableStream<Uint8Array>({ start(controller) { controller.close(); } });
    const options: RequestInit & { duplex: "half" } = { method: "POST", body, duplex: "half" };
    new globalThis.Request("https://hpke-http.invalid/", options);
    return true;
  } catch {
    return false;
  }
}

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

async function inspectBody(
  body: ReadableStream<Uint8Array>,
  maximum: number,
  signal: AbortSignal,
): Promise<InspectedBody> {
  throwIfAborted(signal);
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let partial: Uint8Array | undefined;
  let partialLength = 0;
  let nextChunkSize = 1024;
  let length = 0;
  // A large body keeps its lock, so that no other reader can take it before the upload.
  let transferred = false;
  let rejectAbort: ((reason?: unknown) => void) | undefined;
  const aborted = new Promise<never>((_resolve, reject) => { rejectAbort = reject; });
  const onAbort = (): void => rejectAbort?.(abortReason(signal));
  signal.addEventListener("abort", onAbort, { once: true });
  try {
    while (true) {
      const next = await Promise.race([reader.read(), aborted]);
      if (next.done) {
        // A browser gives a text or byte body as one part, and its copy is already the whole body.
        const whole = partial === undefined && chunks.length === 1 ? chunks[0] : undefined;
        if (whole !== undefined) { return { kind: "complete", body: whole }; }
        const bytes = new Uint8Array(length);
        let offset = 0;
        for (const chunk of chunks) {
          bytes.set(chunk, offset);
          offset += chunk.byteLength;
        }
        if (partial !== undefined) {
          bytes.set(partial.subarray(0, partialLength), offset);
        }
        return { kind: "complete", body: bytes };
      }
      if (next.value.byteLength > maximum - length) {
        const read = partial === undefined
          ? [...chunks, next.value]
          : [...chunks, partial.subarray(0, partialLength), next.value];
        transferred = true;
        return { kind: "stream", source: reader, read };
      }
      const chunk = next.value;
      length += chunk.byteLength;
      let offset = 0;
      while (offset < chunk.byteLength) {
        if (partial === undefined && chunk.byteLength - offset >= MAX_BUFFER_CHUNK) {
          chunks.push(Uint8Array.from(chunk.subarray(offset)));
          break;
        }
        if (partial === undefined) {
          partial = new Uint8Array(nextChunkSize);
          nextChunkSize = Math.min(nextChunkSize * 2, MAX_BUFFER_CHUNK);
        }
        const count = Math.min(partial.byteLength - partialLength, chunk.byteLength - offset);
        partial.set(chunk.subarray(offset, offset + count), partialLength);
        partialLength += count;
        offset += count;
        if (partialLength === partial.byteLength) {
          chunks.push(partial);
          partial = undefined;
          partialLength = 0;
        }
      }
    }
  } catch (error: unknown) {
    requestCancel(reader, error);
    throw error;
  } finally {
    signal.removeEventListener("abort", onAbort);
    if (!transferred) { reader.releaseLock(); }
  }
}

async function sendEnvelope(
  transport: FetchTransport,
  endpoint: URL,
  envelope: Uint8Array | ReadableStream<Uint8Array>,
  signal: AbortSignal,
): Promise<globalThis.Response> {
  throwIfAborted(signal);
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
      body: envelope instanceof ReadableStream ? envelope : toArrayBuffer(envelope),
      cache: "no-store",
      credentials: "omit",
      redirect: "error",
      referrerPolicy: "no-referrer",
      signal,
    };
    if (envelope instanceof ReadableStream) { options.duplex = "half"; }
    return await transport(endpoint, options);
  } catch (error: unknown) {
    if (signal.aborted) {
      throw abortReason(signal);
    }
    throw new HpkeError("network_error", "protected Fetch request failed", {
      cause: error,
    });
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
    refuse(response.body, new HpkeError("outer_content_encoding", "protected envelope must not use content encoding"));
  }
}

/** Reads the outer reply and gives its checked parts. It owns the envelope: the upload ends with the reply. */
class ReplyPump {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #envelope: RequestEnvelope;
  readonly #signal: AbortSignal;
  #parts: Generator<ResponsePart, void, undefined> | undefined;
  #ended = false;
  #closed = false;
  /** Gets the reason when `close` has one, so that a live body can fail with it. */
  public onAbort: ((reason: unknown) => void) | undefined;

  public constructor(body: ReadableStream<Uint8Array>, envelope: RequestEnvelope, signal: AbortSignal) {
    this.#reader = body.getReader();
    this.#envelope = envelope;
    this.#signal = signal;
    signal.addEventListener("abort", this.#abort, { once: true });
    if (signal.aborted) { this.#abort(); }
  }

  readonly #abort = (): void => {
    const reason = abortReason(this.#signal);
    this.close(reason);
  };

  /** Give the next checked part, or `undefined` after the checked end of the reply. */
  public async next(): Promise<ResponsePart | undefined> {
    while (true) {
      throwIfAborted(this.#signal);
      if (this.#closed) { throw stateError(); }
      const part = this.#parts?.next();
      if (part?.done === false) { return part.value; }
      if (this.#ended) { return undefined; }
      let result: ReadableStreamReadResult<Uint8Array>;
      try {
        result = await this.#reader.read();
      } catch (error: unknown) {
        throwIfAborted(this.#signal);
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
    if (reason !== undefined) { this.onAbort?.(reason); }
    requestCancel(this.#reader, reason);
    this.#reader.releaseLock();
    this.#envelope.close(reason);
  }
}

/** @internal */
export function responseToWeb(method: Method, { status, headers, body }: Response): globalThis.Response {
  const hasBody = method !== "HEAD" && !BODYLESS_RESPONSE_STATUSES.has(status);
  return new globalThis.Response(hasBody ? toArrayBuffer(body) : null, { status, headers: headersToWeb(headers) });
}

/** @internal */
export function copyEndToEndHeaders(headers: Headers): readonly Header[] {
  const coding = headers.get("content-encoding");
  if (coding !== null && coding.split(",").some((name) => name.trim().toLowerCase() !== "identity")) {
    throw new HpkeError("inner_content_encoding", "logical request supports only identity content coding");
  }
  // The engine writes content-encoding itself.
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
      "authenticated response contains a field that Fetch cannot represent",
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

async function readBodyBounded(
  body: ReadableStream<Uint8Array> | null,
  maximum: number,
  signal: AbortSignal,
): Promise<Uint8Array> {
  throwIfAborted(signal);
  if (body === null) {
    return new Uint8Array();
  }
  const inspected = await inspectBody(body, maximum, signal);
  if (inspected.kind === "complete") {
    return inspected.body;
  }
  const error = new HpkeError("request_too_large", "buffered Fetch body exceeds the configured limit");
  if ("releaseLock" in inspected.source) { cancelReader(inspected.source, error); }
  throw error;
}

/** Cancel the body of a reader that this module holds, then give the lock back. */
function cancelReader(reader: ReadableStreamDefaultReader<Uint8Array>, reason: unknown): void {
  requestCancel(reader, reason);
  reader.releaseLock();
}

function refuse(body: ReadableStream<Uint8Array> | null, error: HpkeError): never {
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

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw abortReason(signal);
  }
}

function abortReason(signal: AbortSignal): unknown {
  return signal.reason ?? new DOMException("The operation was aborted", "AbortError");
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.buffer instanceof ArrayBuffer && bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
    return bytes.buffer;
  }
  return Uint8Array.from(bytes).buffer;
}
