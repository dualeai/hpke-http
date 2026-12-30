import { Client, HpkeError, ResponseOpener, ServerKey, checkTrustedRoots, maximumBodyLength, normalizeLimits, ownedBytes, requireFacts, stateError } from "./index.js";
import type { CheckedRecord, Header, Limits, Method, ProtectedRequest, RequestHead, Response as PlaintextResponse, StreamFinishedRequest, StreamRequestSealer } from "./index.js";
import { isMethod } from "./method.js";

/** Media type of an outer protected request envelope. */
export const REQUEST_MEDIA_TYPE = "message/hpke-http-request";

/** Media type of an outer protected response envelope. */
export const RESPONSE_MEDIA_TYPE = "message/hpke-http-response";

const MAX_BUFFER_CHUNK = 64 * 1024;
// The first cut of a reply record. The browser module copies each cut, also the bytes after the record.
const FIRST_FEED_CUT = 4 * 1024;
const KEY_MEDIA_TYPE = "application/octet-stream";

const FETCH_HIDDEN_RESPONSE_HEADERS = new Set(["set-cookie", "set-cookie2"]);

const BODYLESS_RESPONSE_STATUSES = new Set([204, 205, 304]);

/** Fetch-compatible outer transport accepted for dependency injection. */
export type FetchTransport = typeof globalThis.fetch;

/** One checked server key with a service-set lease that starts before GET. */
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
 * One HTTPS endpoint, its trusted Fetch function, and its server key.
 *
 * Keep one object for each endpoint URL and share it between clients. Close it
 * when no client uses it.
 */
export class HpkeEndpoint {
  private readonly endpointUrl: URL;
  private readonly fetchTransport: FetchTransport;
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
   * throws `TypeError`, and a time limit that is not a finite number above 0
   * throws `RangeError`.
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
    this.getTimeoutMs = options.getTimeoutMs ?? 10_000;
    // setTimeout runs at once for a delay above 2^31 - 1 ms (HTML, timer initialization steps).
    if (!Number.isFinite(this.getTimeoutMs) || this.getTimeoutMs <= 0 || this.getTimeoutMs > 2_147_483_647) {
      throw new RangeError("getTimeoutMs must be above 0 and at most 2,147,483,647");
    }
  }

  /** Return a copy of the full HTTPS endpoint URL. */
  public get endpoint(): URL { return new URL(this.endpointUrl.href); }

  /** Return the trusted Fetch function bound to this source. */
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
   * New calls of the clients that use this source then reject with
   * `state_consumed`, for a pinned key too. Calls that started go on. This call
   * is idempotent. Close clients that use this source separately.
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

/** The configuration of one Fetch client. */
export interface HpkeFetchConfiguration {
  /** The endpoint, its Fetch function, and its server key. Clients can share it. */
  readonly endpoint: HpkeEndpoint;

  /**
   * Logical HTTPS origin; defaults to the endpoint origin.
   * No nonroot path, query, fragment, or credentials.
   */
  readonly targetOrigin?: string;

  /**
   * PSK of at least 32 bytes with at least 32 bytes of entropy.
   * The adapter copies but cannot clear this array.
   */
  readonly psk: Uint8Array;

  /** Non-empty public PSK identifier, at most 255 bytes and not equal to `psk`. */
  readonly pskId: Uint8Array;

  /** Optional message limits. Omitted fields use the shared engine defaults. */
  readonly limits?: Limits;
}

/** A Fetch-shaped client with checked live SSE and finite replies. */
export interface HpkeFetch {
  /**
   * Protect one logical request. Finite replies pass END and outer EOF before
   * return. SSE returns after checked START. Each body block passes its own
   * check before delivery. A bad record, transport failure, or EOF before END
   * makes a later body read fail. Normal completion needs END and outer EOF.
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
 * Create an HPKE-aware function backed by the runtime's native Fetch
 * and the shared Rust protocol engine.
 *
 * The returned function uses the URL, method, headers, body, and signal from a
 * Fetch request input. It takes the server key from the endpoint: a shared
 * source gets one key for its lease, and a pin sends no GET. It sends one protected POST with a
 * byte body or a streamed body, based on the runtime and request size. It
 * checks START and returns a live `Response` for SSE. The platform's
 * `Headers` implementation may combine repeated authenticated fields;
 * cookie-setting fields are omitted.
 * Use the low-level client when exact response field-list preservation matters.
 *
 * The adapter owns outer credentials, redirects, cache, referrer, and method.
 * It performs no retry. A retry must call the returned function again so the
 * Rust engine creates a fresh envelope.
 *
 * @throws `HpkeError` with `invalid_target`, or with `invalid_configuration` for
 * an invalid PSK, ID, or limit, or `TypeError` if `endpoint` is not an
 * `HpkeEndpoint`.
 */
export function createHpkeFetch(configuration: HpkeFetchConfiguration): HpkeFetch {
  const limits = normalizeLimits(configuration.limits ?? {});
  const keySource: unknown = configuration.endpoint;
  if (!(keySource instanceof HpkeEndpoint)) {
    throw new TypeError("endpoint must be an HpkeEndpoint");
  }
  const transport = keySource.transport;
  const endpoint = keySource.endpoint;
  const targetOrigin = configuration.targetOrigin === undefined
    ? endpoint.origin
    : parseTargetOrigin(configuration.targetOrigin);
  const psk = ownedBytes(configuration.psk, "psk");
  const pskId = ownedBytes(configuration.pskId, "pskId");
  if (psk.byteLength < 32 || pskId.byteLength < 1 || pskId.byteLength > 255 || bytesEqual(psk, pskId)) {
    throw new HpkeError("invalid_configuration", "invalid PSK or PSK identity");
  }
  // One stop signal: close() aborts the key wait, the body read, the POST, and the live reply of each call.
  const stop = new AbortController();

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
    const maxRequestLength = maximumBodyLength(limits);
    const request = input instanceof globalThis.Request && init === undefined
      ? input
      : new globalThis.Request(input, init);
    const signal = AbortSignal.any([request.signal, stop.signal]);
    const target = parseHttpsUrl(request.url);
    if (target.origin !== targetOrigin) {
      throw new HpkeError("invalid_target", "logical target has the wrong HTTPS origin");
    }
    const method = parseMethod(request.method);
    const headers = copyEndToEndHeaders(request.headers);
    const head: RequestHead = {
      method,
      authority: target.host,
      path: `${target.pathname}${target.search}`,
      headers,
    };
    // Each call takes the key of its lease, so that a pinned and a discovered key share one path.
    let lease = await keySource.getKey(signal);
    if (stop.signal.aborted) { throw stateError(); }
    const requestClient = new Client(lease.serverKey, psk, pskId, limits);
    let envelope: RequestEnvelope | undefined;
    let finiteBody: Uint8Array | undefined;
    let streamBody: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      if (request.body !== null && isNodeRuntime() && supportsRequestStreaming()) {
        streamBody = request.body;
        envelope = makeStreamEnvelope(requestClient.beginStream(head), request.body, signal, lease);
      } else if (request.body !== null && !isNodeRuntime()) {
        const inspected = await inspectBody(request.body, maxRequestLength, signal);
        if (inspected.kind === "complete") {
          finiteBody = inspected.body;
          envelope = makeFiniteEnvelope(requestClient.protect({ ...head, body: inspected.body }));
        } else if (supportsRequestStreaming()) {
          streamBody = inspected.reader;
          try {
            envelope = makeStreamEnvelope(requestClient.beginStream(head), inspected.reader, signal, lease, inspected.read);
          } catch (error: unknown) {
            if (!isExpiredKey(error)) { cancelReader(inspected.reader, error); }
            throw error;
          }
        } else {
          cancelReader(inspected.reader, new HpkeError("request_too_large", "body exceeds the byte POST limit"));
          throw new HpkeError("request_too_large", "body exceeds the byte POST limit");
        }
      } else {
        const body = await readBodyBounded(request.body, maxRequestLength, signal);
        finiteBody = body;
        envelope = makeFiniteEnvelope(requestClient.protect({ ...head, body }));
      }
    } catch (error: unknown) {
      // The key can expire while the body arrives. A body in memory gets a new key below.
      if (!isExpiredKey(error)) { throw error; }
    } finally {
      requestClient.close();
    }

    if (envelope === undefined || !lease.valid()) {
      const expired = new HpkeError("discovery_expired", "key lifetime ended before protected POST");
      if (envelope !== undefined) {
        envelope.close(expired);
      } else if (streamBody !== undefined) {
        if ("releaseLock" in streamBody) { cancelReader(streamBody, expired); } else { requestCancel(streamBody, expired); }
      }
      if (finiteBody === undefined) { throw expired; }
      lease = await keySource.getKey(signal);
      const fresh = new Client(lease.serverKey, psk, pskId, limits);
      try {
        envelope = makeFiniteEnvelope(fresh.protect({ ...head, body: finiteBody }));
      } catch (error: unknown) {
        throw isExpiredKey(error) ? expired : error;
      } finally {
        fresh.close();
      }
      if (!lease.valid()) {
        envelope.close(expired);
        throw expired;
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
        throw new HpkeError("malformed_envelope", "response START is missing");
      }
      const pump = new RecordPump(outerResponse.body, envelope.intoOpener(), signal);
      try {
        const first = await pump.next();
        if (first?.kind !== "start") {
          throw new HpkeError("malformed_envelope", "response START is missing");
        }
        const webHeaders = headersToWeb(first.headers);
        if (first.mode === "finite") {
          while (await pump.next() !== undefined) {
            // The native opener keeps the finite body until checked END and outer EOF.
          }
          const finite = pump.finiteResponse;
          if (finite === undefined) {
            throw new HpkeError("malformed_envelope", "finite response body is missing");
          }
          pump.close();
          return new globalThis.Response(
            responseHasBody(method, finite.status) ? toArrayBuffer(finite.body ?? new Uint8Array()) : null,
            { status: finite.status, headers: webHeaders },
          );
        }
        const clear = new ReadableStream<Uint8Array>({
          start(controller) {
            pump.onAbort = (reason) => controller.error(reason);
          },
          async pull(controller) {
            try {
              let record = await pump.next();
              while (record?.kind === "end") { record = await pump.next(); }
              if (record === undefined) {
                controller.close();
                pump.close();
              } else if (record.kind === "sse_data") {
                controller.enqueue(record.block);
              } else {
                throw new HpkeError("malformed_envelope", "invalid SSE record order");
              }
            } catch (error: unknown) {
              pump.close(error);
            }
          },
          cancel(reason) {
            pump.close(reason);
          },
        });
        return new globalThis.Response(clear, { status: first.status, headers: webHeaders });
      } catch (error: unknown) {
        pump.close(error);
        throw error;
      }
    } finally {
      envelope.close();
    }
  };

  hpkeFetch.close = (): void => {
    if (!stop.signal.aborted) {
      stop.abort(stateError());
      psk.fill(0);
    }
  };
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

function isExpiredKey(error: unknown): boolean {
  return error instanceof HpkeError && error.code === "expired_key";
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) { return false; }
  for (let index = 0; index < left.byteLength; index += 1) {
    if (left[index] !== right[index]) { return false; }
  }
  return true;
}

interface RequestEnvelope {
  readonly body: Uint8Array | ReadableStream<Uint8Array>;
  intoOpener(): ResponseOpener;
  failure(): unknown;
  close(reason?: unknown): void;
}

function makeFiniteEnvelope(protectedRequest: ProtectedRequest): RequestEnvelope {
  return {
    body: protectedRequest.envelope,
    intoOpener: () => protectedRequest.intoOpener(),
    failure: () => undefined,
    close: () => protectedRequest.close(),
  };
}

function makeStreamEnvelope(
  writer: StreamRequestSealer,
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
    throw error;
  }
  let part: Uint8Array<ArrayBufferLike> = new Uint8Array();
  let offset = 0;
  let finished: StreamFinishedRequest | undefined;
  let closed = false;
  let startQueued = false;
  let failed: unknown;
  let controllerRef: ReadableStreamDefaultController<Uint8Array> | undefined;
  const close = (reason?: unknown): void => {
    if (closed) { return; }
    closed = true;
    signal.removeEventListener("abort", onAbort);
    writer.close();
    finished?.close();
    requestCancel(reader, reason);
    if (read !== undefined) { reader.releaseLock(); }
    if (reason !== undefined) {
      controllerRef?.error(reason);
    }
  };
  const onAbort = (): void => close(abortReason(signal));
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controllerRef = controller;
    },
    async pull(controller) {
      try {
        if (!startQueued) {
          if (!lease.valid()) {
            throw new HpkeError("discovery_expired", "key lifetime ended before protected POST START");
          }
          startQueued = true;
          controller.enqueue(writer.start);
          return;
        }
        while (true) {
          if (offset < part.byteLength) {
            const remaining = part.subarray(offset);
            const result = writer.push(remaining);
            if (result.consumed > remaining.byteLength ||
                (result.consumed === 0 && result.record === undefined)) {
              throw new HpkeError("malformed_envelope", "request writer made no progress");
            }
            offset += result.consumed;
            if (result.record !== undefined) {
              controller.enqueue(result.record);
              return;
            }
            continue;
          }
          const queued = read?.shift();
          if (queued !== undefined) {
            part = queued;
            offset = 0;
            continue;
          }
          const next = await reader.read();
          // TODO: An abort during the upload can reject with state_consumed, not with the reason of the signal.
          // onAbort closes this envelope, so this check throws state_consumed and failure() keeps it. The
          // caller throws failure() first, because Fetch gives a body error only as a TypeError. Check
          // the signal before this check. Source: https://fetch.spec.whatwg.org/#dom-global-fetch
          if (closed) { throw stateError(); }
          throwIfAborted(signal);
          if (next.done) {
            finished = writer.finish();
            controller.enqueue(finished.end);
            controller.close();
            reader.releaseLock();
            return;
          }
          part = next.value;
          offset = 0;
        }
      } catch (error: unknown) {
        failed = error;
        close(error);
      }
    },
    cancel: close,
    // With 0, pull and its lease check run only when the transport asks for START.
  }, { highWaterMark: 0 });
  signal.addEventListener("abort", onAbort, { once: true });
  if (signal.aborted) { onAbort(); }
  return {
    body,
    failure: () => failed,
    intoOpener() {
      if (finished === undefined) {
        throw new HpkeError("network_error", "outer transport ended before the request body");
      }
      return finished.intoOpener();
    },
    close,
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

async function inspectBody(
  body: ReadableStream<Uint8Array>,
  maximum: number,
  signal: AbortSignal,
): Promise<{ readonly kind: "complete"; readonly body: Uint8Array } |
           { readonly kind: "stream"; readonly reader: ReadableStreamDefaultReader<Uint8Array>; readonly read: Uint8Array[] }> {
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
        return { kind: "stream", reader, read };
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

class RecordPump {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #opener: ResponseOpener;
  readonly #signal: AbortSignal;
  #pending: Uint8Array = new Uint8Array();
  #offset = 0;
  #cut = FIRST_FEED_CUT;
  #closed = false;
  public finiteResponse: PlaintextResponse | undefined;
  public onAbort: ((reason: unknown) => void) | undefined;

  public constructor(body: ReadableStream<Uint8Array>, opener: ResponseOpener, signal: AbortSignal) {
    this.#reader = body.getReader();
    this.#opener = opener;
    this.#signal = signal;
    signal.addEventListener("abort", this.#abort, { once: true });
    if (signal.aborted) { this.#abort(); }
  }

  readonly #abort = (): void => {
    const reason = abortReason(this.#signal);
    this.close(reason);
  };

  public async next(): Promise<CheckedRecord | undefined> {
    if (this.#closed) {
      throw this.#signal.aborted ? abortReason(this.#signal) : stateError();
    }
    while (true) {
      if (this.#offset < this.#pending.byteLength) {
        const end = Math.min(this.#offset + this.#cut, this.#pending.byteLength);
        const { consumed, record } = this.#opener.feed(this.#pending.subarray(this.#offset, end));
        // A record that needs more bytes gets a cut twice as long, up to 64 KiB.
        this.#cut = record === undefined && this.#offset + consumed === end ? Math.min(this.#cut * 2, MAX_BUFFER_CHUNK) : FIRST_FEED_CUT;
        this.#offset += consumed;
        if (record !== undefined) {
          return record;
        }
        if (consumed === 0) {
          throw new HpkeError("malformed_envelope", "record reader made no progress");
        }
        continue;
      }
      this.#pending = new Uint8Array();
      this.#offset = 0;
      let result: ReadableStreamReadResult<Uint8Array>;
      try {
        result = await this.#reader.read();
      } catch (error: unknown) {
        if (this.#signal.aborted) { throw abortReason(this.#signal); }
        throw new HpkeError("network_error", "protected Fetch response body failed", { cause: error });
      }
      if (this.#signal.aborted) { throw abortReason(this.#signal); }
      if (this.#closed) { throw stateError(); }
      if (result.done) {
        this.finiteResponse = this.#opener.finishEof();
        return undefined;
      }
      this.#pending = result.value;
    }
  }

  public close(reason?: unknown): void {
    if (this.#closed) { return; }
    this.#closed = true;
    this.#signal.removeEventListener("abort", this.#abort);
    if (reason !== undefined) { this.onAbort?.(reason); }
    this.#opener.close();
    requestCancel(this.#reader, reason);
    this.#reader.releaseLock();
  }
}

function responseHasBody(method: Method, status: number): boolean {
  return method !== "HEAD" && !BODYLESS_RESPONSE_STATUSES.has(status);
}

function copyEndToEndHeaders(headers: Headers): readonly Header[] {
  requireIdentityContentCoding(headers.get("content-encoding"), "logical request");
  const excluded = new Set(["accept-encoding", "content-length", ...requireFacts().connectionFields]);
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
  for (const field of fields) {
    if (field.name === "content-encoding") {
      requireIdentityContentCoding(field.value, "authenticated response");
    }
  }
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

function requireIdentityContentCoding(value: string | null, message: string): void {
  if (
    value !== null &&
    value.split(",").some((coding) => coding.trim().toLowerCase() !== "identity")
  ) {
    throw new HpkeError(
      "inner_content_encoding",
      `${message} supports only identity content coding`,
    );
  }
}

function parseMethod(value: string): Method {
  if (isMethod(value)) {
    return value;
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
  cancelReader(inspected.reader, error);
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
