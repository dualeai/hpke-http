import { Client, ProtocolError, ResponseOpener, ServerKey, StateError, checkTrustedRoots, normalizeLimits, ownedBytes } from "./index.js";
import type { CheckedRecord, Header, Limits, Method, ProtectedRequest, RequestHead, Response as PlaintextResponse, StreamFinishedRequest, StreamRequestSealer } from "./index.js";
import { isMethod } from "./method.js";

/** Media type of an outer protected request envelope. */
export const REQUEST_MEDIA_TYPE = "message/hpke-http-request";

/** Media type of an outer protected response envelope. */
export const RESPONSE_MEDIA_TYPE = "message/hpke-http-response";

const DEFAULT_MAX_BODY_LENGTH = 8 * 1024 * 1024;
const MAX_BUFFER_CHUNK = 64 * 1024;
// The first cut of a reply record. The browser module copies each cut, also the bytes after the record.
const FIRST_FEED_CUT = 4 * 1024;
// The largest key record, equal to MAX_KEY_RECORD_LEN in the Rust engine.
const MAX_KEY_RECORD = 6671;
const KEY_MEDIA_TYPE = "application/octet-stream";

const NON_FORWARDABLE_REQUEST_HEADERS = new Set([
  "accept-encoding",
  "connection",
  "content-length",
  "expect",
  "host",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authentication-info",
  "proxy-authorization",
  "proxy-connection",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
]);

const FETCH_HIDDEN_RESPONSE_HEADERS = new Set(["set-cookie", "set-cookie2"]);

const BODYLESS_RESPONSE_STATUSES = new Set([204, 205, 304]);

/** Fetch-compatible outer transport accepted for dependency injection. */
export type FetchTransport = typeof globalThis.fetch;

/**
 * Stable failures of the Fetch adapter.
 *
 * - `invalid_target`: wrong endpoint or `targetOrigin`, or a request URL with
 *   another origin.
 * - `request_too_large`: the body is above `maxBodyLength`, and the runtime cannot
 *   stream it. A streamed body above `maxRequestBytes` gives `ProtocolError` with
 *   `limit_exceeded`.
 * - `network_error`: no Fetch function, or the POST or its reply failed.
 * - `outer_status`, `outer_content_type`, `outer_content_encoding`: the reply is
 *   not a protected envelope.
 * - `inner_content_encoding`: the request or the checked reply has a content
 *   coding other than identity.
 * - `invalid_inner_response`: Web Fetch cannot represent the checked reply.
 * - `discovery_network`, `discovery_status`, `discovery_response`: the key GET
 *   failed, its status was not 200, or the client cannot use its answer. With a
 *   discovered key, a wrong request field also gives `discovery_response`.
 * - `discovery_expired`: the key lease ended before the protected POST started.
 * - `untrusted_key`, `expired_key`, `unsupported_key_record`: no trusted root
 *   signed the record, its end date passed, or it has another version or key type.
 */
export type FetchTransportErrorCode =
  | "invalid_target"
  | "request_too_large"
  | "network_error"
  | "outer_status"
  | "outer_content_type"
  | "outer_content_encoding"
  | "inner_content_encoding"
  | "invalid_inner_response"
  | "discovery_network"
  | "discovery_status"
  | "discovery_response"
  | "discovery_expired"
  | "untrusted_key"
  | "expired_key"
  | "unsupported_key_record";

/** A transport or logical-message error from the Fetch adapter. */
export class FetchTransportError extends Error {
  /** Stable failure code. */
  public readonly code: FetchTransportErrorCode;
  /** HTTP status of a refused key GET. Only `discovery_status` sets it. */
  public readonly statusCode?: number;

  public constructor(code: FetchTransportErrorCode, message: string, options?: ErrorOptions, statusCode?: number) {
    super(message, options);
    this.name = "FetchTransportError";
    this.code = code;
    if (statusCode !== undefined) { this.statusCode = statusCode; }
  }
}

/** One checked server key with a service-set lease that starts before GET. */
export interface DiscoveredKeyLease {
  /** The checked server key. */
  readonly serverKey: ServerKey;
  /** Whether the lease has time left and the key has not reached its end date at this call. */
  valid(): boolean;
}

class KeyLease implements DiscoveredKeyLease {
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

/** Options of one shared endpoint. */
export interface DiscoveredEndpointOptions {
  /**
   * Root public keys of the service as PEM text, written in the client code.
   * The client uses only a server key that one of them signed.
   */
  readonly trustedRoots: readonly string[];
  /** Function for the key GET and the POST. It must obey `signal`. The default is `globalThis.fetch`. */
  readonly fetch?: FetchTransport;
  /**
   * Time limit of one key GET in milliseconds, above 0 and at most 2,147,483,647.
   * The default is 10,000. After this time the call rejects with an `Error` that
   * has no code.
   */
  readonly getTimeoutMs?: number;
}

/**
 * One HTTPS endpoint, trusted Fetch function, and shared key lease.
 *
 * Keep one object for each endpoint URL and share it between clients. Close it
 * when no client uses it.
 */
export class DiscoveredEndpoint {
  private readonly endpointUrl: URL;
  private readonly fetchTransport: FetchTransport;
  private readonly getTimeoutMs: number;
  private readonly trustedRoots: readonly string[];
  private key: KeyLease | undefined;
  private pending: Promise<KeyLease> | undefined;
  private controller: AbortController | undefined;
  private closed = false;

  /**
   * @param endpoint - Full HTTPS URL with no query, fragment, or credentials.
   * @throws `FetchTransportError` with `invalid_target` for a wrong URL, or
   * `network_error` if there is no Fetch function. A wrong root list throws
   * `TypeError`, and a time limit that is not a finite number above 0 throws
   * `RangeError`.
   */
  public constructor(endpoint: string, options: DiscoveredEndpointOptions) {
    this.endpointUrl = parseKeyEndpoint(endpoint);
    // JavaScript callers can leave the option out.
    const trustedRoots: unknown = (options as DiscoveredEndpointOptions | undefined)?.trustedRoots;
    if (!Array.isArray(trustedRoots) || trustedRoots.length === 0 || !trustedRoots.every((root) => typeof root === "string")) {
      throw new TypeError("trustedRoots must be a list of root public keys as PEM text");
    }
    this.trustedRoots = [...trustedRoots];
    this.fetchTransport = options.fetch ?? globalThis.fetch;
    if (typeof this.fetchTransport !== "function") {
      throw new FetchTransportError("network_error", "native Fetch is unavailable; provide options.fetch");
    }
    this.getTimeoutMs = options.getTimeoutMs ?? 10_000;
    if (!Number.isFinite(this.getTimeoutMs) || this.getTimeoutMs <= 0) {
      throw new RangeError("key GET timeout must be positive");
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
   * A failed GET rejects with `FetchTransportError`, and a timeout with an `Error`
   * that has no code. An invalid root key rejects with `ProtocolError`
   * (`invalid_configuration`) before the GET. A closed endpoint rejects with
   * `StateError`.
   */
  public async getKey(signal: AbortSignal): Promise<DiscoveredKeyLease> {
    if (this.closed) { throw new StateError(); }
    throwIfAborted(signal);
    if (this.key !== undefined && this.key.valid()) { return this.key; }
    if (this.pending === undefined) {
      checkTrustedRoots(this.trustedRoots);
      const controller = new AbortController();
      this.controller = controller;
      const startedMonotonic = performance.now();
      const startedWall = Date.now();
      const timeout = setTimeout(() => controller.abort(new Error("key GET timed out")), this.getTimeoutMs);
      const pending = fetchKey(this.fetchTransport, this.endpointUrl, this.trustedRoots, controller.signal).then((serverKey): KeyLease => {
        if (this.closed) { throw new StateError(); }
        const key = new KeyLease(serverKey, startedMonotonic, startedWall);
        if (!key.valid()) {
          throw new FetchTransportError("discovery_response", "key GET consumed its lifetime");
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
   * This call is idempotent. Close clients that use this source separately.
   */
  public close(): void {
    if (this.closed) { return; }
    this.closed = true;
    this.key = undefined;
    this.controller?.abort(new StateError());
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

/** Share one discovered key or use one fixed server public key file (PEM text) with no GET. */
export type HpkeKeySource =
  | DiscoveredEndpoint
  | { readonly kind: "pin"; readonly publicKey: string };

interface HpkeFetchCommonConfiguration {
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

/** Use a shared endpoint source or one fixed key with its full HTTPS endpoint. */
export type HpkeFetchConfiguration = HpkeFetchCommonConfiguration & (
  | { readonly key: DiscoveredEndpoint; readonly endpoint?: never; readonly fetch?: never }
  | {
      readonly key: Exclude<HpkeKeySource, DiscoveredEndpoint>;
      /** Full HTTPS URL with no query, fragment, or credentials. */
      readonly endpoint: string;
      /** Inject a Fetch-compatible transport. The default is `globalThis.fetch`. */
      readonly fetch?: FetchTransport;
    }
);

/** A Fetch-shaped client with checked live SSE and finite replies. */
export interface HpkeFetch {
  /**
   * Protect one logical request. Finite replies pass END and outer EOF before
   * return. SSE returns after checked START. Each body block passes its own
   * check before delivery. A bad record, transport failure, or EOF before END
   * makes a later body read fail. Normal completion needs END and outer EOF.
   *
   * `FetchTransportError` reports a wrong target, a failed key GET or exchange,
   * and a body that is too long to buffer. `ProtocolError` reports protocol
   * failures, and a streamed body or a reply above a limit. `StateError` means
   * that this function or its shared endpoint is closed. Before return these
   * reject the call; after return they fail a body read.
   */
  // TODO: A project without the DOM lib gets a type error from RequestInfo in fetch.d.ts. Only the DOM and
  // WebWorker libs declare RequestInfo, and tsconfig.json adds DOM, so the build shows no error. Write
  // `string | URL | Request`, the input type of fetch in @types/node.
  // Source: https://github.com/microsoft/TypeScript-DOM-lib-generator/blob/main/baselines/dom.generated.d.ts
  (input: RequestInfo | URL, init?: RequestInit): Promise<globalThis.Response>;

  /**
   * Stop new calls and release native credential copies. An upload that waits for
   * body bytes and a live reply end with `StateError`. A POST that waits for the
   * server can stay open; abort its signal to stop it now. This does not close a
   * shared `DiscoveredEndpoint`. This operation is idempotent.
   */
  close(): void;
}

/**
 * Create an HPKE-aware function backed by the runtime's native Fetch
 * and the shared Rust protocol engine.
 *
 * The returned function uses the URL, method, headers, body, and signal from a
 * Fetch request input. A shared source gets one public key for its lease;
 * a pin sends no GET. It sends one protected POST with a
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
 * @throws `FetchTransportError` with `invalid_target` or `network_error`,
 * `ProtocolError` with `invalid_configuration` for an invalid PSK, ID, limit, or
 * pinned key, or `TypeError` for a wrong type or a shared source with its own
 * `endpoint` or `fetch`. A pinned key needs `initialize()` first.
 */
export function createHpkeFetch(configuration: HpkeFetchConfiguration): HpkeFetch {
  const limits = normalizeLimits(configuration.limits ?? {});
  const source = configuration.key instanceof DiscoveredEndpoint ? configuration.key : undefined;
  if (source !== undefined && configuration.fetch !== undefined) {
    throw new TypeError("the shared endpoint owns Fetch");
  }
  const transport = source?.transport ?? configuration.fetch ?? globalThis.fetch;
  if (typeof transport !== "function") {
    throw new FetchTransportError(
      "network_error",
      "native Fetch is unavailable; provide configuration.fetch",
    );
  }
  if (source !== undefined && configuration.endpoint !== undefined) {
    throw new TypeError("the shared source owns the endpoint");
  }
  const endpoint = source?.endpoint ?? parseKeyEndpoint(configuration.endpoint ?? "");
  const targetOrigin = configuration.targetOrigin === undefined
    ? endpoint.origin
    : parseTargetOrigin(configuration.targetOrigin);
  const psk = ownedBytes(configuration.psk, "psk");
  const pskId = ownedBytes(configuration.pskId, "pskId");
  if (psk.byteLength < 32 || pskId.byteLength < 1 || pskId.byteLength > 255 || bytesEqual(psk, pskId)) {
    throw new ProtocolError("invalid_configuration", "invalid PSK or PSK identity");
  }
  let pinnedClient: Client | undefined;
  if (source === undefined) {
    const key = configuration.key;
    if (!("kind" in key) || key.kind !== "pin") {
      throw new TypeError("key must be a shared source or a tagged pin");
    }
    pinnedClient = new Client(ServerKey.pinned(key.publicKey), psk, pskId, limits);
  }
  const maxRequestLength = limits.maxBodyLength ?? DEFAULT_MAX_BODY_LENGTH;
  const active = new Set<RecordPump>();
  const activeUploads = new Set<(reason?: unknown) => void>();
  let closed = false;

  const hpkeFetch = async (
    input: RequestInfo | URL,
    init?: RequestInit,
  ): Promise<globalThis.Response> => {
    if (closed) {
      throw new StateError();
    }

    // TODO: A Request with a used body goes out with an empty body, but fetch() throws a TypeError for it.
    // This shortcut skips the Request constructor and its check for a used body, and a used body with no
    // lock reads as empty below. Throw a TypeError when request.bodyUsed is true.
    // Source: https://fetch.spec.whatwg.org/#dom-request
    const request = input instanceof globalThis.Request && init === undefined
      ? input
      : new globalThis.Request(input, init);
    const target = parseHttpsUrl(request.url);
    if (target.origin !== targetOrigin) {
      throw new FetchTransportError("invalid_target", "logical target has the wrong HTTPS origin");
    }
    const method = parseMethod(request.method);
    const headers = copyEndToEndHeaders(request.headers);
    const head: RequestHead = {
      method,
      authority: target.host,
      path: `${target.pathname}${target.search}`,
      headers,
    };
    let lease = source === undefined ? undefined : await source.getKey(request.signal);
    let requestClient = pinnedClient;
    if (lease !== undefined) {
      if (closed) { throw new StateError(); }
      try {
        requestClient = new Client(lease.serverKey, psk, pskId, limits);
      } catch (error: unknown) {
        throw unusableKey(error);
      }
    }
    if (requestClient === undefined) { throw new StateError(); }
    let envelope: RequestEnvelope | undefined;
    let finiteBody: Uint8Array | undefined;
    let streamBody: ReadableStream<Uint8Array> | ReadableStreamDefaultReader<Uint8Array> | undefined;
    try {
      if (request.body !== null && isNodeRuntime() && supportsRequestStreaming()) {
        streamBody = request.body;
        envelope = makeStreamEnvelope(requestClient.beginStream(head), request.body, request.signal, lease);
      } else if (request.body !== null && !isNodeRuntime()) {
        const inspected = await inspectBody(request.body, maxRequestLength, request.signal);
        if (inspected.kind === "complete") {
          finiteBody = inspected.body;
          envelope = makeFiniteEnvelope(requestClient.protect({ ...head, body: inspected.body }));
        } else if (supportsRequestStreaming()) {
          streamBody = inspected.reader;
          try {
            envelope = makeStreamEnvelope(requestClient.beginStream(head), inspected.reader, request.signal, lease, inspected.read);
          } catch (error: unknown) {
            if (!isExpiredKey(error)) { cancelReader(inspected.reader, error); }
            throw error;
          }
        } else {
          cancelReader(inspected.reader, new FetchTransportError("request_too_large", "body exceeds the byte POST limit"));
          throw new FetchTransportError("request_too_large", "body exceeds the byte POST limit");
        }
      } else {
        const body = await readBodyBounded(request.body, maxRequestLength, request.signal);
        finiteBody = body;
        envelope = makeFiniteEnvelope(requestClient.protect({ ...head, body }));
      }
    } catch (error: unknown) {
      if (lease === undefined) { throw error; }
      // The key can expire while the body arrives. A body in memory gets a new key below.
      if (!isExpiredKey(error)) { throw unusableKey(error); }
    } finally {
      if (lease !== undefined) { requestClient.close(); }
    }

    if (envelope === undefined || (lease !== undefined && !lease.valid())) {
      const expired = new FetchTransportError("discovery_expired", "key lifetime ended before protected POST");
      if (envelope !== undefined) {
        envelope.close(expired);
      } else if (streamBody !== undefined) {
        if ("releaseLock" in streamBody) { cancelReader(streamBody, expired); } else { requestCancel(streamBody, expired); }
      }
      if (finiteBody === undefined || source === undefined) { throw expired; }
      lease = await source.getKey(request.signal);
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

    activeUploads.add(envelope.close);
    try {
      if (closed) { throw new StateError(); }
      let outerResponse: globalThis.Response;
      try {
        outerResponse = await sendEnvelope(
          transport,
          endpoint,
          envelope.body,
          request.signal,
        );
      } catch (error: unknown) {
        throw envelope.failure() ?? error;
      }
      activeUploads.delete(envelope.close);
      validateOuterResponse(outerResponse);
      if (outerResponse.body === null) {
        throw new ProtocolError("malformed_envelope", "response START is missing");
      }
      const pump = new RecordPump(outerResponse.body, envelope.intoOpener(), request.signal, active);
      active.add(pump);
      try {
        const first = await pump.next();
        if (first?.kind !== "start") {
          throw new ProtocolError("malformed_envelope", "response START is missing");
        }
        const webHeaders = headersToWeb(first.headers);
        if (first.mode === "finite") {
          while (await pump.next() !== undefined) {
            // The native opener keeps the finite body until checked END and outer EOF.
          }
          const finite = pump.finiteResponse;
          if (finite === undefined) {
            throw new ProtocolError("malformed_envelope", "finite response body is missing");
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
                throw new ProtocolError("malformed_envelope", "invalid SSE record order");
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
      activeUploads.delete(envelope.close);
      envelope.close();
    }
  };

  hpkeFetch.close = (): void => {
    if (!closed) {
      closed = true;
      for (const pump of active) {
        pump.close(new StateError());
      }
      for (const stop of activeUploads) {
        stop(new StateError());
      }
      pinnedClient?.close();
      psk.fill(0);
    }
  };
  return hpkeFetch;
}

function parseKeyEndpoint(input: string): URL {
  if (typeof input !== "string" || input.includes("?") || input.includes("#")) {
    throw new FetchTransportError("invalid_target", "key endpoint must be one HTTPS URL without query or fragment");
  }
  return parseHttpsUrl(input);
}

function parseTargetOrigin(input: string): string {
  if (typeof input !== "string" || input.includes("?") || input.includes("#")) {
    throw new FetchTransportError("invalid_target", "logical origin must be one HTTPS origin");
  }
  const url = parseHttpsUrl(input);
  if (url.pathname !== "/") {
    throw new FetchTransportError("invalid_target", "logical origin must have no path");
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
  } catch {
    if (signal.aborted) { throw abortReason(signal); }
    throw new FetchTransportError("discovery_network", "key GET failed");
  }
  if (response.status !== 200) {
    refuse(response.body, new FetchTransportError(
      "discovery_status", "key endpoint returned an invalid status", undefined, response.status,
    ));
  }
  const type = response.headers.get("content-type")?.split(";", 1)[0]?.trim().toLowerCase();
  const coding = response.headers.get("content-encoding");
  if (type !== KEY_MEDIA_TYPE || (coding !== null && coding.trim().toLowerCase() !== "identity")) {
    refuse(response.body, new FetchTransportError("discovery_response", "key endpoint returned invalid key bytes"));
  }
  let record: Uint8Array;
  try {
    record = await readBodyBounded(response.body, MAX_KEY_RECORD, signal);
  } catch (error: unknown) {
    if (signal.aborted) { throw abortReason(signal); }
    if (error instanceof FetchTransportError && error.code === "request_too_large") {
      throw new FetchTransportError("discovery_response", `key record exceeds ${String(MAX_KEY_RECORD)} bytes`);
    }
    throw new FetchTransportError("discovery_network", "key GET body failed");
  }
  try {
    return ServerKey.fromRecord(record, trustedRoots);
  } catch (error: unknown) {
    if (error instanceof ProtocolError) {
      switch (error.code) {
        case "malformed_envelope":
          throw new FetchTransportError("discovery_response", "key endpoint returned an invalid key record");
        case "untrusted_key":
        case "expired_key":
        case "unsupported_key_record":
          throw new FetchTransportError(error.code, error.message);
      }
    }
    throw error;
  }
}

function isExpiredKey(error: unknown): boolean {
  return error instanceof ProtocolError && error.code === "expired_key";
}

/** Map a configuration or crypto error to a discovery fault, also for a wrong request field. */
function unusableKey(error: unknown): unknown {
  return error instanceof ProtocolError && (error.code === "invalid_configuration" || error.code === "crypto_failure")
    ? new FetchTransportError("discovery_response", "the server key or a request field is not valid")
    : error;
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
  lease?: DiscoveredKeyLease,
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
          if (lease !== undefined && !lease.valid()) {
            throw new FetchTransportError("discovery_expired", "key lifetime ended before protected POST START");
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
              throw new ProtocolError("malformed_envelope", "request writer made no progress");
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
          // TODO: An abort during the upload can reject with StateError, not with the reason of the signal.
          // onAbort closes this envelope, so this check throws StateError and failure() keeps it. The
          // caller throws failure() first, because Fetch gives a body error only as a TypeError. Check
          // the signal before this check. Source: https://fetch.spec.whatwg.org/#dom-global-fetch
          if (closed) { throw new StateError(); }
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
        throw new FetchTransportError("network_error", "outer transport ended before the request body");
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
    throw new FetchTransportError("network_error", "protected Fetch request failed", {
      cause: error,
    });
  }
}

function validateOuterResponse(response: globalThis.Response): void {
  if (response.status !== 200) {
    refuse(response.body, new FetchTransportError(
      "outer_status",
      `protected endpoint returned outer status ${String(response.status)}`,
    ));
  }
  const contentType = response.headers.get("content-type")?.trim().toLowerCase();
  if (contentType !== RESPONSE_MEDIA_TYPE) {
    refuse(response.body, new FetchTransportError(
      "outer_content_type",
      `protected endpoint must return ${RESPONSE_MEDIA_TYPE}`,
    ));
  }
  const contentEncoding = response.headers.get("content-encoding");
  if (contentEncoding !== null && contentEncoding.trim().toLowerCase() !== "identity") {
    refuse(response.body, new FetchTransportError("outer_content_encoding", "protected envelope must not use content encoding"));
  }
}

class RecordPump {
  readonly #reader: ReadableStreamDefaultReader<Uint8Array>;
  readonly #opener: ResponseOpener;
  readonly #signal: AbortSignal;
  readonly #registry: Set<RecordPump>;
  #pending: Uint8Array = new Uint8Array();
  #offset = 0;
  #cut = FIRST_FEED_CUT;
  #closed = false;
  public finiteResponse: PlaintextResponse | undefined;
  public onAbort: ((reason: unknown) => void) | undefined;

  public constructor(body: ReadableStream<Uint8Array>, opener: ResponseOpener, signal: AbortSignal, registry: Set<RecordPump>) {
    this.#reader = body.getReader();
    this.#opener = opener;
    this.#signal = signal;
    this.#registry = registry;
    signal.addEventListener("abort", this.#abort, { once: true });
    if (signal.aborted) { this.#abort(); }
  }

  readonly #abort = (): void => {
    const reason = abortReason(this.#signal);
    this.close(reason);
  };

  public async next(): Promise<CheckedRecord | undefined> {
    if (this.#closed) {
      throw this.#signal.aborted ? abortReason(this.#signal) : new StateError();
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
          throw new ProtocolError("malformed_envelope", "record reader made no progress");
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
        throw new FetchTransportError("network_error", "protected Fetch response body failed", { cause: error });
      }
      if (this.#signal.aborted) { throw abortReason(this.#signal); }
      if (this.#closed) { throw new StateError(); }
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
    this.#registry.delete(this);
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
  const excluded = new Set(NON_FORWARDABLE_REQUEST_HEADERS);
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
    throw new FetchTransportError(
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
    throw new FetchTransportError(
      "inner_content_encoding",
      `${message} supports only identity content coding`,
    );
  }
}

function parseMethod(value: string): Method {
  if (isMethod(value)) {
    return value;
  }
  throw new ProtocolError("unsupported_method", "request method is not supported by hpke-http");
}

function parseHttpsUrl(input: string | URL): URL {
  let url: URL;
  try {
    url = new URL(input);
  } catch (error: unknown) {
    throw new FetchTransportError("invalid_target", "protected requests require an absolute URL", {
      cause: error,
    });
  }
  if (url.protocol !== "https:" || url.username !== "" || url.password !== "") {
    throw new FetchTransportError(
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
  const error = new FetchTransportError("request_too_large", "buffered Fetch body exceeds the configured limit");
  cancelReader(inspected.reader, error);
  throw error;
}

/** Cancel the body of a reader that this module holds, then give the lock back. */
function cancelReader(reader: ReadableStreamDefaultReader<Uint8Array>, reason: unknown): void {
  requestCancel(reader, reason);
  reader.releaseLock();
}

function refuse(body: ReadableStream<Uint8Array> | null, error: FetchTransportError): never {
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
