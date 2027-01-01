import type * as Native from "../_native/index.js";
import { PACKAGE_VERSION } from "./_package-version.js";

/** Version of this npm package. The native module must have the same version. */
export { PACKAGE_VERSION };

/** HTTP methods that the protocol supports. */
export type Method = "GET" | "POST" | "PUT" | "PATCH" | "DELETE" | "HEAD" | "OPTIONS";

/** One HTTP field. A repeated name gives one entry for each value, in order. */
export interface Header {
  /** The name, in lowercase: the engine refuses `Content-Type`. */
  readonly name: string;

  /** Only printable ASCII and tabs, with no space or tab at the start or end. */
  readonly value: string;
}

/** The head of a request: from the app on the client, and checked on the server. */
export interface RequestHead {
  /** Supported HTTP method. */
  readonly method: Method;

  /** RFC 3986 host and optional decimal port, without user information. */
  readonly authority: string;

  /** Absolute path plus optional query, or `*` for `OPTIONS`. */
  readonly path: string;

  /**
   * Ordered end-to-end fields. The default is an empty field section. On the server, the first one is the `date`
   * that the client library wrote.
   */
  readonly headers?: readonly Header[];
}

/** The head of a reply with server-sent events (SSE). */
export interface ResponseHead {
  /** HTTP status, 200. */
  readonly status: number;

  /** Ordered end-to-end fields. */
  readonly headers: readonly Header[];
}

/** One whole finite reply. */
export interface Response {
  /** Final status from 200 through 599. */
  readonly status: number;

  /** Ordered end-to-end fields. */
  readonly headers: readonly Header[];

  /** Whole clear body. */
  readonly body: Uint8Array;
}

/**
 * What a {@link ResponseReader} gives.
 *
 * - `head`: the head of an SSE reply.
 * - `sse`: clear bytes of the event stream. An event can come in many parts.
 * - `finite`: a whole reply of any other kind. It comes only after the end of the body.
 */
export type ResponsePart =
  | ({ readonly kind: "head" } & ResponseHead)
  | { readonly kind: "sse"; readonly bytes: Uint8Array }
  | ({ readonly kind: "finite" } & Response);

/**
 * Optional limits of one client or server. An omitted value selects the default of the engine.
 * All sizes count bytes. Every value can be zero except `maxRequestBytes`,
 * which must be at least one. The engine refuses a value above its hard maximum.
 * The {@link https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits | limit table}
 * gives each default and hard maximum.
 */
export interface Limits {
  /**
   * Body bytes of a finite reply, one SSE event that the server writes, one received message of a socket, or a
   * request body that the library holds whole: `Client.protect` and `readToEnd`. In a browser, the Fetch function sends
   * a larger request body as a stream. If the browser cannot do this, the call fails with `request_too_large`.
   */
  readonly maxBodyLength?: number;

  /** Combined field-name and field-value bytes of one message. */
  readonly maxHeaderBytes?: number;

  /** Number of fields per message. */
  readonly maxHeaderCount?: number;

  /** Combined authority and path bytes. */
  readonly maxTargetLength?: number;

  /** Total clear request body bytes. */
  readonly maxRequestBytes?: number;
}

/**
 * One server key pair as PEM text.
 *
 * JavaScript cannot erase a string, so move `privateKey` into protected
 * storage and do not keep other copies.
 */
export interface KeyPair {
  /** Server private key file. */
  readonly privateKey: string;

  /** Server public key file. It also holds the key ID. */
  readonly publicKey: string;
}

// The codes of the engine come as text, so the compiler cannot check them. If rust/hpke-http/src/error.rs gets a new
// code, add it here and to the table.
/**
 * Each failure code of this package. See the
 * {@link https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes | table of error codes}.
 */
export type HpkeErrorCode =
  | "invalid_configuration"
  | "limit_exceeded"
  | "malformed_envelope"
  | "unsupported_suite"
  | "unsupported_method"
  | "unknown_recipient_key"
  | "invalid_credential"
  | "authentication_failed"
  | "replay_rejected"
  | "invalid_request_time"
  | "clock_unavailable"
  | "entropy_unavailable"
  | "untrusted_key"
  | "expired_key"
  | "unsupported_key_record"
  | "crypto_failure"
  | "state_consumed"
  | "initialization_failed"
  | "native_error"
  | "invalid_target"
  | "request_too_large"
  | "network_error"
  | "outer_status"
  | "outer_content_type"
  | "outer_content_encoding"
  | "outer_subprotocol"
  | "outer_closed"
  | "socket_refused"
  | "inner_content_encoding"
  | "invalid_inner_response"
  | "discovery_network"
  | "discovery_status"
  | "discovery_response"
  | "discovery_expired";

/**
 * An error of this package. Use `code` for control flow: see the
 * {@link https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes | table of error codes}. A wrong argument
 * can also throw `TypeError` or `RangeError`, and a time limit gives a `DOMException` named `TimeoutError`.
 *
 * The message contains no clear text and no credential. The message of `native_error` is internal text:
 * do not send it to a peer.
 */
export class HpkeError extends Error {
  /** Stable language-neutral failure code. */
  public readonly code: HpkeErrorCode;
  /** HTTP status of a refused key GET, POST or socket: `discovery_status`, `outer_status` and `socket_refused`. */
  public readonly statusCode?: number;
  /** Close code of the server for `outer_closed`, or the code for your own Close after `SocketReader.read`. */
  public readonly closeCode?: number;
  /** The whole reply in place of a socket. Only `socket_refused` sets it. */
  public readonly response?: globalThis.Response;

  public constructor(code: HpkeErrorCode, message: string, options?: ErrorOptions & {
    readonly statusCode?: number; readonly closeCode?: number; readonly response?: globalThis.Response;
  }) {
    super(message, options);
    this.name = "HpkeError";
    this.code = code;
    if (options?.statusCode !== undefined) { this.statusCode = options.statusCode; }
    if (options?.closeCode !== undefined) { this.closeCode = options.closeCode; }
    if (options?.response !== undefined) { this.response = options.response; }
  }
}

/**
 * The server refuses a request. This error has what you send to the client.
 *
 * Without `reply`, send a plain reply with `status` and no body. With it, send `reply` as the body of an outer reply
 * with status 200 and the type `RESPONSE_MEDIA_TYPE`; `status` is the status inside. For a socket, send `reply` as one
 * message, if there is one, and close the outer WebSocket with `closeCode`. `code` is for the log of the server: do not
 * send it.
 *
 * It can come before the end of an upload. After the reply, your HTTP server must then read the rest and drop it for a
 * limited time, or close the connection: see "Resources" in the
 * {@link https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties | server duties}.
 */
export class RefusalError extends HpkeError {
  /** Status of the plain reply, or of the reply inside `reply`. */
  public readonly status: number;
  /** Protected reply, if the start of the request opened. */
  public readonly reply: Uint8Array | undefined;
  /** Code for the outer WebSocket. */
  declare public readonly closeCode: number;

  public constructor(
    code: HpkeErrorCode, message: string, status: number, reply: Uint8Array | undefined, closeCode: number,
  ) {
    super(code, message, { closeCode });
    this.name = "RefusalError";
    this.status = status;
    this.reply = reply;
  }
}

/** The object was closed or already used. @internal */
export function stateError(): HpkeError {
  return new HpkeError("state_consumed", "the object is closed or already used");
}

/**
 * What the WASM module and the Node add-on both have. Only the add-on has `seedRandom`: a client calls it early, so
 * that its first request does not wait for the random source. See `seed_random` in `addon/src/lib.rs`.
 */
type NativeModule = Omit<typeof Native, "__napiBindingTarget" | "seedRandom"> & { seedRandom?(): void };

/** What a reader gives. In the WASM module it is a class object, which holds memory until `free`. */
type Part = Native.Part & { free?(): void };

/** Values of the Rust engine, see `facts` in `boundary.rs`. */
interface Facts {
  readonly maxKeyRecordLength: number;
  readonly defaultMaxBodyLength: number;
  /** The wait for the Close of the peer. */
  readonly socketCloseSeconds: number;
  /** The quiet time before a ping. */
  readonly socketPingSeconds: number;
  /** The pings with no answer that end a socket. */
  readonly socketPings: number;
  readonly methods: readonly string[];
  readonly connectionFields: readonly string[];
}

let nativeModule: NativeModule | undefined;
let engineFacts: Facts | undefined;

/** @internal */
export function installNative(module: NativeModule): void {
  const [version, keyRecord, body, socketClose, socketPing, socketPings, methods = "", ...connectionFields] =
    module.facts().split(" ");
  if (version !== PACKAGE_VERSION) {
    throw new HpkeError("initialization_failed", `hpke-http ${PACKAGE_VERSION} has an engine of version ${String(version)}`);
  }
  if (nativeModule !== undefined && nativeModule !== module) {
    throw new HpkeError("initialization_failed", "hpke-http was already initialized with another module");
  }
  nativeModule = module;
  engineFacts = {
    maxKeyRecordLength: Number(keyRecord),
    defaultMaxBodyLength: Number(body),
    socketCloseSeconds: Number(socketClose),
    socketPingSeconds: Number(socketPing),
    socketPings: Number(socketPings),
    methods: methods.split(","),
    connectionFields,
  };
}

/** @internal */
export function requireFacts(): Facts {
  requireNative();
  return engineFacts as Facts;
}

/** Return whether `initialize()` is complete. */
export function isInitialized(): boolean {
  return nativeModule !== undefined;
}

/**
 * The native object of one wrapper, until it is used up, closed, or ended by an error.
 *
 * `free` clears its secrets and gives the memory of the browser module back, because no garbage collector does it.
 */
class Handle<T extends { free(): void }> {
  #native: T | undefined;

  public constructor(native: T) { this.#native = native; }

  /** Call the native object. It stays open, also after an error. */
  public call<R>(work: (native: T) => R): R {
    const native = this.#native;
    if (native === undefined) { throw stateError(); }
    return callNative(() => work(native));
  }

  /** Call a reader or a writer. An error ends it. */
  public step<R>(work: (native: T) => R): R {
    try {
      return this.call(work);
    } catch (error: unknown) {
      this.free();
      throw error;
    }
  }

  /** Make the last call. */
  public end<R>(work: (native: T) => R): R {
    try {
      return this.call(work);
    } finally {
      this.free();
    }
  }

  /** Drop the native object. A second call has no effect. */
  public free(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Read an object that has only values to take, then free it. */
function unpack<T extends { free?(): void }, R>(native: T, read: (native: T) => R): R {
  try {
    return callNative(() => read(native));
  } finally {
    native.free?.();
  }
}

/**
 * Generate a server key pair with Web Crypto or operating-system entropy.
 *
 * An operator signs the public key with the Python command `python -m hpke_http.keys sign`.
 *
 * @param keyId - Number from 0 to 255. It is public, and each request shows it. Give an ID to a new key only after
 * you deleted the old private key with this ID.
 * @throws {@link HpkeError} with `invalid_configuration` for another ID,
 * `entropy_unavailable` when secure entropy fails, or `crypto_failure` if the
 * crypto library fails.
 */
export function generateKeyPair(keyId: number): KeyPair {
  const id = checkKeyId(keyId);
  return unpack(callNative(() => requireNative().generateKeyPair(id)), (pair) => ({
    privateKey: pair.private_key,
    publicKey: pair.public_key,
  }));
}

/**
 * Return the public key file of a server private key file, as PEM text.
 *
 * A server private key file holds no key ID. So give the ID of this key: the ID
 * in its public key file or key record. With that ID, the result is the public
 * key file that {@link generateKeyPair} gave for this key. Another ID gives a
 * file for the same key, not a new key.
 *
 * @param privateKey - PEM text of the server private key file.
 * @param keyId - Public ID of this key, from 0 to 255.
 * @throws {@link HpkeError} with `invalid_configuration` for an invalid file or ID.
 */
export function publicKeyFromPrivate(privateKey: string, keyId: number): string {
  const [pem, id] = [text(privateKey, "privateKey"), checkKeyId(keyId)];
  return callNative(() => requireNative().publicKeyFromPrivate(pem, id));
}

const serverKeys = new WeakMap<ServerKey, Native.ServerKey>();

/** The server public key that a client encrypts to. It holds no secret and needs no close. */
export class ServerKey {
  /** Public ID of this key, from 0 to 255. */
  public readonly keyId: number;

  /** Unix second from which the key is not valid. A pinned key has none. */
  public readonly expiresAt: number | undefined;

  /**
   * The lease in seconds. A client counts it from the `fromRecord` call: for your own GET, count it from before the
   * GET. A pinned key has none.
   */
  public readonly useForSeconds: number | undefined;

  private constructor(native: Native.ServerKey) {
    serverKeys.set(this, native);
    this.keyId = native.key_id;
    this.expiresAt = native.expires_at;
    this.useForSeconds = native.use_for_s;
  }

  /**
   * Check the raw body of a key GET.
   *
   * @param record - Raw bytes of the GET body, not the PEM file.
   * @param trustedRoots - Root public keys as PEM text, written in the client code.
   * @throws {@link HpkeError} with `untrusted_key` if no listed root signed
   * the record, `expired_key` from its end date, `unsupported_key_record` for
   * another version or key type, `malformed_envelope` for all other bytes, or
   * `invalid_configuration` for an invalid or empty root list. A value of the
   * wrong type throws `TypeError`.
   */
  public static fromRecord(record: Uint8Array, trustedRoots: readonly string[]): ServerKey {
    const module = requireNative();
    const bytes = ownedBytes(record, "record");
    const roots = nativeRoots(module, trustedRoots);
    return new ServerKey(unpack(roots, () => module.ServerKey.from_record(bytes, roots, currentUnixSeconds())));
  }

  /**
   * Trust one server public key file, with no signature and no end date.
   * Get the file through a channel that you trust.
   *
   * @throws {@link HpkeError} with `invalid_configuration` if the text is
   * not one valid server public key.
   */
  public static pinned(publicKey: string): ServerKey {
    const module = requireNative();
    module.seedRandom?.();
    return new ServerKey(callNative(() => module.ServerKey.pinned(text(publicKey, "publicKey"))));
  }
}

function nativeRoots(module: NativeModule, trustedRoots: readonly string[]): Native.TrustedRoots {
  const roots = textList(trustedRoots, "trustedRoots");
  // Each client that has no pinned key comes here before its key GET, and a server never does.
  module.seedRandom?.();
  return callNative(() => new module.TrustedRoots(roots));
}

/** @internal Reject a wrong root list before the first key GET. */
export function checkTrustedRoots(trustedRoots: readonly string[]): void {
  nativeRoots(requireNative(), trustedRoots).free();
}

/**
 * A client for one server key and one PSK. Use it for many requests and sockets.
 *
 * With a key from a record, `protect`, `begin`, and `connect` throw `expired_key`
 * after the lease or from the end date. Then get a new record and make a new client.
 */
export class Client {
  readonly #handle: Handle<Native.Client>;

  /**
   * Check and copy the PSK and its ID.
   *
   * @param serverKey - Key from `ServerKey.fromRecord` or `ServerKey.pinned`.
   * @param psk - Secret with at least 32 random bytes. Use 48.
   * @param pskId - Public ID with 1 to 255 bytes, not equal to `psk`.
   * @param limits - Optional limits of each request, reply, and socket.
   * @throws {@link HpkeError} with `invalid_configuration` for an invalid PSK,
   * ID, or limit. A key, PSK, or ID of the wrong type throws `TypeError`.
   */
  public constructor(
    serverKey: ServerKey,
    psk: Uint8Array,
    pskId: Uint8Array,
    limits: Limits = {},
  ) {
    const module = requireNative();
    const nativeKey = serverKeys.get(serverKey);
    if (nativeKey === undefined) {
      throw new TypeError("serverKey must come from ServerKey.fromRecord or ServerKey.pinned");
    }
    const [secret, id] = [ownedBytes(psk, "psk"), ownedBytes(pskId, "pskId")];
    this.#handle = new Handle(unpack(
      nativeLimits(module, limits),
      (checked) => new module.Client(nativeKey, secret, id, checked),
    ));
  }

  /**
   * Protect one whole request. `bytes` is the outer body, and `reader` reads the reply.
   *
   * Each call gives other bytes. To send a request again, call `protect` again; do not send the same bytes again.
   *
   * @throws {@link HpkeError} with `expired_key`, `unsupported_method`,
   * `invalid_configuration` for an invalid field or a body that does not have the size in `content-length`, or
   * `limit_exceeded`.
   */
  public protect(
    head: RequestHead,
    body: Uint8Array = EMPTY_BYTES,
  ): { readonly bytes: Uint8Array; readonly reader: ResponseReader } {
    const bytes = bodyBytes(body);
    const outgoing = this.#handle.call((native) => native.protect(
      head.method, head.authority, head.path, encodeHeaders(head.headers), bytes, currentUnixSeconds(),
    ));
    return unpack(outgoing, (parts) => ({
      bytes: parts.take_bytes(),
      reader: new ResponseReader(parts.take_reader()),
    }));
  }

  /**
   * Start an upload in parts. Send `first`, then the bytes of `writer`. `reader` reads the reply.
   *
   * `first` holds the whole head, so the server can refuse the request before the upload. Read the reply also while
   * you send. If a refusal comes first, stop the upload.
   *
   * @throws {@link HpkeError} with `expired_key`, `unsupported_method`,
   * `invalid_configuration` for an invalid field, or `limit_exceeded`.
   */
  public begin(
    head: RequestHead,
  ): { readonly first: Uint8Array; readonly writer: RequestWriter; readonly reader: ResponseReader } {
    const outgoing = this.#handle.call((native) => native.begin(
      head.method, head.authority, head.path, encodeHeaders(head.headers), currentUnixSeconds(),
    ));
    return unpack(outgoing, (parts) => ({
      first: parts.take_bytes(),
      writer: new RequestWriter(parts.take_writer()),
      reader: new ResponseReader(parts.take_reader()),
    }));
  }

  /**
   * Start a socket. Open an outer WebSocket with the subprotocol `SOCKET_PROTOCOL`, send `first` as a binary message,
   * and give the first message of the server to `opening`. Send nothing more before its answer.
   *
   * @throws {@link HpkeError} with `expired_key`, `invalid_configuration` for an invalid field, or `limit_exceeded`.
   */
  public connect(head: SocketHead): { readonly first: Uint8Array; readonly opening: SocketOpening } {
    const native = this.#handle.call((client) => client.connect(
      head.authority, head.path, encodeHeaders(head.headers), currentUnixSeconds(),
    ));
    return { first: native.take_bytes(), opening: new SocketOpening(native) };
  }

  /**
   * Clear the copy of the PSK that this client holds. It cannot clear your own array. A second call has no effect.
   */
  public close(): void { this.#handle.free(); }
}

/** Writes the body of one upload. An error closes it: then abort the POST. */
export class RequestWriter {
  readonly #handle: Handle<Native.RequestWriter>;

  public constructor(native: Native.RequestWriter) { this.#handle = new Handle(native); }

  /**
   * Return the protected bytes of the whole part. Send them at once.
   *
   * Each call has a cost of its own, so join parts of a few bytes before. In a browser each call copies the part.
   *
   * @throws {@link HpkeError} with `limit_exceeded` for more bytes than `content-length` or the limit.
   */
  public push(part: Uint8Array): Uint8Array {
    const bytes = bodyBytes(part);
    return this.#handle.step((writer) => writer.push(bytes));
  }

  /**
   * Return the last bytes, and close the writer. Without them the server refuses the request.
   *
   * @throws {@link HpkeError} with `invalid_configuration` for a body shorter than `content-length`.
   */
  public finish(): Uint8Array { return this.#handle.end((writer) => writer.finish()); }

  /** Stop the upload. The server then refuses the request. */
  public close(): void { this.#handle.free(); }
}

/** A reader of the engine that gives one part for each call. */
interface PartReader {
  feed(input: Uint8Array): Part | undefined;
  finish(): Part | undefined;
  free(): void;
}

/** Call a reader until it needs more bytes. */
function* feedParts<T>(
  handle: Handle<PartReader>, data: Uint8Array, convert: (part: Native.Part) => T,
): Generator<T, void, undefined> {
  // The browser module copies each cut, also the bytes after the part that it gives. So start with a small cut, and
  // double it while the reader needs more bytes.
  let offset = 0;
  let size = FIRST_CUT;
  while (true) {
    const cut = bodyBytes(data).subarray(offset, offset + size);
    const part = handle.step((reader) => reader.feed(cut));
    if (part === undefined) {
      offset += cut.byteLength;
      if (offset >= data.byteLength) { return; }
      size = Math.min(size * 2, MAX_CUT);
    } else {
      offset += part.used;
      size = FIRST_CUT;
      yield unpack(part, convert);
    }
  }
}

/** Call a reader until it says that the message is whole. */
function* finishParts<T>(handle: Handle<PartReader>, convert: (part: Native.Part) => T): Generator<T, void, undefined> {
  while (true) {
    const part = handle.step((reader) => reader.finish());
    if (part === undefined) {
      handle.free();
      return;
    }
    yield unpack(part, convert);
  }
}

function clearBytes(part: Native.Part): Uint8Array { return part.bytes; }

function responsePart(part: Native.Part): ResponsePart {
  switch (part.kind) {
    case 1:
      return { kind: "head", status: part.status, headers: decodeHeaders(part.headers_json) };
    case 2:
      return { kind: "sse", bytes: part.bytes };
    default:
      return { kind: "finite", status: part.status, headers: decodeHeaders(part.headers_json), body: part.bytes };
  }
}

/**
 * Reads the reply to one request, from body parts of any size.
 *
 * An error closes it: `authentication_failed`, `malformed_envelope`, or `limit_exceeded`.
 */
export class ResponseReader {
  readonly #handle: Handle<Native.ResponseReader>;

  public constructor(native: Native.ResponseReader) { this.#handle = new Handle(native); }

  /** Yields each part that `data` completes. Loop to the end: the loop does the work. */
  public feed(data: Uint8Array): Generator<ResponsePart, void, undefined> {
    return feedParts(this.#handle, data, responsePart);
  }

  /**
   * Call this at the end of the outer body. It yields each last part, and then closes the reader.
   *
   * The reply is whole only when the loop ends with no error. Do not call it for a body that a lost connection cut.
   */
  public finish(): Generator<ResponsePart, void, undefined> { return finishParts(this.#handle, responsePart); }

  /** Stop the check of the reply. */
  public close(): void { this.#handle.free(); }
}

const requestStarts = new WeakMap<RequestStart, Handle<Native.RequestStart>>();

/** The complete start of a request. No check used a key yet. */
export class RequestStart {
  /** The PSK ID, for the lookup of the PSK. Nothing proved it yet. */
  public readonly pskId: Uint8Array;

  public constructor(native: Native.RequestStart) {
    this.pskId = native.psk_id;
    requestStarts.set(this, new Handle(native));
  }

  /**
   * Read the first message of a client socket. It holds the whole start.
   *
   * @throws {@link RefusalError} with no `reply` and the `closeCode` 4400.
   */
  public static fromMessage(message: Uint8Array): RequestStart {
    const bytes = bodyBytes(message);
    return new RequestStart(callNative(() => requireNative().RequestStart.from_message(bytes)));
  }

  /** Drop the request. */
  public close(): void { requestStarts.get(this)?.free(); }
}

/** Reads the start of a request, from body parts of any size. */
export class StartReader {
  readonly #handle: Handle<Native.StartReader> = new Handle(new (requireNative().StartReader)());

  /**
   * Return the start when it is complete, and the bytes of `data` that are left: give them to
   * {@link RequestReader.feed}. `undefined` means that the start needs more bytes.
   *
   * @throws {@link RefusalError} with status 400 and no `reply`.
   */
  public feed(data: Uint8Array): { readonly start: RequestStart; readonly rest: Uint8Array } | undefined {
    const bytes = bodyBytes(data);
    for (let offset = 0; offset < bytes.byteLength; offset += MAX_CUT) {
      const native = this.#handle.step((reader) => reader.feed(bytes.subarray(offset, offset + MAX_CUT)));
      if (native !== undefined) {
        this.close();
        const rest = bytes.subarray(offset + native.used);
        return { start: new RequestStart(native), rest };
      }
    }
    return undefined;
  }

  /**
   * Call at the end of the outer body, if `feed` gave no start.
   *
   * @throws {@link RefusalError} with status 400 and no `reply` for a start that is cut.
   */
  public finish(): RequestStart { return new RequestStart(this.#handle.end((reader) => reader.finish())); }

  /** Stop reading. */
  public close(): void { this.#handle.free(); }
}

/** A server that gives one key to clients and also accepts other keys. Use it for many requests and sockets. */
export class Server {
  /** The public key record: a copy, so that `close()` does not take it away. */
  readonly #keyRecord: Uint8Array | undefined;
  readonly #handle: Handle<Native.Server>;

  /**
   * Check and copy the server keys.
   *
   * All keys are PEM text. The server does not check the signature or the end
   * date of a key record. Check it first with
   * `python -m hpke_http.keys show FILE --roots FILE`.
   *
   * @param privateKey - Server private key file.
   * @param publicKey - Signed key record of this private key, or its public key file.
   * @param limits - Optional limits of each request, reply, and socket.
   * @param acceptedKeys - Other pairs to accept: a private key, then its key record or public key file.
   * @throws {@link HpkeError} with `invalid_configuration` for an invalid file,
   * files that do not belong together, the same key ID twice, or an invalid limit.
   * A key that is not text throws `TypeError`.
   */
  public constructor(
    privateKey: string,
    publicKey: string,
    limits: Limits = {},
    acceptedKeys: ReadonlyArray<readonly [string, string]> = [],
  ) {
    const module = requireNative();
    const [secret, record] = [text(privateKey, "privateKey"), text(publicKey, "publicKey")];
    const accepted = textList(acceptedKeys.flatMap((pair) => [pair[0], pair[1]]), "acceptedKeys");
    this.#handle = new Handle(unpack(
      nativeLimits(module, limits),
      (checked) => new module.Server(secret, record, accepted, checked),
    ));
    this.#keyRecord = this.#handle.call((native) => native.key_record);
  }

  /** Raw key record for a key GET, or `undefined` without a signed record. It stays readable after `close()`. */
  public get keyRecord(): Uint8Array | undefined { return this.#keyRecord?.slice(); }

  /**
   * Check the start of a request. This uses `start` up, but a `TypeError` for `psk` does not.
   *
   * @param psk - The PSK of `start.pskId`, or `undefined` if there is none.
   * @throws {@link RefusalError} with status 422 and no `reply` if the start
   * does not open. With status 503 and no `reply` for a fault of the server:
   * `invalid_credential` for a PSK that is too short or equals its ID, or
   * `entropy_unavailable`. With a `reply` for a request that opens and is not good.
   * @throws {@link HpkeError} with `state_consumed` if the server is closed.
   */
  public authenticate(start: RequestStart, psk: Uint8Array | undefined): Authenticated {
    return new Authenticated(this.#open(start, psk, (server, ...rest) => server.authenticate(...rest)));
  }

  /**
   * {@link authenticate} for a socket. Give it a start of {@link RequestStart.fromMessage}.
   *
   * @throws {@link RefusalError} as {@link authenticate} does.
   */
  public authenticateSocket(start: RequestStart, psk: Uint8Array | undefined): AuthenticatedSocket {
    return new AuthenticatedSocket(this.#open(start, psk, (server, ...rest) => server.authenticate_socket(...rest)));
  }

  #open<T>(
    start: RequestStart, psk: Uint8Array | undefined,
    work: (server: Native.Server, native: Native.RequestStart, psk: Uint8Array | undefined, now: number) => T,
  ): T {
    const secret = psk === undefined ? undefined : ownedBytes(psk, "psk");
    const handle = requestStarts.get(start);
    if (handle === undefined) { throw new TypeError("start must be a RequestStart"); }
    return this.#handle.call((server) => handle.end((native) => work(server, native, secret, currentUnixSeconds())));
  }

  /** Release the private keys that this server holds. It cannot clear your own key text. A second call has no effect. */
  public close(): void { this.#handle.free(); }
}

/** A request with a good start. It gives no clear byte before {@link Authenticated.admit}. */
export class Authenticated {
  readonly #handle: Handle<Native.Authenticated>;
  /** The 32-byte key for one reservation in the replay store. */
  public readonly replayId: Uint8Array;
  /**
   * The Unix second at which the reservation can end. Add the largest clock difference between the workers and the
   * store.
   */
  public readonly retainUntil: number;

  public constructor(native: Native.Authenticated) {
    this.#handle = new Handle(native);
    this.replayId = native.replay_id;
    this.retainUntil = native.retain_until;
  }

  /**
   * Give the answer of the replay store. This uses the object up.
   *
   * `accepted` is `true` only if the store had no entry for `replayId` and holds it now.
   *
   * @throws {@link RefusalError} with a `reply`.
   */
  public admit(options: { readonly accepted: boolean }): Admitted {
    const accepted = isAccepted(options.accepted);
    return unpack(this.#handle.end((native) => native.admit(accepted, currentUnixSeconds())), (native) => ({
      head: {
        method: native.method as Method,
        authority: native.authority,
        path: native.path,
        headers: decodeHeaders(native.headers_json),
      },
      reader: new RequestReader(native.take_reader()),
      right: new ResponseRight(native.take_right()),
    }));
  }

  /**
   * Return a protected reply with only a status from 300 through 599, for example 503 for a store that fails. This
   * uses the object up.
   */
  public refuse(status: number): Uint8Array {
    const checked = checkStatus(status);
    return this.#handle.end((native) => native.refuse(checked));
  }

  /** Drop the request. */
  public close(): void { this.#handle.free(); }
}

/** A request that the replay store accepted. Compare the authority and the path of `head` with your policy now. */
export interface Admitted {
  /**
   * Checked head. Its first field is the `date` of the client. It often has no `content-length`, for example when the
   * client compressed the body: count the clear bytes.
   */
  readonly head: RequestHead & Required<Pick<RequestHead, "headers">>;
  /** Reads the body. */
  readonly reader: RequestReader;
  /**
   * Protects the reply. It does not need the body, so a refusal can come before the end of an upload:
   * {@link RefusalError} says what to do with the rest.
   */
  readonly right: ResponseRight;
}

/**
 * Reads the body of a request, from body parts of any size.
 *
 * An error closes it: `authentication_failed`, `malformed_envelope`, or `limit_exceeded`. Then send
 * `right.protect(400)`.
 */
export class RequestReader {
  readonly #handle: Handle<Native.RequestReader>;

  public constructor(native: Native.RequestReader) { this.#handle = new Handle(native); }

  /** Yields the clear bytes in `data`. Loop to the end: the loop does the work. */
  public feed(data: Uint8Array): Generator<Uint8Array, void, undefined> {
    return feedParts(this.#handle, data, clearBytes);
  }

  /**
   * Call this at the end of the outer body. It yields the last clear bytes, and then closes the reader.
   *
   * The request is whole only when the loop ends with no error. Only then give it to the app.
   */
  public finish(): Generator<Uint8Array, void, undefined> { return finishParts(this.#handle, clearBytes); }

  /**
   * Read a body that you hold whole, and close the reader. `data` has all bytes after the start.
   *
   * The clear body must fit `maxBodyLength`, because it stays in memory.
   */
  public readToEnd(data: Uint8Array): Uint8Array {
    const bytes = bodyBytes(data);
    return this.#handle.end((native) => native.read_to_end(bytes));
  }

  /** Stop reading. */
  public close(): void { this.#handle.free(); }
}

/**
 * The right to protect one reply to one request.
 *
 * A reply that is not valid gives an error and keeps the right, so you can send another one.
 */
export class ResponseRight {
  readonly #handle: Handle<Native.ResponseRight>;

  public constructor(native: Native.ResponseRight) { this.#handle = new Handle(native); }

  /**
   * Protect one whole reply. To refuse a request, give a status and nothing more.
   *
   * `HEAD` and statuses 204, 205, and 304 have no body. An SSE reply throws `invalid_configuration`; use `begin`. But
   * for `HEAD`, use `protect` for each reply, also with `content-type: text/event-stream`.
   */
  public protect(status: number, headers: readonly Header[] = [], body: Uint8Array = EMPTY_BYTES): Uint8Array {
    const [checked, bytes] = [checkStatus(status), bodyBytes(body)];
    const reply = this.#handle.call((native) => native.protect(checked, encodeHeaders(headers), bytes));
    this.close();
    return reply;
  }

  /**
   * Start an SSE reply. Send `first`, then the bytes of `writer`.
   *
   * It needs status 200, `content-type: text/event-stream`, no `content-length`, and a method other than `HEAD`.
   */
  public begin(
    status: number, headers: readonly Header[],
  ): { readonly first: Uint8Array; readonly writer: ResponseWriter } {
    const checked = checkStatus(status);
    const native = this.#handle.call((right) => right.begin(checked, encodeHeaders(headers)));
    this.close();
    return { first: native.take_bytes(), writer: new ResponseWriter(native) };
  }

  /** Drop the right. */
  public close(): void { this.#handle.free(); }
}

/** Writes the events of one SSE reply. An error closes it: then abort the outer reply. */
export class ResponseWriter {
  readonly #handle: Handle<Native.ResponseWriter>;

  public constructor(native: Native.ResponseWriter) { this.#handle = new Handle(native); }

  /**
   * Protect one whole event with LF line ends, and with its final blank line. Send the bytes at once.
   *
   * @throws {@link HpkeError} with `malformed_envelope` for bytes that are not one event, or `limit_exceeded`.
   */
  public sealEvent(event: Uint8Array): Uint8Array {
    const bytes = bodyBytes(event);
    return this.#handle.step((writer) => writer.seal_event(bytes));
  }

  /** Return the last bytes, and close the writer. Without them the client reports a cut stream. */
  public finish(): Uint8Array { return this.#handle.end((writer) => writer.finish()); }

  /** Stop with no end. The client then reports a cut stream. */
  public close(): void { this.#handle.free(); }
}

/** The head of a socket request: from the app on the client, and checked on the server. */
export interface SocketHead {
  /** RFC 3986 host and optional decimal port, without user information. */
  readonly authority: string;

  /** Absolute path plus optional query. */
  readonly path: string;

  /**
   * Ordered fields, such as `sec-websocket-protocol`. On the server, the first two are the `date` and the
   * `sec-websocket-version` that the client library wrote.
   */
  readonly headers?: readonly Header[];
}

/** The two directions of an open socket. Send the messages in the order in which `writer` gives them. */
export interface SocketDirections {
  /** Reads the messages of the peer. */
  readonly reader: SocketReader;
  /** Writes the messages of this side. */
  readonly writer: SocketWriter;
}

/**
 * The answer of a server to a socket request.
 *
 * - `open`: the socket is open. `headers` has the fields of the answer.
 * - `refused`: the app or the server refused it with a whole reply. The server closes the outer WebSocket.
 */
export type SocketAnswer =
  | ({ readonly kind: "open"; readonly headers: readonly Header[] } & SocketDirections)
  | ({ readonly kind: "refused" } & Response);

/**
 * What a {@link SocketReader} gives.
 *
 * - `text` and `binary`: a whole message.
 * - `ping`: send `writer.pong(bytes)`.
 * - `pong`: the answer to a ping.
 * - `too-long`: a message is over `maxBodyLength`. End the socket with the code 1009. The reader gives no message
 *   after it, but still gives the `close` of the peer.
 * - `close`: the peer ended its direction. Reply with a Close, if you did not send one.
 */
export type SocketEvent =
  | { readonly kind: "text"; readonly text: string }
  | { readonly kind: "binary" | "ping" | "pong"; readonly bytes: Uint8Array }
  | { readonly kind: "too-long" }
  | { readonly kind: "close"; readonly code: number | undefined; readonly reason: string };

// A byte order mark is part of the message.
const utf8 = new TextDecoder("utf-8", { ignoreBOM: true });

function socketEvent(part: Native.Part): SocketEvent {
  switch (part.kind) {
    case 4:
      return { kind: "text", text: utf8.decode(part.bytes) };
    case 5:
      return { kind: "binary", bytes: part.bytes };
    case 6:
      return { kind: "ping", bytes: part.bytes };
    case 7:
      return { kind: "pong", bytes: part.bytes };
    case 8:
      return { kind: "too-long" };
    default:
      return { kind: "close", code: part.status === 0 ? undefined : part.status, reason: utf8.decode(part.bytes) };
  }
}

function socketDirections(answer: Native.SocketAnswer): SocketDirections {
  return { reader: new SocketReader(answer.take_reader()), writer: new SocketWriter(answer.take_writer()) };
}

/** A client socket that waits for the first message of the server. */
export class SocketOpening {
  readonly #handle: Handle<Native.SocketOpening>;

  public constructor(native: Native.SocketOpening) { this.#handle = new Handle(native); }

  /**
   * Read the first message of the server. This uses the object up.
   *
   * @throws {@link HpkeError} for an answer that is not good. Then send nothing, and close the outer WebSocket
   * with 4400.
   */
  public read(message: Uint8Array): SocketAnswer {
    const bytes = bodyBytes(message);
    return unpack(this.#handle.end((native) => native.read(bytes)), (answer): SocketAnswer => {
      const headers = decodeHeaders(answer.headers_json);
      return answer.status === 200
        ? { kind: "open", headers, ...socketDirections(answer) }
        : { kind: "refused", status: answer.status, headers, body: answer.bytes };
    });
  }

  /** Drop the socket. */
  public close(): void { this.#handle.free(); }
}

/** A socket request with a good start: {@link Authenticated} for a socket. */
export class AuthenticatedSocket {
  readonly #handle: Handle<Native.AuthenticatedSocket>;
  /** The 32-byte key for one reservation in the replay store. */
  public readonly replayId: Uint8Array;
  /** See {@link Authenticated.retainUntil}. */
  public readonly retainUntil: number;

  public constructor(native: Native.AuthenticatedSocket) {
    this.#handle = new Handle(native);
    this.replayId = native.replay_id;
    this.retainUntil = native.retain_until;
  }

  /**
   * Give the answer of the replay store. This uses the object up.
   *
   * `accepted` is `true` only if the store had no entry for `replayId` and holds it now.
   *
   * @throws {@link RefusalError} with a `reply`.
   */
  public admit(options: { readonly accepted: boolean }): AdmittedSocket {
    const accepted = isAccepted(options.accepted);
    return new AdmittedSocket(this.#handle.end((native) => native.admit(accepted, currentUnixSeconds())));
  }

  /**
   * Return a protected reply with only a status from 300 through 599, for example 503 for a store that fails. This
   * uses the object up.
   */
  public refuse(status: number): Uint8Array {
    const checked = checkStatus(status);
    return this.#handle.end((native) => native.refuse(checked));
  }

  /** Drop the request. */
  public close(): void { this.#handle.free(); }
}

/**
 * A socket request that the replay store accepted. Compare the authority and the path of `head` with your policy,
 * and ask the app.
 *
 * An answer that is not valid gives an error and keeps the object, so you can send another one.
 */
export class AdmittedSocket {
  readonly #handle: Handle<Native.AdmittedSocket>;
  /** Checked head. */
  public readonly head: Required<SocketHead>;

  public constructor(native: Native.AdmittedSocket) {
    this.#handle = new Handle(native);
    this.head = { authority: native.authority, path: native.path, headers: decodeHeaders(native.headers_json) };
  }

  /**
   * Open the socket. Send `first`, then the messages of `writer`.
   *
   * @param headers - Fields of the answer, such as the `sec-websocket-protocol` that the app chose.
   */
  public accept(headers: readonly Header[] = []): { readonly first: Uint8Array } & SocketDirections {
    const answer = this.#handle.call((native) => native.accept(encodeHeaders(headers)));
    this.close();
    return unpack(answer, (native) => ({ first: native.bytes, ...socketDirections(native) }));
  }

  /**
   * Refuse the socket with a whole reply. Send the bytes in one message, and close the outer WebSocket with 1000.
   *
   * @param status - From 300 through 599.
   */
  public refuse(status: number, headers: readonly Header[] = [], body: Uint8Array = EMPTY_BYTES): Uint8Array {
    const [checked, bytes] = [checkStatus(status), bodyBytes(body)];
    const reply = this.#handle.call((native) => native.refuse(checked, encodeHeaders(headers), bytes));
    this.close();
    return reply;
  }

  /** Drop the request. */
  public close(): void { this.#handle.free(); }
}

/** Reads the messages of the peer, one outer message for each call. */
export class SocketReader {
  readonly #handle: Handle<Native.SocketReader>;

  public constructor(native: Native.SocketReader) { this.#handle = new Handle(native); }

  /**
   * Read one outer message. `undefined` means that a message goes on. Each outer message must be binary: if one is
   * text, give an empty array, and the reader reports the fault.
   *
   * @throws {@link HpkeError} with a `closeCode` for bytes that are not good. Send `writer.end(closeCode)` if you
   * did not end this direction, then close the outer WebSocket with 4400. The reader is closed.
   */
  public read(message: Uint8Array): SocketEvent | undefined {
    const bytes = bodyBytes(message);
    const part: Part | undefined = this.#handle.step((reader) => reader.read(bytes));
    return part === undefined ? undefined : unpack(part, socketEvent);
  }

  /** The key of the peer is near its limit: see {@link SocketWriter.nearLimit}. */
  public get nearLimit(): boolean { return this.#handle.call((reader) => reader.near_limit); }

  /** Stop reading. */
  public close(): void { this.#handle.free(); }
}

/** Writes the messages of one side. Each result is one outer binary message, or a list of them. */
export class SocketWriter {
  readonly #handle: Handle<Native.SocketWriter>;

  public constructor(native: Native.SocketWriter) { this.#handle = new Handle(native); }

  /** Protect one whole message. A long one gives many outer messages. Send them in this order. */
  public send(message: string | Uint8Array): Uint8Array[] {
    const isText = typeof message === "string";
    const data = isText ? new TextEncoder().encode(message) : bodyBytes(message);
    return this.#handle.call((writer) => writer.send(isText, data));
  }

  /** Protect a ping with at most 125 bytes. The peer replies with a pong. */
  public ping(data: Uint8Array = EMPTY_BYTES): Uint8Array {
    const bytes = bodyBytes(data);
    return this.#handle.call((writer) => writer.ping(bytes));
  }

  /** Reply to a ping with its data. */
  public pong(data: Uint8Array): Uint8Array {
    const bytes = bodyBytes(data);
    return this.#handle.call((writer) => writer.pong(bytes));
  }

  /**
   * End this direction with a Close, and close the writer.
   *
   * @param code - 1000 to 1003, 1007 to 1014, or 3000 to 4999. `undefined` sends a Close with no code.
   * @param reason - At most 123 bytes of UTF-8, and none without a code.
   * @throws {@link HpkeError} with `invalid_configuration` for another code or a longer reason. The writer stays open.
   */
  public end(code?: number, reason = ""): Uint8Array {
    const checked = code === undefined ? undefined : wholeNumber(code, "code", 0, 65_535);
    const bytes = this.#handle.call((writer) => writer.end(checked, reason));
    this.close();
    return bytes;
  }

  /**
   * Whether the key of this direction is near its limit. A server then ends the socket with the code 1001, and the
   * client opens a new one. A server also does this before the socket is one hour old.
   */
  public get nearLimit(): boolean { return this.#handle.call((writer) => writer.near_limit); }

  /** Stop with no Close. The peer then sees a cut. */
  public close(): void { this.#handle.free(); }
}

const EMPTY_BYTES = new Uint8Array();

// The input of one native call.
const MAX_CUT = 64 * 1024;
const FIRST_CUT = 4 * 1024;

function requireNative(): NativeModule {
  if (nativeModule === undefined) {
    throw new HpkeError("initialization_failed",
      "hpke-http is not initialized; await initialize() from the browser or node entry point",
    );
  }
  return nativeModule;
}

/** The native modules cut a number to its low bits, so check its range here. */
function wholeNumber(value: number, name: string, minimum: number, maximum: number): number {
  if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
    throw new HpkeError(
      "invalid_configuration",
      `${name} must be an integer from ${String(minimum)} through ${String(maximum)}`,
    );
  }
  return value;
}

function checkKeyId(value: number): number { return wholeNumber(value, "keyId", 0, 255); }

function checkStatus(value: number): number { return wholeNumber(value, "status", 200, 599); }

/** A copy of the engine, because `createHpkeFetch` works before `initialize()`. A test compares it. @internal */
export const MAXIMUM_LIMITS: Readonly<Required<Limits>> = {
  maxBodyLength: 64 * 1024 * 1024,
  maxHeaderBytes: 48 * 1024,
  maxHeaderCount: 256,
  maxTargetLength: 8 * 1024,
  maxRequestBytes: 4 * 1024 * 1024 * 1024,
};

/** @internal */
export function normalizeLimits(limits: Limits): Limits {
  const normalized: { -readonly [Name in keyof Limits]: number } = {};
  for (const name of Object.keys(MAXIMUM_LIMITS) as (keyof Limits)[]) {
    const value = limits[name];
    if (value !== undefined) {
      normalized[name] = wholeNumber(value, name, name === "maxRequestBytes" ? 1 : 0, MAXIMUM_LIMITS[name]);
    }
  }
  return normalized;
}

function nativeLimits(module: NativeModule, limits: Limits): Native.Limits {
  const checked = normalizeLimits(limits);
  return callNative(() => new module.Limits(
    checked.maxBodyLength,
    checked.maxHeaderBytes,
    checked.maxHeaderCount,
    checked.maxTargetLength,
    checked.maxRequestBytes,
  ));
}

/** The native module refuses a wrong clock with `clock_unavailable`. */
function currentUnixSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

/** @internal */
export function maximumBodyLength(limits: Limits): number {
  return limits.maxBodyLength ?? requireFacts().defaultMaxBodyLength;
}

function callNative<T>(operation: () => T): T {
  try {
    return operation();
  } catch (error: unknown) {
    throw mapNativeError(error);
  }
}

/** Read the text of an error: see `Fault` in `boundary.rs`. */
function mapNativeError(error: unknown): Error {
  // WASM throws a text. The Node add-on can only throw an Error with that text.
  const raw = typeof error === "string"
    ? error
    : error instanceof Error && "code" in error && error.code === "GenericFailure" ? error.message : undefined;
  if (raw === undefined) {
    return error instanceof Error ? error : new HpkeError("native_error", String(error));
  }
  const [, code, status, closeCode, reply = "", message = ""] =
    /^([a-z_]+)\n(?:(\d+) (\d+) ([0-9a-f]*)\n)?([^]*)$/.exec(raw) ?? [];
  if (code === undefined) { return new HpkeError("native_error", raw); }
  if (status === undefined) { return new HpkeError(code as HpkeErrorCode, message); }
  if (status === "0") { return new HpkeError(code as HpkeErrorCode, message, { closeCode: Number(closeCode) }); }
  const bytes = reply === "" ? undefined : fromHex(reply);
  return new RefusalError(code as HpkeErrorCode, message, Number(status), bytes, Number(closeCode));
}

function fromHex(digits: string): Uint8Array {
  return Uint8Array.from(digits.match(/../g) ?? [], (pair) => Number.parseInt(pair, 16));
}

/**
 * Copy bytes into a plain `Uint8Array`.
 *
 * `Uint8Array.from` turns text and number lists into other bytes without an
 * error, so a text PSK would become almost all zeros. The type tag also accepts a
 * `Buffer` and an array from another window, which `instanceof` refuses.
 *
 * @internal
 */
export function ownedBytes(value: Uint8Array, name: string): Uint8Array {
  return Uint8Array.from(checkedBytes(value, name));
}

/**
 * Refuse each value that is not a `Uint8Array`. The native modules would read some of them as no bytes.
 *
 * @internal
 */
export function checkedBytes(value: Uint8Array, name: string): Uint8Array {
  if (!ArrayBuffer.isView(value) || value[Symbol.toStringTag] !== "Uint8Array") {
    throw new TypeError(`${name} must be a Uint8Array`);
  }
  return value;
}

/** The bytes of a body, not copied. An array whose memory moved to a worker would look like an empty body. */
function bodyBytes(value: Uint8Array): Uint8Array {
  const bytes = checkedBytes(value, "a body");
  void new Uint8Array(bytes.buffer, 0, 0);
  return bytes;
}

/** A replay store can also answer with 0, 1 or null. Only a value that `Number` changes to 1 admits. */
function isAccepted(value: boolean): boolean {
  return Number(value) === 1;
}

function text(value: string, name: string): string {
  if (typeof value !== "string") {
    throw new TypeError(`${name} must be PEM text`);
  }
  return value;
}

function textList(values: readonly string[], name: string): string[] {
  if (!Array.isArray(values)) {
    throw new TypeError(`${name} must be a list of PEM texts`);
  }
  return values.map((value: string) => text(value, name));
}

function encodeHeaders(headers: readonly Header[] | undefined): string {
  return JSON.stringify((headers ?? []).map((field) => [field.name, field.value]));
}

/** The engine writes these fields from a list of string pairs, see `serialize_headers`. */
function decodeHeaders(json: string): readonly Header[] {
  const fields = JSON.parse(json) as [string, string][];
  return Object.freeze(fields.map(([name, value]) => Object.freeze({ name, value })));
}
