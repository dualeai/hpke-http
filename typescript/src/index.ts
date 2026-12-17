import type * as Native from "../_native/index.js";
import { PACKAGE_VERSION } from "./_package-version.js";
import type { Method } from "./method.js";

/** Stable language-neutral wire-protocol identifier. */
export const PROTOCOL_ID = "hpke-http/4";

/** ABI version shared by the TypeScript facade and its private native module. */
export const BINDING_ABI_VERSION = 9;

/** npm package version used to reject a mismatched private native module. */
export { PACKAGE_VERSION };

export type { Method } from "./method.js";

/** One ordered end-to-end HTTP field. Repeated names remain separate entries. */
export interface Header {
  /** Lower-case HTTP token name. */
  readonly name: string;

  /** Canonical ASCII value without leading or trailing optional whitespace. */
  readonly value: string;
}

/** One complete bounded HTTPS request before protection or after authentication. */
export interface Request {
  /** Supported HTTP method. */
  readonly method: Method;

  /** RFC 3986 host and optional decimal port, without user information. */
  readonly authority: string;

  /** Absolute path plus optional query, or `*` for `OPTIONS`. */
  readonly path: string;

  /** Ordered end-to-end fields. The default is an empty field section. */
  readonly headers?: readonly Header[];

  /** Complete request body. The default is an empty body. */
  readonly body?: Uint8Array;
}

/** Request fields without a body. Client input or checked server output after admission. */
export type RequestHead = Omit<Request, "body">;

/** One complete bounded HTTP response before protection or after authentication. */
export interface Response {
  /** Final status from 200 through 599. */
  readonly status: number;

  /** Ordered end-to-end fields. The default is an empty field section. */
  readonly headers?: readonly Header[];

  /** Complete response body. The default is an empty body. */
  readonly body?: Uint8Array;
}

/**
 * Optional per-engine limits. An omitted value selects the documented default.
 * All sizes count bytes. Every value can be zero except `maxRequestBytes`,
 * which must be at least one.
 */
export interface Limits {
  /**
   * One-shot request or finite response body bytes, or one SSE block.
   * One SSE reply stops at 64 GiB. Default: 8 MiB. Hard maximum: 64 MiB.
   */
  readonly maxBodyLength?: number;

  /** Combined field-name and field-value bytes. Default: 16 KiB. Hard maximum: 64 KiB. */
  readonly maxHeaderBytes?: number;

  /** Number of fields per message. Default: 64. Hard maximum: 256. */
  readonly maxHeaderCount?: number;

  /** Combined authority and path bytes. Default and hard maximum: 8 KiB. */
  readonly maxTargetLength?: number;

  /** Total clear request body bytes. Default: 1 GiB. Hard maximum: 4 GiB. */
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

/**
 * Stable protocol failure from the Rust engine or from this package.
 *
 * `code` is language-neutral. Use it for control flow. The message contains no
 * plaintext, credential, or parser offset. The code `native_error` means a fault
 * in the native module. Its message is internal text: do not send it to a peer.
 */
export class ProtocolError extends Error {
  /** Stable language-neutral failure code. */
  public readonly code: string;

  public constructor(code: string, message: string) {
    super(message);
    this.name = "ProtocolError";
    this.code = code;
  }
}

/** The object was closed or already used, or `openResponse` received an SSE reply. */
export class StateError extends ProtocolError {
  public constructor() {
    super("state_consumed", "continuation already consumed");
    this.name = "StateError";
  }
}

/** `initialize()` did not complete, or the native module does not match this package. */
export class InitializationError extends Error {
  public constructor(message: string) {
    super(message);
    this.name = "InitializationError";
  }
}

/** What the WASM module and the Node add-on both have. */
type NativeModule = Omit<typeof Native, "Response" | "__napiBindingTarget">;

let nativeModule: NativeModule | undefined;
const serverHandles = new WeakMap<Server, Native.Server>();
const serverLimits = new WeakMap<Server, { body: number; envelope: number }>();

/** @internal */
export function installNative(module: NativeModule): void {
  const protocol = module.protocol_id();
  const abi = module.binding_abi();
  const version = module.engine_version();
  if (protocol !== PROTOCOL_ID || abi !== BINDING_ABI_VERSION || version !== PACKAGE_VERSION) {
    throw new InitializationError(
      `hpke-http native module mismatch: expected version=${PACKAGE_VERSION}, protocol=${PROTOCOL_ID}, ` +
        `abi=${String(BINDING_ABI_VERSION)}; got version=${version}, protocol=${protocol}, ` +
        `abi=${String(abi)}`,
    );
  }
  if (nativeModule !== undefined && nativeModule !== module) {
    throw new InitializationError("hpke-http was already initialized with another module");
  }
  nativeModule = module;
}

/** Return whether a verified private native module is ready for use. */
export function isInitialized(): boolean {
  return nativeModule !== undefined;
}

/**
 * Generate a server key pair with Web Crypto or operating-system entropy.
 *
 * Use a new key ID for each key. An operator signs the public key with the
 * Python command `python -m hpke_http.keys sign`.
 *
 * @param keyId - Public ID with 1 to 255 bytes.
 * @throws {@link ProtocolError} with `invalid_configuration` for an invalid ID,
 * `entropy_unavailable` when secure entropy fails, or `crypto_failure` if the
 * crypto library fails.
 */
export function generateKeyPair(keyId: Uint8Array): KeyPair {
  const pair = callNative(() => requireNative().generateKeyPair(ownedBytes(keyId, "keyId")));
  try {
    return {
      privateKey: pair.private_key,
      publicKey: pair.public_key,
    };
  } finally {
    pair.free();
  }
}

/**
 * Return the public key file of a server private key file, as PEM text.
 *
 * A server private key file holds no key ID. So give the ID of this key: the ID
 * in its public key file or key record. With that ID, the result is the public
 * key file that {@link generateKeyPair} gave for this key. Another ID gives a
 * file for the same key, not a new key. Use a new key ID for each key.
 *
 * The call needs no root key. It uses no random source, so the same key and
 * ID always give the same text.
 *
 * @param privateKey - PEM text of the server private key file.
 * @param keyId - Public ID of this key, with 1 to 255 bytes.
 * @throws {@link ProtocolError} with `invalid_configuration` for an invalid file or ID.
 */
export function publicKeyFromPrivate(privateKey: string, keyId: Uint8Array): string {
  return callNative(() =>
    requireNative().publicKeyFromPrivate(text(privateKey, "privateKey"), ownedBytes(keyId, "keyId")),
  );
}

const serverKeys = new WeakMap<ServerKey, Native.ServerKey>();

/** The server public key that a client encrypts to. It holds no secret and needs no close. */
export class ServerKey {
  /** Public ID of this key. */
  public readonly keyId: Uint8Array;

  /** Unix second from which the key is not valid. A pinned key has none. */
  public readonly expiresAt: number | undefined;

  /** Seconds for which a client can use this key, from the `fromRecord` call. A pinned key has none. */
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
   * @throws {@link ProtocolError} with `untrusted_key` if no listed root signed
   * the record, `expired_key` from its end date, `unsupported_key_record` for
   * another version or key type, `malformed_envelope` for all other bytes, or
   * `invalid_configuration` for an invalid or empty root list. A value of the
   * wrong type throws `TypeError`.
   */
  public static fromRecord(record: Uint8Array, trustedRoots: readonly string[]): ServerKey {
    const module = requireNative();
    const roots = callNative(() => new module.TrustedRoots(textList(trustedRoots, "trustedRoots")));
    try {
      return new ServerKey(callNative(
        () => module.ServerKey.from_record(ownedBytes(record, "record"), roots, currentUnixSeconds()),
      ));
    } finally {
      roots.free();
    }
  }

  /**
   * Trust one server public key file, with no signature and no end date.
   * Get the file through a channel that you trust.
   *
   * @throws {@link ProtocolError} with `invalid_configuration` if the text is
   * not one valid server public key.
   */
  public static pinned(publicKey: string): ServerKey {
    const module = requireNative();
    return new ServerKey(callNative(() => module.ServerKey.pinned(text(publicKey, "publicKey"))));
  }
}

/** @internal Reject a wrong root list before the first key GET. */
export function checkTrustedRoots(trustedRoots: readonly string[]): void {
  const module = requireNative();
  callNative(() => new module.TrustedRoots(textList(trustedRoots, "trustedRoots"))).free();
}

/**
 * Reusable client configuration for one server key and one explicit PSK identity.
 *
 * With a key from a record, `protect` and `beginStream` throw `expired_key` after
 * the use time or from the end date. Then get a new record and make a new client.
 */
export class Client {
  #native: Native.Client | undefined;
  readonly #maximumBody: number;

  /**
   * Validate and copy one client credential configuration.
   *
   * @param serverKey - Key from `ServerKey.fromRecord` or `ServerKey.pinned`.
   * @param psk - Secret of at least 32 bytes with at least 32 bytes of entropy.
   * @param pskId - Non-empty public opaque identifier, at most 255 bytes and not equal to `psk`.
   * @param limits - Optional limits applied to every request and response.
   * @throws {@link ProtocolError} with `invalid_configuration` for an invalid PSK,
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
    const normalized = normalizeLimits(limits);
    const nativeLimits = makeLimits(module, normalized);
    this.#maximumBody = maximumBodyLength(normalized);
    try {
      this.#native = callNative(
        () =>
          new module.Client(
            nativeKey,
            ownedBytes(psk, "psk"),
            ownedBytes(pskId, "pskId"),
            nativeLimits,
          ),
      );
    } finally {
      nativeLimits.free();
    }
  }

  /**
   * Start one protected request. The body can arrive in any byte cuts.
   *
   * @throws {@link ProtocolError} with `expired_key`, `unsupported_method`,
   * `invalid_configuration` for an invalid field, or `limit_exceeded`.
   */
  public beginStream(head: RequestHead): StreamRequestSealer {
    const native = requireHandle(this.#native);
    return new StreamRequestSealer(callNative(() => native.begin_stream(
      head.method,
      head.authority,
      head.path,
      encodeHeaders(head.headers),
      currentUnixSeconds(),
    )));
  }

  /**
   * Protect one complete request and return its one-shot response transaction.
   *
   * Each call creates a fresh envelope. Retries must call `protect` again.
   *
   * @throws {@link ProtocolError} with `expired_key`, `unsupported_method`,
   * `invalid_configuration` for an invalid field, or `limit_exceeded`.
   */
  public protect(request: Request): ProtectedRequest {
    const native = requireHandle(this.#native);
    const body = bodyBytes(request.body ?? EMPTY_BYTES);
    checkLength(body.byteLength, this.#maximumBody);
    const protectedRequest = callNative(() =>
      native.protect(
        request.method,
        request.authority,
        request.path,
        encodeHeaders(request.headers),
        body,
        currentUnixSeconds(),
      ),
    );
    return new ProtectedRequest(protectedRequest);
  }

  /**
   * Release native credential copies. This method is idempotent.
   *
   * It cannot clear arrays that the caller passed to the constructor.
   */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Protected request bytes plus the one-shot capability that opens its response. */
export class ProtectedRequest {
  #native: Native.ProtectedRequest | undefined;
  /** Owned copy of the complete protected request envelope. */
  public readonly envelope: Uint8Array;

  public constructor(native: Native.ProtectedRequest) {
    this.#native = native;
    this.envelope = native.take_envelope();
  }

  /** Return whether the response capability was used or discarded. */
  public get consumed(): boolean {
    return this.#native === undefined;
  }

  /**
   * Check a complete finite reply. Collect the HTTP body to its real EOF first.
   * This uses the response right, also after an error. An SSE reply throws `StateError`.
   */
  public openResponse(envelope: Uint8Array): Response {
    const opener = this.intoOpener();
    try {
      let offset = 0;
      while (offset < envelope.byteLength) {
        const { consumed, record } = opener.feed(envelope.subarray(offset, Math.min(offset + 64 * 1024, envelope.byteLength)));
        if (record?.kind === "start" && record.mode === "sse") {
          throw new StateError();
        }
        if (consumed === 0) {
          throw new ProtocolError("malformed_envelope", "response reader made no progress");
        }
        offset += consumed;
      }
      const response = opener.finishEof();
      if (response === undefined) {
        throw new ProtocolError("malformed_envelope", "finite response body is missing");
      }
      return response;
    } finally {
      opener.close();
    }
  }

  /** Transfer the one response right to a live checked record reader. */
  public intoOpener(): ResponseOpener {
    const native = requireHandle(this.#native);
    try {
      return new ResponseOpener(callNative(() => native.into_opener()));
    } finally {
      this.close();
    }
  }

  /** Discard the response capability. This method is idempotent. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** One checked request writer. Rust owns all record and compression state. */
export class StreamRequestSealer {
  #native: Native.StreamRequestSealer | undefined;
  /** Protected prefix and START bytes. Send these first. */
  public readonly start: Uint8Array;

  public constructor(native: Native.StreamRequestSealer) {
    this.#native = native;
    this.start = native.take_start();
  }

  /**
   * Accept clear body bytes and return at most one protected DATA record.
   * Pass `input.subarray(consumed)` to the next call until all bytes are used.
   * No record means that the writer waits for more bytes. Bytes above
   * `maxRequestBytes` or Content-Length throw `limit_exceeded`. After an error,
   * close the writer and abort the POST.
   */
  public push(input: Uint8Array): { readonly consumed: number; readonly record?: Uint8Array } {
    // The WASM module copies its input. Keep that copy to one record at most.
    const result = callNative(() => requireHandle(this.#native).push(bodyBytes(input.subarray(0, 64 * 1024))));
    try {
      const record = result.take_record();
      return record === undefined ? { consumed: result.consumed } : { consumed: result.consumed, record };
    } finally {
      result.free();
    }
  }

  /**
   * Seal final DATA, if any, and END, then receive the one-use response right.
   * This closes the writer. Fewer bytes than Content-Length throw `invalid_configuration`.
   */
  public finish(): StreamFinishedRequest {
    const native = requireHandle(this.#native);
    try {
      return new StreamFinishedRequest(callNative(() => native.finish()));
    } finally {
      this.close();
    }
  }

  /** Discard the writer without END. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Final DATA, if any, and END bytes, with the one-use response right. */
export class StreamFinishedRequest {
  #native: Native.ProtectedRequest | undefined;
  /** Final DATA, if any, and END bytes. Send these before outer EOF. */
  public readonly end: Uint8Array;

  public constructor(native: Native.ProtectedRequest) {
    this.#native = native;
    this.end = native.take_envelope();
  }

  /** Transfer the response right to a checked record reader. */
  public intoOpener(): ResponseOpener {
    const native = requireHandle(this.#native);
    try {
      return new ResponseOpener(callNative(() => native.into_opener()));
    } finally {
      this.close();
    }
  }

  /** Discard the response right. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** One checked response record. SSE DATA holds one clear complete block. */
export type CheckedRecord =
  | { readonly kind: "start"; readonly status: number; readonly headers: readonly Header[]; readonly mode: "finite" | "sse" }
  | { readonly kind: "sse_data"; readonly block: Uint8Array }
  | { readonly kind: "end" };

/** One response reader that accepts any byte cuts. */
export class ResponseOpener {
  #native: Native.ResponseOpener | undefined;

  public constructor(native: Native.ResponseOpener) { this.#native = native; }

  /**
   * Consume at most one record. In a browser each call copies its input, so pass
   * at most 64 KiB. Pass `input.subarray(consumed)` to the next call until all
   * bytes are used. Finite DATA returns no public record. After an error, close
   * this reader.
   */
  public feed(input: Uint8Array): { readonly consumed: number; readonly record?: CheckedRecord } {
    const native = requireHandle(this.#native);
    const result = callNative(() => native.feed(bodyBytes(input)));
    try {
      let record: CheckedRecord | undefined;
      switch (result.kind) {
        case 1:
          record = { kind: "start", status: result.status, headers: decodeHeaders(result.headers_json), mode: result.mode === 2 ? "sse" : "finite" };
          break;
        case 2:
          record = { kind: "sse_data", block: result.block };
          break;
        case 3:
          record = { kind: "end" };
          break;
      }
      return record === undefined ? { consumed: result.consumed } : { consumed: result.consumed, record };
    } finally {
      result.free();
    }
  }

  /**
   * Call after the transport reports real outer body EOF. Check END and return
   * a finite response, if any. This method cannot observe transport EOF itself.
   * Without END it throws `malformed_envelope`. Close the reader after an error.
   */
  public finishEof(): Response | undefined {
    const native = requireHandle(this.#native);
    const response = callNative(() => native.finish_eof());
    this.close();
    return response === undefined ? undefined : responseFromNative(response);
  }

  /** Stop without a complete-response claim. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Reusable server with one advertised key and other accepted keys. */
export class Server {
  /**
   * Validate and copy one server key configuration.
   *
   * All keys are PEM text. The server does not check the signature or the end
   * date of a key record. Check it first with
   * `python -m hpke_http.keys show FILE --roots FILE`.
   *
   * @param privateKey - Server private key file.
   * @param publicKey - Signed key record of this private key, or its public key file.
   * @param limits - Optional limits applied to every request and response.
   * @param acceptedKeys - Other pairs to accept: a private key, then its key record or public key file.
   * @throws {@link ProtocolError} with `invalid_configuration` for an invalid file,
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
    const normalized = normalizeLimits(limits);
    const nativeLimits = makeLimits(module, normalized);
    try {
      const native = callNative(
        () =>
          new module.Server(
            text(privateKey, "privateKey"),
            text(publicKey, "publicKey"),
            textList(acceptedKeys.flatMap((pair) => [pair[0], pair[1]]), "acceptedKeys"),
            nativeLimits,
          ),
      );
      const envelope = callNative(() => native.max_complete_envelope_len());
      serverHandles.set(this, native);
      serverLimits.set(this, {
        body: maximumBodyLength(normalized),
        envelope,
      });
    } finally {
      nativeLimits.free();
    }
  }

  /** Raw key record for a key GET, or `undefined` without a signed record. */
  public get keyRecord(): Uint8Array | undefined {
    return requireServerHandle(this).key_record;
  }

  /**
   * Parse bounded public fields from a supplied complete envelope. An HTTP
   * host checks real outer EOF first; this method checks only supplied bytes.
   *
   * @throws {@link ProtocolError} with `malformed_envelope`, `unsupported_version`,
   * `unsupported_suite`, `unknown_recipient_key`, or `limit_exceeded`.
   */
  public preparse(envelope: Uint8Array): PreparsedRequest {
    const native = requireServerHandle(this);
    checkLength(envelope.byteLength, requireServerLimits(this).envelope);
    return new PreparsedRequest(
      callNative(() => native.preparse(ownedBytes(envelope, "envelope"))),
      this,
    );
  }

  /** Return the byte length of the public prefix and START, or `undefined` if more bytes are needed. */
  public streamStartLength(input: Uint8Array): number | undefined {
    // No START is longer, also at the hard limits.
    return callNative(() => requireServerHandle(this).stream_start_length(input.subarray(0, 128 * 1024)));
  }

  /** Read one exact START before the host resolves its public PSK ID. It throws the errors of `preparse`. */
  public preparseStream(first: Uint8Array): PreparsedStreamRequest {
    checkLength(first.byteLength, 128 * 1024);
    return new PreparsedStreamRequest(
      callNative(() => requireServerHandle(this).preparse_stream(ownedBytes(first, "first"))),
      this,
    );
  }

  /**
   * Release the native private-key copies and revoke pending pre-authentication stages.
   * This method is idempotent and cannot clear key text that the caller holds.
   */
  public close(): void {
    const native = serverHandles.get(this);
    native?.free();
    serverHandles.delete(this);
    serverLimits.delete(this);
  }
}

/** Parsed START waiting for the host's PSK lookup and tag check. */
export class PreparsedStreamRequest {
  #native: Native.PreparsedStreamRequest | undefined;
  readonly #server: Server;
  /** Untrusted public PSK ID for lookup before START authentication; not the PSK. */
  public readonly pskId: Uint8Array;

  public constructor(native: Native.PreparsedStreamRequest, server: Server) {
    this.#native = native;
    this.#server = server;
    this.pskId = native.psk_id;
  }

  /**
   * Authenticate START with the PSK resolved for `pskId`. An error also uses this stage.
   *
   * @throws {@link ProtocolError} with `invalid_credential` for a PSK that is too
   * short or equals its ID, `authentication_failed`, or `invalid_request_time`.
   */
  public authenticate(psk: Uint8Array): AuthenticatedStreamRequest {
    const native = requireHandle(this.#native);
    try {
      return new AuthenticatedStreamRequest(callNative(() => native.authenticate(
        requireServerHandle(this.#server), ownedBytes(psk, "psk"), currentUnixSeconds(),
      )), requireServerLimits(this.#server).body);
    } finally {
      this.close();
    }
  }

  /** Discard this stage. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/**
 * Authenticated START waiting for atomic replay admission.
 * The host must reserve `replayId` atomically if absent and keep it until
 * `retainUntilExclusive`. The reservation may expire at that Unix second.
 * Report an uncertain store result as `accepted: false`.
 */
export class AuthenticatedStreamRequest {
  #native: Native.AuthenticatedStreamRequest | undefined;
  readonly #maximumBody: number;
  /** Stable 32-byte key for one replay reservation. */
  public readonly replayId: Uint8Array;
  /** Unix second when the replay reservation may expire. */
  public readonly retainUntilExclusive: number;

  public constructor(native: Native.AuthenticatedStreamRequest, maximumBody: number) {
    this.#native = native;
    this.#maximumBody = maximumBody;
    this.replayId = native.replay_id;
    this.retainUntilExclusive = native.retain_until_exclusive;
  }

  /**
   * Apply the replay result before its deadline and release checked fields on success.
   *
   * @throws {@link ProtocolError} with `replay_rejected` if `accepted` is false, or
   * `invalid_request_time` from `retainUntilExclusive`.
   */
  public admit(options: { readonly accepted: boolean }): OpenedStreamRequest {
    const native = requireHandle(this.#native);
    try {
      return new OpenedStreamRequest(callNative(() => native.admit(
        isAccepted(options.accepted), currentUnixSeconds(),
      )), this.#maximumBody);
    } finally {
      this.close();
    }
  }

  /** Discard this stage. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** One checked upload record. Clear DATA must be stored until END and EOF. */
export type CheckedRequestRecord =
  | { readonly kind: "data"; readonly block: Uint8Array }
  | { readonly kind: "end" };

/**
 * Checked START and an incremental DATA reader. Check the host target policy
 * and hold DATA from the app until END and real outer EOF.
 */
export class OpenedStreamRequest {
  #native: Native.OpenedStreamRequest | undefined;
  readonly #maximumBody: number;
  /** Authenticated request fields, available after replay admission. */
  public readonly head: RequestHead;

  public constructor(native: Native.OpenedStreamRequest, maximumBody: number) {
    this.#native = native;
    this.#maximumBody = maximumBody;
    this.head = {
      method: native.method as Method,
      authority: native.authority,
      path: native.path,
      headers: decodeHeaders(native.headers_json),
    };
  }

  /**
   * Check at most one DATA or END record from any byte cut. Pass
   * `input.subarray(consumed)` again until all bytes are used.
   */
  public feed(input: Uint8Array): { readonly consumed: number; readonly record?: CheckedRequestRecord } {
    const result = callNative(() => requireHandle(this.#native).feed(bodyBytes(input.subarray(0, 64 * 1024))));
    try {
      let record: CheckedRequestRecord | undefined;
      if (result.kind === 1) { record = { kind: "data", block: result.block }; }
      if (result.kind === 2) { record = { kind: "end" }; }
      return record === undefined ? { consumed: result.consumed } : { consumed: result.consumed, record };
    } finally {
      result.free();
    }
  }

  /**
   * Call after the transport reports real outer EOF. Check END and grant the
   * one-use response right. This method cannot observe transport EOF itself.
   */
  public finishEof(): StreamResponseRight {
    const native = requireHandle(this.#native);
    try {
      return new StreamResponseRight(callNative(() => native.finish_eof()), this.#maximumBody);
    } finally {
      this.close();
    }
  }

  /** Discard the upload and its response right. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** The one-use right to protect the reply to one request. */
class ResponseRight {
  #native: Native.OpenedRequest | undefined;
  readonly #maximumBody: number;

  protected constructor(native: Native.OpenedRequest, maximumBody: number) {
    this.#native = native;
    this.#maximumBody = maximumBody;
  }

  /** Return whether the response right was used or discarded. */
  public get responseConsumed(): boolean {
    return this.#native === undefined;
  }

  /**
   * Protect a complete finite response. An error after status validation
   * closes this right. Close it after any error; do not send a partial reply.
   * An SSE content type throws `invalid_configuration`.
   */
  public protectResponse(response: Response): Uint8Array {
    const native = requireHandle(this.#native);
    validateResponseStatus(response.status);
    try {
      const body = bodyBytes(response.body ?? EMPTY_BYTES);
      checkLength(body.byteLength, this.#maximumBody);
      return callNative(() => native.protect_response(
        response.status, encodeHeaders(response.headers), body,
      ));
    } finally {
      this.close();
    }
  }

  /**
   * Start a checked response stream. `Content-Type: text/event-stream` selects SSE:
   * use `sealSseBlock`. It needs status 200, no Content-Length, and no
   * Content-Encoding. For other types call `sealFiniteBody` once. An error after
   * status validation closes this right. Close it after any error.
   */
  public startResponse(status: number, headers: readonly Header[]): ResponseSealer {
    const native = requireHandle(this.#native);
    validateResponseStatus(status);
    try {
      return new ResponseSealer(callNative(() => native.start_response(status, encodeHeaders(headers))));
    } finally {
      this.close();
    }
  }

  /** Discard the response right. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Response right granted after checked END and real outer EOF seen by the caller. */
export class StreamResponseRight extends ResponseRight {
  public constructor(native: Native.OpenedRequest, maximumBody: number) {
    super(native, maximumBody);
  }
}

/** One-shot server stage waiting for host PSK resolution. */
export class PreparsedRequest {
  #native: Native.PreparsedRequest | undefined;
  readonly #server: Server;
  /** Untrusted public PSK ID for lookup before START authentication; not the PSK. */
  public readonly pskId: Uint8Array;

  public constructor(native: Native.PreparsedRequest, server: Server) {
    this.#native = native;
    this.#server = server;
    this.pskId = native.psk_id;
  }

  /** Return whether this stage was used, discarded, or revoked with its server. */
  public get consumed(): boolean {
    return this.#native === undefined || !serverHandles.has(this.#server);
  }

  /**
   * Consume this stage, authenticate the request, and retain plaintext until replay
   * admission. An error also uses this stage.
   *
   * @throws {@link ProtocolError} with `invalid_credential` for a PSK that is too
   * short or equals its ID, `authentication_failed`, `invalid_request_time`,
   * `malformed_envelope`, or `limit_exceeded`.
   */
  public authenticate(psk: Uint8Array): AuthenticatedRequest {
    const native = requireHandle(this.#native);
    try {
      return new AuthenticatedRequest(
        callNative(() =>
          native.authenticate(
            requireServerHandle(this.#server),
            ownedBytes(psk, "psk"),
            currentUnixSeconds(),
          ),
        ),
        requireServerLimits(this.#server).body,
      );
    } finally {
      this.close();
    }
  }

  /** Discard this stage without authenticating. This method is idempotent. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Authenticated request paused before atomic replay admission and plaintext release. */
export class AuthenticatedRequest {
  #native: Native.AuthenticatedRequest | undefined;
  readonly #maximumBody: number;
  /** Stable 32-byte key for one atomic reserve-if-absent operation. */
  public readonly replayId: Uint8Array;

  /** Unix second when the replay reservation may expire. */
  public readonly retainUntilExclusive: number;

  public constructor(native: Native.AuthenticatedRequest, maximumBody: number) {
    this.#native = native;
    this.#maximumBody = maximumBody;
    this.replayId = native.replay_id;
    this.retainUntilExclusive = native.retain_until_exclusive;
  }

  /** Return whether this admission stage was used or discarded. */
  public get consumed(): boolean {
    return this.#native === undefined;
  }

  /**
   * Consume this stage and apply the result of one atomic replay-store operation.
   *
   * Plaintext is released only when `accepted` is true and the authenticated
   * deadline has not passed. Uncertain store results must be reported as false.
   *
   * @throws {@link ProtocolError} with `replay_rejected` if `accepted` is false, or
   * `invalid_request_time` from `retainUntilExclusive`.
   */
  public admit(options: { readonly accepted: boolean }): OpenedRequest {
    const native = requireHandle(this.#native);
    try {
      return new OpenedRequest(
        callNative(() => native.admit(isAccepted(options.accepted), currentUnixSeconds())),
        this.#maximumBody,
      );
    } finally {
      this.close();
    }
  }

  /** Discard the authenticated request without releasing plaintext. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

/** Verified plaintext request plus its one-shot response protector. */
export class OpenedRequest extends ResponseRight {
  /** Owned authenticated request data. Check host target policy before dispatch. */
  public readonly request: Required<Request>;

  public constructor(native: Native.OpenedRequest, maximumBody: number) {
    super(native, maximumBody);
    this.request = {
      method: native.method as Method,
      authority: native.authority,
      path: native.path,
      headers: decodeHeaders(native.headers_json),
      body: native.take_body(),
    };
  }
}

/**
 * One checked response writer for a finite body or complete LF-normalized SSE
 * blocks. A failed native seal or finish leaves the writer unable to send END.
 * Close it and abort any partial outer response after such an error.
 */
export class ResponseSealer {
  #native: Native.ResponseSealer | undefined;
  /** Protected response prefix and START bytes. Send these first. */
  public readonly start: Uint8Array;

  public constructor(native: Native.ResponseSealer) {
    this.#native = native;
    this.start = native.take_start();
  }

  /** Protect a finite body once. An empty body emits no DATA record. */
  public sealFiniteBody(body: Uint8Array): Uint8Array | undefined {
    return callNative(() => requireHandle(this.#native).seal_finite_body(ownedBytes(body, "body")));
  }

  /** Protect one complete LF-normalized SSE block, including its final blank line. */
  public sealSseBlock(block: Uint8Array): Uint8Array {
    return callNative(() => requireHandle(this.#native).seal_sse_block(ownedBytes(block, "block")));
  }

  /**
   * Protect END. For a finite reply, call `sealFiniteBody` once first, even
   * when the body is empty. The caller must then end the outer HTTP body.
   */
  public finish(): Uint8Array {
    const native = requireHandle(this.#native);
    try { return callNative(() => native.finish()); }
    finally { this.close(); }
  }

  /** Discard the writer without END. This method is idempotent. */
  public close(): void {
    this.#native?.free();
    this.#native = undefined;
  }
}

const EMPTY_BYTES = new Uint8Array();

function validateResponseStatus(status: number): void {
  if (!Number.isSafeInteger(status) || status < 200 || status > 599) {
    throw new ProtocolError("invalid_configuration", "response status must be an integer from 200 through 599");
  }
}

function requireNative(): NativeModule {
  if (nativeModule === undefined) {
    throw new InitializationError(
      "hpke-http is not initialized; await initialize() from the browser or node entry point",
    );
  }
  return nativeModule;
}

function makeLimits(module: NativeModule, limits: Limits): Native.Limits {
  return callNative(
    () =>
      new module.Limits(
        limits.maxBodyLength,
        limits.maxHeaderBytes,
        limits.maxHeaderCount,
        limits.maxTargetLength,
        limits.maxRequestBytes,
      ),
  );
}

const MAXIMUM_LIMITS: Readonly<Required<Limits>> = {
  maxBodyLength: 64 * 1024 * 1024,
  maxHeaderBytes: 64 * 1024,
  maxHeaderCount: 256,
  maxTargetLength: 8 * 1024,
  maxRequestBytes: 4 * 1024 * 1024 * 1024,
};

/** @internal */
export function normalizeLimits(limits: Limits): Limits {
  const normalized: { -readonly [Name in keyof Limits]: number } = {};
  for (const name of Object.keys(MAXIMUM_LIMITS) as (keyof Limits)[]) {
    const value = limits[name];
    if (value === undefined) { continue; }
    const minimum = name === "maxRequestBytes" ? 1 : 0;
    const maximum = MAXIMUM_LIMITS[name];
    if (!Number.isSafeInteger(value) || value < minimum || value > maximum) {
      throw new ProtocolError(
        "invalid_configuration",
        `${name} must be an integer from ${String(minimum)} through ${String(maximum)}`,
      );
    }
    normalized[name] = value;
  }
  return normalized;
}

function currentUnixSeconds(): number {
  const seconds = Math.floor(Date.now() / 1000);
  if (!Number.isSafeInteger(seconds) || seconds < 0) {
    throw new ProtocolError("clock_unavailable", "system clock cannot provide a Unix timestamp");
  }
  return seconds;
}

function requireHandle<T>(handle: T | undefined): T {
  if (handle === undefined) {
    throw new StateError();
  }
  return handle;
}

function requireServerHandle(server: Server): Native.Server {
  return requireHandle(serverHandles.get(server));
}

function requireServerLimits(server: Server): { body: number; envelope: number } {
  return requireHandle(serverLimits.get(server));
}

function maximumBodyLength(limits: Limits): number {
  return limits.maxBodyLength ?? 8 * 1024 * 1024;
}

function checkLength(length: number, maximum: number): void {
  if (length > maximum) {
    throw new ProtocolError("limit_exceeded", "limit exceeded");
  }
}

function callNative<T>(operation: () => T): T {
  try {
    return operation();
  } catch (error: unknown) {
    throw mapNativeError(error);
  }
}

function mapNativeError(error: unknown): Error {
  // WASM throws a text. The Node add-on can only throw an Error with that text.
  const raw = typeof error === "string"
    ? error
    : error instanceof Error && "code" in error && error.code === "GenericFailure" ? error.message : undefined;
  if (raw !== undefined) {
    const [, code = "native_error", message = raw] = /^([a-z_]+)\n([^]*)$/.exec(raw) ?? [];
    return code === "state_consumed" ? new StateError() : new ProtocolError(code, message);
  }
  return error instanceof Error ? error : new ProtocolError("native_error", String(error));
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
  if (!ArrayBuffer.isView(value) || value[Symbol.toStringTag] !== "Uint8Array") {
    throw new TypeError(`${name} must be a Uint8Array`);
  }
  return Uint8Array.from(value);
}

/**
 * Give both native modules the same body bytes. The browser module also accepts
 * other number lists, and refuses an array whose memory moved to a worker.
 */
function bodyBytes(value: Uint8Array): Uint8Array {
  const bytes = value[Symbol.toStringTag] === "Uint8Array" ? value : Uint8Array.from(value);
  // This throws a TypeError for moved memory, which else looks like an empty body.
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

function responseFromNative(native: Native.Response): Response {
  try {
    return {
      status: native.status,
      headers: decodeHeaders(native.headers_json),
      body: native.body,
    };
  } finally {
    native.free();
  }
}
