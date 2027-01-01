import { ClientCore, copyEndToEndHeaders, responseToWeb } from "./fetch.js";
import type { HpkeClientConfiguration } from "./fetch.js";
import { HpkeError, requireFacts, stateError } from "./index.js";
import type { SocketEvent, SocketHead, SocketOpening, SocketReader, SocketWriter } from "./index.js";

/** Subprotocol of the outer WebSocket. */
export const SOCKET_PROTOCOL = "hpke-http-6";

// A copy of the engine. No test compares it: if it changes in rust/hpke-http/src/socket.rs, change it here too.
/** Largest outer message of a client in bytes. Set it as the message limit of the WebSocket server that you use. */
export const MAX_CLIENT_MESSAGE = 67_485;

// Outer close codes: PROTOCOL.md, "Socket".
const OUTER_OK = 1000;
const OUTER_FAILED = 1011;
const OUTER_FAULT = 4400;
const OUTER_TIMEOUT = 4408;
// Close codes of RFC 6455, section 7.4.1. The last two are never sent.
const PROTOCOL_FAULT = 1002;
const TOO_LONG = 1009;
const NO_CODE = 1005;
const CUT = 1006;

/** RFC 6455, section 4.1: a subprotocol is a token. A comma would make two of one. */
const TOKEN = /^[!#$%&'*+.^_`|~0-9A-Za-z-]+$/;

/** The configuration of one WebSocket class. */
export interface HpkeWebSocketConfiguration extends HpkeClientConfiguration {
  /**
   * Time limit in milliseconds from the end of the key GET to the answer of the app, above 0 and at most
   * 2,147,483,647. The default is 30,000. After it, the socket gets an `error` event with a `DOMException` named
   * `TimeoutError`.
   */
  readonly openTimeoutMs?: number;
}

/** Options of one socket. */
export interface HpkeWebSocketOptions {
  /** Subprotocols, the best one first. */
  readonly protocols?: string | readonly string[];
  /** Fields for the app, such as `authorization`. The client encrypts them. */
  // Not `HeadersInit`: only the DOM and WebWorker libs declare it, as with `RequestInfo` in fetch.ts.
  readonly headers?: ConstructorParameters<typeof Headers>[0];
}

/**
 * A class with the shape of the platform's `WebSocket`, for `wss:` URLs of the app.
 *
 * The second argument has the subprotocols, or {@link HpkeWebSocketOptions}.
 */
export interface HpkeWebSocketConstructor {
  /**
   * @throws `HpkeError` with `invalid_target` for a wrong URL, `invalid_configuration` for a wrong subprotocol,
   * `inner_content_encoding`, `initialization_failed` before `initialize()`, or `state_consumed` after `close()`. A
   * wrong field in `headers` throws the `TypeError` of `Headers`.
   */
  new (url: string | URL, options?: string | readonly string[] | HpkeWebSocketOptions): WebSocket;
  readonly prototype: WebSocket;
  readonly CONNECTING: 0;
  readonly OPEN: 1;
  readonly CLOSING: 2;
  readonly CLOSED: 3;

  /**
   * Stop new sockets, clear the copy of the PSK, and cut each socket of this class: it gets an `error` event
   * with `state_consumed`, and its app at the server gets the code 1006. A second call has no effect.
   */
  close(): void;
}

/**
 * The `error` event of a protected socket. A `close` event with the code 1006 comes after it.
 *
 * After a received message over `maxBodyLength` (`limit_exceeded`), the socket still waits for the Close of the server.
 * Then the `close` event has the code of the server.
 */
export class HpkeErrorEvent extends Event {
  /**
   * An `HpkeError`, a `DOMException` named `TimeoutError` or `AbortError`, or what the class of the outer WebSocket
   * threw.
   */
  public readonly error: unknown;

  public constructor(error: unknown) {
    super("error");
    this.error = error;
  }
}

/**
 * Create a class that opens protected WebSockets, with the shape of the platform's `WebSocket`. So you can give it to
 * a library that takes a WebSocket class.
 *
 * The differences from the platform:
 *
 * - The second argument can have `headers`.
 * - The `error` event is an {@link HpkeErrorEvent} with the reason. If the app refuses the socket, its `error` has the
 *   code `socket_refused`, and `response` has the whole reply.
 * - `send` takes text, `ArrayBuffer`, and views, but no `Blob`.
 * - `bufferedAmount` counts the encrypted bytes.
 * - The constructor and `close` throw an `HpkeError` for a wrong URL, subprotocol, code, or reason.
 * - The class adds no `Origin` and no cookies to the request that the app gets: give an `origin` in `headers`. In a
 *   browser, the outer WebSocket can still carry both, and a proxy can read them.
 * - If the app chooses none of the subprotocols, the socket still opens, with an empty `protocol`.
 *
 * The class answers and sends pings itself. It does not connect again. A server ends a socket with the code 1001
 * before it is one hour old.
 *
 * @throws The errors of `createHpkeFetch`, and `RangeError` for a wrong `openTimeoutMs`.
 */
export function createHpkeWebSocket(configuration: HpkeWebSocketConfiguration): HpkeWebSocketConstructor {
  const core = new ClientCore(configuration);
  const openTimeoutMs = configuration.openTimeoutMs ?? 30_000;
  // setTimeout runs at once for a delay above 2^31 - 1 ms.
  if (!Number.isFinite(openTimeoutMs) || openTimeoutMs <= 0 || openTimeoutMs > 2_147_483_647) {
    throw new RangeError("openTimeoutMs must be above 0 and at most 2,147,483,647");
  }
  class HpkeWebSocket extends ProtectedWebSocket {
    public static close(): void { core.close(); }

    public constructor(url: string | URL, options?: string | readonly string[] | HpkeWebSocketOptions) {
      super(core, openTimeoutMs, url, options);
    }
  }
  // The platform type has overloads of addEventListener for each event, which a class cannot take from EventTarget.
  return HpkeWebSocket as unknown as HpkeWebSocketConstructor;
}

type Handler<E extends Event> = ((this: WebSocket, event: E) => unknown) | null;

/** One protected socket. A member with no comment is as in the platform's `WebSocket`. */
class ProtectedWebSocket extends EventTarget implements Omit<WebSocket, "addEventListener" | "removeEventListener"> {
  public static readonly CONNECTING = 0;
  public static readonly OPEN = 1;
  public static readonly CLOSING = 2;
  public static readonly CLOSED = 3;
  public readonly CONNECTING = 0;
  public readonly OPEN = 1;
  public readonly CLOSING = 2;
  public readonly CLOSED = 3;

  public readonly url: string;
  /** The format has no extension. */
  public readonly extensions = "";
  public binaryType: BinaryType = "blob";
  public onopen: Handler<Event> = null;
  public onmessage: Handler<MessageEvent> = null;
  public onerror: Handler<Event> = null;
  public onclose: Handler<CloseEvent> = null;

  readonly #core: ClientCore;
  readonly #origin: string;
  /** Ends the steps before the first message. */
  readonly #cut = new AbortController();
  #state: 0 | 1 | 2 | 3 = 0;
  #protocol = "";
  #outer: WebSocket | undefined;
  #opening: SocketOpening | undefined;
  #reader: SocketReader | undefined;
  #writer: SocketWriter | undefined;
  /** The one timer: for the opening, then for the silence of the server, then for its Close. */
  #timer: ReturnType<typeof setTimeout> | undefined;
  #heardAt = 0;
  /** What the outer socket gave right after `open`, for the next task. */
  #held: (() => void)[] | undefined;
  #pings = 0;

  public constructor(
    core: ClientCore, openTimeoutMs: number, url: string | URL,
    options: string | readonly string[] | HpkeWebSocketOptions = {},
  ) {
    super();
    if (core.stop.signal.aborted) { throw stateError(); }
    // The app URL of a socket has the scheme https inside (RFC 8441, section 5).
    const target = core.target(String(url).replace(/^wss:/i, "https:"));
    this.url = target.href.replace(/^https:/, "wss:");
    this.#origin = target.origin.replace(/^https:/, "wss:");
    const { protocols = [], headers }: HpkeWebSocketOptions = typeof options === "string" || isList(options)
      ? { protocols: options }
      : options;
    const asked = typeof protocols === "string" ? [protocols] : protocols;
    if (new Set(asked).size !== asked.length || !asked.every((protocol) => TOKEN.test(protocol))) {
      throw new HpkeError("invalid_configuration", "each subprotocol must be a token, and occur once");
    }
    const fields = [...copyEndToEndHeaders(new Headers(headers))];
    if (asked.length > 0) { fields.push({ name: "sec-websocket-protocol", value: asked.join(", ") }); }

    this.#core = core;
    for (const type of ["open", "message", "error", "close"] as const) {
      // A listener that comes first, so that it runs before those of the app.
      this.addEventListener(type, (event) => {
        (this[`on${type}`] as Handler<Event>)?.call(this as unknown as WebSocket, event);
      });
    }
    core.stop.signal.addEventListener("abort", this.#stop, { once: true });
    void this.#open({ authority: target.host, path: `${target.pathname}${target.search}`, headers: fields }, openTimeoutMs)
      .catch((error: unknown) => { this.#fail(error); });
  }

  public get readyState(): 0 | 1 | 2 | 3 { return this.#state; }

  /** The subprotocol that the app chose, or "". */
  public get protocol(): string { return this.#protocol; }

  /** The encrypted bytes that wait in the outer WebSocket. */
  public get bufferedAmount(): number { return this.#outer?.bufferedAmount ?? 0; }

  /**
   * Send one message. After the socket began to close, this drops the message, as the platform does.
   *
   * @throws `DOMException` named `InvalidStateError` before the `open` event, and `TypeError` for a `Blob` and for
   * each value that is not text or bytes.
   */
  public send(data: string | ArrayBufferLike | ArrayBufferView | Blob): void {
    const message = typeof data === "string" ? data : toBytes(data);
    if (this.#state === 0) { throw new DOMException("the socket is not open", "InvalidStateError"); }
    if (this.#state !== 1) { return; }
    for (const part of this.#writer?.send(message) ?? []) { this.#put(part); }
  }

  /**
   * Send a Close after the messages of `send`. The `close` event comes after the Close of the server. With none in 10
   * seconds, an `error` event comes, and then a `close` event with the code 1006. Before the `open` event, this drops
   * the socket, with the same two events.
   *
   * @throws `HpkeError` with `invalid_configuration` for a code that no side can send, and for a reason of more than
   * 123 bytes.
   */
  public close(code?: number, reason?: string): void {
    if (this.#state === 0) {
      this.#fail(new DOMException("the socket was closed before it opened", "AbortError"));
    } else if (this.#state === 1) {
      this.#sendClose(code, reason);
    }
  }

  readonly #stop = (): void => { this.#fail(stateError()); };

  /** Open the outer WebSocket and send the first message. {@link #receive} gets the answer. */
  async #open(head: SocketHead, openTimeoutMs: number): Promise<void> {
    const { endpoint } = this.#core;
    await endpoint.getKey(this.#cut.signal);
    // A close can come between the end of the GET and this line.
    this.#cut.signal.throwIfAborted();
    this.#later(openTimeoutMs, () => {
      this.#fail(new DOMException("the socket did not open in time", "TimeoutError"));
    });
    const outer = new endpoint.webSocket(endpoint.endpoint.href.replace(/^https:/, "wss:"), SOCKET_PROTOCOL);
    this.#outer = outer;
    outer.binaryType = "arraybuffer";
    let cause: unknown;
    // A browser gives no cause. A close event comes after each error event.
    outer.onerror = (event) => { cause = "error" in event ? event.error : undefined; };
    outer.onclose = (event) => { this.#inOrder(() => { this.#outerClosed(event.code, cause); }); };
    outer.onmessage = (event) => { this.#inOrder(() => { this.#receive(event.data); }); };
    await new Promise<void>((resolve) => { outer.onopen = () => { resolve(); }; });
    if (outer.protocol !== SOCKET_PROTOCOL) {
      throw new HpkeError("outer_subprotocol", `protected endpoint must select ${SOCKET_PROTOCOL}`);
    }
    const { started } = await this.#core.start((client) => client.connect(head), ({ opening }) => opening.close(),
      this.#cut.signal);
    if (this.#state !== 0) {
      started.opening.close();
      return;
    }
    this.#opening = started.opening;
    this.#put(started.first);
  }

  #inOrder(work: () => void): void {
    if (this.#held === undefined) { work(); } else { this.#held.push(work); }
  }

  #receive(data: unknown): void {
    if (this.#state === 3) { return; }
    this.#heardAt = performance.now();
    this.#pings = 0;
    try {
      // The engine refuses an empty message, so a text message is a fault.
      const message = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array();
      if (this.#reader === undefined) {
        this.#answer(message);
      } else {
        this.#give(this.#reader.read(message));
      }
    } catch (error: unknown) {
      this.#fault(error);
    }
  }

  /** Read the first message of the server. */
  #answer(message: Uint8Array): void {
    if (this.#opening === undefined) { throw new HpkeError("malformed_envelope", "the server sent a message too early"); }
    const answer = this.#opening.read(message);
    if (answer.kind === "refused") {
      this.#fail(new HpkeError("socket_refused", `the socket was refused with status ${String(answer.status)}`, {
        statusCode: answer.status,
        response: responseToWeb("GET", answer),
      }));
      return;
    }
    this.#reader = answer.reader;
    this.#writer = answer.writer;
    this.#protocol = answer.headers.find((field) => field.name === "sec-websocket-protocol")?.value ?? "";
    this.#state = 1;
    this.#listen();
    // Node.js can give the next messages in this same task. An app that awaits `open` adds its listeners after it.
    const held: (() => void)[] = [];
    this.#held = held;
    setTimeout(() => {
      this.#held = undefined;
      for (const work of held) { work(); }
    }, 0);
    this.dispatchEvent(new Event("open"));
  }

  #give(event: SocketEvent | undefined): void {
    switch (event?.kind) {
      case "text":
        this.#message(event.text);
        break;
      case "binary":
        // The facade gives an array of its own.
        this.#message(this.binaryType === "blob" ? new Blob([event.bytes as Uint8Array<ArrayBuffer>]) : event.bytes.buffer);
        break;
      case "ping":
        if (this.#state === 1 && this.#writer !== undefined) { this.#put(this.#writer.pong(event.bytes)); }
        break;
      case "too-long":
        if (this.#state === 1) {
          this.#sendClose(TOO_LONG);
          this.dispatchEvent(new HpkeErrorEvent(new HpkeError("limit_exceeded", "a message is over maxBodyLength")));
        }
        break;
      case "close":
        // RFC 6455, section 5.5.1: reply with the code of the peer.
        if (this.#state === 1) { this.#sendClose(event.code); }
        this.#end();
        this.dispatchEvent(new CloseEvent("close", { code: event.code ?? NO_CODE, reason: event.reason, wasClean: true }));
        break;
      default:
    }
  }

  #message(data: unknown): void {
    if (this.#state === 1) { this.dispatchEvent(new MessageEvent("message", { data, origin: this.#origin })); }
  }

  /** The bytes of the server are not good. */
  #fault(error: unknown): void {
    if (this.#state === 1 && this.#writer !== undefined) {
      const code = error instanceof HpkeError ? error.closeCode : undefined;
      this.#put(this.#writer.end(code ?? PROTOCOL_FAULT));
    }
    this.#fail(error, OUTER_FAULT);
  }

  /** Send one outer message. The engine gives a copy of its own, which is never in shared memory. */
  #put(message: Uint8Array): void { this.#outer?.send(message as Uint8Array<ArrayBuffer>); }

  #sendClose(code?: number, reason?: string): void {
    if (this.#writer === undefined) { return; }
    this.#put(this.#writer.end(code, reason));
    this.#state = 2;
    this.#later(requireFacts().socketCloseSeconds * 1000, () => {
      this.#fail(new HpkeError("network_error", "the server did not close the socket in time"), OUTER_TIMEOUT);
    });
  }

  /** Send a ping after a quiet time. End if nothing comes after the last ping. */
  #listen(): void {
    const { socketPingSeconds, socketPings } = requireFacts();
    const quiet = socketPingSeconds * 1000;
    const idle = performance.now() - this.#heardAt;
    if (idle < quiet) {
      // setTimeout drops the fraction of a delay, so without this the timer comes too early, again and again.
      this.#later(Math.ceil(quiet - idle), () => { this.#listen(); });
    } else if (this.#pings === socketPings) {
      this.#fail(new HpkeError("network_error", "the server is silent"), OUTER_TIMEOUT);
    } else if (this.#writer !== undefined) {
      this.#pings += 1;
      this.#put(this.#writer.ping());
      this.#later(quiet, () => { this.#listen(); });
    }
  }

  #outerClosed(code: number, cause: unknown): void {
    if (this.#state === 3) {
      clearTimeout(this.#timer);
    } else if (this.#state === 0 && (code === OUTER_FAILED || (code >= 4400 && code < 4500))) {
      this.#fail(new HpkeError("outer_closed", `protected endpoint closed the WebSocket with code ${String(code)}`, {
        closeCode: code,
      }));
    } else {
      this.#fail(new HpkeError("network_error", "protected WebSocket failed", { cause }));
    }
  }

  /** The socket is lost: an `error` event, then a `close` event. The method that calls this ends first. */
  #fail(error: unknown, outerCode = OUTER_OK): void {
    if (this.#state === 3) { return; }
    this.#end();
    this.#cut.abort(error);
    this.#closeOuter(outerCode);
    queueMicrotask(() => {
      this.dispatchEvent(new HpkeErrorEvent(error));
      this.dispatchEvent(new CloseEvent("close", { code: CUT, wasClean: false }));
    });
  }

  /** No more message goes in or out. The server closes the outer socket (RFC 6455, section 7.1.1), or a timer does. */
  #end(): void {
    this.#state = 3;
    this.#core.stop.signal.removeEventListener("abort", this.#stop);
    this.#opening?.close();
    this.#reader?.close();
    this.#writer?.close();
    this.#later(requireFacts().socketCloseSeconds * 1000, () => { this.#closeOuter(OUTER_OK); });
  }

  #closeOuter(code: number): void {
    clearTimeout(this.#timer);
    // This has no effect after the end of the outer socket.
    this.#outer?.close(code);
  }

  #later(delayMs: number, work: () => void): void {
    clearTimeout(this.#timer);
    this.#timer = setTimeout(work, delayMs);
  }
}

function isList(value: unknown): value is readonly string[] { return Array.isArray(value); }

function toBytes(data: unknown): Uint8Array {
  if (ArrayBuffer.isView(data)) { return new Uint8Array(data.buffer, data.byteOffset, data.byteLength); }
  if (data instanceof ArrayBuffer || (typeof SharedArrayBuffer !== "undefined" && data instanceof SharedArrayBuffer)) {
    return new Uint8Array(data);
  }
  throw new TypeError("a message must be text or bytes; for a Blob, send await blob.arrayBuffer()");
}
