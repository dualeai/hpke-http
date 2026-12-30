import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate as turn } from "node:timers/promises";

import {
  HpkeEndpoint,
  HpkeError,
  HpkeErrorEvent,
  MAX_CLIENT_MESSAGE,
  RefusalError,
  RequestStart,
  SOCKET_PROTOCOL,
  Server,
  createHpkeWebSocket,
  initialize,
} from "../dist/node.js";
import { signedKey } from "./keys.mjs";

const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");
const URL_LIVE = "wss://api.example.test/live?room=1";
const bytes = (text) => new TextEncoder().encode(text);
const text = (data) => new TextDecoder().decode(data);

/** An outer WebSocket in memory. `serve` gets this object too, and uses the methods below the line. */
function outerClass(serve) {
  return class Outer {
    static made = [];
    bufferedAmount = 0;
    protocol = "";
    sent = [];

    constructor(url, protocols) {
      Object.assign(this, { url, protocols });
      Outer.made.push(this);
      setImmediate(serve, this);
    }

    send(message) {
      assert.equal(this.closedWith, undefined, "a message after the outer close");
      assert.ok(message.byteLength <= MAX_CLIENT_MESSAGE);
      this.sent.push(message);
      setImmediate(() => this.take?.(message));
    }

    close(code) {
      this.closedWith ??= code;
      setImmediate(() => this.end(code));
    }

    // ---- The server.

    open(protocol = SOCKET_PROTOCOL) {
      this.protocol = protocol;
      this.onopen(new Event("open"));
    }

    give(message) {
      const data = typeof message === "string" ? message : Uint8Array.from(message).buffer;
      this.onmessage(new MessageEvent("message", { data }));
    }

    end(code) {
      if (this.ended) { return; }
      this.ended = true;
      this.onclose(new CloseEvent("close", { code }));
    }
  };
}

/** Admit each socket and give it to `app`. */
function admitting(server, app) {
  return (outer) => {
    outer.take = (message) => {
      const start = RequestStart.fromMessage(message);
      assert.deepEqual(start.pskId, PSK_ID);
      app(outer, server.authenticateSocket(start, PSK).admit({ accepted: true }));
    };
    outer.open();
  };
}

/** Accept a socket. `app` gets each event of the reader. */
function accept(outer, admitted, app, headers = []) {
  const { first, reader, writer } = admitted.accept(headers);
  outer.writer = writer;
  outer.take = (message) => {
    const event = reader.read(message);
    if (event !== undefined) { app(event, outer); }
  };
  outer.give(first);
}

const accepting = (server, app) => admitting(server, (outer, admitted) => accept(outer, admitted, app));

function closing(event, outer) {
  if (event.kind !== "close") { return; }
  outer.closeOfClient = event;
  outer.give(outer.writer.end(event.code));
  outer.end(1000);
}

function echo(event, outer) {
  if (event.kind === "text") { outer.writer.send(event.text).forEach((message) => outer.give(message)); }
  if (event.kind === "binary") { outer.writer.send(event.bytes).forEach((message) => outer.give(message)); }
  closing(event, outer);
}

/** Make a class and run the test with it. */
async function withSockets(serve, run, { limits, ...options } = {}) {
  await initialize();
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const webSocket = outerClass(serve(server));
  const gets = [];
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    webSocket,
    fetch: async (_input, init) => {
      gets.push(init.method);
      return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
    },
  });
  const Socket = createHpkeWebSocket({ endpoint, psk: PSK, pskId: PSK_ID, ...(limits && { limits }), ...options });
  try {
    await run(Socket, { made: webSocket.made, gets, server });
  } finally {
    Socket.close();
    endpoint.close();
    server.close();
  }
}

const once = (target, type) => new Promise((resolve) => { target.addEventListener(type, resolve, { once: true }); });

/** Wait for the end of a socket that fails. Gives the error. */
async function failure(socket) {
  const types = [];
  for (const type of ["open", "error", "close"]) { socket.addEventListener(type, () => types.push(type)); }
  const [error, close] = await Promise.all([once(socket, "error"), once(socket, "close")]);
  assert.ok(error instanceof HpkeErrorEvent);
  assert.deepEqual(types.slice(-2), ["error", "close"]);
  assert.deepEqual([close.code, close.reason, close.wasClean, socket.readyState], [1006, "", false, 3]);
  return error.error;
}

test("a socket has the shape of the platform and moves messages of each size", async () => {
  let head;
  const serve = (server) => admitting(server, (outer, admitted) => {
    head = admitted.head;
    accept(outer, admitted, echo, [{ name: "sec-websocket-protocol", value: "log" }]);
  });
  await withSockets(serve, async (Socket, { made, gets }) => {
    const socket = new Socket(URL_LIVE, { protocols: ["chat", "log"], headers: { authorization: "Bearer app" } });
    const calls = [];
    socket.onopen = function () { calls.push(["onopen", this === socket]); };
    socket.addEventListener("open", () => calls.push(["listener"]));
    assert.deepEqual([Socket.CONNECTING, Socket.OPEN, Socket.CLOSING, Socket.CLOSED], [0, 1, 2, 3]);
    assert.deepEqual([socket.CONNECTING, socket.OPEN, socket.CLOSING, socket.CLOSED], [0, 1, 2, 3]);
    assert.deepEqual([socket.readyState, socket.url, socket.protocol, socket.extensions, socket.binaryType],
      [0, URL_LIVE, "", "", "blob"]);
    assert.throws(() => socket.send("early"), { name: "InvalidStateError" });
    await once(socket, "open");
    assert.deepEqual(calls, [["onopen", true], ["listener"]]);
    assert.deepEqual([socket.readyState, socket.protocol, socket.bufferedAmount], [1, "log", 0]);
    assert.deepEqual([made[0].url, made[0].protocols, gets], ["wss://api.example.test/protected", SOCKET_PROTOCOL, ["GET"]]);
    assert.deepEqual([head.authority, head.path], ["api.example.test", "/live?room=1"]);
    assert.deepEqual(head.headers.slice(1), [
      { name: "sec-websocket-version", value: "13" },
      { name: "authorization", value: "Bearer app" },
      { name: "sec-websocket-protocol", value: "chat, log" },
    ]);

    socket.send("h\u00e9llo \ufeff");
    const message = await once(socket, "message");
    assert.deepEqual([message.data, message.origin], ["h\u00e9llo \ufeff", "wss://api.example.test"]);
    socket.send("");
    assert.equal((await once(socket, "message")).data, "");
    socket.send(bytes("blob"));
    const { data } = await once(socket, "message");
    assert.ok(data instanceof Blob);
    assert.equal(await data.text(), "blob");

    socket.binaryType = "arraybuffer";
    // Around the size of one frame of each side, and many frames.
    for (const size of [0, 1, 65_524, 65_525, 65_528, 65_529, 1_000_000]) {
      const sent = new Uint8Array(size).fill(7);
      socket.send(size % 2 === 0 ? sent.buffer : new DataView(sent.buffer));
      assert.deepEqual(new Uint8Array((await once(socket, "message")).data), sent);
    }
    assert.throws(() => socket.send(new Blob(["x"])), TypeError);
    assert.throws(() => socket.send(7), TypeError);

    assert.throws(() => socket.close(1005), { name: "HpkeError", code: "invalid_configuration" });
    assert.throws(() => socket.close(3000, "x".repeat(124)), { name: "HpkeError", code: "invalid_configuration" });
    socket.close(3000, "bye");
    socket.send("late");
    assert.equal(socket.readyState, 2);
    const close = await once(socket, "close");
    assert.deepEqual([close.code, close.wasClean, socket.readyState], [3000, true, 3]);
    assert.deepEqual(made[0].closeOfClient, { kind: "close", code: 3000, reason: "bye" });
    socket.close();
    assert.equal(gets.length, 1);
  });
});

test("the server can close, with and without a code", async () => {
  const serve = (server) => accepting(server, (event, outer) => {
    if (event.kind === "close") { outer.closeOfClient = event; outer.end(1000); return; }
    outer.give(event.text === "none" ? outer.writer.end() : outer.writer.end(4001, "over"));
  });
  await withSockets(serve, async (Socket, { made }) => {
    for (const [word, code, reason, reply] of [["code", 4001, "over", 4001], ["none", 1005, "", undefined]]) {
      const socket = new Socket(URL_LIVE);
      await once(socket, "open");
      socket.send(word);
      const close = await once(socket, "close");
      assert.deepEqual([close.code, close.reason, close.wasClean], [code, reason, true]);
      await turn();
      await turn();
      assert.deepEqual(made.at(-1).closeOfClient, { kind: "close", code: reply, reason: "" });
    }
  });
});

test("messages that come with the answer wait for the listeners of the app", async () => {
  // Node.js gives all the messages of one TCP packet in one task.
  const serve = (server) => admitting(server, (outer, admitted) => {
    accept(outer, admitted, () => {});
    for (const word of ["one", "two"]) { outer.writer.send(word).forEach((message) => outer.give(message)); }
    outer.give(outer.writer.end(3000, "done"));
    outer.end(1000);
  });
  await withSockets(serve, async (Socket) => {
    const socket = new Socket(URL_LIVE);
    // An app can wait through functions of its own, which takes more than one microtask.
    await (async () => { await once(socket, "open"); })();
    const got = [];
    socket.onmessage = ({ data }) => got.push(data);
    const close = await once(socket, "close");
    assert.deepEqual(got, ["one", "two"]);
    assert.deepEqual([close.code, close.reason, close.wasClean], [3000, "done", true]);
  });
});

test("a refusal of the app gives its whole reply", async () => {
  const serve = (server) => admitting(server, (outer, admitted) => {
    assert.throws(() => admitted.refuse(200), { code: "invalid_configuration" });
    outer.give(admitted.refuse(429, [{ name: "retry-after", value: "5" }], bytes("slow down")));
    outer.end(1000);
  });
  await withSockets(serve, async (Socket) => {
    const error = await failure(new Socket(URL_LIVE));
    assert.deepEqual([error.name, error.code, error.statusCode], ["HpkeError", "socket_refused", 429]);
    assert.equal(error.response.headers.get("retry-after"), "5");
    assert.equal(await error.response.text(), "slow down");
  });
});

test("an outer socket that does not open gives one error", async () => {
  const cases = [
    [(outer) => { outer.onerror(Object.assign(new Event("error"), { error: new Error("no route") })); outer.end(1006); },
      { code: "network_error", closeCode: undefined }, undefined, 0],
    [(outer) => outer.open(""), { code: "outer_subprotocol", closeCode: undefined }, 1000, 0],
    [(outer) => { outer.take = () => outer.end(4422); outer.open(); }, { code: "outer_closed", closeCode: 4422 }, undefined, 1],
    [(outer) => { outer.take = () => outer.end(1011); outer.open(); }, { code: "outer_closed", closeCode: 1011 }, undefined, 1],
    [(outer) => { outer.take = () => outer.end(1000); outer.open(); }, { code: "network_error", closeCode: undefined }, undefined, 1],
    [(outer) => { outer.take = () => outer.give("text"); outer.open(); }, { code: "malformed_envelope" }, 4400, 1],
    [(outer) => { outer.take = () => outer.give(new Uint8Array(100)); outer.open(); }, { code: "authentication_failed" }, 4400, 1],
  ];
  for (const [serve, wanted, closedWith, sent] of cases) {
    await withSockets(() => serve, async (Socket, { made }) => {
      const error = await failure(new Socket(URL_LIVE));
      assert.ok(error instanceof HpkeError);
      assert.equal(error.code, wanted.code);
      assert.equal(error.closeCode, wanted.closeCode);
      assert.equal(error.cause?.message, wanted.code === "network_error" && sent === 0 ? "no route" : undefined);
      if (closedWith !== undefined) { assert.equal(made[0].closedWith, closedWith); }
      assert.equal(made[0].sent.length, sent);
    });
  }
});

test("bad bytes after the opening give a Close and the outer code 4400", async () => {
  for (const [fault, code, inner] of [
    ["text", "malformed_envelope", 1002],
    ["changed", "authentication_failed", 1002],
    ["cut", "malformed_envelope", 1002],
    ["lost", "network_error", undefined],
  ]) {
    const serve = (server) => accepting(server, (event, outer) => {
      if (event.kind === "close") { outer.closeOfClient = event; return; }
      const [message] = outer.writer.send("reply");
      if (fault === "text") { outer.give("reply"); }
      if (fault === "changed") { message[message.length - 1] ^= 1; outer.give(message); }
      if (fault === "cut") { outer.give(message.subarray(0, -1)); }
      if (fault === "lost") { outer.end(1006); }
    });
    await withSockets(serve, async (Socket, { made }) => {
      const socket = new Socket(URL_LIVE);
      await once(socket, "open");
      socket.send("go");
      const error = await failure(socket);
      assert.equal(error.code, code);
      await turn();
      await turn();
      assert.equal(made[0].closeOfClient?.code, inner);
      if (inner !== undefined) { assert.equal(made[0].closedWith, 4400); }
    });
  }
});

test("a message over maxBodyLength ends the socket with 1009", async () => {
  const serve = (server) => accepting(server, (event, outer) => {
    if (event.kind === "text") { outer.writer.send("eleven byte").forEach((message) => outer.give(message)); }
    closing(event, outer);
  });
  await withSockets(serve, async (Socket) => {
    const socket = new Socket(URL_LIVE);
    socket.onmessage = () => assert.fail("the message is too long");
    await once(socket, "open");
    socket.send("go");
    const [{ error }, close] = await Promise.all([once(socket, "error"), once(socket, "close")]);
    assert.equal(error.code, "limit_exceeded");
    assert.deepEqual([close.code, close.wasClean], [1009, true]);
  }, { limits: { maxBodyLength: 10 } });
});

/** Fake timers and a clock that move together. */
function clock(context) {
  context.mock.timers.enable({ apis: ["setTimeout"] });
  // A whole number, so that the sums below have no rounding.
  const start = Math.ceil(performance.now());
  let passed = 0;
  context.mock.method(performance, "now", () => start + passed);
  return async (milliseconds) => {
    passed += milliseconds;
    context.mock.timers.tick(milliseconds);
    for (let index = 0; index < 4; index += 1) { await turn(); }
  };
}

test("a quiet socket sends pings, and a silent server ends it", async (context) => {
  const pass = clock(context);
  const events = [];
  let silent = false;
  const serve = (server) => accepting(server, (event, outer) => {
    events.push(event.kind);
    if (event.kind === "ping" && !silent) { outer.give(outer.writer.pong(event.bytes)); }
    if (event.kind === "text") { outer.give(outer.writer.ping(bytes("are you there"))); }
    if (event.kind === "pong") { assert.equal(text(event.bytes), "are you there"); }
  });
  await withSockets(serve, async (Socket, { made }) => {
    const socket = new Socket(URL_LIVE);
    await once(socket, "open");
    socket.send("ping me");
    await pass(19_999);
    assert.deepEqual(events, ["text", "pong"]);
    for (let round = 0; round < 5; round += 1) { await pass(20_000); }
    assert.equal(socket.readyState, 1);
    silent = true;
    events.length = 0;
    const failed = failure(socket);
    for (let round = 0; round < 5; round += 1) { await pass(20_000); }
    assert.equal((await failed).code, "network_error");
    assert.deepEqual(events, ["ping", "ping", "ping"]);
    assert.equal(made[0].closedWith, 4408);
  });
});

test("each wait has a limit", async (context) => {
  const pass = clock(context);
  await withSockets((server) => accepting(server, () => {}), async (Socket, { made }) => {
    const socket = new Socket(URL_LIVE);
    await once(socket, "open");
    socket.close();
    const failed = failure(socket);
    await pass(10_000);
    assert.equal((await failed).code, "network_error");
    assert.equal(made[0].closedWith, 4408);
  });
  await withSockets((server) => admitting(server, () => {}), async (Socket, { made }) => {
    const failed = failure(new Socket(URL_LIVE));
    for (let index = 0; index < 10; index += 1) { await turn(); }
    assert.equal(made[0].sent.length, 1);
    await pass(1_000);
    const error = await failed;
    assert.ok(error instanceof DOMException);
    assert.equal(error.name, "TimeoutError");
  }, { openTimeoutMs: 1_000 });
});

test("close() drops a socket that did not open, and close() of the class cuts each socket", async () => {
  await withSockets((server) => accepting(server, echo), async (Socket, { made }) => {
    const early = new Socket(URL_LIVE);
    let sync = true;
    early.onerror = () => assert.equal(sync, false);
    const dropped = failure(early);
    early.close();
    assert.equal(early.readyState, 3);
    sync = false;
    assert.equal((await dropped).name, "AbortError");
    assert.equal(made.length, 0);

    const socket = new Socket(URL_LIVE);
    await once(socket, "open");

    // The key is in the cache now, so this close comes between the key and the outer socket.
    const cached = new Socket(URL_LIVE);
    const gone = failure(cached);
    cached.close();
    assert.equal((await gone).name, "AbortError");
    await turn();
    assert.equal(made.length, 1);

    const cut = failure(socket);
    Socket.close();
    assert.equal((await cut).code, "state_consumed");
    assert.equal(made[0].closedWith, 1000);
    assert.throws(() => new Socket(URL_LIVE), { code: "state_consumed" });
  });
});

test("a key that ends while the outer socket opens gets a new key", async (context) => {
  const realNow = performance.now.bind(performance);
  let passed = 0;
  context.mock.method(performance, "now", () => realNow() + passed);
  const serve = (server) => (outer) => {
    if (passed === 0) { passed = signedKey.useForSeconds * 1000; }
    accepting(server, echo)(outer);
  };
  await withSockets(serve, async (Socket, { gets }) => {
    await once(new Socket(URL_LIVE), "open");
    assert.deepEqual(gets, ["GET", "GET"]);
  });
});

test("wrong arguments throw before a key GET", async () => {
  await withSockets((server) => accepting(server, echo), async (Socket, { gets }) => {
    for (const [url, options, code] of [
      ["wss://other.example.test/live", {}, "invalid_target"],
      ["ws://api.example.test/live", {}, "invalid_target"],
      ["/live", {}, "invalid_target"],
      [URL_LIVE, ["chat", "chat"], "invalid_configuration"],
      [URL_LIVE, "chat, log", "invalid_configuration"],
      [URL_LIVE, { protocols: [""] }, "invalid_configuration"],
      [URL_LIVE, { headers: { "content-encoding": "gzip" } }, "inner_content_encoding"],
    ]) {
      assert.throws(() => new Socket(url, options), { name: "HpkeError", code });
    }
    assert.deepEqual(gets, []);
    const endpoint = new HpkeEndpoint("https://api.example.test/protected", { trustedRoots: [signedKey.root] });
    for (const openTimeoutMs of [0, Number.NaN, 2_147_483_648]) {
      assert.throws(() => createHpkeWebSocket({ endpoint, psk: PSK, pskId: PSK_ID, openTimeoutMs }), RangeError);
    }
    endpoint.close();
  });
});

test("a low-level server gets the code for the outer socket with each refusal", async () => {
  await withSockets((server) => (outer) => {
    outer.take = (message) => {
      assert.throws(() => RequestStart.fromMessage(new Uint8Array()),
        (error) => error instanceof RefusalError && error.status === 400 && error.closeCode === 4400 && error.reply === undefined);
      assert.throws(() => server.authenticateSocket(RequestStart.fromMessage(message), undefined),
        (error) => error.status === 422 && error.closeCode === 4422 && error.reply === undefined);
      const again = server.authenticateSocket(RequestStart.fromMessage(message), PSK);
      assert.throws(() => again.admit({ accepted: false }),
        (error) => error.status === 409 && error.closeCode === 1000 && error.reply.byteLength > 0);
      const authenticated = server.authenticateSocket(RequestStart.fromMessage(message), PSK);
      assert.equal(authenticated.replayId.byteLength, 32);
      assert.ok(authenticated.retainUntil > Date.now() / 1000);
      outer.give(authenticated.refuse(503));
      outer.end(1000);
    };
    outer.open();
  }, async (Socket) => {
    const error = await failure(new Socket(URL_LIVE));
    assert.deepEqual([error.code, error.statusCode], ["socket_refused", 503]);
  });
});
