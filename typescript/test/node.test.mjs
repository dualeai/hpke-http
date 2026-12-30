import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { promisify } from "node:util";
import { runInNewContext } from "node:vm";

import {
  PACKAGE_VERSION,
  Client,
  HpkeEndpoint,
  HpkeError,
  RefusalError,
  Server,
  ServerKey,
  StartReader,
  createHpkeFetch,
  generateKeyPair,
  initialize,
  isInitialized,
  publicKeyFromPrivate,
} from "../dist/node.js";
import { MAXIMUM_LIMITS } from "../dist/index.js";
import { Limits } from "../_native/index.js";
import { otherRoot, signedKey } from "./keys.mjs";
import { readReply, serverSteps } from "./whole-request.mjs";

const { admit, openRequest, readStart } = serverSteps(StartReader);

const packageMetadata = JSON.parse(
  await readFile(new URL("../package.json", import.meta.url), "utf8"),
);

const KEY_ID = 9;
const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");
const VECTORS = JSON.parse(
  await readFile(new URL("../../rust/hpke-http/tests/vectors/protocol-v6.json", import.meta.url), "utf8"),
);
const SSE = [{ name: "content-type", value: "text/event-stream" }];

const execFileAsync = promisify(execFile);
const fromHex = (value) => new Uint8Array(Buffer.from(value, "hex"));
const toHex = (bytes) => Buffer.from(bytes).toString("hex");
const encode = (text) => new TextEncoder().encode(text);
const code = (expected) => (error) => error instanceof HpkeError && error.code === expected;

/** A client and a server with one new key. */
function makePair(clientLimits, serverLimits = clientLimits) {
  const keys = generateKeyPair(KEY_ID);
  return {
    keys,
    client: new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID, clientLimits),
    server: new Server(keys.privateKey, keys.publicKey, serverLimits),
  };
}

function head(method = "GET", path = "/items", headers = []) {
  return { method, authority: "api.example.test", path, headers };
}

test("the engine accepts each maximum limit and refuses one more", async () => {
  for (const [index, maximum] of Object.values(MAXIMUM_LIMITS).entries()) {
    const values = Array(5).fill(undefined);
    assert.ok(new Limits(...values.with(index, maximum)));
    assert.throws(() => new Limits(...values.with(index, maximum + 1)), /invalid_configuration/);
  }
});

test("Node loader and complete hpke-http transaction", async () => {
  await initialize();
  assert.equal(isInitialized(), true);
  assert.equal(PACKAGE_VERSION, packageMetadata.version);

  const { client, server } = makePair();
  const sent = head("POST", "/v3/items?limit=2", [{ name: "content-type", value: "application/json" }]);
  const { bytes, reader } = client.protect(sent, encode('{"name":"Ada"}'));
  const { start, rest } = readStart(bytes);
  assert.deepEqual(start.pskId, PSK_ID);
  const authenticated = server.authenticate(start, PSK);
  assert.equal(authenticated.replayId.byteLength, 32);
  assert.ok(Number.isSafeInteger(authenticated.retainUntil));
  assert.ok(authenticated.retainUntil > Math.floor(Date.now() / 1000));
  assert.throws(() => server.authenticate(start, PSK), code("state_consumed"));
  // The later steps need no server key.
  server.close();
  const opened = authenticated.admit({ accepted: true });
  assert.throws(() => authenticated.admit({ accepted: true }), code("state_consumed"));
  const [date, ...headers] = opened.head.headers;
  assert.equal(date.name, "date");
  assert.deepEqual({ ...opened.head, headers }, sent);
  assert.deepEqual(opened.reader.readToEnd(rest), encode('{"name":"Ada"}'));

  const reply = { status: 201, headers: sent.headers, body: encode('{"id":"item-1"}') };
  const wire = opened.right.protect(reply.status, reply.headers, reply.body);
  assert.throws(() => opened.right.protect(200), code("state_consumed"));
  assert.deepEqual(readReply(reader, wire), reply);
  assert.throws(() => readReply(reader, wire), code("state_consumed"));
  client.close();
  assert.throws(() => client.protect(head()), code("state_consumed"));
  assert.throws(() => server.authenticate(readStart(bytes).start, PSK), code("state_consumed"));
});

test("the add-on gives each frozen request its result", async (context) => {
  await initialize();
  let now = 0;
  context.mock.method(Date, "now", () => now * 1000);
  const [psk, pskId] = [fromHex(VECTORS.psk), VECTORS.psk_id];
  const stored = new Set();
  const results = new Set();
  /** Do the steps of a host. Give the head and the body, or throw what the host sends. */
  const serve = (server, wire) => {
    const { start, rest } = readStart(wire);
    const authenticated = server.authenticate(start, toHex(start.pskId) === pskId ? psk : undefined);
    const id = toHex(authenticated.replayId);
    const accepted = !stored.has(id);
    stored.add(id);
    const opened = authenticated.admit({ accepted });
    const refuse = (status) => new RefusalError("native_error", "the host refuses", status, opened.right.protect(status));
    if (!/^api\.example\.test(:0*443)?$/i.test(opened.head.authority)) { throw refuse(421); }
    try {
      return { head: opened.head, body: Buffer.concat([...opened.reader.feed(rest), ...opened.reader.finish()]) };
    } catch (error) {
      assert.ok(error instanceof HpkeError && !(error instanceof RefusalError));
      throw refuse(400);
    }
  };
  for (const entry of VECTORS.requests.filter((request) => request.use === "http")) {
    now = entry.now;
    const limits = entry.max_header_bytes === undefined ? {} : { maxHeaderBytes: entry.max_header_bytes };
    const server = new Server(signedKey.privateKey, signedKey.recordPem, limits);
    let result = "admitted";
    try {
      const request = serve(server, fromHex(entry.encapsulated_request));
      const { method, authority, path, fields, decoded_content_sha256: digest } = entry.request;
      assert.deepEqual(request.head, { method, authority, path, headers: fields.map(([name, value]) => ({ name, value })) });
      assert.equal(createHash("sha256").update(request.body).digest("hex"), digest, entry.name);
    } catch (error) {
      if (!(error instanceof RefusalError)) { throw error; }
      result = error.reply === undefined ? "plain" : "encapsulated";
      assert.equal(error.status, entry.status, entry.name);
      // The response nonce is random, so only the size is fixed.
      if (error.reply !== undefined) {
        assert.equal(error.reply.byteLength * 2, entry.encapsulated_response.length, entry.name);
      }
    } finally {
      server.close();
    }
    assert.equal(result, entry.result, entry.name);
    results.add(`${result} ${entry.status}`);
  }
  assert.deepEqual([...results].sort(), [
    "admitted undefined", "encapsulated 400", "encapsulated 409", "encapsulated 421", "plain 400", "plain 422",
  ]);
});

test("server accepts the old key ID while it advertises a new key", async () => {
  await initialize();
  const [oldKeys, newKeys, sameIdKeys] = [1, 2, 2].map(generateKeyPair);
  const server = new Server(newKeys.privateKey, newKeys.publicKey, {}, [[oldKeys.privateKey, oldKeys.publicKey]]);
  for (const keys of [oldKeys, newKeys]) {
    const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
    const { bytes, reader } = client.protect(head());
    const opened = openRequest(server, bytes, PSK);
    assert.equal(opened.head.path, "/items");
    assert.equal(readReply(reader, opened.right.protect(200)).status, 200);
    client.close();
  }
  assert.throws(
    () => new Server(newKeys.privateKey, newKeys.publicKey, {}, [[sameIdKeys.privateKey, sameIdKeys.publicKey]]),
    code("invalid_configuration"),
  );
  server.close();
});

test("an upload in parts goes over the limit of a whole body", async () => {
  await initialize();
  const { client, server } = makePair({ maxBodyLength: 32, maxRequestBytes: 512 * 1024 });
  const body = new Uint8Array(256 * 1024 + 7).fill(0x61);
  for (const headers of [[], [{ name: "content-length", value: String(body.byteLength) }]]) {
    const { first, writer, reader } = client.begin(head("POST", "/large", headers));
    // The first bytes hold the whole head, so the server can answer before the upload.
    const opened = admit(server, first, PSK);
    assert.equal(opened.head.path, "/large");
    assert.equal(opened.rest.byteLength, 0);
    const wire = [];
    const clear = [];
    for (let offset = 0; offset < body.byteLength; offset += 77_777) {
      wire.push(writer.push(body.subarray(offset, offset + 77_777)));
      clear.push(...opened.reader.feed(wire.at(-1)));
      // The server can read each part at once.
      assert.equal(Buffer.concat(clear).byteLength, Math.min(offset + 77_777, body.byteLength));
    }
    wire.push(writer.finish());
    clear.push(...opened.reader.feed(wire.at(-1)), ...opened.reader.finish());
    assert.ok(Buffer.concat(clear).equals(body));
    assert.ok(Buffer.concat(wire).byteLength < body.byteLength / 10);
    assert.throws(() => writer.push(body), code("state_consumed"));
    assert.throws(() => [...opened.reader.finish()], code("state_consumed"));
    assert.deepEqual(readReply(reader, opened.right.protect(200, [], encode("ok"))).body, encode("ok"));

    // The same bytes in small cuts.
    const again = Buffer.concat([first, ...wire]);
    const start = new StartReader();
    let whole;
    const parts = [];
    for (let offset = 0; offset < again.byteLength; offset += 17) {
      const cut = again.subarray(offset, offset + 17);
      if (whole !== undefined) {
        parts.push(...whole.reader.feed(cut));
        continue;
      }
      const found = start.feed(cut);
      if (found !== undefined) {
        whole = server.authenticate(found.start, PSK).admit({ accepted: true });
        parts.push(...whole.reader.feed(found.rest));
      }
    }
    parts.push(...whole.reader.finish());
    assert.ok(Buffer.concat(parts).equals(body));
  }
  client.close();
  server.close();
});

test("a server can refuse an upload before its end", async () => {
  await initialize();
  const { client, server } = makePair();
  const { first, writer, reader } = client.begin(head("POST", "/upload"));
  writer.push(PSK);
  assert.deepEqual(readReply(reader, admit(server, first, PSK).right.protect(421)), {
    status: 421, headers: [], body: new Uint8Array(),
  });
  writer.close();
  assert.throws(() => writer.finish(), code("state_consumed"));
  client.close();
  server.close();
});

test("events go out one by one", async () => {
  await initialize();
  const { client, server } = makePair();
  const { bytes, reader } = client.protect(head("GET", "/events"));
  const { first, writer } = openRequest(server, bytes, PSK).right.begin(200, SSE);
  assert.deepEqual([...reader.feed(first)], [{ kind: "head", status: 200, headers: SSE }]);
  for (const event of ["data: one\n\n", `data: ${"x".repeat(100_000)}\n\n`, ": two\n\n"].map(encode)) {
    const parts = [...reader.feed(writer.sealEvent(event))];
    assert.ok(parts.every((part) => part.kind === "sse"));
    assert.ok(Buffer.concat(parts.map((part) => part.bytes)).equals(event));
  }
  assert.deepEqual([...reader.feed(writer.finish())], []);
  assert.deepEqual([...reader.finish()], []);

  // A bad event ends the writer, so the client reports a cut stream.
  const second = client.protect(head("GET", "/events"));
  const cut = openRequest(server, second.bytes, PSK).right.begin(200, SSE);
  assert.throws(() => cut.writer.sealEvent(encode("data: no end")), code("malformed_envelope"));
  assert.throws(() => cut.writer.finish(), code("state_consumed"));
  assert.equal([...second.reader.feed(cut.first)].length, 1);
  assert.throws(() => [...second.reader.finish()], code("malformed_envelope"));
  client.close();
  server.close();
});

test("native zstd request and response coding preserves logical HTTP", async () => {
  await initialize();
  const { client, server } = makePair();
  const body = new Uint8Array(16 * 1024).fill(0x41);
  // The content-length of the app counts the clear body, so it goes away with the coding.
  const headers = [{ name: "content-length", value: String(body.byteLength) }, { name: "x-a", value: "b" }];
  const { bytes, reader } = client.protect(head("POST", "/compressed", headers), body);
  assert.ok(bytes.byteLength < body.byteLength);
  const opened = openRequest(server, bytes, PSK);
  assert.deepEqual(opened.body, body);
  assert.deepEqual(opened.head.headers.slice(1), headers.slice(1));
  const wire = opened.right.protect(200, headers, body);
  assert.ok(wire.byteLength < body.byteLength);
  assert.deepEqual(readReply(reader, wire), { status: 200, headers: headers.slice(1), body });
  client.close();
  server.close();
});

test("each limit reaches the engine", async () => {
  await initialize();
  const key = ServerKey.pinned(generateKeyPair(KEY_ID).publicKey);
  // The date of the library counts too: its name has 4 bytes and its value 29.
  const exact = { maxBodyLength: 2, maxHeaderBytes: 36, maxHeaderCount: 2, maxTargetLength: 5, maxRequestBytes: 2 };
  const protect = (limits) => {
    const client = new Client(key, PSK, PSK_ID, limits);
    try {
      const sent = { method: "POST", authority: "a.io", path: "/", headers: [{ name: "x", value: "12" }] };
      client.protect(sent, new Uint8Array(2)).reader.close();
    } finally {
      client.close();
    }
  };
  protect(exact);
  for (const [name, value] of Object.entries(exact)) {
    assert.throws(() => protect({ ...exact, [name]: value - 1 }), code("limit_exceeded"), name);
  }
});

test("an invalid reply keeps the right, and the client has its own limit", async () => {
  await initialize();
  const { client, server } = makePair({ maxBodyLength: 1 }, { maxBodyLength: 2 });
  const { bytes, reader } = client.protect(head());
  const { right } = openRequest(server, bytes, PSK);
  assert.throws(() => right.protect(200, [], new Uint8Array(3)), code("limit_exceeded"));
  assert.throws(() => right.protect(200, SSE), code("invalid_configuration"));
  assert.throws(() => right.begin(201, SSE), code("invalid_configuration"));
  for (const status of [Number.NaN, Number.POSITIVE_INFINITY, 199, 600, 201.5, 65_736]) {
    assert.throws(() => right.protect(status), code("invalid_configuration"));
    assert.throws(() => right.begin(status, SSE), code("invalid_configuration"));
  }
  assert.throws(() => readReply(reader, right.protect(200, [], new Uint8Array(2))), code("limit_exceeded"));
  assert.throws(() => [...reader.finish()], code("state_consumed"));
  assert.throws(() => right.protect(200), code("state_consumed"));
  client.close();
  server.close();
});

test("readToEnd reads a whole body under maxBodyLength", async () => {
  await initialize();
  const body = new Uint8Array(200_000); // it compresses to a few bytes
  const { client, server, keys } = makePair();
  const { bytes } = client.protect(head("POST"), body);
  const { reader, rest } = admit(server, bytes, PSK);
  assert.ok(Buffer.from(reader.readToEnd(rest)).equals(body));
  assert.throws(() => reader.readToEnd(rest), code("state_consumed"));
  const small = new Server(keys.privateKey, keys.publicKey, { maxBodyLength: body.byteLength - 1 });
  assert.throws(() => openRequest(small, bytes, PSK), code("limit_exceeded"));
  for (const one of [client, server, small]) { one.close(); }
});

test("a refusal says what the host sends", async (context) => {
  await initialize();
  const { client, server } = makePair();
  const refusal = (call) => {
    try {
      call();
    } catch (error) {
      assert.ok(error instanceof RefusalError && error instanceof HpkeError);
      return error;
    }
    return assert.fail("the call gave no refusal");
  };
  const plain = (call) => {
    const { code: name, status, reply } = refusal(call);
    assert.equal(reply, undefined);
    return [name, status];
  };
  const { bytes } = client.protect(head());
  const start = () => readStart(bytes).start;
  assert.deepEqual(plain(() => new StartReader().finish()), ["malformed_envelope", 400]);
  assert.deepEqual(plain(() => new StartReader().feed(new Uint8Array(10))), ["malformed_envelope", 400]);
  assert.deepEqual(plain(() => server.authenticate(start(), undefined)), ["authentication_failed", 422]);
  assert.deepEqual(plain(() => server.authenticate(start(), new Uint8Array(32))), ["authentication_failed", 422]);
  assert.deepEqual(plain(() => server.authenticate(start(), PSK.subarray(0, 31))), ["invalid_credential", 503]);

  /** Refuse a new request, and give the reply that the client reads. */
  const inside = (call) => {
    const sent = client.protect(head());
    const error = refusal(() => call(readStart(sent.bytes).start));
    const reply = readReply(sent.reader, error.reply);
    assert.equal(reply.status, error.status);
    return [error.code, reply.status, reply.body.byteLength > 0];
  };
  assert.deepEqual(
    inside((sent) => server.authenticate(sent, PSK).admit({ accepted: false })), ["replay_rejected", 409, false],
  );
  let late = 0;
  const now = Date.now;
  context.mock.method(Date, "now", () => now() + late);
  assert.deepEqual(inside((sent) => {
    const authenticated = server.authenticate(sent, PSK);
    late = authenticated.retainUntil * 1000 - now();
    authenticated.admit({ accepted: true });
  }), ["invalid_request_time", 409, false]);
  late = 0;
  // An old date gets the problem report of RFC 9458, section 6.5.2.
  assert.deepEqual(inside((sent) => {
    late = 600_000;
    server.authenticate(sent, PSK);
  }), ["invalid_request_time", 400, true]);
  late = 0;

  const sent = client.protect(head());
  const authenticated = server.authenticate(readStart(sent.bytes).start, PSK);
  assert.throws(() => authenticated.refuse(1), code("invalid_configuration"));
  assert.equal(readReply(sent.reader, authenticated.refuse(503)).status, 503);
  assert.throws(() => authenticated.refuse(503), code("state_consumed"));
  client.close();
  server.close();
});

test("server key record and pinned key state their trust", async () => {
  await initialize();
  for (const [record, seconds] of [
    [signedKey.record, signedKey.useForSeconds], [signedKey.longRecord, signedKey.longUseForSeconds],
  ]) {
    const key = ServerKey.fromRecord(record, [otherRoot, signedKey.root]);
    assert.equal(key.keyId, signedKey.keyId);
    assert.equal(key.useForSeconds, seconds);
    assert.equal(key.expiresAt, signedKey.expiresAt);
  }
  const server = new Server(signedKey.privateKey, signedKey.recordPem);
  assert.deepEqual(server.keyRecord, signedKey.record);
  server.keyRecord.fill(0);
  server.close();
  // A host can still serve the public record after it closed the private key.
  assert.deepEqual(server.keyRecord, signedKey.record);

  const pinned = ServerKey.pinned(signedKey.publicKey);
  assert.deepEqual([pinned.keyId, pinned.useForSeconds, pinned.expiresAt], [signedKey.keyId, undefined, undefined]);
  const unsigned = new Server(signedKey.privateKey, signedKey.publicKey);
  assert.equal(unsigned.keyRecord, undefined);
  unsigned.close();
});

test("the public key file comes from the private key file and its ID", async () => {
  await initialize();
  // The core tests own the file and ID rules. Here: the frozen file, the error mapping and the facade guard.
  const { privateKey, publicKey, keyId } = signedKey;
  assert.equal(publicKeyFromPrivate(privateKey, keyId), publicKey);
  assert.throws(() => publicKeyFromPrivate(publicKey, keyId), code("invalid_configuration"));
  // The native modules would cut these to 8 bits.
  for (const wrong of [-1, 256, 1.5, Number.NaN, "7", undefined, Uint8Array.of(7)]) {
    assert.throws(() => publicKeyFromPrivate(privateKey, wrong), code("invalid_configuration"));
    assert.throws(() => generateKeyPair(wrong), code("invalid_configuration"));
  }
  // The add-on error for a value that is not text shows the key bytes, so the facade refuses it first.
  assert.throws(() => publicKeyFromPrivate(encode(privateKey), keyId), TypeError);
});

test("wrong keys have stable errors", async (context) => {
  await initialize();
  const { record, root, privateKey, publicKey } = signedKey;
  const changed = Uint8Array.from(record);
  changed[changed.length - 1] ^= 1;
  assert.throws(() => ServerKey.fromRecord(changed, [root]), code("untrusted_key"));
  assert.throws(() => ServerKey.fromRecord(record, [otherRoot]), code("untrusted_key"));
  assert.throws(() => ServerKey.fromRecord(record.subarray(1), [root]), code("malformed_envelope"));
  assert.throws(() => ServerKey.fromRecord(Uint8Array.of(0x48, 0x48, 0x4b, 0x44, 3), [root]), code("unsupported_key_record"));
  assert.throws(() => ServerKey.fromRecord(record, []), code("invalid_configuration"));
  assert.throws(() => ServerKey.fromRecord(record, [publicKey]), code("invalid_configuration"));
  assert.throws(() => ServerKey.fromRecord(record, root), TypeError);
  assert.throws(() => ServerKey.pinned(root), code("invalid_configuration"));
  assert.throws(() => new Server(privateKey, generateKeyPair(KEY_ID).publicKey), code("invalid_configuration"));
  assert.throws(() => new Client({ publicKey }, PSK, PSK_ID), TypeError);

  // Each way ends the key: its use time, then its end date.
  const start = Date.now();
  let now = start;
  context.mock.method(Date, "now", () => now);
  const client = new Client(ServerKey.fromRecord(record, [root]), PSK, PSK_ID);
  client.protect(head()).reader.close();
  now = start + (signedKey.useForSeconds + 1) * 1000;
  assert.throws(() => client.protect(head()), code("expired_key"));
  assert.throws(() => client.begin(head()), code("expired_key"));
  client.close();
  now = signedKey.expiresAt * 1000;
  assert.throws(() => ServerKey.fromRecord(record, [root]), code("expired_key"));
});

test("text and number lists are never taken for secret bytes", async () => {
  await initialize();
  const { keys, server } = makePair();
  const serverKey = ServerKey.pinned(keys.publicKey);
  const text = "a 32-byte minimum test credential!";
  for (const wrong of [text, [...PSK], new Uint16Array(32), new DataView(PSK.buffer), PSK.buffer, { length: 32 }, undefined]) {
    assert.throws(() => new Client(serverKey, wrong, PSK_ID), TypeError);
    assert.throws(() => new Client(serverKey, PSK, wrong), TypeError);
    assert.throws(() => createHpkeFetch({
      endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey }), psk: wrong, pskId: PSK_ID,
    }), TypeError);
  }
  const other = runInNewContext("new Uint8Array(bytes)", { bytes: [...PSK] });
  assert.equal(other instanceof Uint8Array, false);
  for (const psk of [Buffer.from(PSK), other]) {
    const client = new Client(serverKey, psk, PSK_ID);
    const { start } = readStart(client.protect(head()).bytes);
    for (const wrong of [text, null]) { assert.throws(() => server.authenticate(start, wrong), TypeError); }
    // A wrong type did not use the start up.
    server.authenticate(start, PSK).close();
    client.close();
  }
  server.close();
});

/** Run `initialize` in a new process, because it keeps its result. */
async function initializeError(setup) {
  const script = `${setup}; const { initialize } = await import("./dist/node.js");
    try { await initialize(); console.log("loaded"); } catch (error) { console.log(error.name, error.code, error.message); }`;
  const options = { cwd: new URL("..", import.meta.url), encoding: "utf8" };
  return (await execFileAsync(process.execPath, ["--input-type=module", "-e", script], options)).stdout;
}

test("a missing Node add-on gives an initialization error", async () => {
  const otherCpu = process.arch === "arm64" ? "x64" : "arm64";
  // The two processes are independent, so they run at the same time.
  const [loaded, missing] = await Promise.all([
    initializeError(""),
    initializeError(`Object.defineProperty(process, "arch", { value: "${otherCpu}" })`),
  ]);
  assert.equal(loaded, "loaded\n");
  assert.match(missing, /^HpkeError initialization_failed could not initialize the hpke-http Node add-on: .*Cannot find native binding/);
});

test("native byte results are plain arrays that own their memory", async () => {
  await initialize();
  const { client, server } = makePair();
  const { bytes, reader } = client.protect(head("POST"), Uint8Array.of(1, 2));
  const authenticated = server.authenticate(readStart(bytes).start, PSK);
  const opened = openRequest(server, bytes, PSK);
  const reply = opened.right.protect(200);
  const upload = client.begin(head("POST"));
  const results = [
    bytes, authenticated.replayId, opened.body, reply, readReply(reader, reply).body, upload.first,
    upload.writer.push(PSK), upload.writer.finish(),
  ];
  for (const result of results) {
    assert.equal(Object.getPrototypeOf(result), Uint8Array.prototype);
    assert.equal(result.byteLength, result.buffer.byteLength);
    // Only memory that belongs to JavaScript can go to a worker.
    assert.deepEqual(structuredClone(result.slice(), { transfer: [] }), structuredClone(result, { transfer: [result.buffer] }));
  }
  client.close();
  server.close();
});

test("the add-on reads bodies and replay decisions as the browser module does", async () => {
  await initialize();
  const { client, server } = makePair();
  const authenticate = () => server.authenticate(readStart(client.protect(head()).bytes).start, PSK);
  const moved = Uint8Array.of(1, 2, 3);
  structuredClone(moved, { transfer: [moved.buffer] });
  const { right } = authenticate().admit({ accepted: 1 });
  const { bytes } = client.protect(head("POST"), Buffer.from([1, 2, 3]));
  const { reader, rest } = admit(server, bytes, PSK);
  const { writer } = client.begin(head("POST"));
  // The native modules would read some of these as no bytes. A wrong type closes nothing.
  for (const body of ["12", 5, [1, 2, 3], { length: 3 }, new ArrayBuffer(3), new DataView(new ArrayBuffer(3)), Uint8ClampedArray.of(1), new Blob(["a"]), moved]) {
    assert.throws(() => client.protect(head("POST"), body), TypeError);
    assert.throws(() => writer.push(body), TypeError);
    assert.throws(() => right.protect(200, [], body), TypeError);
    assert.throws(() => reader.readToEnd(body), TypeError);
    assert.throws(() => [...reader.feed(body)], TypeError);
    assert.throws(() => new StartReader().feed(body), TypeError);
  }
  assert.deepEqual(reader.readToEnd(rest), Uint8Array.of(1, 2, 3));
  assert.ok(writer.finish().byteLength > 0);
  right.close();
  for (const accepted of [false, 0, null, undefined, "OK"]) {
    assert.throws(() => authenticate().admit({ accepted }), code("replay_rejected"));
  }
  client.close();
  server.close();
});

test("an error of the native module has one stable form", async () => {
  // Another query gives a second module, so a replacement can be its native part.
  const facade = await import("../dist/index.js?panic");
  let thrown;
  facade.installNative({
    facts: () => PACKAGE_VERSION,
    generateKeyPair: () => { throw thrown; },
  });
  for (const [text, expected] of [
    ["assertion `left == right` failed\n  left: 1\n right: 2", { name: "HpkeError", code: "native_error" }],
    ["index out of bounds", { name: "HpkeError", code: "native_error" }],
    ["limit_exceeded\nlimit exceeded", { name: "HpkeError", code: "limit_exceeded", message: "limit exceeded" }],
    ["limit_exceeded\n400 4400 \nlimit exceeded", {
      name: "RefusalError", code: "limit_exceeded", message: "limit exceeded", status: 400, reply: undefined, closeCode: 4400,
    }],
    ["replay_rejected\n409 1000 00ff\nreplay", {
      name: "RefusalError", code: "replay_rejected", status: 409, reply: Uint8Array.of(0, 255), closeCode: 1000,
    }],
    ["malformed_envelope\n0 1007 \nbad text", {
      name: "HpkeError", code: "malformed_envelope", message: "bad text", closeCode: 1007,
    }],
  ]) {
    for (thrown of [text, Object.assign(new Error(text), { code: "GenericFailure" })]) {
      assert.throws(() => facade.generateKeyPair(KEY_ID), expected);
    }
  }
});

test("free drops the clear content of the add-on objects now", async () => {
  const addon = await import("../_native/index.js");
  const now = Math.floor(Date.now() / 1000);
  const keys = addon.generateKeyPair(KEY_ID);
  const limits = new addon.Limits();
  const client = new addon.Client(addon.ServerKey.pinned(keys.public_key), PSK, PSK_ID, limits);
  const server = new addon.Server(keys.private_key, keys.public_key, [], limits);
  const headers = JSON.stringify([["authorization", "secret"]]);
  const sent = client.protect("POST", "a.example.test", "/secret", headers, PSK, now);
  const start = new addon.StartReader();
  // This request is one last chunk, so its start is complete only at the end.
  assert.equal(start.feed(sent.take_bytes()), undefined);
  const admitted = server.authenticate(start.finish(), PSK, now).admit(true, now);
  assert.deepEqual([admitted.path, JSON.parse(admitted.headers_json)[1]], ["/secret", ["authorization", "secret"]]);
  const body = admitted.take_reader();
  const part = body.feed(new Uint8Array());
  assert.deepEqual(new Uint8Array(part.bytes), PSK);
  const right = admitted.take_right();
  const reader = sent.take_reader();
  assert.equal(reader.feed(right.protect(200, headers, PSK)), undefined);
  const reply = reader.finish();
  assert.deepEqual([reply.headers_json, reply.bytes.length], [headers, PSK.length]);
  for (const one of [admitted, part, reply, keys]) { one.free(); }
  assert.deepEqual([admitted.authority, admitted.path, admitted.headers_json], ["", "", ""]);
  assert.deepEqual([part.bytes.length, reply.headers_json, reply.bytes.length, keys.private_key], [0, "", 0, ""]);

  const upload = client.begin("POST", "a.example.test", "/", "[]", now);
  const writer = upload.take_writer();
  for (const [one, call] of [
    [client, () => client.begin("POST", "a.example.test", "/", "[]", now)],
    [server, () => server.key_record],
    [writer, () => writer.finish()],
    [reader, () => reader.finish()],
    [body, () => body.finish()],
    [right, () => right.protect(200, "[]", PSK)],
    [admitted, () => admitted.take_right()],
    [upload, () => upload.take_reader()],
  ]) {
    one.free();
    assert.throws(call, /state_consumed/);
  }
});
