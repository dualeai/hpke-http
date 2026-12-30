import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { promisify } from "node:util";
import { runInNewContext } from "node:vm";

import {
  PACKAGE_VERSION,
  Client,
  ProtocolError,
  Server,
  ServerKey,
  createHpkeFetch,
  generateKeyPair,
  initialize,
  isInitialized,
  publicKeyFromPrivate,
} from "../dist/node.js";
import { MAXIMUM_LIMITS } from "../dist/index.js";
import { Limits } from "../_native/index.js";
import { otherRoot, signedKey } from "./keys.mjs";
import { openWhole, preparseWhole, readWhole } from "./whole-request.mjs";

const packageMetadata = JSON.parse(
  await readFile(new URL("../package.json", import.meta.url), "utf8"),
);

const KEY_ID = new TextEncoder().encode("primary-2026-09");
const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");
const WIRE_CORPUS = JSON.parse(
  await readFile(new URL("../../rust/hpke-http/tests/vectors/protocol-v4.json", import.meta.url), "utf8"),
);

const execFileAsync = promisify(execFile);

function fromHex(value) {
  return Uint8Array.from(Buffer.from(value, "hex"));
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

  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const request = {
    method: "POST",
    authority: "api.example.test",
    path: "/v3/items?limit=2",
    headers: [{ name: "content-type", value: "application/json" }],
    body: new TextEncoder().encode('{"name":"Ada"}'),
  };

  const protectedRequest = client.protect(request);
  const { preparsed, rest } = preparseWhole(server, protectedRequest.envelope);
  assert.deepEqual(preparsed.pskId, PSK_ID);
  const authenticated = preparsed.authenticate(PSK);
  assert.equal(authenticated.replayId.byteLength, 32);
  assert.equal(Number.isSafeInteger(authenticated.retainUntilExclusive), true);
  assert.ok(authenticated.retainUntilExclusive > Math.floor(Date.now() / 1000));
  server.close();
  const opened = readWhole(authenticated.admit({ accepted: true }), rest);
  assert.equal(opened.request.method, request.method);
  assert.equal(opened.request.authority, request.authority);
  assert.deepEqual(opened.request.body, request.body);

  const expectedResponse = {
    status: 201,
    headers: [{ name: "content-type", value: "application/json" }],
    body: new TextEncoder().encode('{"id":"item-1"}'),
  };
  const protectedResponse = opened.protectResponse(expectedResponse);
  const response = protectedRequest.openResponse(protectedResponse);
  assert.equal(response.status, expectedResponse.status);
  assert.deepEqual(response.headers, expectedResponse.headers);
  assert.deepEqual(response.body, expectedResponse.body);
  assert.throws(() => protectedRequest.openResponse(protectedResponse), { name: "StateError", code: "state_consumed" });

  client.close();
  server.close();
});

test("Node binding opens the independent v4 request corpus", async (context) => {
  await initialize();
  // Make the fixed issue time current for the native request-time check.
  context.mock.method(Date, "now", () => WIRE_CORPUS.issued_at_unix_s * 1000);
  const server = new Server(signedKey.privateKey, signedKey.recordPem);
  try {
    const { preparsed, rest } = preparseWhole(server, fromHex(WIRE_CORPUS.request_envelope));
    assert.deepEqual(preparsed.pskId, fromHex(WIRE_CORPUS.psk_id));
    const authenticated = preparsed.authenticate(fromHex(WIRE_CORPUS.psk));
    assert.equal(Buffer.from(authenticated.replayId).toString("hex"), WIRE_CORPUS.intermediates.replay_id);
    assert.equal(authenticated.retainUntilExclusive, WIRE_CORPUS.issued_at_unix_s + 330);
    const opened = readWhole(authenticated.admit({ accepted: true }), rest);
    assert.equal(opened.request.method, WIRE_CORPUS.request.method);
    assert.equal(opened.request.authority, WIRE_CORPUS.request.authority);
    assert.equal(opened.request.path, WIRE_CORPUS.request.path);
    assert.deepEqual(opened.request.headers, WIRE_CORPUS.request.headers.map(([name, value]) => ({ name, value })));
    assert.deepEqual(opened.request.body, fromHex(WIRE_CORPUS.request.body));
  } finally {
    server.close();
  }
});

test("server accepts the old KID while it advertises a new key", async () => {
  await initialize();
  const oldKeys = generateKeyPair(new TextEncoder().encode("old-key"));
  const newKeys = generateKeyPair(new TextEncoder().encode("new-key"));
  const sameIdKeys = generateKeyPair(new TextEncoder().encode("new-key"));
  const server = new Server(newKeys.privateKey, newKeys.publicKey, {}, [[oldKeys.privateKey, oldKeys.publicKey]]);
  const oldClient = new Client(ServerKey.pinned(oldKeys.publicKey), PSK, PSK_ID);
  const newClient = new Client(ServerKey.pinned(newKeys.publicKey), PSK, PSK_ID);
  try {
    for (const client of [oldClient, newClient]) {
      const protectedRequest = client.protect({ method: "GET", authority: "api.example.test", path: "/items" });
      const opened = openWhole(server, protectedRequest.envelope, PSK);
      assert.equal(opened.request.path, "/items");
      protectedRequest.openResponse(opened.protectResponse({ status: 200 }));
    }
    assert.throws(() => new Server(newKeys.privateKey, newKeys.publicKey, {}, [[sameIdKeys.privateKey, sameIdKeys.publicKey]]), ProtocolError);
  } finally {
    oldClient.close();
    newClient.close();
    server.close();
  }
});

test("native request writer accepts uneven cuts and one v4 wire form", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID, {
    maxRequestBytes: 512 * 1024,
  });
  const server = new Server(keys.privateKey, keys.publicKey, { maxRequestBytes: 512 * 1024 });
  const body = new Uint8Array(256 * 1024).fill(0x41);
  const writer = client.beginStream({
    method: "POST", authority: "api.example.test", path: "/stream",
    headers: [{ name: "content-length", value: String(body.byteLength) }],
  });
  const records = [writer.start];
  try {
    for (let offset = 0; offset < body.byteLength;) {
      const result = writer.push(body.subarray(offset, Math.min(offset + 7777, body.byteLength)));
      assert.ok(result.consumed > 0);
      offset += result.consumed;
      if (result.record !== undefined) records.push(result.record);
    }
    const finished = writer.finish();
    records.push(finished.end);
    const envelope = Buffer.concat(records);
    assert.ok(envelope.byteLength < body.byteLength);
    const opened = openWhole(server, envelope, PSK);
    assert.deepEqual(opened.request.body, body);
    const protectedResponse = opened.protectResponse({ status: 200, body: new TextEncoder().encode("ok") });
    const opener = finished.intoOpener();
    try {
      let offset = 0;
      while (offset < protectedResponse.byteLength) {
        const result = opener.feed(protectedResponse.subarray(offset));
        assert.ok(result.consumed > 0);
        offset += result.consumed;
      }
      assert.equal(new TextDecoder().decode(opener.finishEof().body), "ok");
    } finally {
      opener.close();
    }
  } finally {
    writer.close();
    client.close();
    server.close();
  }
});

test("staged TypeScript server reads a request beyond the one-shot body limit", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const limits = { maxBodyLength: 32, maxRequestBytes: 256 * 1024 };
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID, limits);
  const server = new Server(keys.privateKey, keys.publicKey, limits);
  const body = new Uint8Array(128 * 1024 + 7).fill(0x61);
  const writer = client.beginStream({ method: "POST", authority: "api.example.test", path: "/large" });
  const records = [];
  try {
    for (let offset = 0; offset < body.byteLength;) {
      const result = writer.push(body.subarray(offset));
      offset += result.consumed;
      if (result.record !== undefined) records.push(result.record);
    }
    const finished = writer.finish();
    records.push(finished.end);
    assert.equal(server.streamStartLength(writer.start.subarray(0, 4)), undefined);
    assert.equal(server.streamStartLength(writer.start), writer.start.byteLength);
    const preparsed = server.preparseStream(writer.start);
    assert.deepEqual(preparsed.pskId, PSK_ID);
    const authenticated = preparsed.authenticate(PSK);
    assert.equal(authenticated.replayId.byteLength, 32);
    const opened = authenticated.admit({ accepted: true });
    assert.equal(opened.head.path, "/large");
    const clearParts = [];
    let endSeen = false;
    for (const record of records) {
      for (let offset = 0; offset < record.byteLength;) {
        const result = opened.feed(record.subarray(offset, offset + 17));
        assert.ok(result.consumed > 0);
        offset += result.consumed;
        if (result.record?.kind === "data") clearParts.push(result.record.block);
        if (result.record?.kind === "end") endSeen = true;
      }
    }
    assert.equal(endSeen, true);
    assert.deepEqual(Uint8Array.from(Buffer.concat(clearParts)), body);
    const right = opened.finishEof();
    const encrypted = right.protectResponse({ status: 200, body: new TextEncoder().encode("ok") });
    const opener = finished.intoOpener();
    try {
      let offset = 0;
      while (offset < encrypted.byteLength) {
        offset += opener.feed(encrypted.subarray(offset)).consumed;
      }
      assert.equal(new TextDecoder().decode(opener.finishEof().body), "ok");
    } finally { opener.close(); }
  } finally {
    writer.close();
    client.close();
    server.close();
  }
});

test("low-level finite response sealer handles empty and nonempty bodies", async () => {
  await initialize();
  for (const body of [new Uint8Array(), new TextEncoder().encode("finite body")]) {
    const keys = generateKeyPair(KEY_ID);
    const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
    const server = new Server(keys.privateKey, keys.publicKey);
    try {
      const protectedRequest = client.protect({
        method: "POST", authority: "api.example.test", path: "/finite",
      });
      const opened = openWhole(server, protectedRequest.envelope, PSK);
      const headers = [{ name: "content-type", value: "text/plain" }];
      const writer = opened.startResponse(200, headers);
      const data = writer.sealFiniteBody(body);
      assert.equal(data === undefined, body.byteLength === 0);
      const end = writer.finish();
      const envelope = new Uint8Array(writer.start.byteLength + (data?.byteLength ?? 0) + end.byteLength);
      envelope.set(writer.start);
      if (data !== undefined) envelope.set(data, writer.start.byteLength);
      envelope.set(end, writer.start.byteLength + (data?.byteLength ?? 0));
      assert.deepEqual(protectedRequest.openResponse(envelope), { status: 200, headers, body });
    } finally {
      client.close();
      server.close();
    }
  }
});

test("native zstd request and response coding preserves logical HTTP", async () => {
    await initialize();
    const keys = generateKeyPair(KEY_ID);
    const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
    const server = new Server(keys.privateKey, keys.publicKey);
    const body = new Uint8Array(16 * 1024).fill(0x41);
    const request = {
      method: "POST",
      authority: "api.example.test",
      path: "/compressed",
      headers: [{ name: "content-length", value: String(body.byteLength) }],
      body,
    };
    const protectedRequest = client.protect(request);
    assert.ok(protectedRequest.envelope.byteLength < body.byteLength);
    const opened = openWhole(server, protectedRequest.envelope, PSK);
    assert.deepEqual(opened.request.body, body);
    assert.deepEqual(opened.request.headers, request.headers);
    const responseBody = new Uint8Array(16 * 1024).fill(0x42);
    const response = {
      status: 200,
      headers: [{ name: "content-length", value: String(responseBody.byteLength) }],
      body: responseBody,
    };
    const envelope = opened.protectResponse(response);
    assert.ok(envelope.byteLength < responseBody.byteLength);
    assert.deepEqual(protectedRequest.openResponse(envelope), response);
    client.close();
    server.close();
});

test("each limit reaches the engine", async () => {
  await initialize();
  const key = ServerKey.pinned(generateKeyPair(KEY_ID).publicKey);
  const exact = { maxBodyLength: 2, maxHeaderBytes: 3, maxHeaderCount: 1, maxTargetLength: 5, maxRequestBytes: 2 };
  const protect = (limits) => {
    const client = new Client(key, PSK, PSK_ID, limits);
    try {
      client.protect({
        method: "POST", authority: "a.io", path: "/", headers: [{ name: "x", value: "12" }], body: new Uint8Array(2),
      }).close();
    } finally {
      client.close();
    }
  };
  protect(exact);
  for (const [name, value] of Object.entries(exact)) {
    assert.throws(() => protect({ ...exact, [name]: value - 1 }), { code: "limit_exceeded" }, name);
  }
});

test("binding size guards reject before copying and preserve one-shot consumption", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID, { maxBodyLength: 1, maxRequestBytes: 1 });
  const server = new Server(keys.privateKey, keys.publicKey, { maxBodyLength: 1, maxRequestBytes: 1 });
  const oversizedBody = new Uint8Array(2);

  assert.throws(
    () => client.protect({ method: "POST", authority: "api.example.test", path: "/", body: oversizedBody }),
    (error) => error instanceof ProtocolError && error.code === "limit_exceeded",
  );

  const protectedRequest = client.protect({ method: "POST", authority: "api.example.test", path: "/" });
  const opened = openWhole(server, protectedRequest.envelope, PSK);
  assert.throws(
    () => opened.protectResponse({ status: 200, body: oversizedBody }),
    (error) => error instanceof ProtocolError && error.code === "limit_exceeded",
  );
  assert.equal(opened.responseConsumed, true);
  const largeServer = new Server(keys.privateKey, keys.publicKey);
  const largeOpened = openWhole(largeServer, protectedRequest.envelope, PSK);
  const validLargeResponse = largeOpened.protectResponse({ status: 200, body: oversizedBody });
  assert.throws(
    () => protectedRequest.openResponse(validLargeResponse),
    (error) => error instanceof ProtocolError && error.code === "limit_exceeded",
  );
  assert.equal(protectedRequest.consumed, true);
  client.close();
  server.close();
  largeServer.close();
});

test("readToEnd reads a whole body under maxBodyLength", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const body = new Uint8Array(200_000); // it compresses to a few bytes
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const { envelope } = client.protect({ method: "POST", authority: "api.example.test", path: "/", body });
  const open = (maxBodyLength) => {
    const server = new Server(keys.privateKey, keys.publicKey, { maxBodyLength });
    const { preparsed, rest } = preparseWhole(server, envelope);
    return { opened: preparsed.authenticate(PSK).admit({ accepted: true }), rest };
  };
  const { opened, rest } = open(body.byteLength);
  const read = opened.readToEnd(rest);
  assert.deepEqual(read.body, body);
  read.right.close();
  assert.throws(() => opened.readToEnd(rest), { code: "state_consumed" });
  assert.throws(() => open(body.byteLength - 1).opened.readToEnd(rest), { code: "limit_exceeded" });
  const part = open(body.byteLength).opened;
  const { consumed } = part.feed(rest);
  assert.throws(() => part.readToEnd(rest.subarray(consumed)), { code: "invalid_configuration" });
  client.close();
});

test("replay rejection stays a stable protocol error", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const protectedRequest = client.protect({
    method: "GET",
    authority: "api.example.test",
    path: "/health",
  });
  const authenticated = preparseWhole(server, protectedRequest.envelope).preparsed.authenticate(PSK);
  assert.throws(
    () => authenticated.admit({ accepted: false }),
    (error) => error instanceof ProtocolError && error.code === "replay_rejected",
  );
  protectedRequest.close();
  client.close();
  server.close();
});

test("closing a server revokes pending pre-authentication stages", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const protectedRequest = client.protect({
    method: "GET",
    authority: "api.example.test",
    path: "/pending",
  });
  const { preparsed } = preparseWhole(server, protectedRequest.envelope);

  server.close();

  assert.throws(() => preparsed.authenticate(PSK), { name: "StateError", code: "state_consumed" });
  preparsed.close();
  protectedRequest.close();
  client.close();
});

test("replay admission rechecks the authenticated deadline", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const protectedRequest = client.protect({
    method: "GET",
    authority: "api.example.test",
    path: "/delayed",
  });
  const authenticated = preparseWhole(server, protectedRequest.envelope).preparsed.authenticate(PSK);
  const originalDateNow = Date.now;
  Date.now = () => authenticated.retainUntilExclusive * 1000;
  try {
    assert.throws(
      () => authenticated.admit({ accepted: true }),
      (error) => error instanceof ProtocolError && error.code === "invalid_request_time",
    );
  } finally {
    Date.now = originalDateNow;
  }
  protectedRequest.close();
  client.close();
  server.close();
});

test("response statuses are validated before the native module converts them", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const protectedRequest = client.protect({
    method: "GET",
    authority: "api.example.test",
    path: "/status",
  });
  const opened = openWhole(server, protectedRequest.envelope, PSK);

  for (const status of [Number.NaN, Number.POSITIVE_INFINITY, 199, 600, 201.5, 65_736]) {
    assert.throws(
      () => opened.protectResponse({ status }),
      (error) => error instanceof ProtocolError && error.code === "invalid_configuration",
    );
  }
  const protectedResponse = opened.protectResponse({ status: 204 });
  assert.equal(protectedRequest.openResponse(protectedResponse).status, 204);

  client.close();
  server.close();
});

test("server key record and pinned key state their trust", async () => {
  await initialize();
  for (const [record, seconds] of [
    [signedKey.record, signedKey.useForSeconds], [signedKey.longRecord, signedKey.longUseForSeconds],
  ]) {
    const key = ServerKey.fromRecord(record, [otherRoot, signedKey.root]);
    assert.deepEqual(key.keyId, signedKey.keyId);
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
  assert.throws(() => publicKeyFromPrivate(publicKey, keyId), { name: "ProtocolError", code: "invalid_configuration" });
  // The add-on error for a value that is not text shows the key bytes, so the facade refuses it first.
  assert.throws(() => publicKeyFromPrivate(new TextEncoder().encode(privateKey), keyId), TypeError);
});

test("wrong keys have stable errors", async (context) => {
  await initialize();
  const { record, root, privateKey, publicKey } = signedKey;
  const code = (expected) => (error) => error instanceof ProtocolError && error.code === expected;
  const changed = Uint8Array.from(record);
  changed[changed.length - 1] ^= 1;
  assert.throws(() => ServerKey.fromRecord(changed, [root]), code("untrusted_key"));
  assert.throws(() => ServerKey.fromRecord(record, [otherRoot]), code("untrusted_key"));
  assert.throws(() => ServerKey.fromRecord(record.subarray(1), [root]), code("malformed_envelope"));
  assert.throws(() => ServerKey.fromRecord(Uint8Array.of(0x48, 0x48, 0x4b, 0x44, 2), [root]), code("unsupported_key_record"));
  assert.throws(() => ServerKey.fromRecord(record, []), code("invalid_configuration"));
  assert.throws(() => ServerKey.fromRecord(record, [publicKey]), code("invalid_configuration"));
  assert.throws(() => ServerKey.fromRecord(record, root), TypeError);
  assert.throws(() => ServerKey.pinned(root), code("invalid_configuration"));
  assert.throws(() => new Server(privateKey, generateKeyPair(KEY_ID).publicKey), code("invalid_configuration"));
  assert.throws(() => generateKeyPair(new Uint8Array()), code("invalid_configuration"));
  assert.throws(() => new Client({ publicKey }, PSK, PSK_ID), TypeError);

  // Each way ends the key: its use time, then its end date.
  const start = Date.now();
  let now = start;
  context.mock.method(Date, "now", () => now);
  const client = new Client(ServerKey.fromRecord(record, [root]), PSK, PSK_ID);
  const request = { method: "GET", authority: "api.example.test", path: "/items" };
  client.protect(request).close();
  now = start + (signedKey.useForSeconds + 1) * 1000;
  assert.throws(() => client.protect(request), code("expired_key"));
  client.close();
  now = signedKey.expiresAt * 1000;
  assert.throws(() => ServerKey.fromRecord(record, [root]), code("expired_key"));
});

test("text and number lists are never taken for secret bytes", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const serverKey = ServerKey.pinned(keys.publicKey);
  const text = "a 32-byte minimum test credential!";
  for (const wrong of [text, [...PSK], new Uint16Array(32), new DataView(PSK.buffer), PSK.buffer, { length: 32 }, undefined]) {
    assert.throws(() => new Client(serverKey, wrong, PSK_ID), TypeError);
    assert.throws(() => new Client(serverKey, PSK, wrong), TypeError);
    assert.throws(() => generateKeyPair(wrong), TypeError);
    assert.throws(() => createHpkeFetch({
      endpoint: "https://api.example.test/protected", key: { kind: "pin", publicKey: keys.publicKey }, psk: wrong, pskId: PSK_ID,
    }), TypeError);
  }
  const server = new Server(keys.privateKey, keys.publicKey);
  const other = runInNewContext("new Uint8Array(bytes)", { bytes: [...PSK] });
  assert.equal(other instanceof Uint8Array, false);
  for (const psk of [Buffer.from(PSK), other]) {
    const client = new Client(serverKey, psk, PSK_ID);
    const protectedRequest = client.protect({ method: "GET", authority: "api.example.test", path: "/items" });
    const { preparsed } = preparseWhole(server, protectedRequest.envelope);
    assert.throws(() => preparsed.authenticate(text), TypeError);
    preparseWhole(server, protectedRequest.envelope).preparsed.authenticate(PSK).close();
    protectedRequest.close();
    client.close();
  }
  server.close();
});

/** Run `initialize` in a new process, because it keeps its result. */
async function initializeError(setup) {
  const script = `${setup}; const { initialize } = await import("./dist/node.js");
    try { await initialize(); console.log("loaded"); } catch (error) { console.log(error.name, error.message); }`;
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
  assert.match(missing, /^InitializationError could not initialize the hpke-http Node add-on: .*Cannot find native binding/);
});

test("native byte results are plain arrays that own their memory", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  try {
    const sent = client.protect({ method: "POST", authority: "a.example.test", path: "/", body: Uint8Array.of(1, 2) });
    const opened = openWhole(server, sent.envelope, PSK);
    const reply = opened.protectResponse({ status: 200 });
    for (const bytes of [sent.envelope, opened.request.body, reply, sent.openResponse(reply).body]) {
      assert.equal(Object.getPrototypeOf(bytes), Uint8Array.prototype);
      assert.equal(bytes.byteLength, bytes.buffer.byteLength);
      // Only memory that belongs to JavaScript can go to a worker.
      assert.deepEqual(structuredClone(bytes.slice(), { transfer: [] }), structuredClone(bytes, { transfer: [bytes.buffer] }));
    }
  } finally {
    client.close();
    server.close();
  }
});

test("the add-on reads bodies and replay decisions as the browser module does", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const head = { method: "POST", authority: "a.example.test", path: "/" };
  const authenticate = (body) => {
    const { preparsed, rest } = preparseWhole(server, client.protect({ ...head, body }).envelope);
    const authenticated = preparsed.authenticate(PSK);
    return { admit: (options) => readWhole(authenticated.admit(options), rest) };
  };
  try {
    assert.deepEqual(authenticate(Buffer.from([1, 2, 3])).admit({ accepted: 1 }).request.body, Uint8Array.of(1, 2, 3));
    // The native modules would read some of these as no bytes.
    for (const body of ["12", 5, [1, 2, 3], { length: 3 }, new ArrayBuffer(3), new DataView(new ArrayBuffer(3)), Uint8ClampedArray.of(1), new Blob(["a"])]) {
      assert.throws(() => client.protect({ ...head, body }), TypeError);
      assert.throws(() => authenticate().admit({ accepted: true }).protectResponse({ status: 200, body }), TypeError);
    }
    const whole = preparseWhole(server, client.protect({ ...head, body: PSK }).envelope);
    const opened = whole.preparsed.authenticate(PSK).admit({ accepted: true });
    assert.throws(() => opened.readToEnd("12"), TypeError);
    assert.deepEqual(opened.readToEnd(whole.rest).body, PSK);
    const moved = Uint8Array.of(1, 2, 3);
    structuredClone(moved, { transfer: [moved.buffer] });
    assert.throws(() => client.protect({ ...head, body: moved }), TypeError);
    assert.throws(() => authenticate().admit({ accepted: true }).protectResponse({ status: 200, body: moved }), TypeError);
    for (const accepted of [false, 0, null, undefined, "OK"]) {
      assert.throws(() => authenticate().admit({ accepted }), { code: "replay_rejected" });
    }
  } finally {
    client.close();
    server.close();
  }
});

test("an engine panic has one stable code, whatever its text", async () => {
  // Another query gives a second module, so a replacement can be its native part.
  const facade = await import("../dist/index.js?panic");
  let thrown;
  facade.installNative({
    facts: () => PACKAGE_VERSION,
    generateKeyPair: () => { throw thrown; },
  });
  for (const [text, code] of [
    ["assertion `left == right` failed\n  left: 1\n right: 2", "native_error"],
    ["index out of bounds", "native_error"],
    ["limit_exceeded\nlimit exceeded", "limit_exceeded"],
  ]) {
    for (thrown of [text, Object.assign(new Error(text), { code: "GenericFailure" })]) {
      assert.throws(() => facade.generateKeyPair(KEY_ID), { name: "ProtocolError", code });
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
  const envelope = sent.take_envelope();
  const length = server.stream_start_length(envelope);
  const open = () => server.preparse_stream(envelope.subarray(0, length)).authenticate(server, PSK, now).admit(true, now);
  const stream = open();
  for (let rest = envelope.subarray(length); rest.length > 0;) {
    const fed = stream.feed(rest);
    rest = rest.subarray(fed.consumed);
    fed.free();
  }
  const right = stream.finish_eof();
  const opener = sent.into_opener();
  for (let rest = right.protect_response(200, headers, PSK); rest.length > 0;) {
    rest = rest.subarray(opener.feed(rest).consumed);
  }
  const reply = opener.finish_eof();
  assert.deepEqual([stream.path, stream.headers_json, reply.headers_json, reply.body.length], ["/secret", headers, headers, PSK.length]);
  stream.free();
  right.free();
  reply.free();
  assert.deepEqual([stream.authority, stream.path, stream.headers_json], ["", "", ""]);
  assert.deepEqual([reply.headers_json, reply.body.length], ["", 0]);
  // A right that no reply used, and a whole body with its right.
  const unused = open().read_to_end(envelope.subarray(length)).take_right();
  unused.free();
  assert.throws(() => unused.protect_response(200, "[]", PSK), /state_consumed/);
  const whole = open().read_to_end(envelope.subarray(length));
  assert.equal(whole.body.length, PSK.length);
  whole.free();
  assert.equal(whole.body.length, 0);
  assert.throws(() => whole.take_right(), /state_consumed/);
});
