import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  Client,
  Server,
  ServerKey,
  StartReader,
  generateKeyPair,
  initialize,
  publicKeyFromPrivate,
} from "../dist/browser.js";
import { signedKey } from "./keys.mjs";
import { readReply, serverSteps } from "./whole-request.mjs";

const { admit, openRequest, readStart } = serverSteps(StartReader);

const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");
const VECTORS = JSON.parse(
  await readFile(new URL("../../rust/hpke-http/tests/vectors/protocol-v6.json", import.meta.url), "utf8"),
);
const hex = (value) => new Uint8Array(Buffer.from(value, "hex"));

test("browser ESM glue accepts explicit WASM bytes under Node", async () => {
  const wasm = await readFile(
    new URL("../_wasm/browser/hpke_http_wasm_bg.wasm", import.meta.url),
  );
  await initialize(wasm);

  const keys = generateKeyPair(9);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const { bytes, reader } = client.protect({ method: "GET", authority: "api.example.test", path: "/health" });
  const opened = openRequest(server, bytes, PSK);
  assert.equal(opened.head.path, "/health");
  assert.deepEqual(readReply(reader, opened.right.protect(204)), { status: 204, headers: [], body: new Uint8Array() });
  client.close();
  server.close();
});

test("browser WASM checks the fixed signed key", async () => {
  await initialize();
  const { keyId, privateKey, publicKey, record, root } = signedKey;
  assert.equal(ServerKey.fromRecord(record, [root]).keyId, keyId);
  assert.equal(publicKeyFromPrivate(privateKey, keyId), publicKey);
  assert.throws(() => publicKeyFromPrivate(publicKey, keyId), { code: "invalid_configuration" });
  // Without the facade guard, the WASM glue reads each of these as another ID and returns a file.
  for (const wrong of ["api", 256 + keyId, keyId + 0.5]) {
    assert.throws(() => publicKeyFromPrivate(privateKey, wrong), { code: "invalid_configuration" });
  }
  const changed = Uint8Array.from(record);
  changed[changed.length - 1] ^= 1;
  assert.throws(() => ServerKey.fromRecord(changed, [root]), { code: "untrusted_key" });
});

test("browser WASM opens each good frozen request", async (context) => {
  await initialize();
  let now = 0;
  context.mock.method(Date, "now", () => now * 1000);
  const server = new Server(signedKey.privateKey, signedKey.recordPem);
  const good = VECTORS.requests.filter((entry) => entry.use === "http" && entry.result === "admitted" && entry.max_header_bytes === undefined);
  assert.ok(good.length > 0);
  // Some of them have zstd content from another writer.
  assert.ok(VECTORS.cases.some((entry) => entry.request.decoded_content !== undefined));
  for (const { name, now: time, encapsulated_request: wire, request } of good) {
    now = time;
    const { head, reader, rest } = admit(server, hex(wire), hex(VECTORS.psk));
    assert.deepEqual([head.method, head.authority, head.path], [request.method, request.authority, request.path], name);
    assert.deepEqual(head.headers.map((field) => [field.name, field.value]), request.fields, name);
    const body = Buffer.concat([...reader.feed(rest), ...reader.finish()]);
    assert.equal(createHash("sha256").update(body).digest("hex"), request.decoded_content_sha256, name);
  }
  server.close();
});

test("browser WASM reads and writes zstd content", async (context) => {
  await initialize();
  context.mock.method(Date, "now", () => 1_800_000_000 * 1000);
  const fixed = new Server(signedKey.privateKey, signedKey.recordPem);
  for (const { name, request, request_chunks: chunks, use } of VECTORS.cases) {
    if (use !== "http") { continue; }
    const opened = openRequest(fixed, hex(chunks.join("")), hex(VECTORS.psk));
    assert.deepEqual(opened.body, hex(request.decoded_content ?? request.content), name);
  }
  fixed.close();

  // A body that compresses well: the WASM writer must make the message shorter than the body.
  const pair = generateKeyPair(9);
  const client = new Client(ServerKey.pinned(pair.publicKey), PSK, PSK_ID);
  const server = new Server(pair.privateKey, pair.publicKey);
  const body = new Uint8Array(200 * 1024).fill(0x41);
  const { bytes, reader } = client.protect({ method: "POST", authority: "api.example.test", path: "/upload" }, body);
  assert.ok(bytes.byteLength < body.byteLength);
  const opened = openRequest(server, bytes, PSK);
  assert.deepEqual(opened.body, body);
  assert.deepEqual(readReply(reader, opened.right.protect(200, [], body)).body, body);
  client.close();
  server.close();
});

test("browser WASM protects an upload and events in parts", async () => {
  await initialize();
  const pair = generateKeyPair(9);
  const client = new Client(ServerKey.pinned(pair.publicKey), PSK, PSK_ID);
  const server = new Server(pair.privateKey, pair.publicKey);
  const upload = client.begin({ method: "POST", authority: "api.example.test", path: "/upload" });
  const { reader, right } = admit(server, upload.first, PSK);
  assert.deepEqual([...reader.feed(upload.writer.push(PSK))], [PSK]);
  assert.deepEqual([...reader.feed(upload.writer.finish()), ...reader.finish()], []);
  const headers = [{ name: "content-type", value: "text/event-stream" }];
  assert.throws(() => right.protect(200, headers), { code: "invalid_configuration" });
  const { first, writer } = right.begin(200, headers);
  assert.deepEqual([...upload.reader.feed(first)], [{ kind: "head", status: 200, headers }]);
  const event = new TextEncoder().encode("data: one\n\n");
  assert.deepEqual([...upload.reader.feed(writer.sealEvent(event))], [{ kind: "sse", bytes: event }]);
  assert.deepEqual([...upload.reader.feed(writer.finish()), ...upload.reader.finish()], []);

  // A refusal comes out of the WASM module as a text with the status and the reply.
  const refused = client.protect({ method: "GET", authority: "api.example.test", path: "/" });
  const authenticated = server.authenticate(readStart(refused.bytes).start, PSK);
  assert.throws(() => authenticated.admit({ accepted: false }), (error) => {
    assert.deepEqual([error.name, error.code, error.status], ["RefusalError", "replay_rejected", 409]);
    assert.equal(readReply(refused.reader, error.reply).status, 409);
    return true;
  });
  client.close();
  server.close();
});

test("browser WASM clears its copies of private keys and PSKs", async () => {
  const { privateKey, publicKey, keyId } = signedKey;
  // A new instance of the glue, so that no other test put a key in its memory.
  const glue = await import("../_wasm/browser/hpke_http_wasm.js?memory");
  const wasm = glue.initSync({
    module: await readFile(new URL("../_wasm/browser/hpke_http_wasm_bg.wasm", import.meta.url)),
  });
  const inMemory = (text) => Buffer.from(wasm.memory.buffer).includes(text);
  const body = (pem) => pem.split("\n")[1];
  const pair = glue.generateKeyPair(1);
  const made = pair.private_key;
  pair.free();
  assert.equal(inMemory(body(made)), false);
  glue.publicKeyFromPrivate(privateKey, keyId);
  assert.equal(inMemory(body(privateKey)), false);
  const accepted = [made, glue.publicKeyFromPrivate(made, 1)];
  const server = new glue.Server(privateKey, publicKey, accepted, new glue.Limits());

  // The allocator writes over the first bytes of a free block, so search for the end of the PSK.
  const end = "the end of this PSK";
  const psk = new TextEncoder().encode(`a test credential, ${end}`);
  const now = Math.floor(Date.now() / 1000);
  const newClient = () => new glue.Client(glue.ServerKey.pinned(publicKey), psk, PSK_ID, new glue.Limits());
  // Check before another call can write over the memory.
  newClient().free();
  assert.equal(inMemory(end), false);
  const client = newClient();
  const first = client.begin("GET", "api.example.test", "/", "[]", now).take_bytes();
  client.free();
  const start = new glue.StartReader().feed(first);
  server.authenticate(start, psk, now).free();
  assert.equal(inMemory(end), false);

  server.free();
  assert.equal(inMemory(body(privateKey)), false);
  assert.equal(inMemory(body(made)), false);
  // Control: ServerKey.pinned takes a &str, which wasm-bindgen frees without clearing. So the search works.
  assert.throws(() => glue.ServerKey.pinned(privateKey));
  assert.equal(inMemory(body(privateKey)), true);
});
