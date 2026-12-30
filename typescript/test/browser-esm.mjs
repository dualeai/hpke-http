import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  Client,
  Server,
  ServerKey,
  generateKeyPair,
  initialize,
  publicKeyFromPrivate,
} from "../dist/browser.js";
import { signedKey } from "./keys.mjs";
import { openWhole, preparseWhole, readWhole } from "./whole-request.mjs";

const KEY_ID = new TextEncoder().encode("primary-2026-09");
const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");

/** Read one JSON file of the shared test vectors. */
const read = async (name) => JSON.parse(
  await readFile(new URL(`../../rust/hpke-http/tests/vectors/${name}`, import.meta.url), "utf8"),
);
const hex = (value) => Uint8Array.from(Buffer.from(value, "hex"));

test("browser ESM glue accepts explicit WASM bytes under Node", async () => {
  const wasm = await readFile(
    new URL("../_wasm/browser/hpke_http_wasm_bg.wasm", import.meta.url),
  );
  await initialize(wasm);

  const keys = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const protectedRequest = client.protect({
    method: "GET",
    authority: "api.example.test",
    path: "/health",
  });
  const opened = openWhole(server, protectedRequest.envelope, PSK);
  assert.equal(opened.request.path, "/health");

  const protectedResponse = opened.protectResponse({ status: 204 });
  const response = protectedRequest.openResponse(protectedResponse);
  assert.equal(response.status, 204);
  assert.equal(response.body?.byteLength, 0);

  client.close();
  server.close();
});

test("browser WASM opens the fixed request and checks the fixed signed key", async (context) => {
  await initialize();
  const keys = await read("key-discovery-v3.json");
  const corpus = await read("protocol-v4.json");
  context.mock.method(Date, "now", () => corpus.issued_at_unix_s * 1000);
  const record = hex(keys.record);
  assert.deepEqual(ServerKey.fromRecord(record, [keys.root_public_key_pem]).keyId, hex(corpus.recipient_key_id));
  assert.equal(publicKeyFromPrivate(keys.server_private_key_pem, hex(keys.key_id)), keys.server_public_key_pem);
  assert.throws(() => publicKeyFromPrivate(keys.server_public_key_pem, hex(keys.key_id)), { code: "invalid_configuration" });
  // Without the facade guard, the WASM glue reads the text "api" as the ID [0, 0, 0] and returns a file.
  assert.throws(() => publicKeyFromPrivate(keys.server_private_key_pem, "api"), TypeError);
  record[record.length - 1] ^= 1;
  assert.throws(() => ServerKey.fromRecord(record, [keys.root_public_key_pem]), { code: "untrusted_key" });
  const server = new Server(keys.server_private_key_pem, keys.key_record_pem);
  const { preparsed, rest } = preparseWhole(server, hex(corpus.request_envelope));
  const authenticated = preparsed.authenticate(hex(corpus.psk));
  assert.deepEqual(authenticated.replayId, hex(corpus.intermediates.replay_id));
  assert.deepEqual(readWhole(authenticated.admit({ accepted: true }), rest).request.body, hex(corpus.request.body));
  // The same request in parts.
  const parts = preparseWhole(server, hex(corpus.request_envelope)).preparsed.authenticate(hex(corpus.psk)).admit({ accepted: true });
  const body = [];
  for (let left = rest; left.length > 0;) {
    const { consumed, record } = parts.feed(left);
    if (record?.kind === "data") { body.push(...record.block); }
    left = left.subarray(consumed);
  }
  assert.deepEqual(Uint8Array.from(body), hex(corpus.request.body));
  parts.finishEof().close();
  server.close();
});

test("browser WASM reads and writes zstd DATA", async (context) => {
  await initialize();
  const keys = await read("key-discovery-v3.json");
  const corpus = await read("protocol-v4.json");
  const compressed = corpus.compressed_request;
  // A frozen request from another zstd writer: the WASM build must decode it.
  const now = context.mock.method(Date, "now", () => compressed.issued_at_unix_s * 1000);
  const fixed = new Server(keys.server_private_key_pem, keys.key_record_pem);
  const opened = openWhole(fixed, hex(compressed.envelope), hex(corpus.psk));
  assert.deepEqual(
    opened.request.body,
    new Uint8Array(compressed.clear_body_size).fill(compressed.clear_body_byte),
  );
  fixed.close();
  now.mock.restore();

  // A body that compresses well: the WASM writer must make the envelope shorter than the body.
  const pair = generateKeyPair(KEY_ID);
  const client = new Client(ServerKey.pinned(pair.publicKey), PSK, PSK_ID);
  const server = new Server(pair.privateKey, pair.publicKey);
  const body = new Uint8Array(16 * 1024).fill(0x41);
  const protectedRequest = client.protect({ method: "POST", authority: "api.example.test", path: "/upload", body });
  assert.ok(protectedRequest.envelope.byteLength < body.byteLength);
  const admitted = openWhole(server, protectedRequest.envelope, PSK);
  assert.deepEqual(admitted.request.body, body);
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
  const pair = glue.generateKeyPair(Uint8Array.of(1));
  const made = pair.private_key;
  pair.free();
  assert.equal(inMemory(body(made)), false);
  glue.publicKeyFromPrivate(privateKey, keyId);
  assert.equal(inMemory(body(privateKey)), false);
  const accepted = [made, glue.publicKeyFromPrivate(made, Uint8Array.of(1))];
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
  const start = client.begin_stream("GET", "api.example.test", "/", "[]", now).take_start();
  client.free();
  server.preparse_stream(start).authenticate(server, psk, now).free();
  assert.equal(inMemory(end), false);

  server.free();
  assert.equal(inMemory(body(privateKey)), false);
  assert.equal(inMemory(body(made)), false);
  // Control: ServerKey.pinned takes a &str, which wasm-bindgen frees without clearing. So the search works.
  assert.throws(() => glue.ServerKey.pinned(privateKey));
  assert.equal(inMemory(body(privateKey)), true);
});
