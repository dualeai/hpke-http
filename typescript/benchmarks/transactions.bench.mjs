// CodSpeed measures public Node add-on transactions without transport or setup.

import assert from "node:assert/strict";
import { randomBytes } from "node:crypto";

import { afterAll, beforeAll, bench, describe } from "vitest";

import { Client, Server, ServerKey, StartReader, generateKeyPair, initialize } from "../dist/node.js";
import { readReply, serverSteps } from "../test/whole-request.mjs";

const { openRequest } = serverSteps(StartReader);
const encoder = new TextEncoder();
const psk = encoder.encode("a 32-byte minimum benchmark credential");
const pskId = encoder.encode("benchmark-tenant");
let client;
let server;

beforeAll(async () => {
  await initialize();
  const keys = generateKeyPair(7);
  client = new Client(ServerKey.pinned(keys.publicKey), psk, pskId);
  server = new Server(keys.privateKey, keys.publicKey);
});

afterAll(() => {
  client.close();
  server.close();
});

for (const [label, size, random] of [
  ["empty", 0, false], ["1KiB", 1024, false], ["1MiB", 1024 * 1024, false],
  ["8MiB", 8 * 1024 * 1024, false], ["1MiB-random", 1024 * 1024, true],
  ["8MiB-random", 8 * 1024 * 1024, true],
]) {
  describe(`roundtrip/${label}`, () => {
    const head = { method: "POST", authority: "api.example.test", path: "/benchmark" };
    const body = random ? randomBytes(size) : new Uint8Array(size).fill(0x42);
    const replyBody = random ? randomBytes(size) : new Uint8Array(size).fill(0x43);

    bench("protect-authenticate-response-open", () => {
      const { bytes, reader } = client.protect(head, body);
      const { right } = openRequest(server, bytes, psk);
      assert.equal(readReply(reader, right.protect(200, [], replyBody)).body.byteLength, size);
    });
  });
}

for (const [label, random] of [["repeated", false], ["random", true]]) {
  describe(`upload-stream/1MiB/${label}`, () => {
    const head = { method: "POST", authority: "api.example.test", path: "/upload" };
    const body = random ? randomBytes(1024 * 1024) : new Uint8Array(1024 * 1024).fill(0x42);

    bench("seal", () => {
      const { first, writer, reader } = client.begin(head);
      let wireBytes = first.byteLength;
      for (let offset = 0; offset < body.byteLength; offset += 64 * 1024) {
        wireBytes += writer.push(body.subarray(offset, offset + 64 * 1024)).byteLength;
      }
      wireBytes += writer.finish().byteLength;
      reader.close();
      assert.ok(wireBytes > 0);
    });
  });
}

for (const [label, payloadSize, count] of [["100-small-events", 1, 100], ["one-large-event", 1024 * 1024, 1]]) {
  describe(`sse/${label}`, () => {
    const head = { method: "GET", authority: "api.example.test", path: "/events" };
    const event = encoder.encode(`data:${"x".repeat(payloadSize)}\n\n`);
    const headers = [{ name: "content-type", value: "text/event-stream" }];

    bench("protect-authenticate-seal-open", () => {
      const { bytes, reader } = client.protect(head);
      const { first, writer } = openRequest(server, bytes, psk).right.begin(200, headers);
      let total = 0;
      const read = (wire) => {
        for (const part of reader.feed(wire)) { total += part.kind === "sse" ? part.bytes.byteLength : 0; }
      };
      try {
        read(first);
        for (let index = 0; index < count; index += 1) { read(writer.sealEvent(event)); }
        read(writer.finish());
        assert.deepEqual([...reader.finish()], []);
        assert.equal(total, event.byteLength * count);
      } finally {
        writer.close();
        reader.close();
      }
    });
  });
}
