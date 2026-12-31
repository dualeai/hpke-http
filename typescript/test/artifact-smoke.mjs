import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { readReply, serverSteps } from "./whole-request.mjs";

const binding = await import("@dualeai/hpke-http/node");
const browser = await import("@dualeai/hpke-http/browser");
await binding.initialize();
assert.equal(binding.isInitialized(), true);
assert.equal(typeof browser.createHpkeFetch, "function");
if (process.env.EXPECTED_VERSION !== undefined) {
  assert.equal(binding.PACKAGE_VERSION, process.env.EXPECTED_VERSION);
}

const { openRequest } = serverSteps(binding.StartReader);
const text = new TextEncoder();
const psk = text.encode("a 32-byte minimum artifact credential");
const pskId = text.encode("artifact-tenant");
const authority = "artifact.example.test";
const keys = binding.generateKeyPair(7);
const client = new binding.Client(binding.ServerKey.pinned(keys.publicKey), psk, pskId);
const server = new binding.Server(keys.privateKey, keys.publicKey);
try {
  const small = client.protect({ method: "GET", authority, path: "/smoke" });
  const smallReply = openRequest(server, small.bytes, psk).right.protect(200, [], text.encode("artifact-ok"));
  assert.deepEqual(readReply(small.reader, smallReply), { status: 200, headers: [], body: text.encode("artifact-ok") });

  const body = text.encode("artifact-compression-".repeat(1024));
  const large = client.protect({ method: "POST", authority, path: "/compressed" }, body);
  assert.ok(large.bytes.byteLength < body.byteLength);
  const opened = openRequest(server, large.bytes, psk);
  assert.deepEqual(opened.body, body);
  const largeReply = opened.right.protect(200, [], body);
  assert.ok(largeReply.byteLength < body.byteLength);
  assert.deepEqual(readReply(large.reader, largeReply).body, body);

  const live = client.protect({ method: "GET", authority, path: "/events" });
  const headers = [{ name: "content-type", value: "text/event-stream" }];
  const { first, writer } = openRequest(server, live.bytes, psk).right.begin(200, headers);
  assert.deepEqual([...live.reader.feed(first)], [{ kind: "head", status: 200, headers }]);
  const event = text.encode(": ready\n\n");
  // The writer has not made its last bytes, but the event is already checked.
  assert.deepEqual([...live.reader.feed(writer.sealEvent(event))], [{ kind: "sse", bytes: event }]);
  assert.deepEqual([...live.reader.feed(writer.finish()), ...live.reader.finish()], []);
} finally {
  client.close();
  server.close();
}

// The package cannot sign, so the Makefile puts the fixed signed key next to this file.
const fixed = JSON.parse(await readFile(new URL("key-discovery-v4.json", import.meta.url), "utf8"));
const discoveryServer = new binding.Server(fixed.server_private_key_pem, fixed.key_record_pem);
const calls = [];
const source = new binding.HpkeEndpoint(`https://${authority}/protected`, {
  trustedRoots: [fixed.root_public_key_pem],
  fetch: async (input, init) => {
    const request = new Request(input, init);
    calls.push(request.method);
    if (request.method === "GET") {
      return new Response(discoveryServer.keyRecord, { status: 200, headers: { "content-type": "application/octet-stream" } });
    }
    const { right } = openRequest(discoveryServer, new Uint8Array(await request.arrayBuffer()), psk);
    const reply = right.protect(200, [], text.encode("artifact-discovery-ok"));
    return new Response(reply, { status: 200, headers: { "content-type": binding.RESPONSE_MEDIA_TYPE } });
  },
});
try {
  for (let i = 0; i < 2; i += 1) {
    const discovery = binding.createHpkeFetch({ endpoint: source, psk, pskId });
    try {
      const response = await discovery(`https://${authority}/items`);
      assert.equal(await response.text(), "artifact-discovery-ok");
    } finally { discovery.close(); }
  }
  assert.deepEqual(calls, ["GET", "POST", "POST"]);
} finally {
  source.close();
  discoveryServer.close();
}
