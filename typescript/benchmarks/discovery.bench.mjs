// Measure the Fetch adapter with an in-memory transport and no network delay.

import assert from "node:assert/strict";
import { afterAll, beforeAll, bench, describe } from "vitest";

import { HpkeEndpoint, Server, StartReader, createHpkeFetch, initialize, RESPONSE_MEDIA_TYPE } from "../dist/node.js";
import { signedKey } from "../test/keys.mjs";
import { serverSteps } from "../test/whole-request.mjs";

const { openRequest } = serverSteps(StartReader);
const encoder = new TextEncoder();
const psk = encoder.encode("a 32-byte minimum benchmark credential");
const pskId = encoder.encode("benchmark-tenant");
const endpoint = "https://api.example.test/protected";
const target = "https://api.example.test/items";
let server;
let pinned;
let discovered;
let source;

beforeAll(async () => {
  await initialize();
  server = new Server(signedKey.privateKey, signedKey.publicKey);
  const transport = async (input, init) => {
    const request = new Request(input, init);
    if (request.method === "GET") {
      return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
    }
    const { right } = openRequest(server, new Uint8Array(await request.arrayBuffer()), psk);
    return new Response(right.protect(200, [], encoder.encode("ok")), {
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };
  pinned = createHpkeFetch({ endpoint: new HpkeEndpoint(endpoint, { pinnedKey: signedKey.publicKey, fetch: transport }), psk, pskId });
  source = new HpkeEndpoint(endpoint, { fetch: transport, trustedRoots: [signedKey.root] });
  discovered = createHpkeFetch({ endpoint: source, psk, pskId });
});

afterAll(() => {
  pinned.close();
  discovered.close();
  source.close();
  server.close();
});

for (const mode of ["pin", "discover"]) {
  describe(`fetch-adapter/${mode}`, () => {
    bench("roundtrip", async () => {
      const response = await (mode === "pin" ? pinned : discovered)(target);
      assert.equal(await response.text(), "ok");
    });
  });
}
