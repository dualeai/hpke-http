import assert from "node:assert/strict";
import { createServer } from "node:http";
import test from "node:test";
import { createHash, randomBytes } from "node:crypto";

import {
  Client,
  HpkeEndpoint,
  HpkeError,
  REQUEST_MEDIA_TYPE,
  RESPONSE_MEDIA_TYPE,
  Server,
  ServerKey,
  StartReader,
  createHpkeFetch,
  generateKeyPair,
  initialize,
} from "../dist/node.js";
import { otherRoot, signedKey } from "./keys.mjs";
import { requireFacts } from "../dist/index.js";
import { readReply, serverSteps } from "./whole-request.mjs";

const { openRequest, readStart } = serverSteps(StartReader);

const KEY_ID = 9;
const PSK = new TextEncoder().encode("a 32-byte minimum test credential!");
const PSK_ID = new TextEncoder().encode("tenant-42");
const ON_BUN = "Bun" in globalThis;

function createDiscoveredFetch({ endpoint, fetch, trustedRoots = [signedKey.root], ...configuration }) {
  const source = new HpkeEndpoint(endpoint, { fetch, trustedRoots });
  const client = createHpkeFetch({ endpoint: source, ...configuration });
  const run = (input, init) => client(input, init);
  run.close = () => { client.close(); source.close(); };
  run.source = source;
  return run;
}

test("createHpkeFetch refuses each PSK and PSK ID that the engine refuses", async () => {
  // createHpkeFetch checks the values before initialize(), so it keeps its own copy of the engine rule.
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const cases = [
    [PSK, PSK_ID, true],
    [PSK.subarray(0, 31), PSK_ID, false],
    [PSK, new Uint8Array(0), false],
    [PSK, new Uint8Array(255), true],
    [PSK, new Uint8Array(256), false],
    [PSK, PSK, false],
  ];
  for (const [psk, pskId, valid] of cases) {
    const source = new HpkeEndpoint("https://api.example.test/protected", { trustedRoots: [signedKey.root] });
    const engine = () => new Client(ServerKey.pinned(keys.publicKey), psk, pskId).close();
    const adapter = () => createHpkeFetch({ endpoint: source, psk, pskId }).close();
    for (const make of [engine, adapter]) {
      if (valid) {
        make();
      } else {
        assert.throws(make, { name: "HpkeError", code: "invalid_configuration" });
      }
    }
    source.close();
  }
});

test("Fetch gives a body of the largest record size to the engine and stops a longer one", async () => {
  await initialize();
  // "Another version" comes from the engine, so the adapter passed the whole body on.
  const maximum = requireFacts().maxKeyRecordLength;
  for (const [size, code] of [[maximum, "unsupported_key_record"], [maximum + 1, "discovery_response"]]) {
    const body = new Uint8Array(size);
    body.set(signedKey.record.subarray(0, 4));
    const source = new HpkeEndpoint("https://api.example.test/protected", {
      trustedRoots: [signedKey.root],
      fetch: async () => new Response(body, { headers: { "content-type": "application/octet-stream" } }),
    });
    await assert.rejects(source.getKey(new AbortController().signal),
      (error) => error instanceof HpkeError && error.code === code);
    source.close();
  }
});

test("Fetch reads the high byte of the key lifetime from fixed wire data", async (context) => {
  await initialize();
  let wallNow = Date.now();
  context.mock.method(Date, "now", () => wallNow);
  const calls = [];
  assert.equal(signedKey.longUseForSeconds, 257);
  const source = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    fetch: async (_input, init) => {
      calls.push(init.method);
      return new Response(signedKey.longRecord, { headers: { "content-type": "application/octet-stream" } });
    },
  });
  try {
    const lease = await source.getKey(new AbortController().signal);
    wallNow += 2000;
    assert.equal(lease.valid(), true);
    await source.getKey(new AbortController().signal);
    assert.deepEqual(calls, ["GET"]);
  } finally { source.close(); }
});

test("Fetch shares a key across calls", async () => {
  await initialize();
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const calls = [];
  const client = createDiscoveredFetch({
    endpoint: "https://api.example.test/protected",
    psk: PSK, pskId: PSK_ID,
    fetch: async (input, init) => {
      const request = new Request(input, init);
      calls.push(request.method);
      assert.equal(request.url, "https://api.example.test/protected");
      // A Request of Bun loses these two.
      // Sources: https://github.com/oven-sh/bun/issues/49880 and https://github.com/oven-sh/bun/issues/30124
      assert.equal(init.credentials, "omit");
      assert.equal(init.referrerPolicy, "no-referrer");
      assert.equal(request.redirect, "error");
      if (request.method === "GET") {
        assert.equal(request.headers.get("accept"), "application/octet-stream");
        assert.equal(request.cache, "no-store");
        return new Response(signedKey.record, {
          status: 200, headers: { "content-type": "application/octet-stream" },
        });
      }
      const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
      assert.equal(opened.head.path, "/items");
      return new Response(opened.right.protect(200, [], new TextEncoder().encode("ok")), {
        status: 200, headers: { "content-type": RESPONSE_MEDIA_TYPE },
      });
    },
  });
  try {
    assert.equal(await (await client("https://API.example.test:443/items")).text(), "ok");
    assert.equal(await (await client("https://api.example.test/items")).text(), "ok");
    assert.deepEqual(calls, ["GET", "POST", "POST"]);
  } finally { client.close(); server.close(); }
});

test("concurrent clients share one key GET and keep credentials in protected POST", async () => {
  await initialize();
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const token = new TextEncoder().encode("a complete API token with more than 32 bytes");
  const pskId = createHash("sha512").update(token).digest();
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const calls = [];
  const source = new HpkeEndpoint("https://api.example.test/libraries/v1/hpke", {
    trustedRoots: [signedKey.root],
    fetch: async (input, init) => {
      const request = new Request(input, init);
      calls.push(request.method);
      if (request.method === "GET") {
        assert.equal(request.headers.get("authorization"), null);
        await gate;
        return new Response(signedKey.record, {
          headers: { "content-type": "application/octet-stream" },
        });
      }
      assert.equal(request.headers.get("authorization"), null);
      const wire = new Uint8Array(await request.arrayBuffer());
      assert.deepEqual(readStart(wire).start.pskId, new Uint8Array(pskId));
      const opened = openRequest(server, wire, token);
      assert.ok(opened.head.headers.some((field) => field.name === "authorization" && field.value === "Bearer library"));
      return new Response(opened.right.protect(200), {
        headers: { "content-type": RESPONSE_MEDIA_TYPE },
      });
    },
  });
  const first = createHpkeFetch({ endpoint: source, psk: token, pskId });
  const second = createHpkeFetch({ endpoint: source, psk: token, pskId });
  try {
    const one = first("https://api.example.test/items", { headers: { authorization: "Bearer library" } });
    const two = second("https://api.example.test/items", { headers: { authorization: "Bearer library" } });
    await Promise.resolve();
    release();
    assert.equal((await one).status, 200);
    assert.equal((await two).status, 200);
    assert.deepEqual(calls, ["GET", "POST", "POST"]);
  } finally {
    release();
    first.close();
    second.close();
    source.close();
    server.close();
  }
});

test("same-origin endpoints keep separate leases", async () => {
  await initialize();
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const calls = [];
  const fetch = async (input, init) => {
    const request = new Request(input, init);
    const library = request.url.endsWith("/libraries/v1/hpke");
    calls.push([library ? "library" : "bridge", request.method]);
    if (request.method === "GET") {
      return new Response(signedKey.record, {
        headers: { "content-type": "application/octet-stream" },
      });
    }
    const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
    return new Response(opened.right.protect(200), {
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };
  const bridgeSource = new HpkeEndpoint("https://api.example.test/http-bridge/v1/hpke", { fetch, trustedRoots: [signedKey.root] });
  const librarySource = new HpkeEndpoint("https://api.example.test/libraries/v1/hpke", { fetch, trustedRoots: [signedKey.root] });
  try {
    const endpointView = bridgeSource.endpoint;
    endpointView.pathname = "/libraries/v1/hpke";
    assert.equal(bridgeSource.endpoint.pathname, "/http-bridge/v1/hpke");
    const keyView = await bridgeSource.getKey(new AbortController().signal);
    assert.equal(keyView.serverKey.keyId, signedKey.keyId);
    for (const source of [bridgeSource, librarySource]) {
      for (let index = 0; index < 2; index += 1) {
        const client = createHpkeFetch({ endpoint: source, psk: PSK, pskId: PSK_ID });
        try { assert.equal((await client("https://api.example.test/items")).status, 200); }
        finally { client.close(); }
      }
    }
    assert.deepEqual(calls, [
      ["bridge", "GET"], ["bridge", "POST"], ["bridge", "POST"],
      ["library", "GET"], ["library", "POST"], ["library", "POST"],
    ]);
  } finally {
    bridgeSource.close();
    librarySource.close();
    server.close();
  }
});

test("an expired lease gets a new key and a lost reply never repeats POST", async (context) => {
  await initialize();
  // Only the monotonic clock moves. The wall clock can stand still or go back.
  const realNow = performance.now.bind(performance);
  let passed = 0;
  context.mock.method(performance, "now", () => realNow() + passed);
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const calls = [];
  let loseReply = true;
  const source = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    fetch: async (input, init) => {
      const request = new Request(input, init);
      calls.push(request.method);
      if (request.method === "GET") {
        return new Response(signedKey.record, {
          headers: { "content-type": "application/octet-stream" },
        });
      }
      const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
      if (loseReply) { loseReply = false; throw new TypeError("reply lost after admission"); }
      return new Response(opened.right.protect(200), {
        headers: { "content-type": RESPONSE_MEDIA_TYPE },
      });
    },
  });
  const client = createHpkeFetch({ endpoint: source, psk: PSK, pskId: PSK_ID });
  try {
    await assert.rejects(client("https://api.example.test/items"), HpkeError);
    assert.deepEqual(calls, ["GET", "POST"]);
    passed = signedKey.useForSeconds * 1000;
    assert.equal((await client("https://api.example.test/items")).status, 200);
    assert.deepEqual(calls, ["GET", "POST", "GET", "POST"]);
  } finally { client.close(); source.close(); server.close(); }
});

test("a key that ends while a slow body arrives gets a new key", async (context) => {
  await initialize();
  let wallNow = Date.now();
  context.mock.method(Date, "now", () => wallNow);
  const server = new Server(signedKey.privateKey, signedKey.publicKey);
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "process");
  const calls = [];
  const client = createDiscoveredFetch({
    endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
    fetch: async (input, init) => {
      const request = new Request(input, init);
      calls.push(request.method);
      if (request.method === "GET") {
        return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
      }
      const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
      return new Response(opened.right.protect(200, [], opened.body), {
        headers: { "content-type": RESPONSE_MEDIA_TYPE },
      });
    },
  });
  const body = new ReadableStream({
    pull(controller) {
      wallNow += signedKey.useForSeconds * 1000;
      controller.enqueue(new Uint8Array([7]));
      controller.close();
    },
  }, { highWaterMark: 0 });
  try {
    // Only a browser waits for the body before it seals.
    Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined });
    const response = await client("https://api.example.test/items", { method: "POST", body, duplex: "half" });
    assert.deepEqual(new Uint8Array(await response.arrayBuffer()), new Uint8Array([7]));
    assert.deepEqual(calls, ["GET", "GET", "POST"]);
  } finally {
    Object.defineProperty(globalThis, "process", descriptor);
    client.close();
    server.close();
  }
});

test("Fetch stops a stream before POST START when its key lease ends", async (context) => {
  await initialize();
  let wallNow = Date.now();
  context.mock.method(Date, "now", () => wallNow);
  const calls = [];
  let startChunks = 0;
  const source = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    fetch: async (input, init) => {
      calls.push(init.method);
      if (init.method === "GET") {
        return new Response(signedKey.record, {
          headers: { "content-type": "application/octet-stream" },
        });
      }
      wallNow += 61_000;
      const reader = init.body.getReader();
      try {
        const first = await reader.read();
        if (!first.done) startChunks += 1;
      } finally { reader.releaseLock(); }
      throw new Error(`protected START reached ${String(input)}`);
    },
  });
  const client = createHpkeFetch({ endpoint: source, psk: PSK, pskId: PSK_ID });
  const body = new ReadableStream({
    start(controller) { controller.enqueue(new TextEncoder().encode("one-use")); controller.close(); },
  });
  try {
    await assert.rejects(client("https://api.example.test/items", { method: "POST", body, duplex: "half" }),
      (error) => error instanceof HpkeError && error.code === "discovery_expired");
    assert.deepEqual(calls, ["GET", "POST"]);
    assert.equal(startChunks, 0);
  } finally { client.close(); source.close(); }
});

test("Fetch cancels a one-use body with the lease error when the key ends at any point before POST", async (context) => {
  await initialize();
  const start = Math.floor(Date.now() / 1000) * 1000;
  let left = 0;
  context.mock.method(Date, "now", () => (left -= 1) < 0 ? start + 61_000 : start);
  const codes = [];
  for (let reads = 1; reads <= 6; reads += 1) {
    const reasons = [];
    const client = createDiscoveredFetch({
      endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
      fetch: async (_input, init) => {
        if (init.method !== "GET") { left = 0; await init.body.getReader().read(); throw new Error("POST START was sent"); }
        left = reads;
        return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
      },
    });
    const body = new ReadableStream({ cancel: (reason) => { reasons.push(reason.code); } });
    try {
      await assert.rejects(client("https://api.example.test/items", { method: "POST", body, duplex: "half" }), (error) => {
        codes.push(error.code);
        // A call that fails before it has a key does not touch the body. Each later error is also the reason.
        assert.deepEqual(reasons, ["discovery_expired", "network_error"].includes(error.code) ? [error.code] : []);
        return true;
      });
    } finally { client.close(); }
  }
  assert.ok(codes.filter((code) => code === "discovery_expired").length >= 2, codes.join());
});

test("Fetch rejects bad key GET before any protected POST", async (context) => {
  await initialize();
  const valid = signedKey.record;
  const codes = {
    status: "discovery_status", network: "discovery_network", signature: "untrusted_key", root: "untrusted_key",
    version: "unsupported_key_record", expired: "expired_key",
  };
  for (const fault of ["status", "type", "coding", "size", "cut", "longer", "signature", "root", "version", "network", "expired"]) {
    const calls = [];
    if (fault === "expired") { context.mock.method(Date, "now", () => signedKey.expiresAt * 1000); }
    const client = createDiscoveredFetch({
      endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
      ...(fault === "root" ? { trustedRoots: [otherRoot] } : {}),
      fetch: async (input, init) => {
        const request = new Request(input, init);
        calls.push(request.method);
        assert.equal(request.method, "GET");
        if (fault === "network") { throw new TypeError("key source unavailable"); }
        const headers = { "content-type": fault === "type" ? "text/plain" : "application/octet-stream" };
        if (fault === "coding") { headers["content-encoding"] = "gzip"; }
        const record = fault === "size" ? new Uint8Array(requireFacts().maxKeyRecordLength + 1)
          : fault === "cut" ? valid.subarray(0, -1)
          : fault === "longer" ? new Uint8Array([...valid, 10])
          : fault === "signature" ? new Uint8Array([...valid.subarray(0, -1), valid.at(-1) ^ 1])
          : fault === "version" ? new Uint8Array([...valid.subarray(0, 4), 2, ...valid.subarray(5)]) : valid;
        return new Response(record, { status: fault === "status" ? 503 : 200, headers });
      },
    });
    try {
      await assert.rejects(client("https://api.example.test/items"), (error) => {
        assert.ok(error instanceof HpkeError);
        assert.equal(error.code, codes[fault] ?? "discovery_response");
        assert.equal(error.statusCode, fault === "status" ? 503 : undefined);
        assert.equal(error.cause?.message, fault === "network" ? "key source unavailable" : undefined);
        return true;
      });
      assert.deepEqual(calls, ["GET"]);
    } finally { client.close(); }
  }
});

test("Fetch key errors settle when body cancellation stays pending", async () => {
  await initialize();
  for (const fault of ["status", "type", "oversize"]) {
    let cancels = 0;
    const body = new ReadableStream({
      start(controller) {
        if (fault === "oversize") controller.enqueue(new Uint8Array(requireFacts().maxKeyRecordLength + 1));
      },
      cancel() {
        cancels += 1;
        return new Promise(() => {});
      },
    });
    const client = createDiscoveredFetch({
      endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
      fetch: async () => new Response(body, {
        status: fault === "status" ? 503 : 200,
        headers: { "content-type": fault === "type" ? "text/plain" : "application/octet-stream" },
      }),
    });
    try {
      await assert.rejects(within(client("https://api.example.test/items"), 5000), (error) => {
        assert.ok(error instanceof HpkeError);
        assert.equal(error.code, fault === "status" ? "discovery_status" : "discovery_response");
        return true;
      });
      assert.equal(cancels, 1);
    } finally { client.close(); }
  }
});

test("Fetch outer error settles when body cancellation stays pending", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let cancels = 0;
  const client = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () => new Response(new ReadableStream({
        cancel() {
          cancels += 1;
          return new Promise(() => {});
        },
      }), { status: 503 }),
    }), psk: PSK, pskId: PSK_ID,
  });
  try {
    await assert.rejects(within(client("https://api.example.test/items"), 5000),
      (error) => error instanceof HpkeError && error.code === "outer_status");
    assert.equal(cancels, 1);
  } finally { client.close(); }
});

test("Fetch checks origin before body read and close blocks a late key GET", async () => {
  await initialize();
  let calls = 0;
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const client = createDiscoveredFetch({
    endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
    fetch: async () => {
      calls += 1;
      await pending;
      return new Response(signedKey.record, {
        status: 200, headers: { "content-type": "application/octet-stream" },
      });
    },
  });
  let bodyReads = 0;
  const body = new ReadableStream({
    pull(controller) { bodyReads += 1; controller.enqueue(new Uint8Array([1])); controller.close(); },
  }, { highWaterMark: 0 });
  try {
    await assert.rejects(
      client("https://other.example.test/items", { method: "POST", body, duplex: "half" }),
      (error) => error instanceof HpkeError && error.code === "invalid_target",
    );
    assert.equal(calls, 0);
    assert.equal(bodyReads, 0);
    const inFlight = client("https://api.example.test/items");
    await Promise.resolve();
    client.close();
    release();
    await assert.rejects(inFlight, (error) => error instanceof HpkeError && error.code === "state_consumed");
    assert.equal(calls, 1);
  } finally { release(); client.close(); }
});

test("Fetch normalizes DNS, IDNA, IPv6, and the default HTTPS port", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const cases = [
    ["https://API.example.test:443", "https://api.example.test/items", "api.example.test"],
    ["https://bücher.example", "https://xn--bcher-kva.example:443/items", "xn--bcher-kva.example"],
    ["https://[2001:0db8::1]", "https://[2001:db8::1]:443/items", "[2001:db8::1]"],
  ];
  try {
    for (const [targetOrigin, input, expectedAuthority] of cases) {
      let calls = 0;
      const client = createHpkeFetch({
        endpoint: new HpkeEndpoint("https://api.example.test/protected", {
          pinnedKey: keys.publicKey,
          fetch: async (outerInput, init) => {
            calls += 1;
            const outer = new Request(outerInput, init);
            const opened = openRequest(server, new Uint8Array(await outer.arrayBuffer()), PSK);
            assert.equal(opened.head.authority, expectedAuthority);
            return new Response(opened.right.protect(204), {
              status: 200,
              headers: { "content-type": RESPONSE_MEDIA_TYPE },
            });
          },
        }),
        targetOrigin,
        psk: PSK,
        pskId: PSK_ID,
      });
      try {
        assert.equal((await client(input)).status, 204);
        const otherPort = new URL(input);
        otherPort.port = "8443";
        await assert.rejects(client(otherPort.href),
          (error) => error instanceof HpkeError && error.code === "invalid_target");
        assert.equal(calls, 1);
      } finally { client.close(); }
    }
  } finally { server.close(); }
});

test("Fetch caller abort during key GET sends no protected POST", async () => {
  await initialize();
  const controller = new AbortController();
  const reason = new Error("caller stopped key GET");
  let entered;
  const started = new Promise((resolve) => { entered = resolve; });
  let release;
  const pendingGet = new Promise((resolve) => { release = resolve; });
  const calls = [];
  const client = createDiscoveredFetch({
    endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
    fetch: async (input, init) => {
      const request = new Request(input, init);
      calls.push(request.method);
      entered();
      await pendingGet;
      return new Response(signedKey.record, {
        status: 200, headers: { "content-type": "application/octet-stream" },
      });
    },
  });
  try {
    const pending = client("https://api.example.test/items", { signal: controller.signal });
    await started;
    controller.abort(reason);
    release();
    await assert.rejects(pending, (error) => error === reason);
    assert.deepEqual(calls, ["GET"]);
  } finally { release(); client.close(); }
});

async function within(promise, milliseconds) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("response read timed out")), milliseconds);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

test("Fetch live body cancel settles when outer cancellation stays pending", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  let cancels = 0;
  const client = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
        const { first: start, writer } = opened.right.begin(200, [{ name: "content-type", value: "text/event-stream" }]);
        writer.close();
        return new Response(new ReadableStream({
          start(controller) { controller.enqueue(start); },
          cancel() {
            cancels += 1;
            return new Promise(() => {});
          },
        }), { status: 200, headers: { "content-type": RESPONSE_MEDIA_TYPE } });
      },
    }), psk: PSK, pskId: PSK_ID,
  });
  try {
    const response = await client("https://api.example.test/events");
    assert.ok(response.body);
    await within(response.body.cancel(), 5000);
    assert.equal(cancels, 1);
  } finally {
    client.close();
    server.close();
  }
});

test("real Fetch yields each checked event before server completion", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const serverEngine = new Server(keys.privateKey, keys.publicKey);
  const first = new TextEncoder().encode(": ready\n\n");
  const second = new TextEncoder().encode("data: two\n\n");
  let releaseSecond;
  const gate = new Promise((resolve) => { releaseSecond = resolve; });
  let releaseEnd;
  const endGate = new Promise((resolve) => { releaseEnd = resolve; });
  let firstSent;
  const firstOnWire = new Promise((resolve) => { firstSent = resolve; });
  let serverFinished = false;
  const httpServer = createServer((request, response) => {
    void (async () => {
      const parts = [];
      for await (const part of request) { parts.push(part); }
      const envelope = Buffer.concat(parts);
      const opened = openRequest(serverEngine, envelope, PSK);
      const headers = [{ name: "content-type", value: "text/event-stream; charset=utf-8" }];
      const { first: head, writer } = opened.right.begin(200, headers);
      try {
        response.writeHead(200, { "content-type": RESPONSE_MEDIA_TYPE, "cache-control": "no-store" });
        response.write(head);
        response.write(writer.sealEvent(first));
        firstSent();
        await gate;
        response.write(writer.sealEvent(second));
        await endGate;
        response.end(writer.finish());
        serverFinished = true;
      } finally {
        writer.close();
      }
    })().catch((error) => response.destroy(error));
  });
  await new Promise((resolve) => httpServer.listen(0, "127.0.0.1", resolve));
  const address = httpServer.address();
  assert.ok(address && typeof address !== "string");
  const relay = `http://127.0.0.1:${address.port}/protected`;
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey, fetch: (_input, init) => fetch(relay, init) }), psk: PSK, pskId: PSK_ID,
  });
  try {
    const response = await hpkeFetch("https://api.example.test/events");
    assert.equal(response.status, 200);
    assert.ok(response.body);
    const reader = response.body.getReader();
    const firstRead = await within(reader.read(), 5000);
    await firstOnWire;
    assert.deepEqual(firstRead.value, first);
    assert.equal(serverFinished, false);
    releaseSecond();
    assert.deepEqual((await within(reader.read(), 5000)).value, second);
    assert.equal(serverFinished, false);
    releaseEnd();
    assert.equal((await within(reader.read(), 5000)).done, true);
  } finally {
    releaseSecond();
    releaseEnd();
    hpkeFetch.close();
    serverEngine.close();
    httpServer.closeAllConnections();
    await new Promise((resolve) => httpServer.close(resolve));
  }
});

test("Fetch gives one checked event before a later bad chunk", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const client = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
        const { first: head, writer } = opened.right.begin(200, [{ name: "content-type", value: "text/event-stream" }]);
        try {
          const first = writer.sealEvent(new TextEncoder().encode(": ready\n\n"));
          const badEnd = writer.finish();
          badEnd[badEnd.length - 1] ^= 1;
          const bytes = new Uint8Array([...head, ...first, ...badEnd]);
          return new Response(new ReadableStream({ start(controller) { controller.enqueue(bytes); controller.close(); } }), {
            status: 200, headers: { "content-type": RESPONSE_MEDIA_TYPE },
          });
        } finally { writer.close(); }
      },
    }), psk: PSK, pskId: PSK_ID,
  });
  try {
    const response = await client("https://api.example.test/events");
    const reader = response.body.getReader();
    assert.deepEqual((await reader.read()).value, new TextEncoder().encode(": ready\n\n"));
    await assert.rejects(reader.read(), (error) => error instanceof HpkeError && error.code === "authentication_failed");
  } finally {
    client.close();
    server.close();
  }
});

test("closing Fetch ends a pending live body read", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  let outerCancelled = false;
  const client = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
        const { first: head, writer } = opened.right.begin(200, [{ name: "content-type", value: "text/event-stream" }]);
        const first = writer.sealEvent(new TextEncoder().encode(": ready\n\n"));
        writer.close();
        return new Response(new ReadableStream({
          start(controller) { controller.enqueue(new Uint8Array([...head, ...first])); },
          cancel() { outerCancelled = true; },
        }), { status: 200, headers: { "content-type": RESPONSE_MEDIA_TYPE } });
      },
    }), psk: PSK, pskId: PSK_ID,
  });
  try {
    const response = await client("https://api.example.test/events");
    const reader = response.body.getReader();
    assert.deepEqual((await reader.read()).value, new TextEncoder().encode(": ready\n\n"));
    const pending = reader.read();
    client.close();
    await assert.rejects(within(pending, 5000), (error) => error instanceof HpkeError && error.code === "state_consumed");
    assert.equal(outerCancelled, true);
  } finally {
    client.close();
    server.close();
  }
});

test("native Fetch adapter authenticates request and response before exposure", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  let observedOuter;

  const transport = async (input, init) => {
    observedOuter = new Request(input, init);
    const envelope = new Uint8Array(await observedOuter.arrayBuffer());
    const opened = openRequest(server, envelope, PSK);
    assert.equal(opened.head.method, "POST");
    assert.equal(opened.head.authority, "api.example.test");
    assert.equal(opened.head.path, "/items?limit=2");
    assert.equal(observedOuter.headers.get("incremental"), "?1");
    assert.equal(init.credentials, "omit");
    assert.equal(opened.head.headers[0].name, "date");
    assert.deepEqual(opened.head.headers.slice(1), [
      { name: "content-type", value: "application/json" },
      { name: "x-trace", value: "public" },
    ]);
    assert.equal(new TextDecoder().decode(opened.body), '{"name":"Ada"}');

    const protectedResponse = opened.right.protect(201, [
      { name: "content-type", value: "application/json" },
      { name: "x-result", value: "authenticated" },
    ], new TextEncoder().encode('{"id":"item-1"}'));
    return new Response(protectedResponse, {
      status: 200,
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };

  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey, fetch: transport }),
    psk: PSK,
    pskId: PSK_ID,
  });
  const response = await hpkeFetch("https://api.example.test/items?limit=2#ignored", {
    method: "POST",
    headers: {
      "accept-encoding": "gzip",
      connection: "X-Hop, keep-alive",
      "content-length": "999",
      "content-type": "application/json",
      expect: "100-continue",
      host: "wrong.example.test",
      "keep-alive": "timeout=5",
      "proxy-authenticate": 'Basic realm="proxy"',
      "proxy-authentication-info": "nextnonce=abc",
      "proxy-authorization": "Basic dGVzdA==",
      "proxy-connection": "keep-alive",
      te: "trailers",
      trailer: "x-trailer",
      "transfer-encoding": "chunked",
      upgrade: "websocket",
      "x-hop": "private",
      "x-trace": "public",
    },
    body: '{"name":"Ada"}',
  });

  assert.equal(observedOuter.method, "POST");
  assert.equal(observedOuter.url, "https://api.example.test/protected");
  assert.equal(observedOuter.headers.get("content-type"), REQUEST_MEDIA_TYPE);
  assert.equal(observedOuter.headers.get("accept"), RESPONSE_MEDIA_TYPE);
  assert.equal(observedOuter.redirect, "error");
  assert.equal(response.status, 201);
  assert.equal(response.headers.get("x-result"), "authenticated");
  assert.equal(await response.text(), '{"id":"item-1"}');

  hpkeFetch.close();
  server.close();
});

test("Fetch uses the runtime transport when no transport is injected", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const originalFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = async (input, init) => {
    calls += 1;
    const outer = new Request(input, init);
    const opened = openRequest(server, new Uint8Array(await outer.arrayBuffer()), PSK);
    assert.equal(opened.head.path, "/default-fetch");
    return new Response(opened.right.protect(204), {
      status: 200,
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };
  try {
    const hpkeFetch = createHpkeFetch({
      endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey }),
      psk: PSK,
      pskId: PSK_ID,
    });
    try {
      const response = await hpkeFetch("https://api.example.test/default-fetch");
      assert.equal(response.status, 204);
      assert.equal(calls, 1);
    } finally {
      hpkeFetch.close();
    }
  } finally {
    globalThis.fetch = originalFetch;
    server.close();
  }
});

test("real Fetch sends checked upload data before its source ends", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const serverEngine = new Server(keys.privateKey, keys.publicKey);
  let releaseSource;
  const sourceGate = new Promise((resolve) => { releaseSource = resolve; });
  let sawData;
  const dataOnWire = new Promise((resolve) => { sawData = resolve; });
  let sourceEnded = false;
  const source = new ReadableStream({
    start(controller) { controller.enqueue(new Uint8Array(64 * 1024).fill(0x41)); },
    async pull(controller) {
      await sourceGate;
      controller.enqueue(new Uint8Array([0x42]));
      controller.close();
      sourceEnded = true;
    },
  });
  const httpServer = createServer((request, response) => {
    void (async () => {
      assert.equal(request.method, "POST");
      assert.equal(request.headers["content-type"], REQUEST_MEDIA_TYPE);
      const start = new StartReader();
      let opened;
      const clearParts = [];
      const keep = (parts) => { for (const part of parts) { clearParts.push(part); sawData(); } };
      for await (const part of request) {
        if (opened !== undefined) {
          keep(opened.reader.feed(part));
          continue;
        }
        const found = start.feed(part);
        if (found !== undefined) {
          opened = serverEngine.authenticate(found.start, PSK).admit({ accepted: true });
          assert.equal(opened.head.path, "/stream");
          keep(opened.reader.feed(found.rest));
        }
      }
      keep(opened.reader.finish());
      assert.deepEqual(Buffer.concat(clearParts), Buffer.concat([
        Buffer.alloc(64 * 1024, 0x41), Buffer.from([0x42]),
      ]));
      response.writeHead(200, { "content-type": RESPONSE_MEDIA_TYPE });
      response.end(opened.right.protect(200, [], new TextEncoder().encode("ok")));
    })().catch((error) => response.destroy(error));
  });
  await new Promise((resolve) => httpServer.listen(0, "127.0.0.1", resolve));
  const address = httpServer.address();
  assert.ok(address && typeof address !== "string");
  const relay = `http://127.0.0.1:${address.port}/protected`;
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey, fetch: (_input, init) => fetch(relay, init) }),
    psk: PSK, pskId: PSK_ID,
  });
  try {
    const pending = hpkeFetch("https://api.example.test/stream", {
      method: "POST", body: source, duplex: "half",
    });
    await within(Promise.race([
      dataOnWire,
      pending.then(() => { throw new Error("Fetch returned before the upload source ended"); }),
    ]), 5000);
    assert.equal(sourceEnded, false);
    releaseSource();
    assert.equal(await (await within(pending, 5000)).text(), "ok");
  } finally {
    releaseSource();
    hpkeFetch.close();
    serverEngine.close();
    httpServer.closeAllConnections();
    await new Promise((resolve) => httpServer.close(resolve));
  }
});

test("Fetch adapter rejects method spellings that Fetch does not normalize", {
  skip: ON_BUN && "Bun makes PATCH of patch",
}, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let transportCalled = false;
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () => {
        transportCalled = true;
        throw new Error("transport must not run");
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });

  await assert.rejects(
    hpkeFetch("https://api.example.test/items", { method: "patch" }),
    (error) => error instanceof HpkeError && error.code === "unsupported_method",
  );
  assert.equal(transportCalled, false);
  hpkeFetch.close();
});

test("Fetch adapter rejects bad outer protected reply headers", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  try {
    for (const { headers, code } of [
      { headers: { "content-type": "application/octet-stream" }, code: "outer_content_type" },
      { headers: { "content-type": RESPONSE_MEDIA_TYPE, "content-encoding": "gzip" }, code: "outer_content_encoding" },
    ]) {
      let postCount = 0;
      const client = createHpkeFetch({
        endpoint: new HpkeEndpoint("https://api.example.test/protected", {
          pinnedKey: keys.publicKey,
          fetch: async (input, init) => {
            postCount += 1;
            const request = new Request(input, init);
            const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
            return new Response(opened.right.protect(200, [], new TextEncoder().encode("ok")), {
              status: 200, headers,
            });
          },
        }),
        psk: PSK, pskId: PSK_ID,
      });
      try {
        await assert.rejects(client("https://api.example.test/items"),
          (error) => error instanceof HpkeError && error.code === code);
        assert.equal(postCount, 1);
      } finally { client.close(); }
    }
  } finally { server.close(); }
});

test("Fetch adapter rejects nonidentity logical content coding", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let transportCalled = false;
  const requestClient = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () => {
        transportCalled = true;
        throw new Error("transport must not run");
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });
  await assert.rejects(
    requestClient("https://api.example.test/items", {
      method: "POST",
      headers: { "content-encoding": "gzip" },
      body: "compressed",
    }),
    (error) => error instanceof HpkeError && error.code === "inner_content_encoding",
  );
  assert.equal(transportCalled, false);
  requestClient.close();
});

test("Fetch facade hides cookie fields without changing low-level responses", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const client = new Client(ServerKey.pinned(keys.publicKey), PSK, PSK_ID);
  const cookieFields = [
    { name: "set-cookie", value: "session=one; Path=/; HttpOnly" },
    { name: "set-cookie", value: "theme=dark; Path=/" },
    { name: "set-cookie2", value: "legacy=one; Version=1" },
  ];

  const { bytes, reader } = client.protect({ method: "GET", authority: "api.example.test", path: "/cookies" });
  const lowLevelReply = openRequest(server, bytes, PSK).right.protect(200, cookieFields);
  assert.deepEqual(readReply(reader, lowLevelReply).headers, cookieFields);
  client.close();

  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const envelope = new Uint8Array(await request.arrayBuffer());
        const opened = openRequest(server, envelope, PSK);
        const protectedResponse = opened.right.protect(200, [...cookieFields, { name: "x-result", value: "visible" }]);
        return new Response(protectedResponse, {
          status: 200,
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });

  const response = await hpkeFetch("https://api.example.test/cookies");
  assert.equal(response.headers.get("set-cookie"), null);
  assert.equal(response.headers.get("set-cookie2"), null);
  assert.equal(response.headers.get("x-result"), "visible");

  hpkeFetch.close();
  server.close();
});

test("each caller-approved Fetch attempt uses a fresh protected envelope", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const envelopes = [];
  let attempt = 0;
  const transport = async (input, init) => {
    const request = new Request(input, init);
    const envelope = new Uint8Array(await request.arrayBuffer());
    envelopes.push(envelope);
    attempt += 1;
    if (attempt === 1) {
      return new Response(null, { status: 503 });
    }
    const opened = openRequest(server, envelope, PSK);
    return new Response(opened.right.protect(204), {
      status: 200,
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey, fetch: transport }),
    psk: PSK,
    pskId: PSK_ID,
  });

  await assert.rejects(
    hpkeFetch("https://api.example.test/health"),
    (error) => error instanceof HpkeError && error.code === "outer_status" && error.statusCode === 503,
  );
  const response = await hpkeFetch("https://api.example.test/health");
  assert.equal(response.status, 204);
  assert.equal(envelopes.length, 2);
  assert.notDeepEqual(envelopes[0], envelopes[1]);

  hpkeFetch.close();
  await assert.rejects(hpkeFetch("https://api.example.test/health"), { name: "HpkeError", code: "state_consumed" });
  server.close();
});

test("Fetch adapter bounds bodies and never exposes a tampered response", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey, { maxBodyLength: 4 });
  const transport = async (input, init) => {
    const request = new Request(input, init);
    const envelope = new Uint8Array(await request.arrayBuffer());
    const opened = openRequest(server, envelope, PSK);
    const protectedResponse = opened.right.protect(200, [], new TextEncoder().encode("pong"));
    protectedResponse[protectedResponse.length - 1] ^= 1;
    return new Response(protectedResponse, {
      status: 200,
      headers: { "content-type": RESPONSE_MEDIA_TYPE },
    });
  };
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: keys.publicKey, fetch: transport }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 4, maxRequestBytes: 4 },
  });

  await assert.rejects(
    hpkeFetch("https://api.example.test/items", { method: "POST", body: "12345" }),
    (error) => error instanceof HpkeError && error.code === "limit_exceeded",
  );
  await assert.rejects(
    hpkeFetch("https://api.example.test/ping", { method: "POST", body: "ping" }),
    (error) => error instanceof HpkeError && error.code === "authentication_failed",
  );

  hpkeFetch.close();
  server.close();
});

test("Fetch limits reject values that an integer conversion could change", async () => {
  await initialize();
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: generateKeyPair(KEY_ID).publicKey });
  // The engine refuses the last value of the first list. The others are no unsigned number for it.
  const bodyLengths = [Number.NaN, Number.POSITIVE_INFINITY, -1, 1.5, 2 ** 32, 64 * 1024 * 1024 + 1];
  const requestBytes = [0, Number.NaN, 1.5];
  for (const limits of [
    ...bodyLengths.map((maxBodyLength) => ({ maxBodyLength })),
    ...requestBytes.map((maxRequestBytes) => ({ maxRequestBytes })),
  ]) {
    assert.throws(
      () => createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID, limits }),
      (error) => error instanceof HpkeError && error.code === "invalid_configuration",
    );
  }
});

test("Browser Fetch sends a body when the browser has no Request.body", {
  skip: ON_BUN && "Bun lets nobody take Request.body away",
}, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        const opened = openRequest(server, init.body, PSK);
        return new Response(opened.right.protect(200, [], opened.body), {
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 16 },
  });
  const process = Object.getOwnPropertyDescriptor(globalThis, "process");
  const NodeRequest = globalThis.Request;
  const body = Object.getOwnPropertyDescriptor(NodeRequest.prototype, "body");
  const stream = (text) => new Blob([text]).stream();
  try {
    Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined });
    delete NodeRequest.prototype.body;
    // Such a browser makes a text of a stream.
    globalThis.Request = class extends NodeRequest {
      constructor(input, init) {
        super(input, init?.body instanceof ReadableStream ? { ...init, body: String(init.body) } : init);
      }
    };
    for (const content of ["hello", stream("hello")]) {
      const reply = await hpkeFetch("https://api.example.test/items", { method: "POST", body: content, duplex: "half" });
      assert.equal(await reply.text(), "hello");
    }
    assert.equal(await (await hpkeFetch("https://api.example.test/items")).text(), "");
    for (const content of ["a".repeat(17), stream("a".repeat(17))]) {
      await assert.rejects(
        hpkeFetch("https://api.example.test/items", { method: "POST", body: content, duplex: "half" }),
        (error) => error instanceof HpkeError && error.code === "request_too_large",
      );
    }
    await assert.rejects(hpkeFetch("https://api.example.test/items", { body: stream("a"), duplex: "half" }), TypeError);
  } finally {
    globalThis.Request = NodeRequest;
    Object.defineProperty(NodeRequest.prototype, "body", body);
    Object.defineProperty(globalThis, "process", process);
    hpkeFetch.close();
    server.close();
  }
});

/** A Request with the body "hello" in two parts. */
function requestInParts() {
  return new Request("https://api.example.test/items", {
    method: "POST",
    body: new ReadableStream({
      start(controller) {
        for (const part of ["hel", "lo"]) { controller.enqueue(new TextEncoder().encode(part)); }
        controller.close();
      },
    }),
    duplex: "half",
  });
}

/** Read the first part of a body, then give the lock back, as other code can do. */
async function readOnePart(body) {
  const reader = body.getReader();
  await reader.read();
  reader.releaseLock();
}

test("Fetch refuses a Request whose body was already read", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const bodies = [];
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        const opened = openRequest(server, new Uint8Array(await new Response(init.body).arrayBuffer()), PSK);
        bodies.push(new TextDecoder().decode(opened.body));
        return new Response(opened.right.protect(503), { headers: { "content-type": RESPONSE_MEDIA_TYPE } });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });
  const process = Object.getOwnPropertyDescriptor(globalThis, "process");
  try {
    for (const browser of [false, true]) {
      if (browser) { Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined }); }
      bodies.length = 0;
      // A retry with the same object fails, and with the clone it works.
      const request = requestInParts();
      const clone = request.clone();
      assert.equal((await hpkeFetch(request)).status, 503);
      await assert.rejects(hpkeFetch(request), TypeError);
      assert.equal((await hpkeFetch(clone)).status, 503);
      const partRead = requestInParts();
      await readOnePart(partRead.body);
      await assert.rejects(hpkeFetch(partRead), TypeError);
      // The server got each whole body, and nothing for a refused call.
      assert.deepEqual(bodies, ["hello", "hello"]);
    }
  } finally {
    Object.defineProperty(globalThis, "process", process);
    hpkeFetch.close();
    server.close();
  }
});

test("Fetch refuses a Request whose body other code reads during the key GET", async () => {
  await initialize();
  const process = Object.getOwnPropertyDescriptor(globalThis, "process");
  for (const browser of [false, true]) {
    const request = requestInParts();
    const calls = [];
    const client = createDiscoveredFetch({
      endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
      fetch: async (_input, init) => {
        calls.push(init.method);
        await readOnePart(request.body);
        return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
      },
    });
    try {
      if (browser) { Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined }); }
      await assert.rejects(client(request), TypeError);
      assert.deepEqual(calls, ["GET"]);
    } finally {
      Object.defineProperty(globalThis, "process", process);
      client.close();
    }
  }
});

test("Fetch refuses a Request whose body other code reads during the GET of a second key", async (context) => {
  await initialize();
  const start = Math.floor(Date.now() / 1000) * 1000;
  let left = 0;
  context.mock.method(Date, "now", () => (left -= 1) < 0 ? start + signedKey.useForSeconds * 1000 : start);
  let secondGets = 0;
  // The first lease ends at a later read of the clock in each round, so the call notices it at another step. Only an end
  // before or during the seal gives a second GET.
  for (let reads = 1; reads <= 6; reads += 1) {
    const request = requestInParts();
    const calls = [];
    const client = createDiscoveredFetch({
      endpoint: "https://api.example.test/protected", psk: PSK, pskId: PSK_ID,
      fetch: async (_input, init) => {
        calls.push(init.method);
        if (init.method !== "GET") { throw new Error("no server"); }
        if (calls.length === 1) {
          left = reads;
        } else {
          secondGets += 1;
          await readOnePart(request.body);
        }
        return new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } });
      },
    });
    left = Number.POSITIVE_INFINITY;
    try {
      await assert.rejects(client(request), (error) => {
        if (calls[1] === "GET") {
          assert.ok(error instanceof TypeError, String(error));
          assert.deepEqual(calls, ["GET", "GET"]);
        }
        return true;
      });
    } finally { client.close(); }
  }
  assert.ok(secondGets > 0);
});

test("Fetch refuses a body stream with a part that is not a Uint8Array", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let posts = 0;
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        if (init.body instanceof ReadableStream) { await new Response(init.body).arrayBuffer(); }
        posts += 1;
        throw new Error("no server");
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });
  const process = Object.getOwnPropertyDescriptor(globalThis, "process");
  try {
    for (const browser of [false, true]) {
      if (browser) { Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined }); }
      for (const part of [new Uint8Array([1, 2]).buffer, "text", new Uint16Array([1])]) {
        const body = new ReadableStream({
          start(controller) {
            controller.enqueue(new Uint8Array([0]));
            controller.enqueue(part);
            controller.close();
          },
        });
        await assert.rejects(
          hpkeFetch("https://api.example.test/items", { method: "POST", body, duplex: "half" }),
          (error) => /Uint8Array/.test(String(error.cause ?? error)),
        );
      }
    }
    assert.equal(posts, 0);
  } finally {
    Object.defineProperty(globalThis, "process", process);
    hpkeFetch.close();
  }
});

test("Browser Fetch refuses a large body when the browser cannot send a stream", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let posts = 0;
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () => {
        posts += 1;
        throw new TypeError("no stream here");
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 16 },
  });
  const process = Object.getOwnPropertyDescriptor(globalThis, "process");
  const NodeRequest = globalThis.Request;
  try {
    Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined });
    // Safari before 27.3 takes a stream in a Request, does not read `duplex`, and then fails in fetch().
    globalThis.Request = class extends NodeRequest {
      constructor(input, { method, headers, signal, body } = {}) {
        super(input, { method, headers, signal, body, duplex: "half" });
      }
    };
    await assert.rejects(
      hpkeFetch("https://api.example.test/items", { method: "POST", body: "a".repeat(17) }),
      (error) => error instanceof HpkeError && error.code === "request_too_large",
    );
    assert.equal(posts, 0);
  } finally {
    globalThis.Request = NodeRequest;
    Object.defineProperty(globalThis, "process", process);
    hpkeFetch.close();
  }
});

test("Fetch names the network error when the transport stops an upload that waits for its source", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const lost = new TypeError("connection lost");
  let asked;
  const sourceAsked = new Promise((resolve) => { asked = resolve; });
  const source = new ReadableStream({ pull: () => { asked(); } }, { highWaterMark: 0 });
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        const reader = init.body.getReader();
        await reader.read();
        // The source gives no part, so this read waits in the adapter.
        void reader.read();
        await sourceAsked;
        await reader.cancel();
        await new Promise((resolve) => setTimeout(resolve, 0));
        throw lost;
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });
  try {
    await assert.rejects(
      hpkeFetch("https://api.example.test/items", { method: "POST", body: source, duplex: "half" }),
      (error) => error instanceof HpkeError && error.code === "network_error" && error.cause === lost,
    );
  } finally { hpkeFetch.close(); }
});

test("Browser Fetch keeps the lock of a large body until the upload has read it", {
  skip: ON_BUN && "Bun does not read duplex, but this browser does",
}, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let index = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (index < 3) { controller.enqueue(new Uint8Array(10).fill(++index)); } else { controller.close(); }
    },
  }, { highWaterMark: 0 });
  // Another reader tries to take the body while the call works.
  const take = (round = 0) => {
    try {
      body.getReader();
    } catch {
      if (round < 20_000) { queueMicrotask(() => take(round + 1)); }
    }
  };
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        for await (const _part of init.body) { /* Read the whole upload. */ }
        return new Response(null, { status: 503 });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 16 },
  });
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "process");
  try {
    // Only a browser reads the body before it seals.
    Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined });
    const pending = hpkeFetch("https://api.example.test/items", { method: "POST", body, duplex: "half" });
    queueMicrotask(take);
    await assert.rejects(pending, (error) => error instanceof HpkeError && error.code === "outer_status");
  } finally {
    Object.defineProperty(globalThis, "process", descriptor);
    hpkeFetch.close();
  }
});

test("Fetch abort cancels a pending outer response body", { timeout: 5000 }, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const controller = new AbortController();
  const reason = new Error("caller aborted");
  let canceled = false;
  let transportReturned;
  const transportDone = new Promise((resolve) => {
    transportReturned = resolve;
  });
  const body = new ReadableStream({
    cancel() {
      canceled = true;
    },
  });
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () => {
        transportReturned();
        return new Response(body, {
          status: 200,
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });

  try {
    const pending = hpkeFetch("https://api.example.test/abort", {
      signal: controller.signal,
    });
    await transportDone;
    setTimeout(() => controller.abort(reason), 0);
    await assert.rejects(pending, (error) => error === reason);
    assert.equal(canceled, true);
  } finally {
    hpkeFetch.close();
  }
});

test("Fetch adapter bounds actual bytes instead of trusting declared length", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const envelope = new Uint8Array(await request.arrayBuffer());
        const opened = openRequest(server, envelope, PSK);
        const large = opened.head.path === "/large";
        const reply = large ? opened.right.protect(200, [], new TextEncoder().encode("ab")) : opened.right.protect(204);
        return new Response(reply, {
          status: 200,
          headers: {
            "content-length": large ? "0" : "99999999",
            "content-type": RESPONSE_MEDIA_TYPE,
          },
        });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 1 },
  });

  const response = await hpkeFetch("https://api.example.test/health");
  assert.equal(response.status, 204);
  await assert.rejects(
    hpkeFetch("https://api.example.test/large"),
    (error) => error instanceof HpkeError && error.code === "limit_exceeded",
  );
  hpkeFetch.close();
  server.close();
});

test("Fetch waits for outer EOF before returning a finite response", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  let reachedEofRead;
  const eofRead = new Promise((resolve) => { reachedEofRead = resolve; });
  let releaseEof;
  const eofGate = new Promise((resolve) => { releaseEof = resolve; });
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const request = new Request(input, init);
        const opened = openRequest(server, new Uint8Array(await request.arrayBuffer()), PSK);
        const envelope = opened.right.protect(200, [], new TextEncoder().encode("complete"));
        return new Response(new ReadableStream({
          start(controller) { controller.enqueue(envelope); },
          async pull(controller) {
            reachedEofRead();
            await eofGate;
            controller.close();
          },
        }, { highWaterMark: 0 }), {
          status: 200,
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        });
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });
  let eofReleased = false;
  let settledBeforeEof = false;
  const pending = hpkeFetch("https://api.example.test/finite");
  void pending.then(
    () => { if (!eofReleased) settledBeforeEof = true; },
    () => { if (!eofReleased) settledBeforeEof = true; },
  );
  try {
    const first = await within(Promise.race([
      eofRead.then(() => "eof_read"),
      pending.then(() => "returned", () => "failed"),
    ]), 5000);
    assert.equal(first, "eof_read");
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(settledBeforeEof, false);
    eofReleased = true;
    releaseEof();
    const response = await within(pending, 5000);
    assert.equal(await response.text(), "complete");
    assert.equal(settledBeforeEof, false);
  } finally {
    releaseEof();
    hpkeFetch.close();
    server.close();
  }
});

test("Fetch adapter rejects a malformed reply and cancels the body", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let canceled = false;
  const body = new ReadableStream({
    pull(controller) {
      controller.enqueue(new Uint8Array(100_000));
    },
    cancel() {
      canceled = true;
    },
  });
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () =>
        new Response(body, {
          status: 200,
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        }),
    }),
    psk: PSK,
    pskId: PSK_ID,
    limits: { maxBodyLength: 1 },
  });

  await assert.rejects(
    hpkeFetch("https://api.example.test/health"),
    (error) => error instanceof HpkeError && error.code === "malformed_envelope",
  );
  assert.equal(canceled, true);
  hpkeFetch.close();
});

test("Fetch adapter coalesces tiny and empty response chunks before authentication", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const expected = new Uint8Array(2048).fill(7);
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (input, init) => {
        const outer = new Request(input, init);
        const envelope = new Uint8Array(await outer.arrayBuffer());
        const opened = openRequest(server, envelope, PSK);
        const protectedResponse = opened.right.protect(200, [], expected);
        let offset = 0;
        let empty = true;
        return new Response(
          new ReadableStream({
            pull(controller) {
              if (offset === protectedResponse.byteLength) {
                controller.close();
              } else if (empty) {
                controller.enqueue(new Uint8Array());
                empty = false;
              } else {
                controller.enqueue(protectedResponse.subarray(offset, offset + 1));
                offset += 1;
                empty = true;
              }
            },
          }),
          { status: 200, headers: { "content-type": RESPONSE_MEDIA_TYPE } },
        );
      },
    }),
    psk: PSK,
    pskId: PSK_ID,
  });

  const response = await hpkeFetch("https://api.example.test/tiny-chunks");
  assert.deepEqual(new Uint8Array(await response.arrayBuffer()), expected);
  hpkeFetch.close();
  server.close();
});

test("Fetch adapter maps response-stream failures to network errors", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(new Uint8Array([1]));
      controller.error(new TypeError("response stream failed"));
    },
  });
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async () =>
        new Response(body, {
          status: 200,
          headers: { "content-type": RESPONSE_MEDIA_TYPE },
        }),
    }),
    psk: PSK,
    pskId: PSK_ID,
  });

  await assert.rejects(
    hpkeFetch("https://api.example.test/items"),
    (error) =>
      error instanceof HpkeError &&
      error.code === "network_error" &&
      error.cause instanceof TypeError,
  );
  hpkeFetch.close();
});

test("an endpoint needs a valid root list before any key GET", async () => {
  await initialize();
  const endpoint = "https://api.example.test/protected";
  const root = signedKey.root;
  for (const options of [undefined, {}, { trustedRoots: [root], pinnedKey: signedKey.publicKey }]) {
    assert.throws(() => new HpkeEndpoint(endpoint, options), /give one of trustedRoots and pinnedKey/);
  }
  for (const options of [{ trustedRoots: [] }, { trustedRoots: root }, { trustedRoots: [undefined] }]) {
    assert.throws(() => new HpkeEndpoint(endpoint, options), /trustedRoots must be a list/);
  }
  const source = new HpkeEndpoint(endpoint, {
    trustedRoots: [root, signedKey.publicKey],
    fetch: async () => assert.fail("a wrong root list must not reach the network"),
  });
  await assert.rejects(source.getKey(new AbortController().signal),
    (error) => error instanceof HpkeError && error.code === "invalid_configuration");
  source.close();
});

test("a pinned endpoint gives its key with no GET, and its lease does not end", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    pinnedKey: keys.publicKey,
    fetch: async () => assert.fail("a pinned key must not send a GET"),
  });
  const lease = await endpoint.getKey(new AbortController().signal);
  assert.equal(lease.serverKey.keyId, KEY_ID);
  assert.equal(lease.valid(), true);
  assert.throws(() => new HpkeEndpoint("https://api.example.test/protected", { pinnedKey: "not a key" }),
    (error) => error instanceof HpkeError && error.code === "invalid_configuration");
  endpoint.close();
  await assert.rejects(endpoint.getKey(new AbortController().signal),
    (error) => error instanceof HpkeError && error.code === "state_consumed");
});

test("a closed endpoint stops the calls of its clients, for a pinned key too", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  for (const options of [{ pinnedKey: keys.publicKey }, { trustedRoots: [signedKey.root] }]) {
    const calls = [];
    const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
      ...options,
      fetch: async (_input, init) => {
        calls.push(init?.method ?? "GET");
        throw new Error("no outer call is expected");
      },
    });
    const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
    endpoint.close();
    await assert.rejects(hpkeFetch("https://api.example.test/health"),
      (error) => error instanceof HpkeError && error.code === "state_consumed");
    assert.deepEqual(calls, []);
    hpkeFetch.close();
  }
});

test("a bad app field gives invalid_configuration for each key source, with no POST", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  for (const options of [{ pinnedKey: keys.publicKey }, { trustedRoots: [signedKey.root] }]) {
    const methods = [];
    const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
      ...options,
      fetch: async (input, init) => {
        methods.push(new Request(input, init).method);
        return new Response(signedKey.record, { status: 200, headers: { "content-type": "application/octet-stream" } });
      },
    });
    const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
    try {
      await assert.rejects(hpkeFetch("https://api.example.test/a%2Fb"),
        (error) => error instanceof HpkeError && error.code === "invalid_configuration");
      assert.deepEqual(methods, options.pinnedKey === undefined ? ["GET"] : []);
    } finally {
      hpkeFetch.close();
      endpoint.close();
    }
  }
});

test("closing Fetch aborts a POST that waits for the server", { timeout: 5000 }, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  let posted;
  const reached = new Promise((resolve) => { posted = resolve; });
  let abortedWith;
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    pinnedKey: keys.publicKey,
    fetch: (_input, init) => new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => { abortedWith = init.signal.reason; reject(init.signal.reason); });
      posted();
    }),
  });
  const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
  try {
    const call = hpkeFetch("https://api.example.test/items", { method: "POST", body: "small" });
    await reached;
    hpkeFetch.close();
    await assert.rejects(call, (error) => error instanceof HpkeError && error.code === "state_consumed");
    assert.equal(abortedWith?.code, "state_consumed");
  } finally {
    hpkeFetch.close();
    endpoint.close();
  }
});

test("a key GET that passes its time limit rejects with a TimeoutError", { timeout: 5000 }, async () => {
  await initialize();
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    getTimeoutMs: 20,
    fetch: (_input, init) => new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => reject(new TypeError("fetch failed")));
    }),
  });
  try {
    await assert.rejects(endpoint.getKey(new AbortController().signal),
      (error) => error instanceof DOMException && error.name === "TimeoutError" && !(error instanceof HpkeError));
  } finally {
    endpoint.close();
  }
});

test("a key GET time limit outside 1 to 2^31 - 1 ms is a RangeError", () => {
  for (const getTimeoutMs of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, 2_147_483_648]) {
    assert.throws(() => new HpkeEndpoint("https://api.example.test/protected", {
      trustedRoots: [signedKey.root], getTimeoutMs, fetch: async () => new Response(),
    }), RangeError, String(getTimeoutMs));
  }
  new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root], getTimeoutMs: 2_147_483_647, fetch: async () => new Response(),
  }).close();
});

test("a key stops at its end date inside its lease", async (context) => {
  await initialize();
  const end = signedKey.expiresAt;
  const start = (end - 10) * 1000;
  let now = start;
  context.mock.method(Date, "now", () => now);
  const source = new HpkeEndpoint("https://api.example.test/protected", {
    trustedRoots: [signedKey.root],
    fetch: async () => new Response(signedKey.record, { headers: { "content-type": "application/octet-stream" } }),
  });
  try {
    const lease = await source.getKey(new AbortController().signal);
    now = end * 1000 - 1;
    assert.equal(lease.valid(), true);
    now = end * 1000;
    assert.equal(lease.valid(), false);
    now = start;
    assert.equal(lease.valid(), false);
    now = end * 1000;
    await assert.rejects(source.getKey(new AbortController().signal),
      (error) => error instanceof HpkeError && error.code === "expired_key");
  } finally { source.close(); }
});

test("Browser Fetch buffers a body of one part and of many parts to the same bytes", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const body = new Uint8Array(randomBytes(100 * 1024));
  const received = [];
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        // A byte envelope, so the adapter sent the body in one POST and not as a stream.
        const opened = openRequest(server, new Uint8Array(init.body), PSK);
        received.push(opened.body);
        return new Response(opened.right.protect(204), { headers: { "content-type": RESPONSE_MEDIA_TYPE } });
      },
    }),
    psk: PSK, pskId: PSK_ID,
  });
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "process");
  try {
    Object.defineProperty(globalThis, "process", { configurable: true, get: () => undefined });
    for (const size of [body.byteLength, 1000]) {
      let offset = 0;
      let last;
      const stream = new ReadableStream({
        async pull(controller) {
          if (offset < body.byteLength) {
            last = body.slice(offset, offset + size);
            controller.enqueue(last);
            offset += size;
            return;
          }
          // The caller changes its last part after the adapter read it, so the adapter must keep a copy.
          await new Promise((resolve) => { setTimeout(resolve, 0); });
          last.fill(0);
          controller.close();
        },
      });
      const response = await hpkeFetch("https://api.example.test/items", { method: "POST", body: stream, duplex: "half" });
      assert.equal(response.status, 204);
    }
    // Digests, because assert takes minutes to show the difference of two large arrays.
    const digest = (bytes) => createHash("sha256").update(bytes).digest("hex");
    assert.deepEqual(received.map(digest), [digest(body), digest(body)]);
  } finally {
    Object.defineProperty(globalThis, "process", descriptor);
    hpkeFetch.close();
    server.close();
  }
});

test("Fetch reads small and large events from one outer part", async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const events = [10, 10 * 1024, 100 * 1024, 10].map((size) => new TextEncoder().encode(`data:${"x".repeat(size)}\n\n`));
  const finite = new Uint8Array(randomBytes(200 * 1024));
  const hpkeFetch = createHpkeFetch({
    endpoint: new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey,
      fetch: async (_input, init) => {
        const opened = openRequest(server, new Uint8Array(init.body), PSK);
        if (opened.head.path === "/finite") {
          return new Response(opened.right.protect(200, [], finite), { headers: { "content-type": RESPONSE_MEDIA_TYPE } });
        }
        const { first, writer } = opened.right.begin(200, [{ name: "content-type", value: "text/event-stream" }]);
        const wire = Buffer.concat([first, ...events.map((event) => writer.sealEvent(event)), writer.finish()]);
        return new Response(wire, { headers: { "content-type": RESPONSE_MEDIA_TYPE } });
      },
    }),
    psk: PSK, pskId: PSK_ID, limits: { maxBodyLength: 256 * 1024 },
  });
  try {
    assert.deepEqual(new Uint8Array(await (await hpkeFetch("https://api.example.test/finite")).arrayBuffer()), finite);
    const parts = [];
    for await (const part of (await hpkeFetch("https://api.example.test/events")).body) { parts.push(part); }
    assert.ok(Buffer.concat(parts).equals(Buffer.concat(events)));
  } finally {
    hpkeFetch.close();
    server.close();
  }
});

test("a refusal before the end of an upload reaches the app and stops the source", { timeout: 20_000 }, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const serverEngine = new Server(keys.privateKey, keys.publicKey);
  const replies = {
    409: (authenticated) => {
      try { authenticated.admit({ accepted: false }); } catch (error) { return error.reply; }
      return assert.fail("the engine admitted a replay");
    },
    421: (authenticated) => authenticated.admit({ accepted: true }).right.protect(421),
    503: (authenticated) => authenticated.refuse(503),
  };
  for (const [status, reply] of Object.entries(replies)) {
    let stopped;
    const sourceStopped = new Promise((resolve) => { stopped = resolve; });
    // This source never ends.
    const source = new ReadableStream({
      start(controller) { controller.enqueue(new Uint8Array(1024)); },
      cancel() { stopped(true); },
    });
    const httpServer = createServer((request, response) => {
      const reader = new StartReader();
      let answered = false;
      request.on("data", (part) => {
        if (answered) { return; }
        try {
          const found = reader.feed(part);
          if (found === undefined) { return; }
          answered = true;
          response.writeHead(200, { "content-type": RESPONSE_MEDIA_TYPE });
          response.end(reply(serverEngine.authenticate(found.start, PSK)));
        } catch (error) { response.destroy(error); }
      });
    });
    await new Promise((resolve) => httpServer.listen(0, "127.0.0.1", resolve));
    const relay = `http://127.0.0.1:${httpServer.address().port}/protected`;
    const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
      pinnedKey: keys.publicKey, fetch: (_input, init) => fetch(relay, init),
    });
    const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
    try {
      const call = hpkeFetch("https://api.example.test/upload", { method: "POST", body: source, duplex: "half" });
      assert.equal((await within(call, 5000)).status, Number(status));
      assert.equal(await within(sourceStopped, 5000), true);
    } finally {
      hpkeFetch.close();
      endpoint.close();
      httpServer.closeAllConnections();
      await new Promise((resolve) => httpServer.close(resolve));
    }
  }
  serverEngine.close();
});

test("an abort during an upload rejects with its reason and stops the source", { timeout: 5000 }, async () => {
  await initialize();
  const keys = generateKeyPair(KEY_ID);
  const controller = new AbortController();
  const reason = new Error("caller stopped the upload");
  let stoppedWith;
  const source = new ReadableStream({
    start(stream) { stream.enqueue(new Uint8Array(1024)); },
    cancel(error) { stoppedWith = error; },
  });
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    pinnedKey: keys.publicKey,
    fetch: async (_input, init) => {
      const reader = init.body.getReader();
      // The head, then the one part of the source.
      await reader.read();
      await reader.read();
      controller.abort(reason);
      await reader.read();
      return assert.fail("the upload went on after the abort");
    },
  });
  const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
  try {
    const call = hpkeFetch("https://api.example.test/upload", {
      method: "POST", body: source, duplex: "half", signal: controller.signal,
    });
    await assert.rejects(call, (error) => error === reason);
    assert.equal(stoppedWith, reason);
  } finally {
    hpkeFetch.close();
    endpoint.close();
  }
});

/**
 * Make a Fetch function with a server in memory. `reply` gets the right to reply, and gives the outer body.
 * `outer.signal` is the signal that the transport got with the last call.
 */
function fetchInMemory(reply) {
  const keys = generateKeyPair(KEY_ID);
  const server = new Server(keys.privateKey, keys.publicKey);
  const outer = {};
  const endpoint = new HpkeEndpoint("https://api.example.test/protected", {
    pinnedKey: keys.publicKey,
    fetch: async (_input, init) => {
      outer.signal = init.signal;
      const { right } = openRequest(server, new Uint8Array(await new Response(init.body).arrayBuffer()), PSK);
      return new Response(reply(right), { headers: { "content-type": RESPONSE_MEDIA_TYPE } });
    },
  });
  const hpkeFetch = createHpkeFetch({ endpoint, psk: PSK, pskId: PSK_ID });
  const close = () => { hpkeFetch.close(); endpoint.close(); server.close(); };
  return { hpkeFetch, outer, close };
}

/** Give an SSE reply with one event. With `end`, the reply then ends. Without it, no more bytes come. */
function liveReply(right, { end }) {
  const { first, writer } = right.begin(200, [{ name: "content-type", value: "text/event-stream" }]);
  const parts = [first, writer.sealEvent(new TextEncoder().encode("data: 1\n\n"))];
  return new ReadableStream({
    start(stream) {
      for (const part of end ? [...parts, writer.finish()] : parts) { stream.enqueue(part); }
      if (end) { stream.close(); }
    },
  });
}

test("Fetch works in a browser without AbortSignal.any", { timeout: 5000 }, async () => {
  await initialize();
  // Chrome before 116, Firefox before 124, and Safari before 17.4 do not have it.
  const descriptor = Object.getOwnPropertyDescriptor(AbortSignal, "any");
  delete AbortSignal.any;
  try {
    const finite = fetchInMemory((right) => right.protect(200, [], new Uint8Array([7])));
    const reply = await finite.hpkeFetch("https://api.example.test/items", { method: "POST", body: "small" });
    assert.deepEqual(new Uint8Array(await reply.arrayBuffer()), new Uint8Array([7]));
    const reason = new Error("caller stopped the call");
    await assert.rejects(finite.hpkeFetch("https://api.example.test/items", { signal: AbortSignal.abort(reason) }),
      (error) => error === reason);
    finite.close();

    // The caller and close() each stop a live reply, with their own reason.
    for (const byCaller of [true, false]) {
      const { hpkeFetch, close } = fetchInMemory((right) => liveReply(right, { end: false }));
      const controller = new AbortController();
      const live = await hpkeFetch("https://api.example.test/live", { signal: controller.signal });
      const reader = live.body.getReader();
      assert.equal(new TextDecoder().decode((await reader.read()).value), "data: 1\n\n");
      const next = reader.read();
      if (byCaller) { controller.abort(reason); } else { hpkeFetch.close(); }
      await assert.rejects(next, (error) => (byCaller ? error === reason : error.code === "state_consumed"));
      close();
    }
  } finally {
    Object.defineProperty(AbortSignal, "any", descriptor);
  }
});

test("a call that ended no longer follows the signal of the caller or close()", { timeout: 5000 }, async () => {
  // A client can live for days. A call that still follows its signals after its end stays in memory for that time.
  // The signal that the transport got shows this from outside.
  await initialize();
  const cases = {
    "finite reply": { reply: (right) => right.protect(200), end: (response) => response.arrayBuffer() },
    "live reply to its end": { reply: (right) => liveReply(right, { end: true }), end: (response) => response.text() },
    "live reply that the app cancels": {
      reply: (right) => liveReply(right, { end: false }), end: (response) => response.body.cancel(),
    },
    "transport error": { reply: () => { throw new TypeError("no network"); }, code: "network_error" },
    "wrong reply": { reply: () => new Uint8Array([1]), code: "malformed_envelope" },
  };
  for (const [name, { reply, end, code }] of Object.entries(cases)) {
    for (const byCaller of [true, false]) {
      const { hpkeFetch, outer, close } = fetchInMemory(reply);
      const controller = new AbortController();
      const call = hpkeFetch("https://api.example.test/items", { signal: controller.signal });
      if (code === undefined) { await end(await call); } else { await assert.rejects(call, { code }); }
      if (byCaller) { controller.abort(); } else { hpkeFetch.close(); }
      assert.equal(outer.signal.aborted, false, name);
      close();
    }
  }
});
