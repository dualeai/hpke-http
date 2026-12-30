import { spawn } from "node:child_process";
import { createHash, generateKeyPairSync } from "node:crypto";
import { once } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer as createHttpServer } from "node:http";
import { createServer } from "node:https";
import { tmpdir } from "node:os";
import { extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { chromeArguments, findChrome, stop, withTimeout } from "../test/chrome.mjs";

const packageRoot = resolve(fileURLToPath(new URL("../", import.meta.url)));
const repositoryRoot = resolve(packageRoot, "..");
const chrome = await findChrome();
let resolveBrowserResult = () => {};
let pendingRelay;
const browserResult = new Promise((resolveResult) => {
  resolveBrowserResult = resolveResult;
});
const profile = await mkdtemp(join(tmpdir(), "hpke-http-browser-"));
// Chrome and the ASGI host start at the same time. Thus this script makes the TLS key and its pin,
// and the host signs a certificate for this key.
const tlsKey = generateKeyPairSync("ec", { namedCurve: "prime256v1" });
const privateKey = tlsKey.privateKey.export({ type: "pkcs8", format: "pem" });
const publicKey = tlsKey.publicKey.export({ type: "spki", format: "der" });
const certificatePin = createHash("sha256").update(publicKey).digest("base64");
await writeFile(join(profile, "key.pem"), privateKey);
// Chrome first opens this plain HTTP address. The answer waits until the test page is ready, then sends Chrome to it.
const testPage = Promise.withResolvers();
const start = createHttpServer((_request, response) => {
  void testPage.promise.then((url) => response.writeHead(302, { location: url }).end());
});
const startPort = await listen(start);
let execution;
let discovery;
let server;
try {
  const hostStart = startDiscoveryHost(profile);
  execution = run(chrome, chromeArguments(
    profile, `http://127.0.0.1:${startPort}/`, `--ignore-certificate-errors-spki-list=${certificatePin}`,
  ));
  discovery = await hostStart;
  server = createServer({ cert: await readFile(discovery.cert), key: privateKey }, (request, response) => {
    void serve(request, response).catch((error) => {
      if (response.headersSent) {
        response.destroy(error);
      } else {
        response.writeHead(500, { "content-type": "text/plain; charset=utf-8" });
        response.end(String(error));
      }
    });
  });
  const port = await listen(server);
  testPage.resolve(`https://127.0.0.1:${port}/test/browser-smoke.html?discovery_endpoint=${encodeURIComponent(discovery.endpoint)}&discovery_root=${encodeURIComponent(discovery.root)}`);
  const outcome = await withTimeout(
    Promise.race([
      browserResult.then((result) => ({ kind: "browser", result })),
      execution.completion.then((result) => ({ kind: "process", result })),
    ]),
    30_000,
    "browser smoke test timed out",
  );
  if (outcome.kind === "process") {
    throw new Error(
      [
        `browser exited before reporting a result (code ${outcome.result.code}, signal ${outcome.result.signal})`,
        outcome.result.error?.stack ?? "",
        outcome.result.stdout,
        outcome.result.stderr,
      ].join("\n"),
    );
  }
  if (outcome.result.status !== "pass") {
    throw new Error(`browser smoke test failed: ${outcome.result.detail}`);
  }
} finally {
  // Stop Chrome and the host at the same time.
  await Promise.all([
    execution === undefined ? undefined : stop(execution),
    discovery === undefined ? undefined : stop(discovery.execution),
  ]);
  server?.close();
  start.close();
  // A Chrome helper can write to the profile for a short time after Chrome exits.
  await rm(profile, { recursive: true, force: true, maxRetries: 5 });
}

async function listen(httpServer) {
  await once(httpServer.listen(0, "127.0.0.1"), "listening");
  return httpServer.address().port;
}

async function serve(request, response) {
  const requestUrl = new URL(request.url ?? "/", "https://127.0.0.1");
  const pathname = decodeURIComponent(requestUrl.pathname);
  if (pathname === "/relay") {
    if (request.method === "PUT") {
      if (pendingRelay === undefined) {
        response.writeHead(409).end();
        return;
      }
      const held = pendingRelay;
      if (held.middle === undefined) {
        pendingRelay = undefined;
        held.response.end(held.last);
      } else {
        held.response.write(held.middle);
        held.middle = undefined;
      }
      response.writeHead(204).end();
      return;
    }
    if (request.method !== "POST" || pendingRelay !== undefined) {
      response.writeHead(409).end();
      return;
    }
    let body = "";
    for await (const part of request) {
      body += part;
      if (body.length > 65_536) { throw new Error("browser relay input exceeds 64 KiB"); }
    }
    const parts = JSON.parse(body);
    if (!Array.isArray(parts.first) || !Array.isArray(parts.last) ||
        (parts.middle !== undefined && !Array.isArray(parts.middle))) {
      throw new Error("browser relay needs byte arrays");
    }
    const first = Buffer.from(parts.first);
    const middle = parts.middle === undefined ? undefined : Buffer.from(parts.middle);
    const last = Buffer.from(parts.last);
    response.writeHead(200, { "content-type": "message/vnd.dualeai.hpke-http-res", "cache-control": "no-store" });
    response.write(first);
    pendingRelay = { response, middle, last };
    response.once("close", () => {
      if (pendingRelay?.response === response) { pendingRelay = undefined; }
    });
    return;
  }
  if (pathname === "/result") {
    if (request.method !== "POST") {
      response.writeHead(405).end();
      return;
    }
    request.setEncoding("utf8");
    let detail = "";
    for await (const chunk of request) {
      detail += chunk;
      if (detail.length > 65_536) {
        throw new Error("browser result exceeds 64 KiB");
      }
    }
    response.writeHead(204).end();
    resolveBrowserResult({ status: requestUrl.searchParams.get("status"), detail });
    return;
  }
  const allowed =
    pathname === "/test/browser-smoke.html" ||
    pathname === "/test/whole-request.mjs" ||
    pathname.startsWith("/dist/") ||
    pathname.startsWith("/_wasm/browser/");
  const path = pathname === "/vectors/key-discovery-v4.json"
    ? join(repositoryRoot, "rust/hpke-http/tests", pathname)
    : resolve(packageRoot, `.${pathname}`);
  if (!path.startsWith(`${repositoryRoot}${sep}rust${sep}`) && (!allowed || !path.startsWith(`${packageRoot}${sep}`))) {
    response.writeHead(404).end();
    return;
  }
  let body;
  try {
    body = await readFile(path);
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      response.writeHead(404).end();
      return;
    }
    throw error;
  }
  const contentType = new Map([
    [".html", "text/html; charset=utf-8"],
    [".js", "text/javascript; charset=utf-8"],
    [".mjs", "text/javascript; charset=utf-8"],
    [".json", "application/json"],
    [".wasm", "application/wasm"],
  ]).get(extname(path));
  response.writeHead(200, {
    "cache-control": "no-store",
    "content-length": body.byteLength,
    "content-type": contentType ?? "application/octet-stream",
  });
  response.end(body);
}

async function startDiscoveryHost(directory) {
  let pending = "";
  let resolveReady;
  const ready = new Promise((resolveResult) => { resolveReady = resolveResult; });
  const execution = run(
    "uv",
    [
      "run", "--project", join(repositoryRoot, "python"), "--frozen", "--all-extras",
      "python", join(repositoryRoot, "python/tests/browser_discovery_host.py"), directory,
    ],
    {
      cwd: repositoryRoot,
      onStdout(chunk) {
        pending += chunk;
        while (pending.includes("\n")) {
          const index = pending.indexOf("\n");
          const line = pending.slice(0, index);
          pending = pending.slice(index + 1);
          try {
            const info = JSON.parse(line);
            if (typeof info.endpoint === "string" && typeof info.cert === "string" && typeof info.root === "string") {
              resolveReady(info);
            }
          } catch { /* Wait for the host's JSON line. */ }
        }
      },
    },
  );
  try {
    const info = await withTimeout(
      Promise.race([
        ready,
        execution.completion.then((result) => {
          throw new Error(`ASGI discovery host exited early: ${result.stderr}\n${result.stdout}`);
        }),
      ]),
      15_000,
      "ASGI discovery host did not start",
    );
    return { ...info, execution };
  } catch (error) {
    await stop(execution);
    throw error;
  }
}

function run(command, args, options = {}) {
  const child = spawn(command, args, { cwd: options.cwd, stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  child.stdout.on("data", (chunk) => {
    stdout += chunk;
    options.onStdout?.(chunk);
  });
  child.stderr.on("data", (chunk) => {
    stderr += chunk;
  });
  const completion = new Promise((resolveRun) => {
    child.once("error", (error) => {
      resolveRun({ code: null, signal: null, error, stdout, stderr });
    });
    child.once("close", (code, signal) => {
      resolveRun({ code, signal, error: undefined, stdout, stderr });
    });
  });
  return { child, completion };
}
