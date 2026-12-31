// A TypeScript project that uses the package with no DOM lib. `npm run test:types` compiles it against `dist`, with
// skipLibCheck off, so a type name that only the DOM lib declares is an error here. The build itself cannot see such a
// name, because it needs the DOM lib. Nothing runs this file.

import { HpkeEndpoint, createHpkeFetch, createHpkeWebSocket } from "@dualeai/hpke-http/node";
import type { FetchTransport } from "@dualeai/hpke-http/node";
import type { BrowserWasmInput } from "@dualeai/hpke-http/browser";

declare global {
  // The types of Bun add this function to `fetch`. A Fetch function of the app does not have it.
  namespace fetch { function preconnect(url: string): void; }
  // The one name that `/browser` needs and the types of Node.js do not have.
  namespace WebAssembly { interface Module { readonly brand: unique symbol } }
}

const own: FetchTransport = async (url, init) => await fetch(url, init);
const endpoint = new HpkeEndpoint("https://api.example.test/protected", { trustedRoots: ["root"], fetch: own });
new HpkeEndpoint("https://api.example.test/protected", { trustedRoots: ["root"], fetch });

const configuration = { endpoint, psk: new Uint8Array(48), pskId: new Uint8Array(4) };
const hpkeFetch = createHpkeFetch(configuration);
for (const input of ["https://api.example.test/", new URL("https://api.example.test/"), new Request("https://api.example.test/")]) {
  await hpkeFetch(input, { method: "POST", body: "text" });
}
// @ts-expect-error A name that no lib declares becomes `any`, and then this compiles.
await hpkeFetch(123);

const HpkeWebSocket = createHpkeWebSocket(configuration);
for (const headers of [{ name: "value" }, [["name", "value"]] as [string, string][], new Headers()]) {
  new HpkeWebSocket("wss://api.example.test/", { headers });
}
// @ts-expect-error As above.
new HpkeWebSocket("wss://api.example.test/", { headers: 5 });

export const inputs: BrowserWasmInput[] = ["module.wasm", new URL("https://example.test/"), new Response(), new Uint8Array(), new ArrayBuffer()];
// @ts-expect-error As above.
export const wrong: BrowserWasmInput = 5;
