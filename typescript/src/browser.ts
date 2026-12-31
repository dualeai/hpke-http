import { HpkeError, installNative } from "./index.js";

export * from "./api.js";

/** Explicit browser WASM input accepted by `initialize`. */
// This is InitInput of the wasm-bindgen glue, without the names RequestInfo and BufferSource: only the DOM and WebWorker
// libs declare them. WebAssembly.Module has no other name: with only the types of Node.js, it is still an error.
// test/types/consumer.ts checks this. If wasm-bindgen adds an input, add it here too.
// Source: https://github.com/microsoft/TypeScript-DOM-lib-generator/blob/main/baselines/dom.generated.d.ts
export type BrowserWasmInput =
  | string
  | URL
  | Request
  | Response
  | ArrayBuffer
  | ArrayBufferView
  | WebAssembly.Module;

let initialization: Promise<void> | undefined;

/**
 * Load and check the WebAssembly module of this package.
 *
 * The first call selects the WASM input. Later calls share its result. After
 * a failed call, a new call can try again. The call first imports a JavaScript
 * module of this package. A site CSP must allow that module, any WASM fetch,
 * and WASM instantiation (`'wasm-unsafe-eval'` in `script-src`).
 * What the browser must have: https://github.com/dualeai/hpke-http/blob/main/typescript/README.md#runtime-support
 */
export function initialize(input?: BrowserWasmInput): Promise<void> {
  initialization ??= initializeOnce(input).catch((error: unknown) => {
    initialization = undefined;
    if (error instanceof HpkeError && error.code === "initialization_failed") {
      throw error;
    }
    throw new HpkeError(
      "initialization_failed",
      `could not load the WebAssembly module of hpke-http; check its JavaScript module, the WASM asset URL, and the CSP: ${String(error)}`,
    );
  });
  return initialization;
}

async function initializeOnce(input?: BrowserWasmInput): Promise<void> {
  // @ts-ignore The CI jobs of the Node add-on do not build the WASM files.
  const bindings = await import("../_wasm/browser/hpke_http_wasm.js");
  if (input === undefined) {
    await bindings.default();
  } else {
    await bindings.default({ module_or_path: input });
  }
  installNative(bindings);
}
