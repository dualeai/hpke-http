import { HpkeError, installNative } from "./index.js";

export * from "./api.js";

/** Explicit browser WASM input accepted by `initialize`. */
// TODO: A project without the DOM lib gets type errors from this type in browser.d.ts. It is InitInput of the
// wasm-bindgen glue: only the DOM and WebWorker libs declare RequestInfo, BufferSource, and WebAssembly. Write
// `string | Request` and `ArrayBuffer | ArrayBufferView`; WebAssembly.Module still needs one of these libs.
// Source: https://github.com/microsoft/TypeScript-DOM-lib-generator/blob/main/baselines/dom.generated.d.ts
export type BrowserWasmInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

let initialization: Promise<void> | undefined;

/**
 * Load and verify the browser ESM WASM module exactly once.
 *
 * The first call selects the WASM input. Later calls share its result. After
 * a failed call, a new call can try again. The loader imports its JS glue only
 * when called, before it uses the input. A site CSP must allow that module,
 * any WASM fetch, and WASM instantiation (`'wasm-unsafe-eval'` in `script-src`).
 * The runtime must provide WebAssembly, Fetch, Web Crypto, and Web Streams.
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
