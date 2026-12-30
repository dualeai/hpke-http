import { HpkeError, installNative } from "./index.js";

export * from "./api.js";

let initialization: Promise<void> | undefined;

/**
 * Load and verify the native add-on of this system exactly once.
 *
 * Wait for this promise before you use other functions of this package. It
 * rejects with `HpkeError` (`initialization_failed`) if the add-on does not load or does not
 * match this package. Node.js keeps a failed import, so correct the cause and
 * start the process again.
 */
export function initialize(): Promise<void> {
  initialization ??= initializeOnce().catch((error: unknown) => {
    initialization = undefined;
    if (error instanceof HpkeError && error.code === "initialization_failed") {
      throw error;
    }
    throw new HpkeError(
      "initialization_failed",
      `could not initialize the hpke-http Node add-on: ${String(error)}`,
    );
  });
  return initialization;
}

async function initializeOnce(): Promise<void> {
  installNative(await import("../_native/index.js"));
}
