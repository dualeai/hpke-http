import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const typescriptRoot = fileURLToPath(new URL("..", import.meta.url));
const repositoryRoot = fileURLToPath(new URL("../..", import.meta.url));
const wasmInput = fileURLToPath(
  new URL("../../target/wasm32-unknown-unknown/wasm/hpke_http_wasm.wasm", import.meta.url),
);
const browserOutput = fileURLToPath(new URL("../_wasm/browser", import.meta.url));

run(
  "cargo",
  ["build", "--locked", "--profile", "wasm", "--target", "wasm32-unknown-unknown", "-p", "hpke-http-wasm"],
  repositoryRoot,
);

run(
  "wasm-bindgen",
  ["--target", "web", "--out-dir", browserOutput, "--out-name", "hpke_http_wasm", "--remove-name-section", wasmInput],
  typescriptRoot,
);

function run(command, arguments_, cwd) {
  const result = spawnSync(command, arguments_, { cwd, stdio: "inherit" });
  if (result.error !== undefined) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`${command} failed with status ${String(result.status)}`);
  }
}
