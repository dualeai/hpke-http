/** Find, start, and stop Chrome for the two browser tests. */
import { constants } from "node:fs";
import { access } from "node:fs/promises";
import { delimiter, join } from "node:path";

export async function findChrome() {
  const candidates = [
    process.env.CHROME_BIN,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    process.env.PROGRAMFILES &&
      join(process.env.PROGRAMFILES, "Google/Chrome/Application/chrome.exe"),
    process.env["PROGRAMFILES(X86)"] &&
      join(process.env["PROGRAMFILES(X86)"], "Google/Chrome/Application/chrome.exe"),
  ].filter(Boolean);
  for (const directory of (process.env.PATH ?? "").split(delimiter)) {
    if (directory) {
      candidates.push(
        ...["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"].map(
          (name) => join(directory, name),
        ),
      );
    }
  }
  for (const candidate of candidates) {
    try {
      await access(candidate, constants.X_OK);
      return candidate;
    } catch {
      // Continue to the next conventional installation path.
    }
  }
  throw new Error(
    "Chrome or Chromium is required for the browser smoke test; set CHROME_BIN explicitly",
  );
}

export function chromeArguments(profile, url, ...extra) {
  const args = [
    "--headless=new",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--no-default-browser-check",
    "--no-first-run",
    ...extra,
    `--user-data-dir=${profile}`,
    url,
  ];
  if (typeof process.getuid === "function" && process.getuid() === 0) {
    args.unshift("--no-sandbox");
  }
  return args;
}

export async function stop(execution) {
  if (execution.child.exitCode !== null || execution.child.signalCode !== null) {
    return;
  }
  execution.child.kill("SIGTERM");
  try {
    await withTimeout(execution.completion, 5_000, "browser did not stop after SIGTERM");
  } catch {
    execution.child.kill("SIGKILL");
    await execution.completion;
  }
}

export async function withTimeout(promise, milliseconds, message) {
  let timeout;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error(message)), milliseconds);
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}
