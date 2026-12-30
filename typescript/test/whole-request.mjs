/**
 * Read a whole request through the one server path, for tests and benchmarks.
 * Each step is a public call: streamStartLength, preparseStream, authenticate,
 * admit, and readToEnd.
 */

/** Read START of a whole request. Return the stage and the bytes after START. */
export function preparseWhole(server, envelope) {
  const length = server.streamStartLength(envelope);
  if (length === undefined || length > envelope.byteLength) {
    throw new Error("the request has no whole START");
  }
  return { preparsed: server.preparseStream(envelope.subarray(0, length)), rest: envelope.subarray(length) };
}

/** Read the bytes after START and check END. Return the request and its response right. */
export function readWhole(opened, rest) {
  const { body, right } = opened.readToEnd(rest);
  return {
    request: { ...opened.head, body },
    right,
    get responseConsumed() { return right.responseConsumed; },
    protectResponse: (response) => right.protectResponse(response),
    startResponse: (status, headers) => right.startResponse(status, headers),
    close: () => right.close(),
  };
}

/** All steps, with an admitted replay result. */
export function openWhole(server, envelope, psk) {
  const { preparsed, rest } = preparseWhole(server, envelope);
  return readWhole(preparsed.authenticate(psk).admit({ accepted: true }), rest);
}
