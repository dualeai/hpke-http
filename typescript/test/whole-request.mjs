/** The steps of a server and of a client, for tests and benchmarks that need the whole message only. */

/** Give the steps of a server for the `StartReader` of one entry point. */
export function serverSteps(StartReader) {
  /** Return the start of a request and the bytes after it. */
  function readStart(wire) {
    const reader = new StartReader();
    // A short request is one last chunk, and only the end of the body ends that chunk.
    return reader.feed(wire) ?? { start: reader.finish(), rest: new Uint8Array() };
  }

  /** Do all steps before the body, with a new replay ID. */
  function admit(server, wire, psk) {
    const { start, rest } = readStart(wire);
    return { ...server.authenticate(start, psk).admit({ accepted: true }), rest };
  }

  /** Do all steps for one whole request. */
  function openRequest(server, wire, psk) {
    const { head, reader, right, rest } = admit(server, wire, psk);
    return { head, body: reader.readToEnd(rest), right };
  }

  return { readStart, admit, openRequest };
}

/** Read one whole finite reply. */
export function readReply(reader, wire) {
  const parts = [...reader.feed(wire), ...reader.finish()];
  if (parts.length !== 1 || parts[0].kind !== "finite") {
    throw new Error("this is not one finite reply");
  }
  const { status, headers, body } = parts[0];
  return { status, headers, body };
}
