"""The steps of a server and of a client, for tests that need the whole message only.

``artifact_smoke.py`` imports this file where pytest is not installed.
"""

from typing import NamedTuple

from hpke_http import (
    Admitted,
    RequestHead,
    RequestStart,
    Response,
    ResponseReader,
    ResponseRight,
    Server,
    StartReader,
)


class OpenedRequest(NamedTuple):
    """One whole request, and the right to answer it."""

    head: RequestHead
    body: bytes
    right: ResponseRight


def read_start(wire: bytes) -> tuple[RequestStart, bytes]:
    """Return the start of a request and the bytes after it."""
    reader = StartReader()
    used, start = reader.feed(wire)
    # A short request is one last chunk, and only the end of the body ends that chunk.
    return (reader.finish(), b"") if start is None else (start, wire[used:])


def admit(server: Server, wire: bytes, psk: bytes) -> tuple[Admitted, bytes]:
    """Do all steps before the body, with a new replay ID."""
    start, rest = read_start(wire)
    return server.authenticate(start, psk).admit(accepted=True), rest


def open_request(server: Server, wire: bytes, psk: bytes) -> OpenedRequest:
    """Do all steps of the server for one whole request."""
    (head, reader, right), rest = admit(server, wire, psk)
    return OpenedRequest(head, reader.read_to_end(rest), right)


def read_reply(reader: ResponseReader, wire: bytes) -> Response:
    """Read one whole finite reply."""
    parts = [*reader.feed(wire), *reader.finish()]
    assert len(parts) == 1
    assert isinstance(parts[0], Response)
    return parts[0]
