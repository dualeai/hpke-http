"""Read one whole request body in tests, through the one server path."""

from collections.abc import Sequence
from dataclasses import dataclass

from hpke_http import (
    Header,
    OpenedStreamRequest,
    PreparsedStreamRequest,
    Request,
    Response,
    ResponseSealer,
    Server,
    StreamResponseRight,
)


@dataclass(slots=True)
class BufferedStreamRequest:
    request: Request
    response_right: StreamResponseRight

    @property
    def response_consumed(self) -> bool:
        return self.response_right.response_consumed

    def protect_response(self, response: Response) -> bytes:
        return self.response_right.protect_response(response)

    def into_sealer(self, status: int, headers: Sequence[Header]) -> tuple[ResponseSealer, bytes]:
        return self.response_right.into_sealer(status, headers)

    def close(self) -> None:
        self.response_right.close()


def preparse_whole(server: Server, raw: bytes) -> tuple[PreparsedStreamRequest, bytes]:
    """Read START of a whole request; return the stage and the bytes after START."""
    first_length = server.stream_start_length(raw)
    assert first_length is not None
    assert first_length <= len(raw)
    return server.preparse_stream(raw[:first_length]), raw[first_length:]


def read_whole(opened_stream: OpenedStreamRequest, rest: bytes) -> BufferedStreamRequest:
    """Read the bytes after START and check END."""
    body, right = opened_stream.read_to_end(rest)
    head = opened_stream.head
    return BufferedStreamRequest(Request(head.method, head.authority, head.path, head.headers, body), right)


def open_stream_request(server: Server, raw: bytes, psk: bytes) -> BufferedStreamRequest:
    """All steps, with an admitted replay result."""
    preparsed, rest = preparse_whole(server, raw)
    return read_whole(preparsed.authenticate(psk).admit(accepted=True), rest)
