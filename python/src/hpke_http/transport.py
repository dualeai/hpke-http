"""Shared HTTP transport rules for native protocol adapters."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from hpke_http import _native
from hpke_http.protocol import Header

REQUEST_MEDIA_TYPE = _native.REQUEST_MEDIA_TYPE
RESPONSE_MEDIA_TYPE = _native.RESPONSE_MEDIA_TYPE

_OUTER_OK_STATUS = 200
_CONNECTION_FIELDS = frozenset(_native.CONNECTION_FIELDS)  # The engine refuses these names.


class TransportError(RuntimeError):
    """The HTTP adapter could not produce a supported logical exchange.

    ``code`` is stable for adapter control flow. ``invalid_target`` and
    ``inner_content_encoding`` are faults of the app request or reply.
    ``network_error``, ``outer_status``, ``outer_content_type``, and
    ``outer_content_encoding`` are faults of the protected POST. A socket has
    ``network_error``, ``outer_status`` for a handshake that fails,
    ``outer_subprotocol`` for a server that does not know this protocol, and
    ``outer_closed`` for a server that closes before its answer.

    Key GET failures use ``discovery_network``, ``discovery_status``,
    ``discovery_response``, or ``discovery_expired``. The last code means a
    lease ended before the POST started. A key record that no trusted root
    signed gives ``untrusted_key``. Other record faults are ``expired_key`` and
    ``unsupported_key_record``. A field of the app request that the engine
    refuses, such as a path with ``%2F``, gives ``ProtocolError`` with the
    code ``invalid_configuration`` for each kind of key.

    ``status_code`` is set only for ``outer_status`` and ``discovery_status``,
    and ``close_code`` only for ``outer_closed``.
    Protocol failures, including request body and response limits, use
    :class:`hpke_http.ProtocolError` instead.
    """

    def __init__(
        self, code: str, message: str, *, status_code: int | None = None, close_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.close_code = close_code


def decode_headers(fields: Iterable[tuple[bytes, bytes]]) -> list[tuple[str, str]]:
    """Return ASGI fields as text, with lower-case names."""
    return [(name.decode("ascii").lower(), value.decode("ascii")) for name, value in fields]


def filter_request_headers(fields: Iterable[tuple[str, str]]) -> tuple[Header, ...]:
    """Drop transport fields and ``Accept-Encoding``. Keep the order of the other fields."""
    # The HTTP library sets Accept-Encoding, but the engine selects the coding of a reply.
    return _filter_headers(fields, _CONNECTION_FIELDS | {"accept-encoding"})


def filter_response_headers(fields: Iterable[tuple[str, str]]) -> tuple[Header, ...]:
    """Drop response transport fields while preserving response metadata."""
    return _filter_headers(fields, _CONNECTION_FIELDS)


def _filter_headers(fields: Iterable[tuple[str, str]], denied: frozenset[str]) -> tuple[Header, ...]:
    normalized = tuple((name.lower(), value) for name, value in fields)
    for name, value in normalized:
        if name == "content-encoding" and any(coding.strip().lower() != "identity" for coding in value.split(",")):
            raise TransportError(
                "inner_content_encoding",
                "the app body of a protected message must have no content coding",
            )
    connection_options = {
        option.strip().lower()
        for name, value in normalized
        if name == "connection"
        for option in value.split(",")
        if option.strip()
    }
    # The engine writes Content-Encoding itself. Here it can only be "identity", which says nothing.
    excluded = denied | connection_options | {"content-encoding"}
    return tuple(Header(name, value) for name, value in normalized if name not in excluded)


def media_type(value: str | None) -> str:
    """Return a normalized media type without optional parameters."""
    if value is None:
        return ""
    return value.partition(";")[0].strip().lower()


def validate_outer_response(
    status_code: int,
    content_types: Sequence[str],
    content_encodings: Sequence[str],
) -> None:
    """Check the outer reply before its body is read."""
    if status_code != _OUTER_OK_STATUS:
        raise TransportError(
            "outer_status",
            f"protected endpoint returned outer status {status_code}",
            status_code=status_code,
        )
    if len(content_types) != 1 or media_type(content_types[0]) != RESPONSE_MEDIA_TYPE:
        raise TransportError("outer_content_type", f"protected endpoint must return {RESPONSE_MEDIA_TYPE}")
    if len(content_encodings) > 1 or (content_encodings and content_encodings[0].lower() != "identity"):
        raise TransportError("outer_content_encoding", "protected envelope must not use content encoding")


__all__ = [
    "REQUEST_MEDIA_TYPE",
    "RESPONSE_MEDIA_TYPE",
    "TransportError",
]
