"""Shared HTTP transport rules for native protocol adapters."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from hpke_http.protocol import Header

REQUEST_MEDIA_TYPE = "message/hpke-http-request"
RESPONSE_MEDIA_TYPE = "message/hpke-http-response"

_OUTER_OK_STATUS = 200
_NON_FORWARDABLE_FIELDS = frozenset(
    {
        "connection",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authentication-info",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
# The HTTP library sets Accept-Encoding, but a logical reply has no content coding.
_REQUEST_ONLY_NON_FORWARDABLE_FIELDS = frozenset({"accept-encoding", "expect"})


class TransportError(RuntimeError):
    """The HTTP adapter could not produce a supported logical exchange.

    ``code`` is stable for adapter control flow. ``invalid_target`` and
    ``inner_content_encoding`` are faults of the app request or reply.
    ``network_error``, ``outer_status``, ``outer_content_type``, and
    ``outer_content_encoding`` are faults of the protected POST.

    Key GET failures use ``discovery_network``, ``discovery_status``,
    ``discovery_response``, or ``discovery_expired``. The last code means a
    lease ended before POST START was sent. A key record that no trusted root
    signed gives ``untrusted_key``. Other record faults are ``expired_key`` and
    ``unsupported_key_record``. With a key from a GET, ``discovery_response``
    also means that the engine refused a field of the app request, such as a
    path with ``%2F``.

    ``status_code`` is set only for ``outer_status`` and ``discovery_status``.
    Protocol failures, including request body and response limits, use
    :class:`hpke_http.ProtocolError` instead.
    """

    def __init__(self, code: str, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def filter_request_headers(fields: Iterable[tuple[str, str]]) -> tuple[Header, ...]:
    """Drop transport fields, ``Accept-Encoding``, and ``Expect``. Keep the order of the other fields."""
    return _filter_headers(fields, _NON_FORWARDABLE_FIELDS | _REQUEST_ONLY_NON_FORWARDABLE_FIELDS)


def filter_response_headers(fields: Iterable[tuple[str, str]]) -> tuple[Header, ...]:
    """Drop response transport fields while preserving response metadata."""
    return _filter_headers(fields, _NON_FORWARDABLE_FIELDS)


def _filter_headers(fields: Iterable[tuple[str, str]], denied: frozenset[str]) -> tuple[Header, ...]:
    normalized = tuple((name.lower(), value) for name, value in fields)
    for name, value in normalized:
        if name == "content-encoding" and any(coding.strip().lower() != "identity" for coding in value.split(",")):
            raise TransportError(
                "inner_content_encoding",
                "logical HTTP messages support only identity content coding",
            )
    connection_options = {
        option.strip().lower()
        for name, value in normalized
        if name == "connection"
        for option in value.split(",")
        if option.strip()
    }
    excluded = denied | connection_options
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
    """Check the outer reply before reading protected response records."""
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
