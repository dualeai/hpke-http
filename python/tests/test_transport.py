"""The fields that an adapter takes out of a request or a reply before the engine protects it."""

from __future__ import annotations

import pytest

from hpke_http import Header, TransportError
from hpke_http.transport import filter_request_headers, filter_response_headers


def test_transport_filters_are_direction_aware_and_honor_connection_nominations() -> None:
    for name in (
        "connection",
        "expect",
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
    ):
        fields = ((name, "field-value"), ("x-logical", "yes"))
        assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
        assert filter_response_headers(fields) == (Header("x-logical", "yes"),)

    fields = (("accept-encoding", "12"), ("x-logical", "yes"))
    assert filter_request_headers(fields) == (Header("x-logical", "yes"),)
    assert filter_response_headers(fields) == (Header("accept-encoding", "12"), Header("x-logical", "yes"))

    assert filter_request_headers((("content-length", "12"),)) == (Header("content-length", "12"),)

    for filter_headers in (filter_request_headers, filter_response_headers):
        with pytest.raises(TransportError) as captured:
            filter_headers((("content-encoding", "gzip"),))
        assert captured.value.code == "inner_content_encoding"
        # The engine writes this field itself, and refuses it from an adapter.
        assert filter_headers((("content-encoding", "Identity"), ("x-app", "1"))) == (Header("x-app", "1"),)

    fields = (
        ("Connection", "X-Hop, X-Other"),
        ("X-Hop", "remove-me"),
        ("x-other", "remove-me-too"),
        ("content-length", "12"),
        ("expect", "100-continue"),
        ("set-cookie", "first=1"),
        ("set-cookie", "second=2"),
    )
    assert filter_request_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )
    assert filter_response_headers(fields) == (
        Header("content-length", "12"),
        Header("set-cookie", "first=1"),
        Header("set-cookie", "second=2"),
    )
