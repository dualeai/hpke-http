"""Shared key discovery, client, and fixed HTTPS origin rules."""

from __future__ import annotations

import ipaddress
from collections.abc import AsyncIterable, Awaitable, Callable, Sequence
from typing import TypeVar
from urllib.parse import urlsplit

import idna

from hpke_http import _native
from hpke_http.middleware._native_async import discard, run_native
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.protocol import (
    Client,
    Limits,
    ProtocolError,
    ServerKey,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
    _call,  # pyright: ignore[reportPrivateUsage]
    _native_limits,  # pyright: ignore[reportPrivateUsage]
    _native_roots,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError, media_type

KEY_MEDIA_TYPE = _native.KEY_RECORD_MEDIA_TYPE
MAX_KEY_RECORD = _native.MAX_KEY_RECORD_LEN
_KEY_OK_STATUS = 200
_StartT = TypeVar("_StartT")


def validate_client_configuration(psk: bytes, psk_id: bytes, limits: Limits) -> tuple[bytes, bytes]:
    """Reject local client faults before a discovery GET. Return the PSK and its ID as bytes."""
    psk, psk_id = _as_bytes(psk), _as_bytes(psk_id)
    _call(_native.native_check_client, psk, psk_id, _native_limits(limits))
    return psk, psk_id


def validate_key_response(status: int, content_types: Sequence[str], content_encodings: Sequence[str]) -> None:
    """Check one key GET response before reading its raw body."""
    if status != _KEY_OK_STATUS:
        raise TransportError("discovery_status", f"the key GET returned status {status}, not 200", status_code=status)
    if len(content_types) != 1 or media_type(content_types[0]) != KEY_MEDIA_TYPE:
        raise TransportError("discovery_response", f"the key GET must return {KEY_MEDIA_TYPE}")
    if len(content_encodings) > 1 or (content_encodings and content_encodings[0].lower() != "identity"):
        raise TransportError(
            "discovery_response",
            "the reply of the key GET has a Content-Encoding: disable HTTP compression in the proxy",
        )


def validate_trusted_roots(trusted_roots: Sequence[str]) -> tuple[str, ...]:
    """Reject a wrong root list before the first key GET."""
    roots = () if isinstance(trusted_roots, str) else tuple(trusted_roots)
    if not roots:
        raise TypeError("trusted_roots must be a non-empty list of root public keys as PEM text")
    _native_roots(roots)
    return roots


async def read_key_record(chunks: AsyncIterable[bytes], trusted_roots: tuple[str, ...]) -> ServerKey:
    """Read at most one key record from raw response chunks and check its signature."""
    record = bytearray()
    async for chunk in chunks:
        if len(chunk) > MAX_KEY_RECORD - len(record):
            raise TransportError("discovery_response", f"key record exceeds {MAX_KEY_RECORD} bytes")
        record.extend(chunk)
    try:
        return ServerKey.from_record(bytes(record), trusted_roots)
    except ProtocolError as error:
        if error.code == "malformed_envelope":
            raise TransportError("discovery_response", "the key GET returned an invalid key record") from error
        raise TransportError(error.code, str(error)) from error


async def start(
    client: Client,
    lease: KeyLease,
    renew: Callable[[], Awaitable[tuple[Client, KeyLease]]],
    begin: Callable[[Client], _StartT],
) -> tuple[_StartT, KeyLease]:
    """Write the start of one request or socket. If the lease of the key ends first, get one more key."""
    for last_try in (False, True):
        try:
            started = await run_native(begin, client)
            if lease.valid():
                return started, lease
            discard(started)
        except ProtocolError as error:
            if error.code != "expired_key":
                raise
        finally:
            client.close()
        if not last_try:
            client, lease = await renew()
    raise TransportError("discovery_expired", "the lease of the server key ended before the call started")


def https_origin(value: str, *, endpoint: bool = False) -> tuple[str, int]:
    """Return the canonical HTTPS host and port, using IDNA2008 for DNS names."""
    if type(value) is not str or not value or any(char.isspace() or char == "\\" for char in value):
        raise TransportError("invalid_target", "an absolute HTTPS URL is required")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = 443 if parts.port is None else parts.port
        if parts.scheme != "https" or parts.username is not None or "?" in value or "#" in value:
            raise ValueError
        if host is None or "%" in host or port == 0 or not (endpoint or parts.path in ("", "/")):
            raise ValueError
        try:
            return ipaddress.ip_address(host).compressed, port
        except ValueError:
            return idna.encode(host).decode("ascii"), port
    except (UnicodeError, ValueError) as error:
        raise TransportError(
            "invalid_target",
            "an absolute HTTPS URL without credentials, query, or fragment is required; "
            "a target_origin must also have no path",
        ) from error


def validate_endpoint(value: str) -> str:
    """Require one fixed HTTPS URL without credentials, query, or fragment."""
    https_origin(value, endpoint=True)
    return value


def validate_target_origin(value: str | None, endpoint: str) -> tuple[str, int]:
    """Return the one logical origin accepted by an adapter."""
    return https_origin(endpoint, endpoint=True) if value is None else https_origin(value)


def same_origin(url: str, origin: tuple[str, int]) -> bool:
    """Check a logical HTTPS URL before its body is read."""
    try:
        parts = urlsplit(url)
        return https_origin(f"https://{parts.netloc}/") == origin and parts.scheme.lower() == "https"
    except TransportError:
        return False
