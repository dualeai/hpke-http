"""Shared key discovery, client, and fixed HTTPS origin rules."""

from __future__ import annotations

import ipaddress
from collections.abc import AsyncIterable, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import idna

from hpke_http.middleware._native_async import run_native
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.protocol import (
    Client,
    Limits,
    ProtocolError,
    RequestHead,
    ServerKey,
    StreamRequestSealer,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
    _native_limits,  # pyright: ignore[reportPrivateUsage]
    _native_roots,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError, media_type

KEY_MEDIA_TYPE = "application/octet-stream"
# Largest key record in bytes: MAX_KEY_RECORD_LEN in the Rust engine.
MAX_KEY_RECORD = 6671
_KEY_OK_STATUS = 200
_MAX_ID_LEN = 255
_MIN_PSK_LEN = 32


@dataclass(frozen=True, slots=True)
class PinnedKey:
    """Use one fixed server public key file (PEM text) without a key GET.

    This key has no signature check and no end date. Wrong text raises
    ``invalid_configuration`` when you make the client.
    """

    public_key: str


def validate_client_configuration(psk: bytes, psk_id: bytes, limits: Limits) -> tuple[bytes, bytes]:
    """Reject local client faults before a discovery GET. Return the PSK and its ID as bytes."""
    _native_limits(limits)
    psk, psk_id = _as_bytes(psk), _as_bytes(psk_id)
    if len(psk) < _MIN_PSK_LEN or not 1 <= len(psk_id) <= _MAX_ID_LEN or psk == psk_id:
        raise ProtocolError("invalid_configuration", "invalid PSK or PSK identity")
    return psk, psk_id


def reject_options(options: dict[str, Any], forbidden: set[str], problem: str) -> None:
    """Reject outer HTTP options that would add credentials or request state."""
    if found := forbidden.intersection(options):
        raise ValueError(f"{problem}: {', '.join(sorted(found))}")


def validate_key_response(status: int, content_types: Sequence[str], content_encodings: Sequence[str]) -> None:
    """Check one key GET response before reading its raw body."""
    if status != _KEY_OK_STATUS:
        raise TransportError("discovery_status", "key endpoint returned an invalid status", status_code=status)
    if len(content_types) != 1 or media_type(content_types[0]) != KEY_MEDIA_TYPE:
        raise TransportError("discovery_response", "key endpoint returned an invalid content type")
    if len(content_encodings) > 1 or (content_encodings and content_encodings[0].lower() != "identity"):
        raise TransportError("discovery_response", "key endpoint returned encoded key bytes")


def validate_trusted_roots(trusted_roots: Sequence[str]) -> tuple[str, ...]:
    """Reject a wrong root list before the first key GET."""
    roots = trusted_roots if isinstance(trusted_roots, str) else tuple(trusted_roots)
    _native_roots(roots)
    return tuple(roots)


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
            raise TransportError("discovery_response", "key endpoint returned an invalid key record") from error
        raise TransportError(error.code, str(error)) from error


def make_discovered_client(server_key: ServerKey, psk: bytes, psk_id: bytes, limits: Limits) -> Client:
    """Make a client with the key from the GET. This fails if the adapter closed and erased its PSK."""
    try:
        return Client(server_key, psk, psk_id, limits=limits)
    except ProtocolError as error:
        raise TransportError("discovery_response", "the client closed during the key GET") from error


async def start_request(
    client: Client,
    lease: KeyLease | None,
    discover: Callable[[], Awaitable[tuple[Client, KeyLease]]],
    head: RequestHead,
) -> tuple[StreamRequestSealer, bytes, KeyLease | None]:
    """Write START. If the lease of a discovered key ends first, get one more key."""
    for last_try in (False, True):
        try:
            sealer, first = await run_native(client.begin_stream, head)
            if lease is None or lease.valid():
                return sealer, first, lease
            sealer.close()
        except ProtocolError as error:
            if lease is not None and error.code in {"invalid_configuration", "crypto_failure"}:
                raise TransportError("discovery_response", "the server key or a request field is not valid") from error
            if lease is None or error.code != "expired_key":
                raise
        finally:
            if lease is not None:
                client.close()
        if not last_try:
            client, lease = await discover()
    raise TransportError("discovery_expired", "key lifetime ended before protected POST")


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
        raise TransportError("invalid_target", "an absolute HTTPS URL without credentials is required") from error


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
