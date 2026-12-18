"""Stable Python protocol API backed exclusively by the shared Rust engine.

The API accepts complete bounded messages, request streams, and checked
response records. Keys are PEM text. ``ProtocolError.code`` is language-neutral
and safe for control flow. ``ProtocolError`` messages never contain credentials,
plaintext, ciphertext, or parser offsets.

Threads can share one ``Client`` or ``Server``. Their ``close()`` stops new
calls; a call that runs at that time still ends normally. Use each other object
from one thread at a time: a second call at the same time raises ``StateError``.
Any thread can call ``close()`` of these other objects at any time. A call that
runs at that time then raises ``StateError``, gives no output, and releases the
native state when it ends.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from importlib.metadata import version
from typing import Literal, TypeVar, cast

from typing_extensions import Self

from hpke_http import _native

PROTOCOL_ID = "hpke-http/4"
# Version of the private interface to the Rust extension.
BINDING_ABI_VERSION = 9
PACKAGE_VERSION = version("hpke_http")

_MIN_STATUS = 200
_MAX_STATUS = 599
_DEFAULT_MAX_BODY_LEN = 8 * 1024 * 1024
# Largest clear part of one request DATA record, in bytes.
STREAM_DATA_LEN = 64 * 1024
# Largest value of Limits.max_request_bytes.
HARD_MAX_REQUEST_BYTES = 4 * 1024 * 1024 * 1024


def validate_build_info(engine_version: str, engine_protocol: str, engine_abi: int) -> None:
    """Reject a private extension that does not match this Python package."""
    if engine_version == PACKAGE_VERSION and engine_protocol == PROTOCOL_ID and engine_abi == BINDING_ABI_VERSION:
        return
    msg = (
        "hpke-http native module mismatch: "
        f"expected version={PACKAGE_VERSION!r}, protocol={PROTOCOL_ID!r}, abi={BINDING_ABI_VERSION}; "
        f"got version={engine_version!r}, protocol={engine_protocol!r}, abi={engine_abi}"
    )
    raise ImportError(msg)


validate_build_info(*_native.native_build_info())


class Method(str, Enum):
    """HTTP methods supported by the protocol."""

    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"
    HEAD = "HEAD"
    OPTIONS = "OPTIONS"


@dataclass(frozen=True, slots=True)
class Header:
    """One ordered end-to-end HTTP field.

    ``name`` must be a lower-case HTTP token. ``value`` must be canonical ASCII
    without leading or trailing optional whitespace. Repeated names remain
    separate fields and keep their order.
    """

    name: str
    value: str


@dataclass(frozen=True, slots=True)
class Request:
    """One complete bounded HTTPS request.

    ``authority`` is an RFC 3986 host with an optional decimal port and no user
    information. ``path`` is an absolute path with an optional query, or ``*``
    for ``OPTIONS``. The Rust engine validates all fields before protection.
    """

    method: Method
    authority: str
    path: str
    headers: tuple[Header, ...] = ()
    body: bytes = b""


@dataclass(frozen=True, slots=True)
class RequestHead:
    """Request fields without a body.

    Callers pass these fields to :meth:`Client.begin_stream`. After server
    admission, :attr:`OpenedStreamRequest.head` holds checked fields.
    """

    method: Method
    authority: str
    path: str
    headers: tuple[Header, ...] = ()


@dataclass(frozen=True, slots=True)
class Response:
    """One complete bounded HTTP response.

    ``status`` must be from 200 through 599. ``HEAD`` responses and statuses
    204, 205, and 304 cannot contain a body.
    """

    status: int
    headers: tuple[Header, ...] = ()
    body: bytes = b""


@dataclass(frozen=True, slots=True)
class Limits:
    """Limits passed to the native engine.

    ``None`` selects the native default. ``max_request_bytes`` defaults to
    1 GiB with a 4 GiB hard maximum. ``max_body_len`` is for a finite reply, one
    SSE block, and a request body that is not a stream; it defaults to 8 MiB
    with a 64 MiB hard maximum. ``max_header_bytes`` defaults to 16 KiB with a
    64 KiB hard maximum. ``max_header_count`` defaults to 64 with a hard maximum
    of 256. ``max_target_len`` is for the authority and the path together; it
    defaults to 8 KiB, which is also its hard maximum. All sizes count bytes.
    Every value can be zero except ``max_request_bytes``, which must be at
    least one.
    """

    max_body_len: int | None = None
    max_header_bytes: int | None = None
    max_header_count: int | None = None
    max_target_len: int | None = None
    max_request_bytes: int | None = None


_DEFAULT_LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class KeyPair:
    """One key pair as PEM text.

    Python cannot erase a string in place, so move ``private_key`` into
    protected storage and do not keep other copies.
    """

    private_key: str = field(repr=False)
    public_key: str


class ProtocolError(Exception):
    """Stable protocol error with a language-neutral ``code``.

    Configuration and parsing codes are ``invalid_configuration``,
    ``limit_exceeded``, ``malformed_envelope``, ``unsupported_version``,
    ``unsupported_suite``, and ``unsupported_method``. Credential and
    authentication codes are ``unknown_recipient_key``, ``invalid_credential``,
    and ``authentication_failed``. Replay and time codes are
    ``replay_rejected``, ``invalid_request_time``,
    ``replay_decision_mismatch``, and ``clock_unavailable``. Server key codes
    are ``untrusted_key``, ``expired_key``, and ``unsupported_key_record``.
    Platform and local failures are ``entropy_unavailable`` and
    ``crypto_failure``. :class:`StateError` has ``state_consumed``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _bounded_integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise ProtocolError("invalid_configuration", f"{name} is outside the supported range")
    return value


def _limit(value: int | None, name: str, minimum: int, maximum: int) -> int | None:
    return None if value is None else _bounded_integer(value, name, minimum, maximum)


def _native_limits(limits: Limits) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    """Check each limit and return them in the order of the Rust extension."""
    return (
        _limit(limits.max_body_len, "max_body_len", 0, 64 * 1024 * 1024),
        _limit(limits.max_header_bytes, "max_header_bytes", 0, 64 * 1024),
        _limit(limits.max_header_count, "max_header_count", 0, 256),
        _limit(limits.max_target_len, "max_target_len", 0, 8 * 1024),
        _limit(limits.max_request_bytes, "max_request_bytes", 1, HARD_MAX_REQUEST_BYTES),
    )


def max_body_len(limits: Limits) -> int:
    """Return the body limit in bytes, with the default of the Rust engine."""
    return limits.max_body_len if limits.max_body_len is not None else _DEFAULT_MAX_BODY_LEN


class StateError(ProtocolError):
    """An object is closed or already used, another call uses it now, or the call is not valid now.

    The code is ``state_consumed``. The HTTP adapters also raise it for an SSE
    reply outside ``stream()``, for a second body reader, and for a key source
    on another event loop.
    """

    def __init__(self, message: str = "state already consumed or closed") -> None:
        super().__init__("state_consumed", message)


def generate_key_pair(key_id: bytes) -> KeyPair:
    """Generate a server key pair. The public key file also holds ``key_id``.

    Use a new key ID for each key.

    Raises:
        ProtocolError: ``invalid_configuration`` if the ID does not have 1 to
            255 bytes, ``entropy_unavailable`` if the platform cannot provide
            secure entropy, or ``crypto_failure`` if the crypto library fails.
        TypeError: if ``key_id`` is not a bytes-like object.
    """
    private_key, public_key = _call(_native.native_generate_key_pair, _as_bytes(key_id))
    return KeyPair(private_key=private_key, public_key=public_key)


def public_key_from_private(private_key: str, key_id: bytes) -> str:
    """Return the public key file of a server private key file, as PEM text.

    A server private key file holds no key ID. So give the ID of this key: the
    ID in its public key file or key record. With that ID, the result is the
    public key file that :func:`generate_key_pair` gave for this key. Another
    ID gives a file for the same key, not a new key. Use a new key ID for each key.

    The call needs no root key. It uses no random source, so the same key and
    ID always give the same text.

    Raises:
        ProtocolError: ``invalid_configuration`` if the text is not one valid
            server private key file, or if the ID does not have 1 to 255 bytes.
        TypeError: if ``private_key`` is not ``str``, or ``key_id`` is not a
            bytes-like object.
    """
    return _call(_native.native_public_key_from_private, private_key, _as_bytes(key_id))


def _native_roots(trusted_roots: Sequence[str]) -> _native.TrustedRoots:
    # A string is a sequence of strings, so a type checker cannot find this fault.
    if isinstance(trusted_roots, str):
        raise TypeError("trusted_roots must be a list of PEM texts, for example [ROOT_2026]")
    return _call(_native.TrustedRoots, list(trusted_roots))


class ServerKey:
    """The server public key that a client encrypts to.

    :meth:`from_record` checks the signature of a key record.
    :meth:`pinned` takes a key that you already trust.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ServerKey) -> None:
        self._inner = inner

    @classmethod
    def from_record(cls, record: bytes, trusted_roots: Sequence[str]) -> Self:
        """Check the raw body of a key GET.

        ``trusted_roots`` holds root public keys as PEM text. Write them in the
        code of the client.

        Raises:
            ProtocolError: ``untrusted_key`` if no listed root signed the
                record, ``expired_key`` after its end date,
                ``unsupported_key_record`` for another version or key type,
                ``malformed_envelope`` for all other bytes, or
                ``invalid_configuration`` for an invalid or empty root list.
        """
        return cls(_call(_native.ServerKey.from_record, _as_bytes(record), _native_roots(trusted_roots)))

    @classmethod
    def pinned(cls, public_key: str) -> Self:
        """Trust one server public key file, with no signature and no end date.

        Raises:
            ProtocolError: ``invalid_configuration`` if the text is not one
                valid server public key.
        """
        return cls(_call(_native.ServerKey.pinned, public_key))

    @property
    def key_id(self) -> bytes:
        """Public ID of this key."""
        return self._inner.key_id

    @property
    def expires_at(self) -> int | None:
        """Unix second from which the key is not valid, or ``None`` for a pinned key."""
        return self._inner.expires_at

    @property
    def use_for_s(self) -> int | None:
        """Seconds for which a client keeps this key after a key GET, or ``None`` for a pinned key."""
        return self._inner.use_for_s


class Client:
    """Reusable client configuration for one server key and PSK identity.

    ``server_key`` comes from :meth:`ServerKey.from_record` or
    :meth:`ServerKey.pinned`. A key from a record gives ``expired_key`` after
    its use time or end date. The PSK must be at least 32 bytes long and
    contain at least 32 bytes of entropy; its public ID has 1 to 255 bytes and
    must not equal it. Inputs are copied into native storage; closing the
    client cannot clear byte strings retained by the caller. Rust may compress
    request DATA before it encrypts each record.

    Raises:
        ProtocolError: ``invalid_configuration`` for a wrong PSK, PSK ID, or
            limit.
    """

    __slots__ = ("_inner", "_maximum_body")

    def __init__(
        self,
        server_key: ServerKey,
        psk: bytes,
        psk_id: bytes,
        *,
        limits: Limits = _DEFAULT_LIMITS,
    ) -> None:
        # Without this check, PEM text raises an unclear AttributeError.
        if not isinstance(server_key, ServerKey):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("server_key must come from ServerKey.from_record() or ServerKey.pinned()")
        native_limits = _native_limits(limits)
        self._inner: _native.Client | None = _call(
            _native.Client,
            server_key._inner,  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            _as_bytes(psk),
            _as_bytes(psk_id),
            native_limits,
        )
        self._maximum_body = max_body_len(limits)

    def protect(self, request: Request) -> ProtectedRequest:
        """Protect one request and return its one-shot response transaction.

        Each call creates a fresh envelope. A transport retry must call this
        method again rather than resend an earlier envelope.
        """
        inner = self._inner
        if inner is None:
            raise StateError("client is closed")
        # Check the size before the copy. nbytes also counts the bytes of a wide memoryview.
        if memoryview(request.body).nbytes > self._maximum_body:
            raise ProtocolError("limit_exceeded", "limit exceeded")
        native = _call(
            inner.protect,
            request.method.value,
            _ascii(request.authority, "authority"),
            _ascii(request.path, "path"),
            _export_headers(request.headers),
            _as_bytes(request.body),
        )
        return ProtectedRequest(native)

    def begin_stream(self, head: RequestHead) -> tuple[StreamRequestSealer, bytes]:
        """Start a protected request. Send the returned bytes before DATA."""
        inner = self._inner
        if inner is None:
            raise StateError("client is closed")
        native, first = _call(
            inner.begin_stream,
            head.method.value,
            _ascii(head.authority, "authority"),
            _ascii(head.path, "path"),
            _export_headers(head.headers),
        )
        return StreamRequestSealer(native), first

    @property
    def closed(self) -> bool:
        """Whether the native configuration and its PSK were released."""
        return self._inner is None

    def close(self) -> None:
        """Release the native configuration and its zeroized PSK storage.

        A call that runs in another thread at that time keeps them until it ends.
        """
        self._inner = None

    def __enter__(self) -> Self:
        if self.closed:
            raise StateError("client is closed")
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


class ProtectedRequest:
    """One response reader right, with bytes for a complete request.

    :meth:`Client.protect` sets ``envelope`` to the full request. The right
    returned by :meth:`StreamRequestSealer.finish` has an empty ``envelope``;
    that method returns the final request bytes separately.

    Call :meth:`close` in a ``finally`` block when transport can fail before
    :meth:`open_response` or :meth:`into_opener` takes the response right.
    After :meth:`into_opener`, close the reader instead.
    """

    __slots__ = ("_envelope", "_inner")

    def __init__(self, inner: _native.ProtectedRequest) -> None:
        self._inner = inner
        self._envelope = inner.take_envelope()

    @property
    def envelope(self) -> bytes:
        """Return complete request bytes, or empty bytes for a stream right."""
        return self._envelope

    @property
    def consumed(self) -> bool:
        """Whether the response continuation is no longer usable."""
        return self._inner.consumed

    def open_response(self, envelope: bytes) -> Response:
        """Check a complete finite reply; collect an HTTP body through real EOF first.

        The call uses the response right even if it fails, but a ``TypeError``
        for ``envelope`` does not. An SSE reply gives ``invalid_configuration``;
        use :meth:`into_opener`.
        """
        status, headers, body = _call(self._inner.open_finite_response, _as_bytes(envelope))
        return Response(status=status, headers=_import_headers(headers), body=body)

    def into_opener(self) -> ResponseOpener:
        """Transfer the one response right to a live record reader."""
        return ResponseOpener(_call(self._inner.take_opener))

    def close(self) -> None:
        """Discard the response continuation now."""
        self._inner.discard()


class StreamRequestSealer:
    """One-use protected request writer."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.StreamRequestSealer) -> None:
        self._inner: _native.StreamRequestSealer | None = inner

    def push(self, part: bytes) -> tuple[int, bytes | None]:
        """Return the byte count used and at most one protected DATA record.

        A call can use only part of ``part``. ``used`` counts bytes. Pass
        ``part[used:]`` again until all input bytes are used. If the items of
        ``part`` are wider than one byte, pass ``bytes(part)`` first, so that
        the slice counts bytes. A record comes after each 64 KiB of input.
        More bytes than ``content-length`` give ``limit_exceeded``. An error
        closes the writer, but a ``TypeError`` for ``part`` does not. A second
        call at the same time raises ``StateError`` and closes the writer, so the
        first call can also fail.
        """
        part = _as_bytes(part)
        inner = self._inner
        if inner is None:
            raise StateError()
        try:
            return _call(inner.push, part)
        except BaseException:
            self.close()
            raise

    def finish(self) -> tuple[bytes, ProtectedRequest]:
        """Return final DATA, if any, and END bytes, then the response right.

        Send all returned bytes before ending the outer HTTP body. The right
        has an empty ``envelope``. A body shorter than ``content-length`` gives
        ``invalid_configuration``.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        # Keep the native writer until the call ends, so that close() from another thread reaches it.
        try:
            end, protected = _call(inner.finish)
        finally:
            self._inner = None
        return end, ProtectedRequest(protected)

    def close(self) -> None:
        """Stop without END."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.close()
            self._inner = None


class Server:
    """Reusable server with one advertised key and other accepted keys.

    All keys are PEM text. ``public_key`` is the signed key record of the
    private key, or its public key file. It gives the key ID. Each
    ``accepted_keys`` pair holds a private key and then its key record or
    public key file. Two files that do not belong together, or two keys with
    one ID, raise ``invalid_configuration``. The server does not check the
    signature or the end date of a record: check the live record with
    ``python -m hpke_http.keys show``. Closing the server releases its native
    key copies and revokes pending pre-authentication stages. It accepts
    bounded raw or zstd DATA records.
    """

    __slots__ = ("_inner", "_maximum_body")

    def __init__(
        self,
        private_key: str,
        public_key: str,
        *,
        limits: Limits = _DEFAULT_LIMITS,
        accepted_keys: Sequence[tuple[str, str]] = (),
    ) -> None:
        native_limits = _native_limits(limits)
        self._inner: _native.Server | None = _call(
            _native.Server,
            private_key,
            public_key,
            list(accepted_keys),
            native_limits,
        )
        self._maximum_body = max_body_len(limits)

    def _open(self) -> _native.Server:
        inner = self._inner  # read once: another thread can close the server
        if inner is None:
            raise StateError("server is closed")
        return inner

    def preparse(self, envelope: bytes) -> PreparsedRequest:
        """Read bounded public fields from a supplied complete envelope.

        An HTTP host checks real outer EOF first; this method checks only
        supplied bytes.
        """
        return PreparsedRequest(_call(self._open().preparse, _as_bytes(envelope)), self, self._maximum_body)

    def stream_start_length(self, data: bytes) -> int | None:
        """Return the length of the prefix and START, or ``None`` until ``data`` holds the START frame size."""
        return _call(self._open().stream_start_length, _as_bytes(data))

    def preparse_stream(self, first: bytes) -> PreparsedStreamRequest:
        """Read the bounded public prefix and START before credential lookup.

        ``first`` must have exactly the :meth:`stream_start_length` bytes.
        """
        return PreparsedStreamRequest(_call(self._open().preparse_stream, _as_bytes(first)), self, self._maximum_body)

    @property
    def key_record(self) -> bytes | None:
        """Return the raw bytes for the body of a key GET, or ``None`` if ``public_key`` is a public key file."""
        return self._open().key_record

    @property
    def closed(self) -> bool:
        """Whether the native recipient-key configuration was released."""
        return self._inner is None

    def close(self) -> None:
        """Release the native recipient-key configuration.

        A call that runs in another thread at that time keeps it until it ends.
        """
        self._inner = None

    def __enter__(self) -> Self:
        if self.closed:
            raise StateError("server is closed")
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


class PreparsedRequest:
    """One-shot continuation waiting for host credential resolution.

    Only the public PSK ID is available before authentication. Close the stage
    if credential lookup cannot complete.
    """

    __slots__ = ("_inner", "_maximum_body", "_server")

    def __init__(self, inner: _native.PreparsedRequest, server: Server, maximum_body: int) -> None:
        self._inner = inner
        self._server: Server | None = server
        self._maximum_body = maximum_body

    @property
    def psk_id(self) -> bytes:
        """Return an untrusted public PSK ID for lookup before START authentication."""
        return self._inner.psk_id

    @property
    def consumed(self) -> bool:
        """Whether this continuation is no longer usable."""
        server = self._server  # read once: close() can clear it
        return self._inner.consumed or server is None or server.closed

    def authenticate(self, psk: bytes) -> AuthenticatedRequest:
        """Consume this stage and authenticate the complete bounded request.

        A ``TypeError`` for ``psk`` does not consume the stage.

        Raises:
            ProtocolError: ``invalid_credential`` for a PSK that is too short
                or equals its ID, ``authentication_failed`` for a wrong PSK or
                changed bytes, and ``invalid_request_time`` or
                ``clock_unavailable`` for the time check. A bad or too large
                body gives ``malformed_envelope`` or ``limit_exceeded``.
        """
        psk = _as_bytes(psk)
        owner = self._server  # read once: close() can clear it
        if owner is None:
            raise StateError("continuation already consumed")
        server = owner._open()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        self._server = None
        return AuthenticatedRequest(_call(self._inner.authenticate, server, psk), self._maximum_body)

    def close(self) -> None:
        """Discard this continuation now."""
        self._server = None
        self._inner.discard()


class PreparsedStreamRequest:
    """One-use public START waiting for credential resolution."""

    __slots__ = ("_inner", "_maximum_body", "_server")

    def __init__(self, inner: _native.PreparsedStreamRequest, server: Server, maximum_body: int) -> None:
        self._inner = inner
        self._server: Server | None = server
        self._maximum_body = maximum_body

    @property
    def psk_id(self) -> bytes:
        """Return an untrusted public PSK ID for lookup before START authentication."""
        return self._inner.psk_id

    def authenticate(self, psk: bytes) -> AuthenticatedStreamRequest:
        """Consume this stage and authenticate START with the resolved PSK.

        A ``TypeError`` for ``psk`` does not consume the stage.

        Raises:
            ProtocolError: ``invalid_credential`` for a PSK that is too short
                or equals its ID, ``authentication_failed`` for a wrong PSK or
                changed bytes, and ``invalid_request_time`` or
                ``clock_unavailable`` for the time check.
        """
        psk = _as_bytes(psk)
        owner = self._server  # read once: close() can clear it
        if owner is None:
            raise StateError()
        server = owner._open()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        self._server = None
        return AuthenticatedStreamRequest(_call(self._inner.authenticate, server, psk), self._maximum_body)

    def close(self) -> None:
        """Discard this stage without releasing request fields."""
        self._server = None
        self._inner.discard()


class AuthenticatedStreamRequest:
    """Authenticated START waiting for atomic replay admission.

    The host must atomically reserve ``replay_id`` if absent. Keep the
    reservation until ``retain_until_exclusive``; it may expire at that Unix
    second. Pass ``accepted=False`` if the store result is uncertain.
    Request fields and DATA stay hidden until admission.
    """

    __slots__ = ("_inner", "_maximum_body")

    def __init__(self, inner: _native.AuthenticatedStreamRequest, maximum_body: int) -> None:
        self._inner = inner
        self._maximum_body = maximum_body

    @property
    def replay_id(self) -> bytes:
        """Return the stable 32-byte key for one replay reservation."""
        return self._inner.replay_id

    @property
    def retain_until_exclusive(self) -> int:
        """Return the Unix second when the reservation may expire."""
        return self._inner.retain_until_exclusive

    def admit(self, *, accepted: bool) -> OpenedStreamRequest:
        """Consume this stage, apply the replay result, and release checked fields.

        Raises:
            ProtocolError: ``replay_rejected`` for ``accepted=False``, or
                ``invalid_request_time`` from ``retain_until_exclusive``.
        """
        native = _call(self._inner.admit, accepted)
        return OpenedStreamRequest(native, self._maximum_body)

    def close(self) -> None:
        """Discard this stage without releasing request fields."""
        self._inner.discard()


class OpenedStreamRequest:
    """Checked head and bounded DATA reader; success waits for END and EOF.

    The host checks its logical target policy and holds DATA from the app
    until END and real outer EOF.
    """

    __slots__ = ("_inner", "_maximum_body", "head")

    def __init__(self, inner: _native.OpenedStreamRequest, maximum_body: int) -> None:
        self._inner: _native.OpenedStreamRequest | None = inner
        self._maximum_body = maximum_body
        self.head = RequestHead(
            method=Method(inner.method),
            authority=inner.authority.decode("ascii"),
            path=inner.path.decode("ascii"),
            headers=_import_headers(inner.headers),
        )

    def feed(self, data: bytes, offset: int = 0) -> tuple[int, tuple[str, bytes] | None]:
        """Read at most one checked DATA or END record from ``data[offset:]``.

        The byte count is relative to ``offset``. Add it to ``offset`` and
        pass any unread bytes again. A record is ``("data", clear_bytes)`` or
        ``("end", b"")``. An error closes the reader, but a ``TypeError`` for
        ``data`` does not. A second call at the same time raises ``StateError``
        and closes the reader, so the first call can also fail.
        """
        data = _as_bytes(data)
        inner = self._inner
        if inner is None:
            raise StateError()
        try:
            return _call(inner.feed, data, offset)
        except BaseException:
            self.close()
            raise

    def finish_eof(self) -> StreamResponseRight:
        """Call after real outer EOF; check END and return the response right.

        The caller checks transport EOF; this method checks only record state.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        # Keep the native reader until the call ends, so that close() from another thread reaches it.
        try:
            right = _call(inner.finish_eof)
        finally:
            self._inner = None
        return StreamResponseRight(right, self._maximum_body)

    def close(self) -> None:
        """Stop reading without a checked END and outer EOF."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.close()
            self._inner = None


class AuthenticatedRequest:
    """Authenticated request paused for atomic replay admission.

    Plaintext remains inside the native engine. The host must atomically reserve
    ``replay_id`` if absent, keep it until ``retain_until_exclusive``, and pass
    an uncertain store result as ``accepted=False``.
    """

    __slots__ = ("_inner", "_maximum_body")

    def __init__(self, inner: _native.AuthenticatedRequest, maximum_body: int) -> None:
        self._inner = inner
        self._maximum_body = maximum_body

    @property
    def replay_id(self) -> bytes:
        """Return the stable 32-byte admission key for this request attempt."""
        return self._inner.replay_id

    @property
    def retain_until_exclusive(self) -> int:
        """Return the Unix second at which the replay reservation may expire."""
        return self._inner.retain_until_exclusive

    @property
    def consumed(self) -> bool:
        """Whether this continuation is no longer usable."""
        return self._inner.consumed

    def admit(self, *, accepted: bool) -> OpenedRequest:
        """Consume the stage, apply one replay decision, and release plaintext.

        Raises:
            ProtocolError: ``replay_rejected`` for ``accepted=False``, or
                ``invalid_request_time`` from ``retain_until_exclusive``.
        """
        native = _call(self._inner.admit, accepted)
        return OpenedRequest(native, self._maximum_body)

    def close(self) -> None:
        """Discard this continuation now."""
        self._inner.discard()


class _ResponseRight:
    """One checked request's right to send one protected response."""

    __slots__ = ("_inner", "_maximum_body")

    def __init__(self, inner: _native.OpenedRequest, maximum_body: int) -> None:
        self._inner = inner
        self._maximum_body = maximum_body

    @property
    def response_consumed(self) -> bool:
        """Whether the response capability is no longer usable."""
        return self._inner.response_consumed

    def protect_response(self, response: Response) -> bytes:
        """Protect one complete finite reply with the record writer.

        An SSE ``content-type`` gives ``invalid_configuration``; use
        :meth:`into_sealer`. A native write consumes the right even if it fails.
        Close the right after any error; do not send a partial protected reply.
        """
        status = _bounded_integer(response.status, "response status", _MIN_STATUS, _MAX_STATUS)
        if memoryview(response.body).nbytes > self._maximum_body:
            self.close()
            raise ProtocolError("limit_exceeded", "limit exceeded")
        return _call(
            self._inner.protect_response,
            status,
            _export_headers(response.headers),
            _as_bytes(response.body),
        )

    def into_sealer(self, status: int, headers: Sequence[Header]) -> tuple[ResponseSealer, bytes]:
        """Start a checked reply and return its prefix and START record.

        ``content-type: text/event-stream`` starts an SSE reply. All other
        replies are finite. SSE needs status 200, a method other than ``HEAD``,
        and no ``content-length`` or ``content-encoding``; if not, the code is
        ``invalid_configuration``. A native start consumes the right even if it
        fails. Close the right after any error.
        """
        checked_status = _bounded_integer(status, "response status", _MIN_STATUS, _MAX_STATUS)
        inner, first = _call(self._inner.take_sealer, checked_status, _export_headers(headers))
        return ResponseSealer(inner), first

    def close(self) -> None:
        """Discard the response capability now."""
        self._inner.discard_response()


class StreamResponseRight(_ResponseRight):
    """Response right after DATA, END, and outer EOF seen by the caller pass.

    The caller checks its target policy and stores checked DATA before app
    dispatch. This right does not hold the request body.
    """

    __slots__ = ()


class OpenedRequest(_ResponseRight):
    """Complete checked request and its right to send one protected response.

    ``request`` includes the full body. The host checks its logical target
    policy before it dispatches the request.
    """

    __slots__ = ("request",)

    def __init__(self, inner: _native.OpenedRequest, maximum_body: int) -> None:
        super().__init__(inner, maximum_body)
        self.request = Request(
            method=Method(inner.method),
            authority=inner.authority.decode("ascii"),
            path=inner.path.decode("ascii"),
            headers=_import_headers(inner.headers),
            body=inner.take_body(),
        )


@dataclass(frozen=True, slots=True)
class CheckedRecord:
    """One checked response record.

    Only ``start`` sets ``status``, ``headers``, and ``mode``. Only SSE ``data``
    sets ``block``.
    """

    kind: Literal["start", "data", "end"]
    status: int = 0
    headers: tuple[Header, ...] = ()
    mode: Literal["finite", "sse", ""] = ""
    block: bytes = b""


class ResponseOpener:
    """One live response reader; input can end at any byte."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ResponseOpener) -> None:
        self._inner: _native.ResponseOpener | None = inner

    def feed(self, data: bytes, offset: int = 0) -> tuple[int, CheckedRecord | None]:
        """Read at most one record from ``data[offset:]``.

        The byte count is relative to ``offset``; add it to ``offset`` before
        the next call. Finite DATA returns no record: :meth:`finish_eof`
        returns the body after END passes.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        used, record = _call(inner.feed, _as_bytes(data), offset)
        if record is None:
            return used, None
        kind, status, headers, mode, block = record
        return used, CheckedRecord(
            kind=cast("Literal['start', 'data', 'end']", kind),
            status=status,
            headers=_import_headers(headers),
            mode=cast("Literal['finite', 'sse', '']", mode),
            block=block,
        )

    def finish_eof(self) -> Response | None:
        """Call after real outer body EOF; check END and return a finite reply, if any.

        The caller checks transport EOF; this method checks only record state.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        result = _call(inner.finish_eof)
        self._inner = None
        if result is None:
            return None
        status, headers, body = result
        return Response(status=status, headers=_import_headers(headers), body=body)

    def close(self) -> None:
        """Stop the response check without claiming a complete reply."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.close()
            self._inner = None


class ResponseSealer:
    """One checked response writer for a finite body or clear SSE blocks.

    A failed native seal or finish leaves the writer unable to send END.
    Close it and abort any partial outer response after such an error.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ResponseSealer) -> None:
        self._inner: _native.ResponseSealer | None = inner

    def seal_finite_body(self, body: bytes) -> bytes | None:
        """Protect a finite body once; an empty body emits no DATA record."""
        inner = self._inner
        if inner is None:
            raise StateError()
        return _call(inner.seal_finite_body, _as_bytes(body))

    def seal_sse_block(self, block: bytes) -> bytes:
        """Protect one complete LF-normalized SSE block."""
        inner = self._inner
        if inner is None:
            raise StateError()
        return _call(inner.seal_sse_block, _as_bytes(block))

    def finish(self) -> bytes:
        """Protect END; the outer sender must then end its HTTP body.

        For a finite reply, call ``seal_finite_body`` once first, even when
        the body is empty.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        result = _call(inner.finish)
        self._inner = None
        return result

    def close(self) -> None:
        """Stop without an END record."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.close()
            self._inner = None


class SseSplitter:
    """Split app bytes into complete LF-normalized SSE blocks.

    ``max_block_len`` counts bytes; use the ``max_body_len`` of the server. A
    longer block raises ``limit_exceeded`` and closes the splitter.
    """

    __slots__ = ("_inner",)

    def __init__(self, max_block_len: int) -> None:
        self._inner: _native.SseSplitter | None = _native.SseSplitter(max_block_len)

    def feed(self, data: bytes, offset: int = 0, max_bytes: int | None = None) -> tuple[int, bytes | None]:
        """Read at most ``max_bytes`` bytes from ``data[offset:]`` and return at most one block.

        The byte count is relative to ``offset``; add it to ``offset`` before
        the next call. Without ``max_bytes``, the input limit is the rest of
        ``data``.
        """
        inner = self._inner
        if inner is None:
            raise StateError()
        return _call(inner.feed, _as_bytes(data), offset, max_bytes)

    def finish(self) -> None:
        """Discard an incomplete final block and close the splitter."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.finish()
            self._inner = None

    def close(self) -> None:
        """Release the splitter and discard any incomplete block."""
        inner = self._inner  # read once: another thread can clear it
        if inner is not None:
            inner.close()
            self._inner = None


_T = TypeVar("_T")
_STATE_ERRORS = frozenset({"continuation already consumed", "object is in use by another call"})


def _call(function: Callable[..., _T], *args: object) -> _T:
    try:
        return function(*args)
    except _native.NativeError as error:
        code, message = error.args
        raise ProtocolError(code, message) from None
    except RuntimeError as error:
        # native/src/lib.rs raises these texts for a used or closed object and for a second call at the same time.
        if str(error) in _STATE_ERRORS:
            raise StateError(str(error)) from None
        raise
    except UnicodeEncodeError:
        # Text from os.environ can hold a lone surrogate. Then this error holds the whole text, and the text can
        # be a private key. So raise after this block: then the new error has no context.
        pass
    raise ProtocolError("invalid_configuration", "invalid configuration")


def _as_bytes(value: bytes) -> bytes:
    """Return a bytes-like value as bytes. Raise ``TypeError`` for another type."""
    # bytes(x) reads __bytes__ and __index__ before the buffer: bytes(5) gives five zero bytes, and so does
    # bytes(numpy.int64(5)). memoryview() takes only the buffer, and refuses a type that has none.
    return value if type(value) is bytes else bytes(memoryview(value))


def _ascii(value: str, field: str) -> bytes:
    try:
        return value.encode("ascii")
    except UnicodeEncodeError:
        # This error holds the whole text, and a query can hold a token. So raise after this block, with no context.
        pass
    msg = f"{field} must contain ASCII characters only"
    raise ValueError(msg)


def _export_headers(headers: Sequence[Header]) -> list[tuple[str, str]]:
    return [(field.name, field.value) for field in headers]


def _import_headers(headers: Sequence[tuple[str, str]]) -> tuple[Header, ...]:
    return tuple(Header(name=name, value=value) for name, value in headers)


__all__ = [
    "BINDING_ABI_VERSION",
    "HARD_MAX_REQUEST_BYTES",
    "PACKAGE_VERSION",
    "PROTOCOL_ID",
    "STREAM_DATA_LEN",
    "AuthenticatedRequest",
    "AuthenticatedStreamRequest",
    "CheckedRecord",
    "Client",
    "Header",
    "KeyPair",
    "Limits",
    "Method",
    "OpenedRequest",
    "OpenedStreamRequest",
    "PreparsedRequest",
    "PreparsedStreamRequest",
    "ProtectedRequest",
    "ProtocolError",
    "Request",
    "RequestHead",
    "Response",
    "ResponseOpener",
    "ResponseSealer",
    "Server",
    "ServerKey",
    "SseSplitter",
    "StateError",
    "StreamRequestSealer",
    "StreamResponseRight",
    "generate_key_pair",
    "public_key_from_private",
]
