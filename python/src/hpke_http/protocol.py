"""Python API of the protocol. The shared Rust engine does all the work.

This API makes no network call. Keys are PEM text. ``ProtocolError.code`` is
language-neutral and safe for control flow. A ``ProtocolError`` message never
contains credentials, clear text, or encrypted bytes.

A client calls :meth:`Client.protect` for a whole body, or :meth:`Client.begin`
for an upload in parts. Each gives a :class:`ResponseReader` for the one reply.

A server does these steps:

1. :class:`StartReader` reads the start of the request.
2. :meth:`Server.authenticate` checks it with the PSK of ``start.psk_id``.
3. Reserve ``authenticated.replay_id`` in the replay store. Give the answer to
   :meth:`Authenticated.admit`. If the store fails, call
   :meth:`Authenticated.refuse` with 503.
4. Compare ``admitted.head.authority`` and ``admitted.head.path`` with your
   policy.
5. ``admitted.reader`` reads the body. Give the request to the app only after
   the loop over ``reader.finish()`` ends. If the head has no
   ``content-length`` and the clear body is not empty, add its size.
6. ``admitted.right`` protects one reply.

Steps 1 to 3 can raise :class:`RefusalError`. It has what you send to the
client. To refuse a request in a later step, send ``right.protect(status)``.
If you reply before the end of the outer body, your HTTP server must then read
the rest and drop it for a limited time, or close the connection: see
"Resources" in
https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties.

A socket is a protected WebSocket. It runs inside an outer WebSocket that you
open. :meth:`Client.connect` gives the first message, and
:meth:`SocketOpening.read` reads the answer. The server uses
:meth:`RequestStart.from_message`, :meth:`Server.authenticate_socket`, and
:class:`AdmittedSocket`. Then each side has a :class:`SocketReader` and a
:class:`SocketWriter`. The timers and the close codes are your work: see
https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket.

Threads can share one ``Client`` or ``Server``. Their ``close()`` stops new
calls; a call that runs at that time still ends normally. Use each other object
from one thread at a time: a second call at the same time raises ``StateError``.
Any thread can call ``close()`` of these other objects at any time. A call that
runs at that time then raises ``StateError``, gives no output, and releases the
native state when it ends. An error of the engine closes the object, with two
exceptions: an answer that is not valid keeps its :class:`ResponseRight` or
:class:`AdmittedSocket`, and a wrong argument keeps its :class:`SocketWriter`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import version
from typing import NamedTuple, Self, TypeVar

from hpke_http import _native

PACKAGE_VERSION = version("hpke_http")
if _native.VERSION != PACKAGE_VERSION:
    raise ImportError(f"hpke-http {PACKAGE_VERSION} has an engine of version {_native.VERSION}")


class Method(StrEnum):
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
    """One HTTP field. A repeated name gives one entry for each value, in order.

    ``name`` is in lowercase: the engine refuses ``Content-Type``. ``value`` has only
    printable ASCII and tabs, with no space or tab at its start or end.
    """

    name: str
    value: str


@dataclass(frozen=True, slots=True)
class RequestHead:
    """The head of a request: from the app on the client, and checked on the server.

    ``authority`` is an RFC 3986 host with an optional decimal port and no user
    information. ``path`` is an absolute path with an optional query, or ``*``
    for ``OPTIONS``. On the server, ``headers`` starts with the ``date`` field
    that the client library wrote.
    """

    method: Method
    authority: str
    path: str
    headers: tuple[Header, ...] = ()


@dataclass(frozen=True, slots=True)
class Response:
    """One whole finite reply. ``status`` is from 200 to 599."""

    status: int
    headers: tuple[Header, ...] = ()
    body: bytes = b""


@dataclass(frozen=True, slots=True)
class ResponseHead:
    """The head of a reply with server-sent events (SSE)."""

    status: int
    headers: tuple[Header, ...] = ()


@dataclass(frozen=True, slots=True)
class Limits:
    """Limits of one client or server, in bytes. The defaults come from the engine.

    ``max_body_len`` is for a finite reply, one SSE event that the server
    writes or ``iter_sse()`` gives, one message that a socket receives, and a
    request body that the library holds whole: ``Client.protect`` and
    ``read_to_end``. ``max_header_bytes`` and ``max_header_count`` are for all
    fields of one message. ``max_target_len`` is for the authority and the path
    together, and ``max_request_bytes`` for the clear body of one request: it
    must be at least one. A client or a server refuses a value above its hard
    maximum: see
    https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#current-engine-limits.
    """

    max_body_len: int = _native.DEFAULT_MAX_BODY_LEN
    max_header_bytes: int = _native.DEFAULT_MAX_HEADER_BYTES
    max_header_count: int = _native.DEFAULT_MAX_HEADER_COUNT
    max_target_len: int = _native.DEFAULT_MAX_TARGET_LEN
    max_request_bytes: int = _native.DEFAULT_MAX_REQUEST_BYTES


DEFAULT_LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class KeyPair:
    """One key pair as PEM text.

    Python cannot erase a string in place, so move ``private_key`` into
    protected storage and do not keep other copies.
    """

    private_key: str = field(repr=False)
    public_key: str


class ProtocolError(Exception):
    """A check of the engine failed, or a value that you gave is not valid. See ``code``.

    ``code`` has the same text in each language, so use it in your program. The table of
    error codes gives the cause of each one:
    https://github.com/dualeai/hpke-http/blob/main/README.md#error-codes
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _whole(value: object, name: str, bits: int) -> int:
    """Refuse what PyO3 changes or answers with another error. The engine checks the range."""
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ProtocolError("invalid_configuration", f"{name} is outside the supported range")
    return value


def _native_limits(limits: Limits) -> tuple[int, int, int, int, int]:
    """Return the limits in the order of the Rust extension."""
    return (
        _whole(limits.max_body_len, "max_body_len", 63),
        _whole(limits.max_header_bytes, "max_header_bytes", 63),
        _whole(limits.max_header_count, "max_header_count", 63),
        _whole(limits.max_target_len, "max_target_len", 63),
        _whole(limits.max_request_bytes, "max_request_bytes", 63),
    )


class StateError(ProtocolError):
    """An object is closed or already used, another call uses it now, or the call is not valid now.

    The code is ``state_consumed``. The HTTP adapters also raise it for an SSE
    reply outside ``stream()``, for a second body reader, for a closed client or
    endpoint, and for an endpoint on another event loop.
    """

    def __init__(self, message: str = "the object is closed or already used") -> None:
        super().__init__("state_consumed", message)


class RefusalError(ProtocolError):
    """The server refuses a request. It has what you send to the client.

    If ``reply`` is ``None``, send a plain reply with ``status`` and no body.
    If not, send ``reply`` as the body of an outer reply with status 200 and
    :data:`hpke_http.RESPONSE_MEDIA_TYPE`; ``status`` is the status inside.
    ``code`` is for the log of the server. Do not send it.

    It can come before the end of the outer body: the docstring of
    :mod:`hpke_http.protocol` says what to do with the rest.

    On a socket, send ``reply`` as a message, if there is one, and close the
    outer WebSocket with ``close_code``.
    """

    def __init__(self, code: str, message: str, status: int, reply: bytes | None, close_code: int) -> None:
        super().__init__(code, message)
        self.status = status
        self.reply = reply
        self.close_code = close_code


def generate_key_pair(key_id: int) -> KeyPair:
    """Generate a server key pair. The public key file also holds ``key_id``.

    The ID is a number from 0 to 255. It is public, and each request shows it.
    Give an ID to a new key only after you deleted the old private key with
    this ID.

    Raises:
        ProtocolError: ``invalid_configuration`` for another ID,
            ``entropy_unavailable`` if the platform cannot provide secure
            entropy, or ``crypto_failure`` if the crypto library fails.
    """
    private_key, public_key = _call(_native.native_generate_key_pair, _whole(key_id, "key_id", 8))
    return KeyPair(private_key=private_key, public_key=public_key)


def public_key_from_private(private_key: str, key_id: int) -> str:
    """Return the public key file of a server private key file, as PEM text.

    A server private key file holds no key ID. So give the ID of this key: the
    ID in its public key file or key record. With that ID, the result is the
    public key file that :func:`generate_key_pair` gave for this key. Another
    ID gives a file for the same key, not a new key.

    Raises:
        ProtocolError: ``invalid_configuration`` if the text is not one valid
            server private key file, or if the ID is not from 0 to 255.
        TypeError: if ``private_key`` is not ``str``.
    """
    return _call(_native.native_public_key_from_private, private_key, _whole(key_id, "key_id", 8))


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
    def key_id(self) -> int:
        """Public ID of this key, from 0 to 255."""
        return self._inner.key_id

    @property
    def expires_at(self) -> int | None:
        """Unix second from which the key is not valid, or ``None`` for a pinned key."""
        return self._inner.expires_at

    @property
    def use_for_s(self) -> int | None:
        """The lease in seconds, or ``None`` for a pinned key.

        A :class:`Client` counts it from the :meth:`from_record` call. For your own
        GET, count it from before the GET.
        """
        return self._inner.use_for_s


class Client:
    """A client for one server key and one PSK. Use it for many requests and sockets.

    ``server_key`` comes from :meth:`ServerKey.from_record` or
    :meth:`ServerKey.pinned`. A key from a record gives ``expired_key`` after
    its lease or end date. The PSK has at least 32 secret random bytes: use
    48. Its public ID has 1 to 255 bytes and must not equal it. The client
    copies both; a close cannot clear byte strings that the caller keeps.

    Raises:
        ProtocolError: ``invalid_configuration`` for a wrong PSK, PSK ID, or
            limit.
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        server_key: ServerKey,
        psk: bytes,
        psk_id: bytes,
        *,
        limits: Limits = DEFAULT_LIMITS,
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

    def _open(self) -> _native.Client:
        inner = self._inner  # read once: another thread can close the client
        if inner is None:
            raise StateError("client is closed")
        return inner

    def protect(self, head: RequestHead, body: bytes = b"") -> tuple[bytes, ResponseReader]:
        """Protect one whole request. Return the outer body and the reader of the reply.

        Each call gives other bytes. To send a request again, call this method
        again; do not send the same bytes again.

        Raises:
            ProtocolError: ``expired_key`` after the lease or the end date of the key,
                ``invalid_configuration`` for a field that is not valid or a body
                that does not have the size in ``content-length``, or
                ``limit_exceeded``.
            ValueError: If the authority or the path has a character that is not ASCII.
            StateError: If the client is closed.
        """
        wire, reader = _call(self._open().protect, *_export_head(head), _as_bytes(body))
        return wire, ResponseReader(reader)

    def begin(self, head: RequestHead) -> tuple[RequestWriter, ResponseReader, bytes]:
        """Start an upload in parts. Return the writer, the reader of the reply, and the first bytes to send.

        The first bytes hold the whole head, so the server can refuse the
        request before the upload. Read the reply also while you send. If a
        refusal comes first, stop the upload.

        Raises:
            ProtocolError: ``expired_key`` after the lease or the end date of the key,
                ``invalid_configuration`` for a field that is not valid, or
                ``limit_exceeded``.
            ValueError: If the authority or the path has a character that is not ASCII.
            StateError: If the client is closed.
        """
        writer, reader, first = _call(self._open().begin, *_export_head(head))
        return RequestWriter(writer), ResponseReader(reader), first

    def connect(self, head: SocketHead) -> tuple[SocketOpening, bytes]:
        """Start a socket. Return the state that waits for the answer, and the first message to send.

        Raises:
            ProtocolError: ``expired_key`` after the lease or the end date of the key,
                ``invalid_configuration`` for a field that is not valid, or
                ``limit_exceeded``.
            ValueError: If the authority or the path has a character that is not ASCII.
            StateError: If the client is closed.
        """
        opening, first = _call(
            self._open().connect,
            _ascii(head.authority, "authority"),
            _ascii(head.path, "path"),
            _export_headers(head.headers),
        )
        return SocketOpening(opening), first

    @property
    def closed(self) -> bool:
        """Whether this client is closed."""
        return self._inner is None

    def close(self) -> None:
        """Close the client and clear its copy of the PSK.

        A call that runs in another thread at that time keeps the copy until it ends.
        """
        self._inner = None

    def __enter__(self) -> Self:
        self._open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


class RequestWriter:
    """Writes the body of one upload."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.RequestWriter) -> None:
        self._inner = inner

    def push(self, part: bytes) -> bytes:
        """Return the protected bytes of the whole part. Send them at once.

        Each call has a cost of its own, so join parts of a few bytes before.
        More bytes than ``content-length`` or the limit give ``limit_exceeded``.
        """
        return _call(self._inner.push, _as_bytes(part))

    def finish(self) -> bytes:
        """Return the last bytes. Without them the server refuses the request.

        A body shorter than ``content-length`` gives ``invalid_configuration``.
        """
        return _call(self._inner.finish)

    def close(self) -> None:
        """Stop the upload. The server then refuses the request."""
        self._inner.close()


# What a ResponseReader gives.
ResponsePart = ResponseHead | bytes | Response


class ResponseReader:
    """Reads the reply to one request, from body parts of any size.

    For server-sent events (SSE), the first part is a :class:`ResponseHead`, and
    each later part is ``bytes``: clear bytes of the event stream. An event can
    come in many parts; :class:`SseSplitter` joins them. For any other reply,
    the one part is a :class:`Response`, and it comes from :meth:`finish`.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ResponseReader) -> None:
        self._inner = inner

    def feed(self, data: bytes) -> Iterator[ResponsePart]:
        """Yield each part that ``data`` completes. Loop to the end: the loop does the work.

        An error closes the reader: ``authentication_failed``, ``malformed_envelope``,
        or ``limit_exceeded``.
        """
        return map(_import_part, _feed(self._inner.feed, _as_bytes(data)))

    def finish(self) -> Iterator[ResponsePart]:
        """Call this at the end of the outer body. It yields each last part.

        The reply is whole only when the loop ends with no error. Do not call
        it for a body that a lost connection cut.
        """
        return map(_import_part, _finish(self._inner.finish))

    def close(self) -> None:
        """Stop the check of the reply."""
        self._inner.close()


class Server:
    """A server that gives one key to clients and also accepts other keys.

    All keys are PEM text. ``public_key`` is the signed key record of the
    private key, or its public key file. It gives the key ID. Each
    ``accepted_keys`` pair holds a private key and then its key record or
    public key file. Two files that do not belong together, or two keys with
    one ID, raise ``invalid_configuration``. The server does not check the
    signature or the end date of a record: check the live record with
    ``python -m hpke_http.keys show``.
    """

    __slots__ = ("_inner",)

    def __init__(
        self,
        private_key: str,
        public_key: str,
        *,
        limits: Limits = DEFAULT_LIMITS,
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

    def _open(self) -> _native.Server:
        inner = self._inner  # read once: another thread can close the server
        if inner is None:
            raise StateError("server is closed")
        return inner

    def authenticate(self, start: RequestStart, psk: bytes | None) -> Authenticated:
        """Check the start of a request. ``psk`` is the PSK of ``start.psk_id``, or ``None`` if there is none.

        This uses ``start`` up, but a ``TypeError`` for ``psk`` does not.

        Raises:
            RefusalError: with status 422 and no ``reply`` if the start does
                not open. With status 503 and no ``reply`` for a fault of the
                server: ``invalid_credential`` for a PSK that is too short or
                equals its ID, ``clock_unavailable``, or
                ``entropy_unavailable``. With a ``reply`` for a request that
                opens and is not good.
            StateError: If the server is closed.
        """
        key = None if psk is None else _as_bytes(psk)
        native = start._inner  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        return Authenticated(_call(self._open().authenticate, native, key))

    def authenticate_socket(self, start: RequestStart, psk: bytes | None) -> AuthenticatedSocket:
        """Check the start of a socket, which comes from :meth:`RequestStart.from_message`.

        The arguments and errors are those of :meth:`authenticate`.
        """
        key = None if psk is None else _as_bytes(psk)
        native = start._inner  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        return AuthenticatedSocket(_call(self._open().authenticate_socket, native, key))

    @property
    def key_record(self) -> bytes | None:
        """Return the raw bytes for the body of a key GET, or ``None`` if ``public_key`` is a public key file.

        Raises:
            StateError: If the server is closed.
        """
        return self._open().key_record

    @property
    def closed(self) -> bool:
        """Whether this server is closed."""
        return self._inner is None

    def close(self) -> None:
        """Close the server and release its private keys.

        A call that runs in another thread at that time keeps them until it ends.
        """
        self._inner = None

    def __enter__(self) -> Self:
        self._open()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


class RequestStart:
    """The complete start of a request. No check used a key yet."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.RequestStart) -> None:
        self._inner = inner

    @classmethod
    def from_message(cls, message: bytes) -> Self:
        """Read the first message of a client socket. It holds the whole start.

        Raises:
            RefusalError: with status 400 and no ``reply``.
        """
        return cls(_call(_native.RequestStart.from_message, _as_bytes(message)))

    @property
    def psk_id(self) -> bytes:
        """The PSK ID, for the lookup of the PSK. Nothing proved it yet."""
        return self._inner.psk_id


class StartReader:
    """Reads the start of a request, from body parts of any size."""

    __slots__ = ("_inner",)

    def __init__(self) -> None:
        self._inner = _native.StartReader()

    def feed(self, data: bytes, offset: int = 0) -> tuple[int, RequestStart | None]:
        """Read ``data[offset:]``. Return the number of bytes used, and the start when it is complete.

        Give the bytes that are left to the :class:`RequestReader`. ``None``
        means that the start needs more bytes.

        Raises:
            RefusalError: with status 400 and no ``reply``.
        """
        used, start = _call(self._inner.feed, _as_bytes(data), offset)
        return used, None if start is None else RequestStart(start)

    def finish(self) -> RequestStart:
        """Call at the end of the outer body, if :meth:`feed` gave no start.

        Raises:
            RefusalError: with status 400 and no ``reply`` for a start that is cut.
        """
        return RequestStart(_call(self._inner.finish))


class Authenticated:
    """A request with a good start. It gives no clear byte before :meth:`admit`."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.Authenticated) -> None:
        self._inner = inner

    @property
    def replay_id(self) -> bytes:
        """The 32-byte key for one reservation in the replay store."""
        return self._inner.replay_id

    @property
    def retain_until(self) -> int:
        """The Unix second at which the reservation can end.

        Add the largest clock difference between the workers and the store.
        """
        return self._inner.retain_until

    def admit(self, *, accepted: bool) -> Admitted:
        """Give the answer of the replay store. This uses the object up.

        ``accepted`` is ``True`` only if the store had no entry for
        :attr:`replay_id` and holds it now.

        Raises:
            RefusalError: with a ``reply``.
        """
        (method, authority, path, headers), reader, right = _call(self._inner.admit, accepted)
        head = RequestHead(Method(method), authority.decode("ascii"), path.decode("ascii"), _import_headers(headers))
        return Admitted(head, RequestReader(reader), ResponseRight(right))

    def refuse(self, status: int) -> bytes:
        """Return a protected reply with only a status from 300 to 599, for example 503 for a store that fails.

        This uses the object up.
        """
        return _call(self._inner.refuse, _whole(status, "status", 16))

    def close(self) -> None:
        """Drop the request."""
        self._inner.close()


class RequestReader:
    """Reads the body of a request, from body parts of any size."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.RequestReader) -> None:
        self._inner = inner

    def feed(self, data: bytes) -> Iterator[bytes]:
        """Yield the clear bytes in ``data``. Loop to the end: the loop does the work.

        The error codes are ``authentication_failed``, ``malformed_envelope``,
        and ``limit_exceeded``. Then send ``right.protect(400)``.
        """
        return _feed(self._inner.feed, _as_bytes(data))

    def finish(self) -> Iterator[bytes]:
        """Call this at the end of the outer body. It yields the last clear bytes.

        The request is whole only when the loop ends with no error. Only then
        give it to the app.
        """
        return _finish(self._inner.finish)

    def read_to_end(self, data: bytes) -> bytes:
        """Read a body that you hold whole. ``data`` has all bytes after the start.

        The clear body must fit ``max_body_len``, because it stays in memory.
        """
        return _call(self._inner.read_to_end, _as_bytes(data))

    def close(self) -> None:
        """Stop reading."""
        self._inner.close()


class ResponseRight:
    """The right to protect one reply to one request.

    It does not need the body, so a refusal can come before the end of an
    upload: the docstring of :mod:`hpke_http.protocol` says what to do with the
    rest. A reply that is not valid gives an error and keeps the right, so you
    can send another one.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ResponseRight) -> None:
        self._inner = inner

    def protect(self, status: int, headers: Sequence[Header] = (), body: bytes = b"") -> bytes:
        """Protect one whole reply. To refuse a request, give a status and nothing more.

        ``HEAD`` and statuses 204, 205, and 304 have no body. An SSE reply gives
        ``invalid_configuration``; use :meth:`begin`. But for ``HEAD``, use this
        method for each reply, also with ``content-type: text/event-stream``.
        """
        return _call(self._inner.protect, _whole(status, "status", 16), _export_headers(headers), _as_bytes(body))

    def begin(self, status: int, headers: Sequence[Header]) -> tuple[ResponseWriter, bytes]:
        """Start an SSE reply. Return its writer and the first bytes to send.

        It needs status 200, ``content-type: text/event-stream``, no
        ``content-length``, and a method other than ``HEAD``.
        """
        writer, first = _call(self._inner.begin, _whole(status, "status", 16), _export_headers(headers))
        return ResponseWriter(writer), first

    def close(self) -> None:
        """Drop the right."""
        self._inner.close()


class Admitted(NamedTuple):
    """A request that the replay store accepted. Compare the authority and the path of ``head`` with your policy now.

    ``head`` often has no ``content-length``, for example when the client
    compressed the body: count the clear bytes.
    """

    head: RequestHead
    reader: RequestReader
    right: ResponseRight


class ResponseWriter:
    """Writes the events of one SSE reply."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.ResponseWriter) -> None:
        self._inner = inner

    def seal_event(self, event: bytes) -> bytes:
        """Protect one event of :class:`SseSplitter`. Send the bytes at once.

        An error closes the writer: ``malformed_envelope`` for bytes that are not
        one event, or ``limit_exceeded``.
        """
        return _call(self._inner.seal_event, _as_bytes(event))

    def finish(self) -> bytes:
        """Return the last bytes. Without them the client reports a cut stream."""
        return _call(self._inner.finish)

    def close(self) -> None:
        """Stop with no end. The client then reports a cut stream."""
        self._inner.close()


class SseSplitter:
    """Split the bytes of an event stream into whole events, with LF line ends.

    ``max_block_len`` counts bytes; use the ``max_body_len`` of your limits. A
    longer event raises ``limit_exceeded``.
    """

    __slots__ = ("_inner",)

    def __init__(self, max_block_len: int) -> None:
        self._inner = _call(_native.SseSplitter, max_block_len)

    def feed(self, data: bytes, offset: int = 0, max_bytes: int | None = None) -> tuple[int, bytes | None]:
        """Read at most ``max_bytes`` bytes from ``data[offset:]`` and return at most one event.

        Also return the number of bytes used; add it to ``offset`` before the
        next call. Without ``max_bytes``, the input limit is the rest of ``data``.
        """
        return _call(self._inner.feed, _as_bytes(data), offset, max_bytes)

    def close(self) -> None:
        """Release the splitter and drop an event that is not complete."""
        self._inner.close()


@dataclass(frozen=True, slots=True)
class SocketHead:
    """The head of a socket request: from the app on the client, and checked on the server.

    ``headers`` can hold ``sec-websocket-protocol``, ``origin`` and other fields.
    The client library writes the version and allows no extension. On the
    server, ``headers`` starts with the fields that the client library wrote.
    """

    authority: str
    path: str
    headers: tuple[Header, ...] = ()


@dataclass(frozen=True, slots=True)
class SocketPing:
    """A ping of the peer. Reply with :meth:`SocketWriter.pong` and the same data."""

    data: bytes


@dataclass(frozen=True, slots=True)
class SocketPong:
    """The answer to a ping."""

    data: bytes


@dataclass(frozen=True, slots=True)
class SocketTooLong:
    """A message is longer than ``max_body_len``. End the socket with code 1009.

    The reader gives no message after it, but still gives the
    :class:`SocketClose` of the peer.
    """


@dataclass(frozen=True, slots=True)
class SocketClose:
    """The peer ended its direction. ``code`` is ``None`` if its Close has no code."""

    code: int | None
    reason: str = ""


# What a SocketReader gives: a text message, a binary message, or one of the classes.
SocketEvent = str | bytes | SocketPing | SocketPong | SocketTooLong | SocketClose


class SocketFaultError(ProtocolError):
    """The peer sent a bad message on a socket, and the reader reads no more.

    Send ``close_code`` in a Close, if you did not send one. Then close the
    outer WebSocket with 4400.
    """

    def __init__(self, code: str, message: str, close_code: int) -> None:
        super().__init__(code, message)
        self.close_code = close_code


class SocketOpening:
    """A client socket that waits for the first message of the server. Send nothing until then."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.SocketOpening) -> None:
        self._inner = inner

    def read(self, message: bytes) -> OpenSocket | Response:
        """Read the first message of the server. A :class:`Response` refuses the socket.

        After an error, send nothing, and close the outer WebSocket with 4400.
        """
        status, headers, body, both = _call(self._inner.read, _as_bytes(message))
        fields = _import_headers(headers)
        if both is None:
            return Response(status, fields, body)
        reader, writer = both
        return OpenSocket(fields, SocketReader(reader), SocketWriter(writer))

    def close(self) -> None:
        """Drop the socket."""
        self._inner.close()


class AuthenticatedSocket:
    """A socket request with a good start. It gives nothing of the request before :meth:`admit`."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.AuthenticatedSocket) -> None:
        self._inner = inner

    @property
    def replay_id(self) -> bytes:
        """The 32-byte key for one reservation in the replay store."""
        return self._inner.replay_id

    @property
    def retain_until(self) -> int:
        """See :attr:`Authenticated.retain_until`."""
        return self._inner.retain_until

    def admit(self, *, accepted: bool) -> AdmittedSocket:
        """Give the answer of the replay store. This uses the object up.

        Raises:
            RefusalError: with a ``reply``.
        """
        (authority, path, headers), inner = _call(self._inner.admit, accepted)
        head = SocketHead(authority.decode("ascii"), path.decode("ascii"), _import_headers(headers))
        return AdmittedSocket(head, inner)

    def refuse(self, status: int) -> bytes:
        """Return a protected reply with only a status from 300 to 599, for example 503 for a store that fails.

        This uses the object up.
        """
        return _call(self._inner.refuse, _whole(status, "status", 16))

    def close(self) -> None:
        """Drop the socket."""
        self._inner.close()


class AdmittedSocket:
    """A socket request that the replay store accepted.

    Compare the authority and the path of ``head`` with your policy, and ask the
    app. An answer that is not valid gives an error and keeps the object, so you
    can give another one.
    """

    __slots__ = ("_inner", "head")

    def __init__(self, head: SocketHead, inner: _native.AdmittedSocket) -> None:
        self.head = head
        self._inner = inner

    def accept(self, headers: Sequence[Header] = ()) -> tuple[SocketReader, SocketWriter, bytes]:
        """Open the socket. Return its two directions and the first message to send.

        ``sec-websocket-protocol`` can name one subprotocol that the client
        asked for.
        """
        reader, writer, first = _call(self._inner.accept, _export_headers(headers))
        return SocketReader(reader), SocketWriter(writer), first

    def refuse(self, status: int, headers: Sequence[Header] = (), body: bytes = b"") -> bytes:
        """Return a reply that refuses the socket. ``status`` is from 300 to 599.

        Send it in one message, and close the outer WebSocket with 1000.
        """
        return _call(self._inner.refuse, _whole(status, "status", 16), _export_headers(headers), _as_bytes(body))

    def close(self) -> None:
        """Drop the socket."""
        self._inner.close()


class SocketReader:
    """Reads the messages of the peer. After a fault or a :class:`SocketClose` it reads no more."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.SocketReader) -> None:
        self._inner = inner

    def read(self, message: bytes) -> SocketEvent | None:
        """Read one binary outer message. ``None`` means that a message goes on.

        Raises:
            SocketFaultError: for a bad message, and for a message after the Close.
        """
        event = _call(self._inner.read, _as_bytes(message))
        if event is None:
            return None
        match event:
            case ("ping", bytes(data), _):
                return SocketPing(data)
            case ("pong", bytes(data), _):
                return SocketPong(data)
            case ("too_long", _, _):
                return SocketTooLong()
            case ("close", str(reason), code):
                return SocketClose(code, reason)
            case (_, data, _):
                return data

    def near_limit(self) -> bool:
        """Whether the key of the peer is near its limit: see :meth:`SocketWriter.near_limit`."""
        return _call(self._inner.near_limit)

    def close(self) -> None:
        """Stop reading."""
        self._inner.close()


class SocketWriter:
    """Writes the messages of one side. Each call gives one outer message: send them in this order."""

    __slots__ = ("_inner",)

    def __init__(self, inner: _native.SocketWriter) -> None:
        self._inner = inner

    def send(self, message: str | bytes, at: int = 0) -> tuple[bytes, int | None]:
        """Write one frame of a message. Return the outer message, and the next ``at`` if the message goes on.

        Call it again with the same message and this number until the number is
        ``None``. A ping, a pong or the Close can go out between two frames.
        """
        if isinstance(message, str):
            return _call(self._inner.send_text, message, at)
        return _call(self._inner.send_binary, _as_bytes(message), at)

    def ping(self, data: bytes = b"") -> bytes:
        """Write a ping with at most 125 bytes."""
        return _call(self._inner.ping, _as_bytes(data))

    def pong(self, data: bytes) -> bytes:
        """Reply to a :class:`SocketPing` with its data."""
        return _call(self._inner.pong, _as_bytes(data))

    def end(self, code: int | None = 1000, reason: str = "") -> bytes:
        """Write the Close, which is the last message of this side.

        ``reason`` has at most 123 UTF-8 bytes. A code that no side can send
        gives ``invalid_configuration``, and the writer still works.
        """
        return _call(self._inner.end, _close_code(code), reason)

    @staticmethod
    def check_end(code: int | None, reason: str) -> None:
        """Raise the error of :meth:`end` for these values, if messages must go out before the Close."""
        _call(_native.SocketWriter.check_end, _close_code(code), reason)

    def near_limit(self) -> bool:
        """Whether the key of this side is near its limit of messages or bytes.

        The server then ends the socket with code 1001, and the client opens a
        new one.
        """
        return _call(self._inner.near_limit)

    def close(self) -> None:
        """Stop with no Close. The peer then reports a cut socket."""
        self._inner.close()


def _close_code(code: int | None) -> int | None:
    return None if code is None else _whole(code, "code", 16)


class OpenSocket(NamedTuple):
    """An open client socket. ``headers`` can name the subprotocol that the server chose."""

    headers: tuple[Header, ...]
    reader: SocketReader
    writer: SocketWriter


_T = TypeVar("_T")
_STATE_ERRORS = frozenset({"the object is closed or already used", "object is in use by another call"})


def _call(function: Callable[..., _T], *args: object) -> _T:
    try:
        return function(*args)
    except _native.NativeError as error:
        code, message = error.args
        raise ProtocolError(code, message) from None
    except _native.NativeRefusalError as error:
        raise RefusalError(*error.args) from None
    except _native.NativeSocketError as error:
        raise SocketFaultError(*error.args) from None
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


def _feed(feed: Callable[[bytes, int], tuple[int, _T | None]], data: bytes) -> Iterator[_T]:
    """Call an engine reader until it needs more bytes."""
    offset = 0
    while True:
        used, part = _call(feed, data, offset)
        if part is None:
            return
        offset += used
        yield part


def _finish(finish: Callable[[], _T | None]) -> Iterator[_T]:
    """Call an engine reader until it says that the message is whole."""
    while (part := _call(finish)) is not None:
        yield part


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


def _export_head(head: RequestHead) -> tuple[str, bytes, bytes, list[tuple[str, str]]]:
    return (
        head.method.value,
        _ascii(head.authority, "authority"),
        _ascii(head.path, "path"),
        _export_headers(head.headers),
    )


def _import_part(part: tuple[str, int, list[tuple[str, str]], bytes]) -> ResponsePart:
    kind, status, headers, body = part
    if kind == "sse":
        return body
    fields = _import_headers(headers)
    return ResponseHead(status, fields) if kind == "head" else Response(status, fields, body)


def _export_headers(headers: Sequence[Header]) -> list[tuple[str, str]]:
    return [(field.name, field.value) for field in headers]


def _import_headers(headers: Sequence[tuple[str, str]]) -> tuple[Header, ...]:
    return tuple(Header(name=name, value=value) for name, value in headers)


__all__ = [
    "PACKAGE_VERSION",
    "Admitted",
    "AdmittedSocket",
    "Authenticated",
    "AuthenticatedSocket",
    "Client",
    "Header",
    "KeyPair",
    "Limits",
    "Method",
    "OpenSocket",
    "ProtocolError",
    "RefusalError",
    "RequestHead",
    "RequestReader",
    "RequestStart",
    "RequestWriter",
    "Response",
    "ResponseHead",
    "ResponsePart",
    "ResponseReader",
    "ResponseRight",
    "ResponseWriter",
    "Server",
    "ServerKey",
    "SocketClose",
    "SocketEvent",
    "SocketFaultError",
    "SocketHead",
    "SocketOpening",
    "SocketPing",
    "SocketPong",
    "SocketReader",
    "SocketTooLong",
    "SocketWriter",
    "SseSplitter",
    "StartReader",
    "StateError",
    "generate_key_pair",
    "public_key_from_private",
]
