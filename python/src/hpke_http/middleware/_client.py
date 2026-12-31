"""The steps of one protected call that are the same for HTTPX2 and aiohttp."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Protocol, TypeVar

from hpke_http.middleware._discovery import (
    KEY_MEDIA_TYPE,
    read_key_record,
    same_origin,
    start,
    validate_client_configuration,
    validate_endpoint,
    validate_key_response,
    validate_target_origin,
    validate_trusted_roots,
)
from hpke_http.middleware._exchange import PUSH_LEN, CheckedStream, UploadError, write_request
from hpke_http.middleware._shared_key import KeyLease, SharedKey
from hpke_http.protocol import (
    Client,
    Header,
    Limits,
    Method,
    ProtocolError,
    RequestHead,
    RequestWriter,
    ResponseReader,
    ServerKey,
    StateError,
)
from hpke_http.transport import (
    REQUEST_MEDIA_TYPE,
    RESPONSE_MEDIA_TYPE,
    TransportError,
    filter_request_headers,
    filter_response_headers,
    validate_outer_response,
)

DEFAULT_GET_TIMEOUT_S = 10.0
_PLAIN_FIELDS = {"accept-encoding": "identity", "cache-control": "no-store"}
KEY_GET_FIELDS = {"accept": KEY_MEDIA_TYPE, **_PLAIN_FIELDS}
# Incremental asks a proxy to pass each part on at once. Source: https://www.rfc-editor.org/rfc/rfc10036.html
POST_FIELDS = {
    "accept": RESPONSE_MEDIA_TYPE,
    "content-type": REQUEST_MEDIA_TYPE,
    "incremental": "?1",
    **_PLAIN_FIELDS,
}


@dataclass(frozen=True, slots=True)
class OuterReply:
    """The outer reply of the HTTP library: its head, its raw body chunks, and how to close it."""

    status: int
    content_types: Sequence[str]
    content_encodings: Sequence[str]
    chunks: AsyncIterator[bytes]
    close: Callable[[], Awaitable[None]]


def reject_options(options: dict[str, Any], forbidden: set[str]) -> None:
    """Refuse outer HTTP options that the endpoint must control, and the proxy state of the environment."""
    if found := forbidden.intersection(options):
        raise ValueError(
            f"HPKEEndpoint refuses these options, because they can change the outer request or its end: "
            f"{', '.join(sorted(found))}"
        )
    if options.pop("trust_env", False) is not False:
        raise ValueError("HPKEEndpoint refuses trust_env, because the environment can add a proxy or credentials")


class EndpointCore(ABC):
    """The key of one HTTPS endpoint and its outer connection, shared by the clients of one event loop."""

    # What the HTTP library raises when a call fails.
    _network_errors: ClassVar[tuple[type[BaseException], ...]]

    def __init__(
        self, endpoint: str, trusted_roots: Sequence[str] | None, pinned_key: str | None, get_timeout_s: float
    ) -> None:
        """Check all arguments. Call this before the HTTP client exists, so that an error leaves none open."""
        self._url = validate_endpoint(endpoint)
        if (trusted_roots is None) == (pinned_key is None):
            raise TypeError("give one of trusted_roots and pinned_key")
        self._trusted_roots = () if trusted_roots is None else validate_trusted_roots(trusted_roots)
        pinned = None if pinned_key is None else ServerKey.pinned(pinned_key)
        self._key = SharedKey(self._fetch_key, get_timeout_s=get_timeout_s, pinned=pinned)

    @property
    def endpoint(self) -> str:
        """Return the URL of the endpoint."""
        return self._url

    @abstractmethod
    async def _get(self, headers: dict[str, str]) -> OuterReply:
        """Send the key GET, with no redirect, cookie, or credential. ``get_timeout_s`` is its only time limit."""

    @abstractmethod
    async def _close_http(self) -> None:
        """Close the outer connections. A cancel must not leave one open: a later close can do nothing."""

    async def _fetch_key(self) -> ServerKey:
        try:
            reply = await self._get(KEY_GET_FIELDS)
        except self._network_errors as error:
            raise TransportError("discovery_network", "key GET failed") from error
        try:
            validate_key_response(reply.status, reply.content_types, reply.content_encodings)
            return await read_key_record(reply.chunks, self._trusted_roots)
        except self._network_errors as error:
            raise TransportError("discovery_network", "key GET failed") from error
        finally:
            await reply.close()

    async def get_key(self) -> KeyLease:
        """Return the server key with its lease. Callers that need it at the same time share one key GET.

        The lease has ``server_key`` and ``valid()``. The lease can end before you
        start a POST: call ``valid()`` just before. A pinned key needs no GET, and
        its lease does not end. A closed endpoint raises
        ``StateError``, also in a caller that waits for the GET. A GET that takes
        longer than ``get_timeout_s`` raises ``TimeoutError``.
        """
        return await self._key.get()

    def check_open(self) -> None:
        """Raise ``StateError`` after a close."""
        self._key.check_open()

    async def _shutdown(self) -> None:
        self._key.check_loop()
        # A cancel can stop a close, so a second close runs each step again.
        try:
            await self._key.aclose()
        finally:
            await self._close_http()


class Closable(Protocol):
    """An open reply or an open socket."""

    async def aclose(self) -> None:
        """Close it now."""


class CheckedReply:
    """A reply of ``stream()``: its checked head, and its body, which you read one time.

    ``mode`` is ``"sse"`` or ``"finite"``. The wrong reader or a second reader
    raises ``StateError``.
    """

    def __init__(self, driver: CheckedStream, registry: set[Closable]) -> None:
        self._driver = driver
        self._registry = registry
        self.mode = driver.mode
        registry.add(self)

    async def read(self) -> bytes:
        """Return the finite body. All its checks passed."""
        return await self._driver.read()

    def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield each whole checked event.

        Only a loop to its end checks the end of the reply. A later event can fail
        after earlier events were yielded.
        """
        return self._driver.iter_sse()

    async def aclose(self) -> None:
        """Release the outer reply and its native reader."""
        self._registry.discard(self)
        await self._driver.aclose()


_EndpointT = TypeVar("_EndpointT", bound=EndpointCore)
_UrlT = TypeVar("_UrlT")
_ReplyT = TypeVar("_ReplyT")


class ClientCore(Generic[_EndpointT, _UrlT, _ReplyT]):
    """Protected calls of one PSK through one endpoint."""

    _endpoint_type: ClassVar[type[EndpointCore]]

    def _configure(
        self, endpoint: _EndpointT, psk: bytes, psk_id: bytes, target_origin: str | None, limits: Limits
    ) -> None:
        """Check the arguments before the client makes an HTTP client of its own."""
        expected = self._endpoint_type
        if not isinstance(endpoint, expected):
            raise TypeError(f"endpoint must be {expected.__module__}.{expected.__name__}")
        if not isinstance(limits, Limits):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("limits must be hpke_http.Limits; the endpoint takes the limits of the connection pool")
        self._source = endpoint
        self._target_origin = validate_target_origin(target_origin, endpoint.endpoint)
        self._psk, self._psk_id = validate_client_configuration(psk, psk_id, limits)
        self._limits = limits
        self._closed = False
        self._streams: set[Closable] = set()

    def _check(self, method: str, url: str) -> Method:
        """Check one app request before its body is built, before a key GET, and before a read of its body."""
        self._check_open()
        if not same_origin(url, self._target_origin):
            raise TransportError("invalid_target", "the app URL has the wrong HTTPS origin")
        try:
            return Method(method.upper())
        except ValueError as error:
            raise ProtocolError("unsupported_method", "request method is not supported by hpke-http") from error

    def _head(self, method: str, url: str, authority: str, path: str, fields: Iterable[tuple[str, str]]) -> RequestHead:
        """Check one app request, and give its head with the fields that the protected request can hold."""
        known = self._check(method, url)
        return RequestHead(method=known, authority=authority, path=path, headers=filter_request_headers(fields))

    async def _exchange(
        self,
        client: Client,
        lease: KeyLease,
        head: RequestHead,
        body: bytes | AsyncGenerator[bytes, None],
        send: Callable[[AsyncGenerator[bytes, None], dict[str, str]], Awaitable[OuterReply]],
    ) -> tuple[CheckedStream, tuple[Header, ...]]:
        """Send one protected request with ``send``, and check the head of its reply.

        ``send`` gets the outer body and the outer fields. Get ``client`` and ``lease`` from ``_make_client()`` before
        you build a body that can be used once.
        """
        (writer, reader, first), lease = await start(
            client, lease, self._make_client, lambda client: self._begin(client, head, body)
        )
        fields = POST_FIELDS
        if writer is None:
            fields = {**POST_FIELDS, "content-length": str(len(first))}
            body = b""  # Do not hold the clear bytes until the reply comes.
        chunks = _one_chunk(body) if isinstance(body, bytes) else body
        failure = UploadError()
        try:
            self._check_open()
            reply = await send(write_request(writer, first, chunks, lease, failure, self._check_open), fields)
            driver = CheckedStream(reader, reply.chunks, reply.close, self._limits.max_body_len)
            try:
                validate_outer_response(reply.status, reply.content_types, reply.content_encodings)
                await driver.start()
                if self._closed:
                    raise StateError("client is closed")
                return driver, filter_response_headers((field.name, field.value) for field in driver.reply.headers)
            except BaseException:
                await driver.aclose()
                raise
        except BaseException as error:
            reader.close()
            # The error of the app body, of its limits, or of the lease says more than the error of the library.
            if isinstance(error, Exception) and failure.error is not None and failure.error is not error:
                raise failure.error from error
            raise
        finally:
            # The HTTP library can still run the body in a task of its own, and a push can still run in a worker
            # thread. close() is safe then: that push gives no bytes.
            if writer is not None:
                writer.close()

    def _begin(
        self, client: Client, head: RequestHead, body: bytes | AsyncGenerator[bytes, None]
    ) -> tuple[RequestWriter | None, ResponseReader, bytes]:
        """Write the start of one request. Without a writer, it is the whole request.

        Each part of an upload has a cost of its own, so a small body goes out with its head. A body that ``protect()``
        would refuse goes in parts: it then gets the limits and the errors of an upload.
        """
        if (
            isinstance(body, bytes)
            and len(body) <= min(PUSH_LEN, self._limits.max_body_len, self._limits.max_request_bytes)
            and all(field.value == str(len(body)) for field in head.headers if field.name == "content-length")
        ):
            wire, reader = client.protect(head, body)
            return None, reader, wire
        return client.begin(head)

    def _check_open(self) -> None:
        if self._closed:
            raise StateError("client is closed")
        self._source.check_open()

    async def _make_client(self) -> tuple[Client, KeyLease]:
        """Make the client of one call, with the key of the current lease."""
        lease = await self._source.get_key()
        # The close erases the PSK, and it can come during the key GET.
        self._check_open()
        return Client(lease.server_key, self._psk, self._psk_id, limits=self._limits), lease

    async def _close_calls(self) -> None:
        """Drop the PSK, and close the open replies and sockets.

        A call that waits for its reply raises ``StateError`` later.
        """
        self._closed = True
        self._psk = b""
        for stream in tuple(self._streams):
            await stream.aclose()

    # Each adapter sends one protected request and checks the complete reply, with the options of its library.
    request: Callable[..., _ReplyT]

    def get(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``GET`` request."""
        return self.request("GET", url, **options)

    def options(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``OPTIONS`` request."""
        return self.request("OPTIONS", url, **options)

    def head(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``HEAD`` request."""
        return self.request("HEAD", url, **options)

    def post(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``POST`` request."""
        return self.request("POST", url, **options)

    def put(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``PUT`` request."""
        return self.request("PUT", url, **options)

    def patch(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``PATCH`` request."""
        return self.request("PATCH", url, **options)

    def delete(self, url: _UrlT, **options: Any) -> _ReplyT:
        """Send one protected ``DELETE`` request."""
        return self.request("DELETE", url, **options)


async def _one_chunk(body: bytes) -> AsyncGenerator[bytes, None]:
    yield body
