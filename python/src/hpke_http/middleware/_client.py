"""The steps of one protected call that are the same for HTTPX and aiohttp."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from hpke_http.middleware._discovery import (
    KEY_MEDIA_TYPE,
    read_key_record,
    same_origin,
    start_request,
    validate_client_configuration,
    validate_endpoint,
    validate_key_response,
    validate_target_origin,
    validate_trusted_roots,
)
from hpke_http.middleware._records import CheckedStream, RequestEnd, seal_request
from hpke_http.middleware._shared_key import FixedLease, KeyLease, SharedKey
from hpke_http.protocol import (
    Client,
    Header,
    Limits,
    Method,
    ProtocolError,
    RequestHead,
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

DEFAULT_LIMITS = Limits()
DEFAULT_GET_TIMEOUT_S = 10.0
_PLAIN_FIELDS = {"accept-encoding": "identity", "cache-control": "no-store"}
KEY_GET_FIELDS = {"accept": KEY_MEDIA_TYPE, **_PLAIN_FIELDS}
POST_FIELDS = {"accept": RESPONSE_MEDIA_TYPE, "content-type": REQUEST_MEDIA_TYPE, **_PLAIN_FIELDS}


@dataclass(frozen=True, slots=True)
class OuterReply:
    """The outer reply of the HTTP library: its head, its raw body chunks, and how to close it."""

    status: int
    content_types: Sequence[str]
    content_encodings: Sequence[str]
    chunks: AsyncIterator[bytes]
    close: Callable[[], Awaitable[None]]


def reject_options(options: dict[str, Any], forbidden: set[str]) -> None:
    """Refuse outer HTTP options that add credentials or request state, and the proxy state of the environment."""
    if found := forbidden.intersection(options):
        raise ValueError(f"outer transport cannot use request defaults or credentials: {', '.join(sorted(found))}")
    if options.pop("trust_env", False) is not False:
        raise ValueError("outer transport cannot use ambient proxy or netrc state: trust_env")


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
        self._trusted_roots: tuple[str, ...] = ()
        self._pinned: FixedLease | None = None
        if pinned_key is not None:
            self._pinned = FixedLease(ServerKey.pinned(pinned_key), 0.0, 0.0)
        elif trusted_roots is not None:
            self._trusted_roots = validate_trusted_roots(trusted_roots)
        # Also for a pinned key: it checks the timeout and the event loop, and holds the closed state.
        self._key = SharedKey(self._fetch_key, get_timeout_s=get_timeout_s)

    @property
    def endpoint(self) -> str:
        """Return the URL of the endpoint."""
        return self._url

    @abstractmethod
    async def _get(self, headers: dict[str, str]) -> OuterReply:
        """Send the key GET, with no redirect, cookie, or credential. ``get_timeout_s`` is its only time limit."""

    @abstractmethod
    async def _close_http(self) -> None:
        """Close the outer connections."""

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
        """Get a lease and share a needed GET with other callers.

        The lease has ``server_key`` and ``valid()``.
        Its remaining life can end before the caller starts a POST. A pinned key
        needs no GET, and its lease does not end. A closed endpoint raises
        ``StateError``, also in a caller that waits for the GET. A GET that takes
        longer than ``get_timeout_s`` raises ``TimeoutError``.
        """
        if self._pinned is None:
            return await self._key.get()
        self._key.check_loop()
        self.check_open()
        return self._pinned

    def check_open(self) -> None:
        """Raise ``StateError`` after a close."""
        self._key.check_open()

    async def _shutdown(self) -> None:
        self._key.check_loop()
        # Each step can run twice, so a second close completes one that was cancelled.
        try:
            await self._key.aclose()
        finally:
            await self._close_http()


class CheckedReply:
    """Checked response head plus one context-owned body reader.

    ``mode`` is ``"sse"`` or ``"finite"``. The wrong reader or a second reader
    raises ``StateError``.
    """

    def __init__(self, driver: CheckedStream, registry: set[CheckedReply]) -> None:
        self._driver = driver
        self._registry = registry
        self.mode = driver.mode
        registry.add(self)

    async def read(self) -> bytes:
        """Return the finite body after DATA, END, and outer EOF pass."""
        return await self._driver.read()

    async def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield each checked SSE block.

        Full iteration checks END and outer EOF. A later read can fail after
        earlier blocks were yielded.
        """
        async for block in self._driver.iter_sse():
            yield block

    async def aclose(self) -> None:
        """Release the outer reply and the native opener."""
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
        self._streams: set[CheckedReply] = set()

    def _check(self, method: str, url: str) -> Method:
        """Check one app request before its body is built, before a key GET, and before a read of its body."""
        if self._closed:
            raise StateError("client is closed")
        if not same_origin(url, self._target_origin):
            raise TransportError("invalid_target", "logical target has the wrong HTTPS origin")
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
        chunks: AsyncGenerator[bytes, None],
        send: Callable[[AsyncIterator[bytes]], Awaitable[OuterReply]],
    ) -> tuple[CheckedStream, tuple[Header, ...]]:
        """Send one protected request with ``send``, and check the head of its reply.

        Get ``client`` and ``lease`` from ``_make_client()`` before you build a body that can be used once.
        """
        sealer, first, lease = await start_request(client, lease, self._make_client, head)
        outcome = RequestEnd()
        try:
            self._check_open()
            reply = await send(seal_request(sealer, first, chunks, lease, outcome, self._check_open))
            driver: CheckedStream | None = None
            try:
                validate_outer_response(reply.status, reply.content_types, reply.content_encodings)
                if outcome.right is None:
                    raise TransportError("network_error", "request ended before its protected END")
                driver = CheckedStream(outcome.right.into_opener(), reply.chunks, reply.close)
                await driver.start()
                if self._closed:
                    raise StateError("client is closed")
                return driver, filter_response_headers((field.name, field.value) for field in driver.headers)
            except BaseException:
                if driver is not None:
                    await driver.aclose()
                else:
                    await reply.close()
                raise
        except Exception as error:
            # The error of the app body, of its limits, or of the lease says more than the error of the library.
            if outcome.error is not None and outcome.error is not error:
                raise outcome.error from error
            raise
        finally:
            # The HTTP library can still run the body in a task of its own, and a push can still run in a worker
            # thread. close() is safe then: that push gives no record.
            sealer.close()
            if outcome.right is not None:
                outcome.right.close()

    def _check_open(self) -> None:
        if self._closed:
            raise StateError("client is closed")
        self._source.check_open()

    async def _make_client(self) -> tuple[Client, KeyLease]:
        """Make the client of one call, with the key of the current lease."""
        lease = await self._source.get_key()
        # The close erases the PSK, and it can come during the key GET.
        if self._closed:
            raise StateError("client is closed")
        return Client(lease.server_key, self._psk, self._psk_id, limits=self._limits), lease

    async def _close_calls(self) -> None:
        """Drop the PSK and close the open replies. A call that waits for its reply raises ``StateError`` later."""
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
