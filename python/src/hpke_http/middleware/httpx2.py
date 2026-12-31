"""HTTPX2 client adapter for checked finite and live SSE responses. It runs on asyncio only, not on trio."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Coroutine, Generator, Iterable, Mapping, Sequence
from contextlib import aclosing, asynccontextmanager, closing
from http.cookiejar import Cookie, CookieJar, DefaultCookiePolicy
from typing import Any, Self, cast

import httpx2

from hpke_http.middleware._client import (
    DEFAULT_GET_TIMEOUT_S,
    CheckedReply,
    ClientCore,
    Closable,
    EndpointCore,
    OuterReply,
    reject_options,
)
from hpke_http.middleware._exchange import PUSH_LEN, CheckedStream
from hpke_http.middleware._native_async import finish
from hpke_http.protocol import (
    DEFAULT_LIMITS,
    Limits,
    StateError,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError

# Options that add credentials, cookies, hooks, redirects, or request defaults to the outer requests.
_FORBIDDEN_OPTIONS = {"auth", "base_url", "cookies", "event_hooks", "follow_redirects", "headers", "params"}
_NETWORK_ERRORS = (httpx2.HTTPError,)


class _RejectAllCookiePolicy(DefaultCookiePolicy):
    def set_ok(self, cookie: Cookie, request: Any) -> bool:
        del cookie, request
        return False

    def return_ok(self, cookie: Cookie, request: Any) -> bool:
        del cookie, request
        return False


class _RequestOnlyTransport(httpx2.AsyncBaseTransport):
    """Let HTTPX2 build logical requests without opening a second pool."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        del request
        raise StateError("logical request client cannot send outer HTTP")


class HPKEEndpoint(EndpointCore):
    """One HTTPS endpoint of the service: its server key and one HTTPX2 pool.

    Give one of ``trusted_roots`` and ``pinned_key``. ``trusted_roots`` holds the
    root public keys of the service as PEM text: the endpoint gets the server key
    with a GET, and uses only a key that one of them signed. ``pinned_key`` is the
    server public key file as PEM text: the endpoint uses it with no GET, no
    signature check, and no end date. ``get_timeout_s`` limits one key GET, in
    seconds. ``timeout`` limits the protected POST of each call that has no
    ``timeout`` of its own. Set TLS, proxy, and pool options here. Share this
    endpoint among the clients of one event loop. A cancelled caller does not stop
    a key GET needed by other callers.

    Raises:
        TransportError: ``invalid_target`` for a wrong endpoint URL.
        ProtocolError: ``invalid_configuration`` for a wrong root key or a wrong pinned key.
        TypeError: For both or neither of ``trusted_roots`` and ``pinned_key``, an empty root list, or
            the wrong type of ``limits``.
        ValueError: For a ``get_timeout_s`` that is not positive and finite, or an option that
            adds credentials, cookies, hooks, redirects, or request defaults.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        trusted_roots: Sequence[str] | None = None,
        pinned_key: str | None = None,
        get_timeout_s: float = DEFAULT_GET_TIMEOUT_S,
        transport: httpx2.AsyncBaseTransport | None = None,
        **transport_options: Any,
    ) -> None:
        reject_options(transport_options, _FORBIDDEN_OPTIONS)
        if isinstance(transport_options.get("limits"), Limits):
            raise TypeError("limits of an endpoint must be httpx2.Limits; give hpke_http.Limits to the client")
        # First, so that an error leaves no open HTTP client.
        super().__init__(endpoint, trusted_roots, pinned_key, get_timeout_s)
        # NOTE: Do not go back to HTTPX. If asyncio cancels a call at the wrong moment, its pool (httpcore 1.0.9) keeps
        # a dead connection, and in the end no new call can start.
        # Source: https://github.com/encode/httpcore/discussions/1137
        self._http = httpx2.AsyncClient(
            transport=transport,
            cookies=CookieJar(policy=_RejectAllCookiePolicy()),
            follow_redirects=False,
            trust_env=False,
            **transport_options,
        )

    _network_errors = _NETWORK_ERRORS

    async def _get(self, headers: dict[str, str]) -> OuterReply:
        return await _send(self._http, "GET", self._url, headers, None, httpx2.Timeout(None).as_dict())

    async def _close_http(self) -> None:
        # NOTE: Keep this finish(), also after an update of httpx2, until the report below is repaired. The client and
        # its pool forget the connections before they close them. If a cancel stops this close, the others stay open,
        # their live replies go on, and a second close does nothing.
        # Source: https://github.com/pydantic/httpx2/discussions/1459
        await finish(self._http.aclose())

    async def aclose(self) -> None:
        """Stop new calls and close the outer pool.

        A call that has not sent its POST raises ``StateError``. A call that waits for its
        reply, and an open live reply, raise ``TransportError`` with ``network_error``.
        If you cancel this close, it still closes each connection, and then raises the
        cancel. So a time limit cannot stop the close of your own ``transport``.
        """
        await self._shutdown()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()


class HPKEAsyncClient(ClientCore[HPKEEndpoint, str | httpx2.URL, Coroutine[Any, Any, httpx2.Response]]):
    """Send protected HTTPX2 requests with one PSK through one endpoint.

    Set the TLS, pool, and timeout options on the ``HPKEEndpoint``. ``headers`` and
    ``params`` are defaults of each app request. The URL of a request must have the
    origin of the endpoint, or ``target_origin`` if you set it. The client removes
    transport fields, such as ``Connection`` and ``Host``, and encrypts the other
    fields and each body. It does not follow redirects.

    Raises:
        TypeError: If ``endpoint`` is not an ``HPKEEndpoint`` of this module, or
            ``limits`` is not an ``hpke_http.Limits``.
    """

    _endpoint_type = HPKEEndpoint

    def __init__(
        self,
        endpoint: HPKEEndpoint,
        psk: bytes,
        psk_id: bytes,
        *,
        target_origin: str | None = None,
        limits: Limits = DEFAULT_LIMITS,
        headers: httpx2.Headers | Mapping[str, str] | Sequence[tuple[str, str]] | None = None,
        params: httpx2.QueryParams | Mapping[str, Any] | Sequence[tuple[str, Any]] | str | None = None,
    ) -> None:
        self._configure(endpoint, psk, psk_id, target_origin, limits)
        self._outer_http = endpoint._http  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        self._http = httpx2.AsyncClient(
            transport=_RequestOnlyTransport(),
            headers=headers,
            params=cast(Any, params),
            timeout=self._outer_http.timeout,
            cookies=CookieJar(policy=_RejectAllCookiePolicy()),
            follow_redirects=False,
            trust_env=False,
        )
        self._endpoint = httpx2.URL(endpoint.endpoint)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop new calls, close the open replies, and drop the PSK. The endpoint stays open.

        A call that waits for its reply raises ``StateError`` when the reply comes. The app may
        have run that request.
        """
        await self._close_calls()
        await self._http.aclose()

    @asynccontextmanager
    async def stream(
        self, method: str, url: str | httpx2.URL, **request_options: Any
    ) -> AsyncGenerator[HPKEStreamResponse, None]:
        """Open a reply with ``async with``.

        An SSE reply opens after the checks of its head, and a finite reply after all
        its checks. Without ``timeout=`` there is no read timeout. Read the body
        once: use ``iter_sse()`` if ``mode`` is ``"sse"``, or ``read()`` if it
        is ``"finite"``.
        """
        async with aclosing(await self._open_stream(method, url, request_options, live=True)) as reply:
            yield reply

    async def request(
        self,
        method: str,
        url: str | httpx2.URL,
        **request_options: Any,
    ) -> httpx2.Response:
        """Send one protected request, and return its whole checked reply.

        The URL must be absolute HTTPS on the target origin, with no credentials in
        it. The app may have run the request even if this call fails.

        Raises:
            TransportError: For a wrong URL, and for a fault of the key GET, the POST,
                or the outer reply. See its ``code``.
            TimeoutError: If the key GET takes longer than ``get_timeout_s``.
            ProtocolError: If a check of the engine fails. A request body or a reply
                over its limit gives ``limit_exceeded``.
            StateError: If the client or the endpoint is closed, or the reply is SSE.
        """
        async with aclosing(await self._open_stream(method, url, request_options, live=False)) as stream:
            if stream.mode == "sse":
                raise StateError("use stream() for an SSE reply")
            return httpx2.Response(
                status_code=stream.status_code,
                headers=stream.headers,
                content=await stream.read(),
                request=stream.request,
            )

    async def _open_stream(
        self,
        method: str,
        url: str | httpx2.URL,
        request_options: dict[str, Any],
        *,
        live: bool,
    ) -> HPKEStreamResponse:
        logical = self._http.build_request(method, url, **request_options)
        head = self._head(
            logical.method,
            str(logical.url),
            logical.url.netloc.decode("ascii"),
            logical.url.raw_path.decode("ascii"),
            logical.headers.multi_items(),
        )
        timeout = dict(logical.extensions.get("timeout", self._http.timeout.as_dict()))
        if live and "timeout" not in request_options:
            timeout["read"] = None

        async def send(body: AsyncIterator[bytes], fields: dict[str, str]) -> OuterReply:
            try:
                return await _send(self._outer_http, "POST", self._endpoint, fields, body, timeout)
            except _NETWORK_ERRORS as error:
                raise TransportError("network_error", "protected HTTP request failed") from error

        client, lease = await self._make_client()
        try:
            # Bytes and a form are streams of both kinds, with no await between their parts. A stream of the async kind
            # only can wait there, so each of its parts must go out at once: do not join them.
            if isinstance(logical.stream, httpx2.SyncByteStream):
                # If the call fails before the upload, its error would keep the source open.
                with closing(_join_parts(logical.stream)) as blocks:
                    driver, headers = await self._exchange(client, lease, head, _plain_body(blocks), send)
            else:
                driver, headers = await self._exchange(client, lease, head, _live_chunks(logical.stream), send)
        finally:
            # start() closes it too, but does not run if the source of the body fails.
            client.close()
        return HPKEStreamResponse(
            driver,
            logical,
            driver.reply.status,
            httpx2.Headers([(field.name, field.value) for field in headers]),
            self._streams,
        )


class HPKEStreamResponse(CheckedReply):
    """A reply of ``stream()``: its checked head, and its body, which you read one time.

    ``mode`` is ``"sse"`` or ``"finite"``. The wrong reader or a second reader
    raises ``StateError``.
    """

    def __init__(
        self,
        driver: CheckedStream,
        request: httpx2.Request,
        status_code: int,
        headers: httpx2.Headers,
        registry: set[Closable],
    ) -> None:
        super().__init__(driver, registry)
        self.request = request
        self.status_code = status_code
        self.headers = headers


async def _send(
    http: httpx2.AsyncClient,
    method: str,
    url: str | httpx2.URL,
    headers: dict[str, str],
    body: AsyncIterator[bytes] | None,
    timeout: dict[str, Any],  # noqa: ASYNC109
) -> OuterReply:
    outer = httpx2.Request(method, url, headers=headers, content=body)
    outer.extensions["timeout"] = timeout
    response = await http.send(outer, stream=True, auth=None, follow_redirects=False)
    return OuterReply(
        response.status_code,
        response.headers.get_list("content-type"),
        response.headers.get_list("content-encoding"),
        _raw_chunks(response),
        # NOTE: If a cancel stops the close of a reply, httpx2 before 2.18.4 keeps the request in its pool for good, and
        # a call that waits for the connection does not start. When the lower limit in pyproject.toml is 2.18.4, remove
        # this finish(), and read aiter_raw() in _raw_chunks. Source: https://github.com/pydantic/httpx2/pull/1447
        lambda: finish(response.aclose()),
    )


async def _raw_chunks(response: httpx2.Response) -> AsyncIterator[bytes]:
    # A custom transport can return a reply that is already read.
    if response.is_stream_consumed:
        yield response.content
    else:
        # Not aiter_raw(): at the end of the body, it closes the reply with no finish(). See _send.
        async for chunk in cast("httpx2.AsyncByteStream", response.stream):
            yield chunk
        # Close here too, as aiter_raw() does: another call can then use the connection before the exit of stream().
        await finish(response.aclose())


def _join_parts(parts: Iterable[bytes]) -> Generator[bytes | None, None, None]:
    """Join parts up to ``PUSH_LEN`` bytes. If this gives more than one block, yield None first.

    A form has many parts of a few bytes, and each part of an upload has a cost of its own.
    """
    held: list[bytes] = []
    size = 0
    whole = True
    for part in parts:
        data = _as_bytes(part)
        if held and size + len(data) > PUSH_LEN:
            if whole:
                whole = False
                yield None
            block, held, size = b"".join(held), [], 0
            yield block
        held.append(data)
        size += len(data)
    yield b"".join(held)


def _plain_body(blocks: Generator[bytes | None, None, None]) -> bytes | AsyncGenerator[bytes, None]:
    """Return the whole body if it is one block, or else its blocks."""
    whole = next(blocks)
    if whole is None:
        return _joined_chunks(blocks)
    blocks.close()  # It still holds clear bytes.
    return whole


async def _joined_chunks(blocks: Iterable[bytes | None]) -> AsyncGenerator[bytes, None]:
    for block in blocks:
        if block:
            yield block


async def _live_chunks(source: httpx2.AsyncByteStream) -> AsyncGenerator[bytes, None]:
    async for chunk in source:
        yield chunk


__all__ = ["HPKEAsyncClient", "HPKEEndpoint", "HPKEStreamResponse"]
