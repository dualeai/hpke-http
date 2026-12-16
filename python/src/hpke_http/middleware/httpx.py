"""HTTPX client adapter for checked finite and live SSE responses."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import ExitStack
from functools import partial
from http.cookiejar import Cookie, CookieJar, DefaultCookiePolicy
from typing import Any

import httpx
from typing_extensions import Self

from hpke_http.middleware._discovery import (
    KEY_MEDIA_TYPE,
    PinnedKey,
    make_discovered_client,
    read_key_record,
    reject_options,
    same_origin,
    start_request,
    validate_client_configuration,
    validate_endpoint,
    validate_key_response,
    validate_target_origin,
    validate_trusted_roots,
)
from hpke_http.middleware._records import CheckedStream, StreamContext, seal_request, seal_request_chunk
from hpke_http.middleware._shared_key import KeyLease, SharedKey
from hpke_http.protocol import (
    Client,
    Limits,
    Method,
    ProtectedRequest,
    ProtocolError,
    RequestHead,
    ServerKey,
    StateError,
    StreamRequestSealer,
)
from hpke_http.transport import (
    REQUEST_MEDIA_TYPE,
    RESPONSE_MEDIA_TYPE,
    TransportError,
    filter_request_headers,
    filter_response_headers,
    validate_outer_response,
)

_DEFAULT_LIMITS = Limits()
_FORBIDDEN_OPTIONS = {
    "auth",
    "base_url",
    "cookies",
    "event_hooks",
    "follow_redirects",
    "proxy",
    "transport_endpoint",
}


class _RejectAllCookiePolicy(DefaultCookiePolicy):
    def set_ok(self, cookie: Cookie, request: Any) -> bool:
        del cookie, request
        return False

    def return_ok(self, cookie: Cookie, request: Any) -> bool:
        del cookie, request
        return False


class _RequestOnlyTransport(httpx.AsyncBaseTransport):
    """Let HTTPX build logical requests without opening a second pool."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        del request
        raise StateError("logical request client cannot send outer HTTP")


class DiscoveredEndpoint:
    """Share one checked server key and one HTTPX pool for one HTTPS endpoint.

    ``trusted_roots`` holds the root public keys of the service as PEM text.
    The client uses only a server key that one of them signed.
    ``get_timeout_s`` limits one key GET, in seconds. Set TLS and pool options
    here. Use this source on one event loop. A cancelled caller does not stop a
    key GET needed by other callers.

    Raises:
        TransportError: ``invalid_target`` for a wrong endpoint URL.
        ProtocolError: ``invalid_configuration`` for a wrong or empty root list.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        trusted_roots: Sequence[str],
        get_timeout_s: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        **transport_options: Any,
    ) -> None:
        endpoint = validate_endpoint(endpoint)
        self._trusted_roots = validate_trusted_roots(trusted_roots)
        forbidden = _FORBIDDEN_OPTIONS | {"headers", "params"}
        reject_options(transport_options, forbidden, "outer transport cannot use request defaults")
        if transport_options.pop("trust_env", False) is not False:
            raise ValueError("outer transport cannot use ambient proxy credentials: trust_env")
        self._endpoint = httpx.URL(endpoint)
        self._http = httpx.AsyncClient(
            transport=transport,
            cookies=CookieJar(policy=_RejectAllCookiePolicy()),
            follow_redirects=False,
            trust_env=False,
            **transport_options,
        )
        self._key = SharedKey(self._fetch_key, get_timeout_s=get_timeout_s)
        self._closed = False

    @property
    def endpoint(self) -> str:
        """Return the full HTTPS endpoint bound to this source."""
        return str(self._endpoint)

    async def _fetch_key(self) -> ServerKey:
        request = httpx.Request(
            "GET",
            self._endpoint,
            headers={"accept": KEY_MEDIA_TYPE, "accept-encoding": "identity", "cache-control": "no-store"},
        )
        request.extensions["timeout"] = self._http.timeout.as_dict()
        try:
            response = await self._http.send(request, stream=True, auth=None, follow_redirects=False)
        except httpx.HTTPError as error:
            raise TransportError("discovery_network", "key GET failed") from error
        try:
            validate_key_response(
                response.status_code,
                response.headers.get_list("content-type"),
                response.headers.get_list("content-encoding"),
            )
            return await read_key_record(_raw_chunks(response), self._trusted_roots)
        except httpx.HTTPError as error:
            raise TransportError("discovery_network", "key GET failed") from error
        finally:
            await response.aclose()

    async def get_key(self) -> KeyLease:
        """Get a lease and share a needed GET with other callers.

        The lease has ``server_key`` and ``valid()``.
        Its remaining life can end before the caller starts a POST.
        """
        return await self._key.get()

    async def aclose(self) -> None:
        """Stop new calls and close the outer pool."""
        if self._closed:
            return
        self._closed = True
        await self._key.aclose()
        await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()


class HPKEAsyncClient:
    """Compose ``httpx.AsyncClient`` with one fixed key endpoint.

    Requests are bounded. Live SSE replies yield one checked block at a time.
    Redirects are never followed for the outer exchange.

    A ``DiscoveredEndpoint`` shares one key GET and owns the outer connection.
    It also supplies the endpoint URL. Set TLS and pool options on that source.
    ``PinnedKey`` uses its fixed key and requires ``endpoint=``;
    ``transport``, TLS, and pool options then set the outer connection.
    Request URLs must have the origin of the endpoint, or ``target_origin`` if
    you set it.
    Default headers and params become logical request fields and target bytes.
    Logical headers are authenticated after transport fields are removed.
    Ambient auth, cookies, event hooks, redirects, and environment
    credentials are rejected or disabled. Every body uses protected records.
    """

    def __init__(
        self,
        key_source: DiscoveredEndpoint | PinnedKey,
        psk: bytes,
        psk_id: bytes,
        *,
        endpoint: str | None = None,
        target_origin: str | None = None,
        limits: Limits = _DEFAULT_LIMITS,
        transport: httpx.AsyncBaseTransport | None = None,
        **client_options: Any,
    ) -> None:
        if type(key_source) not in (DiscoveredEndpoint, PinnedKey):
            raise TypeError("key_source must be DiscoveredEndpoint or PinnedKey")
        if isinstance(key_source, DiscoveredEndpoint):
            if endpoint is not None:
                raise ValueError("the shared source owns the endpoint")
            endpoint = key_source.endpoint
            if transport is not None:
                raise ValueError("the shared source owns the outer transport")
        else:
            if endpoint is None:
                raise ValueError("endpoint is required with PinnedKey")
            endpoint = validate_endpoint(endpoint)
        target_key = validate_target_origin(target_origin, endpoint)
        validate_client_configuration(psk, psk_id, limits)
        reject_options(client_options, _FORBIDDEN_OPTIONS, "outer transport cannot use ambient request state")
        if client_options.pop("trust_env", False) is not False:
            raise ValueError("outer transport cannot use ambient proxy credentials: trust_env")
        if isinstance(key_source, DiscoveredEndpoint):
            unused = set(client_options) - {"headers", "params", "timeout"}
            if unused:
                raise ValueError(f"the shared source owns outer transport options: {', '.join(sorted(unused))}")

        with ExitStack() as cleanup:
            client = (
                Client(ServerKey.pinned(key_source.public_key), psk, psk_id, limits=limits)
                if isinstance(key_source, PinnedKey)
                else None
            )
            if client is not None:
                cleanup.callback(client.close)
            http = httpx.AsyncClient(
                transport=_RequestOnlyTransport() if isinstance(key_source, DiscoveredEndpoint) else transport,
                cookies=CookieJar(policy=_RejectAllCookiePolicy()),
                follow_redirects=False,
                trust_env=False,
                **client_options,
            )
            cleanup.pop_all()
        self._http = http
        self._source = key_source if isinstance(key_source, DiscoveredEndpoint) else None
        self._outer_http = (
            self._source._http if self._source is not None else http  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        )
        self._client = client
        self._endpoint = httpx.URL(endpoint)
        self._target_origin = target_key
        self._psk = bytes(psk) if self._source is not None else b""
        self._psk_id = bytes(psk_id)
        self._limits = limits
        self._closed = False
        self._streams: set[HPKEStreamResponse] = set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release credentials and close this client's HTTPX resources.

        A shared source owns the outer pool; close that source separately.
        """
        self._closed = True
        for stream in tuple(self._streams):
            await stream.aclose()
        self._psk = b""
        if self._client is not None:
            self._client.close()
        await self._http.aclose()

    def stream(self, method: str, url: str | httpx.URL, **request_options: Any) -> StreamContext[HPKEStreamResponse]:
        """Open a reply with ``async with`` after its START record passes.

        Without ``timeout=`` there is no read timeout. Read the body
        once: use ``iter_sse()`` if ``mode`` is ``"sse"``, or ``read()`` if it
        is ``"finite"``.
        """
        return StreamContext(partial(self._open_stream, method, url, request_options, live=True))

    async def request(
        self,
        method: str,
        url: str | httpx.URL,
        **request_options: Any,
    ) -> httpx.Response:
        """Protect one logical request and authenticate its complete response.

        The method must be supported by ``hpke-http/4``. The resolved target
        must be absolute HTTPS on the target origin, without embedded
        credentials. The returned ``httpx.Response`` is fully buffered and
        authenticated. The app may have run the request even if this call fails.

        Raises:
            TransportError: For target, key GET, network, outer-response, and
                content-coding errors.
            ProtocolError: For protected-message failures. A request body or a
                response over its limit gives ``limit_exceeded``.
            StateError: If the client is closed or the reply is SSE.
        """
        stream = await self._open_stream(method, url, request_options, live=False)
        try:
            if stream.mode == "sse":
                raise StateError("use stream() for an SSE response")
            body = await stream.read()
            return httpx.Response(
                status_code=stream.status_code,
                headers=stream.headers,
                content=body,
                request=stream.request,
            )
        finally:
            await stream.aclose()

    async def _open_stream(  # noqa: PLR0912
        self,
        method: str,
        url: str | httpx.URL,
        request_options: dict[str, Any],
        *,
        live: bool,
    ) -> HPKEStreamResponse:
        if self._closed:
            raise StateError("client is closed")
        logical = self._http.build_request(method, url, **request_options)
        target = _https_url(logical.url)
        if not same_origin(str(target), self._target_origin):
            raise TransportError("invalid_target", "logical target has the wrong HTTPS origin")
        try:
            protocol_method = Method(logical.method.upper())
        except ValueError as error:
            raise ProtocolError("unsupported_method", "request method is not supported by hpke-http") from error
        logical_headers = filter_request_headers(logical.headers.multi_items())

        head = RequestHead(
            method=protocol_method,
            authority=target.netloc.decode("ascii"),
            path=target.raw_path.decode("ascii"),
            headers=logical_headers,
        )
        client = self._client
        lease: KeyLease | None = None
        if client is None:
            client, lease = await self._discover_client()
        sealer, first, lease = await start_request(client, lease, self._discover_client, head)
        response_right: list[ProtectedRequest] = []
        try:
            if self._closed:
                raise StateError("client is closed")
            outer = httpx.Request(
                "POST",
                self._endpoint,
                headers={
                    "accept": RESPONSE_MEDIA_TYPE,
                    "accept-encoding": "identity",
                    "cache-control": "no-store",
                    "content-type": REQUEST_MEDIA_TYPE,
                },
                content=seal_request(sealer, first, _request_frames(sealer, logical.stream), lease, response_right),
            )
            timeout = dict(logical.extensions.get("timeout", self._http.timeout.as_dict()))
            if live and "timeout" not in request_options:
                timeout["read"] = None
            outer.extensions["timeout"] = timeout
            try:
                response = await self._outer_http.send(outer, stream=True, auth=None, follow_redirects=False)
            except httpx.HTTPError as error:
                raise TransportError("network_error", "protected HTTP request failed") from error
            driver: CheckedStream | None = None
            try:
                _check_outer(response)
                if not response_right:
                    raise TransportError("network_error", "request ended before its protected END")
                driver = CheckedStream(response_right[0].into_opener(), _raw_chunks(response), response.aclose)
                await driver.start()
                headers = filter_response_headers((field.name, field.value) for field in driver.headers)
                handle = HPKEStreamResponse(
                    driver,
                    logical,
                    driver.status,
                    httpx.Headers([(field.name, field.value) for field in headers]),
                    self._streams,
                )
                self._streams.add(handle)
                return handle
            except BaseException:
                if driver is not None:
                    await driver.aclose()
                else:
                    await response.aclose()
                raise
        finally:
            sealer.close()
            for right in response_right:
                right.close()

    async def _discover_client(self) -> tuple[Client, KeyLease]:
        source = self._source
        if source is None:
            raise StateError("client has no discovered endpoint")
        lease = await source.get_key()
        client = make_discovered_client(lease.server_key, self._psk, self._psk_id, self._limits)
        return client, lease

    async def get(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``GET`` request."""
        return await self.request("GET", url, **options)

    async def options(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``OPTIONS`` request."""
        return await self.request("OPTIONS", url, **options)

    async def head(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``HEAD`` request."""
        return await self.request("HEAD", url, **options)

    async def post(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``POST`` request."""
        return await self.request("POST", url, **options)

    async def put(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``PUT`` request."""
        return await self.request("PUT", url, **options)

    async def patch(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``PATCH`` request."""
        return await self.request("PATCH", url, **options)

    async def delete(self, url: str | httpx.URL, **options: Any) -> httpx.Response:
        """Send one protected ``DELETE`` request."""
        return await self.request("DELETE", url, **options)


class HPKEStreamResponse:
    """Checked response head plus one context-owned body reader.

    ``mode`` is ``"sse"`` or ``"finite"``. The wrong reader or a second reader
    raises ``StateError``.
    """

    def __init__(
        self,
        driver: CheckedStream,
        request: httpx.Request,
        status_code: int,
        headers: httpx.Headers,
        registry: set[HPKEStreamResponse],
    ) -> None:
        self._driver = driver
        self._registry = registry
        self.request = request
        self.status_code = status_code
        self.headers = headers
        self.mode = driver.mode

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
        """Release the outer socket and native opener."""
        self._registry.discard(self)
        await self._driver.aclose()


def _check_outer(response: httpx.Response) -> None:
    validate_outer_response(
        response.status_code,
        response.headers.get_list("content-type"),
        response.headers.get_list("content-encoding"),
    )


async def _raw_chunks(response: httpx.Response) -> AsyncIterator[bytes]:
    # A custom transport can return a reply that is already read.
    if response.is_stream_consumed:
        yield response.content
    else:
        async for chunk in response.aiter_raw():
            yield chunk


async def _request_frames(
    sealer: StreamRequestSealer, source: httpx.SyncByteStream | httpx.AsyncByteStream
) -> AsyncGenerator[bytes, None]:
    if isinstance(source, httpx.AsyncByteStream):
        async for chunk in source:
            async for frame in seal_request_chunk(sealer, chunk):
                yield frame
    else:
        for chunk in source:
            async for frame in seal_request_chunk(sealer, chunk):
                yield frame


def _https_url(value: httpx.URL) -> httpx.URL:
    if not value.is_absolute_url or value.scheme != "https" or value.userinfo:
        raise TransportError(
            "invalid_target",
            "protected requests require an absolute HTTPS URL without embedded credentials",
        )
    return value.copy_with(fragment=None)


__all__ = ["DiscoveredEndpoint", "HPKEAsyncClient", "HPKEStreamResponse"]
