"""aiohttp client adapter for checked finite and live SSE responses."""

from __future__ import annotations

import asyncio
import json as json_module
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import ExitStack
from functools import partial
from http import HTTPStatus
from typing import Any, cast
from urllib.parse import urlencode

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from typing_extensions import Self
from yarl import URL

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
from hpke_http.middleware._records import CheckedStream, StreamContext, seal_request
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
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import (
    REQUEST_MEDIA_TYPE,
    RESPONSE_MEDIA_TYPE,
    TransportError,
    filter_request_headers,
    filter_response_headers,
    media_type,
    validate_outer_response,
)

_DEFAULT_LIMITS = Limits()
_CLIENT_ERROR_STATUS = 400
_FORBIDDEN_OPTIONS = {"auth", "base_url", "cookie_jar", "cookies", "headers", "transport_endpoint"}


class HPKEResponse:
    """A complete authenticated response with a small aiohttp-like surface.

    This class is not ``aiohttp.ClientResponse``. It exposes only ``status``,
    ``headers``, ``url``, ``method``, ``reason``, the properties and buffered
    readers below, status checking, and no-op release/close methods. There is no
    live socket, streaming body, redirect history, or cookie-jar side effect.
    """

    def __init__(
        self,
        *,
        status: int,
        headers: Iterable[tuple[str, str]],
        body: bytes,
        url: URL,
        method: str,
    ) -> None:
        fields = CIMultiDict[str]()
        for name, value in headers:
            fields.add(name, value)
        self.status = status
        self.headers = CIMultiDictProxy(fields)
        self._body = body
        self.url = url
        self.method = method
        self.reason = _reason_phrase(status)

    @property
    def ok(self) -> bool:
        """Return whether the authenticated status is below 400."""
        return self.status < _CLIENT_ERROR_STATUS

    @property
    def closed(self) -> bool:
        """Return ``True`` because the outer response is already consumed."""
        return True

    @property
    def content_type(self) -> str:
        """Return the normalized authenticated media type without parameters."""
        return media_type(self.headers.get("content-type"))

    async def read(self) -> bytes:
        """Return the complete authenticated body."""
        return self._body

    async def text(self, encoding: str | None = None, errors: str = "strict") -> str:
        """Decode the buffered body with an explicit or declared character set."""
        selected = encoding or _charset(self.headers.get("content-type")) or "utf-8"
        return self._body.decode(selected, errors)

    async def json(
        self,
        *,
        encoding: str | None = None,
        loads: Any = json_module.loads,
        content_type: str | None = "application/json",
    ) -> Any:
        """Decode JSON after optional exact or structured-suffix media-type validation."""
        if content_type is not None and not _json_content_type_matches(self.content_type, content_type):
            raise aiohttp.ContentTypeError(
                self.request_info,
                (),
                status=self.status,
                message=f"unexpected content type {self.content_type!r}",
                headers=self.headers,
            )
        return loads(await self.text(encoding=encoding))

    @property
    def request_info(self) -> aiohttp.RequestInfo:
        """Return synthetic request metadata for aiohttp-compatible errors."""
        return aiohttp.RequestInfo(self.url, self.method, CIMultiDictProxy(CIMultiDict[str]()), self.url)

    def raise_for_status(self) -> None:
        """Raise ``aiohttp.ClientResponseError`` for status 400 or greater."""
        if self.status >= _CLIENT_ERROR_STATUS:
            raise aiohttp.ClientResponseError(
                self.request_info,
                (),
                status=self.status,
                message=self.reason,
                headers=self.headers,
            )

    def release(self) -> None:
        """Do nothing; the finite outer response is already released."""

    def close(self) -> None:
        """Do nothing; the finite outer response is already closed."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        self.release()


class _RequestContextManager:
    def __init__(self, coroutine: Any) -> None:
        self._coroutine = coroutine

    def __await__(self) -> Any:
        return self._coroutine.__await__()

    async def __aenter__(self) -> HPKEResponse:
        return await self._coroutine

    async def __aexit__(self, *_exc_info: object) -> None:
        """Do nothing; the outer reply is already closed."""


class DiscoveredEndpoint:
    """Share one checked server key and one aiohttp session for one endpoint.

    ``trusted_roots`` holds the root public keys of the service as PEM text.
    The client uses only a server key that one of them signed.
    ``get_timeout_s`` limits one key GET, in seconds. Set connector and session
    options here. Make and use this source inside one running event loop. A
    cancelled caller does not stop a GET needed by other callers.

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
        connector: aiohttp.BaseConnector | None = None,
        **session_options: Any,
    ) -> None:
        endpoint = validate_endpoint(endpoint)
        self._trusted_roots = validate_trusted_roots(trusted_roots)
        reject_options(session_options, _FORBIDDEN_OPTIONS, "outer transport cannot use request defaults")
        if session_options.pop("trust_env", False) is not False:
            raise ValueError("outer transport cannot use ambient proxy credentials: trust_env")
        self._endpoint = URL(endpoint)
        self._http = aiohttp.ClientSession(
            connector=connector,
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            **session_options,
        )
        self._key = SharedKey(self._fetch_key, get_timeout_s=get_timeout_s)
        self._closed = False

    @property
    def endpoint(self) -> str:
        """Return the full HTTPS endpoint bound to this source."""
        return str(self._endpoint)

    async def _fetch_key(self) -> ServerKey:
        try:
            response = await self._http.get(
                self._endpoint,
                headers={"accept": KEY_MEDIA_TYPE, "accept-encoding": "identity", "cache-control": "no-store"},
                allow_redirects=False,
                auth=None,
                auto_decompress=False,
                raise_for_status=False,
                timeout=self._http.timeout,
            )
        # TODO: On Python 3.10 an aiohttp total timeout escapes this except and the one below as asyncio.TimeoutError.
        # For it, aiohttp raises asyncio.TimeoutError, which on 3.10 is not the built-in TimeoutError.
        # Catch asyncio.TimeoutError, which is the built-in TimeoutError from 3.11.
        # Source: https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.ServerTimeoutError
        except (aiohttp.ClientError, TimeoutError) as error:
            raise TransportError("discovery_network", "key GET failed") from error
        try:
            validate_key_response(
                response.status,
                response.headers.getall("content-type", ()),
                response.headers.getall("content-encoding", ()),
            )
            return await read_key_record(response.content.iter_chunked(64 * 1024), self._trusted_roots)
        except (aiohttp.ClientError, TimeoutError) as error:
            raise TransportError("discovery_network", "key GET failed") from error
        finally:
            response.close()

    async def get_key(self) -> KeyLease:
        """Get a lease and share a needed GET with other callers.

        The lease has ``server_key`` and ``valid()``.
        Its remaining life can end before the caller starts a POST.
        """
        return await self._key.get()

    async def close(self) -> None:
        """Stop new calls and close the outer session."""
        if self._closed:
            return
        self._closed = True
        await self._key.aclose()
        await self._http.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()


class HPKEClientSession:
    """Protect aiohttp requests through one fixed HTTPS key endpoint.

    A ``DiscoveredEndpoint`` shares one key GET, owns the outer session, and
    supplies the endpoint URL. Set its connector and session options on the
    source. ``PinnedKey`` uses its fixed key and requires ``endpoint=``;
    the client then owns its outer session. Set connector and
    session options on that client, and make it inside a running event loop.
    Request URLs must have the origin of the endpoint, or ``target_origin`` if
    you set it. Session default credentials, cookies,
    headers, and environment proxy state are rejected or disabled. This is a
    supported subset, not a drop-in ``ClientSession``.
    Every body uses protected records.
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
        connector: aiohttp.BaseConnector | None = None,
        **session_options: Any,
    ) -> None:
        if type(key_source) not in (DiscoveredEndpoint, PinnedKey):
            raise TypeError("key_source must be DiscoveredEndpoint or PinnedKey")
        source = key_source if isinstance(key_source, DiscoveredEndpoint) else None
        if source is not None:
            if endpoint is not None:
                raise ValueError("the shared source owns the endpoint")
            endpoint = source.endpoint
            if connector is not None or session_options:
                raise ValueError("the shared source owns the outer transport options")
        else:
            if endpoint is None:
                raise ValueError("endpoint is required with PinnedKey")
            endpoint = validate_endpoint(endpoint)
        target_key = validate_target_origin(target_origin, endpoint)
        psk, psk_id = validate_client_configuration(psk, psk_id, limits)
        reject_options(
            session_options, _FORBIDDEN_OPTIONS, "outer transport session cannot use credential-bearing defaults"
        )
        if session_options.pop("trust_env", False) is not False:
            raise ValueError("outer transport session cannot use ambient proxy or netrc state: trust_env")

        with ExitStack() as cleanup:
            client = (
                Client(ServerKey.pinned(key_source.public_key), psk, psk_id, limits=limits)
                if isinstance(key_source, PinnedKey)
                else None
            )
            if client is not None:
                cleanup.callback(client.close)
            http = (
                source._http  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                if source is not None
                else aiohttp.ClientSession(
                    connector=connector,
                    cookie_jar=aiohttp.DummyCookieJar(),
                    trust_env=False,
                    **session_options,
                )
            )
            cleanup.pop_all()
        self._http = http
        self._source = source
        self._endpoint = URL(endpoint)
        self._target_origin = target_key
        self._client = client
        self._psk = psk if source is not None else b""
        self._psk_id = psk_id
        self._limits = limits
        self._closed = False
        self._streams: set[HPKEStreamResponse] = set()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()

    @property
    def closed(self) -> bool:
        """Return whether this client is closed."""
        return self._closed

    async def close(self) -> None:
        """Release credentials and close this client's outer session, if owned.

        A shared source keeps its outer session until the source closes.
        """
        self._closed = True
        for stream in tuple(self._streams):
            await stream.aclose()
        self._psk = b""
        if self._client is not None:
            self._client.close()
        if self._source is None:
            await self._http.close()

    def stream(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
        data: object = None,
        json: object = None,
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> StreamContext[HPKEStreamResponse]:
        """Open a reply with ``async with`` after its START record passes.

        Without ``timeout=`` there is no total or read timeout. Read the body
        once: use ``iter_sse()`` if ``mode`` is ``"sse"``, or ``read()`` if it
        is ``"finite"``.
        """
        return StreamContext(
            partial(
                self._open_stream,
                method,
                url,
                params=params,
                headers=headers,
                data=data,
                json=json,
                timeout=timeout,
                live=True,
            )
        )

    def request(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
        data: object = None,
        json: object = None,
        timeout: aiohttp.ClientTimeout | None = None,
    ) -> _RequestContextManager:
        """Create an awaitable context manager for one protected request.

        The target must resolve to absolute HTTPS without embedded credentials.
        Bodies can be bytes, text, form mappings, ``aiohttp.FormData``, or async
        byte iterables. Use ``json`` for JSON-compatible data. The complete
        response authenticates before the context manager yields
        :class:`HPKEResponse`. The app may have run the request even if this
        call fails.

        Raises:
            TransportError: For target, key GET, network, outer-response, and
                content-coding errors.
            ProtocolError: For protected-message failures. A request body or a
                response over its limit gives ``limit_exceeded``.
            StateError: If the client is closed or the reply is SSE.
        """
        return _RequestContextManager(
            self._request(
                method,
                url,
                params=params,
                headers=headers,
                data=data,
                json=json,
                timeout=timeout,
            )
        )

    def get(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``GET`` request context."""
        return self.request("GET", url, **options)

    def options(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``OPTIONS`` request context."""
        return self.request("OPTIONS", url, **options)

    def head(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``HEAD`` request context."""
        return self.request("HEAD", url, **options)

    def post(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``POST`` request context."""
        return self.request("POST", url, **options)

    def put(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``PUT`` request context."""
        return self.request("PUT", url, **options)

    def patch(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``PATCH`` request context."""
        return self.request("PATCH", url, **options)

    def delete(self, url: str | URL, **options: Any) -> _RequestContextManager:
        """Create one protected ``DELETE`` request context."""
        return self.request("DELETE", url, **options)

    async def _request(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        data: object,
        json: object,
        timeout: aiohttp.ClientTimeout | None,
    ) -> HPKEResponse:
        stream = await self._open_stream(
            method, url, params=params, headers=headers, data=data, json=json, timeout=timeout, live=False
        )
        try:
            if stream.mode == "sse":
                raise StateError("use stream() for an SSE response")
            body = await stream.read()
            return HPKEResponse(
                status=stream.status,
                headers=stream.headers.items(),
                body=body,
                url=stream.url,
                method=stream.method,
            )
        finally:
            await stream.aclose()

    async def _open_stream(  # noqa: PLR0912, PLR0915
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        data: object,
        json: object,
        timeout: aiohttp.ClientTimeout | None,
        live: bool,
    ) -> HPKEStreamResponse:
        if self.closed:
            raise StateError("client is closed")
        target = self._resolve(url)
        if params is not None:
            target = target.update_query(params)
        if not same_origin(str(target), self._target_origin):
            raise TransportError("invalid_target", "logical target has the wrong HTTPS origin")
        source_backed = isinstance(data, (aiohttp.FormData, AsyncIterable))
        if source_backed and json is not None:
            raise ValueError("data and json are mutually exclusive")
        body, default_content_type = (b"", None) if source_backed else _encode_body(data, json)
        fields = CIMultiDict[str](headers or ())
        if default_content_type is not None and "content-type" not in fields:
            fields["content-type"] = default_content_type
        try:
            protocol_method = Method(method.upper())
        except ValueError as error:
            raise ProtocolError("unsupported_method", "request method is not supported by hpke-http") from error
        logical_headers = filter_request_headers(fields.items())

        sealer: StreamRequestSealer | None = None
        response_right: list[ProtectedRequest] = []
        payload: aiohttp.payload.Payload | None = None
        client = self._client
        lease: KeyLease | None = None
        if client is None:
            client, lease = await self._discover_client()
        try:
            if isinstance(data, aiohttp.FormData):
                payload = data()
                payload_content_type = payload.headers.get("Content-Type")
                if payload_content_type is not None:
                    if "content-type" in fields and fields["content-type"] != payload_content_type:
                        raise ValueError("content-type does not match the form boundary")
                    fields["content-type"] = payload_content_type
                    logical_headers = filter_request_headers(fields.items())
            head = RequestHead(
                method=protocol_method,
                authority=target.raw_authority,
                path=target.raw_path_qs,
                headers=logical_headers,
            )

            sealer, first, lease = await start_request(client, lease, self._discover_client, head)
            source: bytes | AsyncIterable[bytes] | aiohttp.payload.Payload = (
                payload if payload is not None else cast(AsyncIterable[bytes], data) if source_backed else body
            )
            outer_data = seal_request(sealer, first, _request_chunks(source), lease, response_right)
        except BaseException:
            if payload is not None:
                await payload.close()
            if sealer is not None:
                sealer.close()
            raise
        finally:
            if client is not self._client:
                client.close()
        try:
            if self.closed:
                raise StateError("client is closed")
            outer_headers = {
                "accept": RESPONSE_MEDIA_TYPE,
                "accept-encoding": "identity",
                "cache-control": "no-store",
                "content-type": REQUEST_MEDIA_TYPE,
            }
            chosen_timeout = timeout or self._http.timeout
            if live and timeout is None:
                session_timeout = self._http.timeout
                chosen_timeout = aiohttp.ClientTimeout(
                    total=None,
                    connect=session_timeout.connect,
                    sock_connect=session_timeout.sock_connect,
                    sock_read=None,
                )
            try:
                outer = await self._http.post(
                    self._endpoint,
                    data=outer_data,
                    headers=outer_headers,
                    allow_redirects=False,
                    auth=None,
                    auto_decompress=False,
                    raise_for_status=False,
                    timeout=chosen_timeout,
                )
            # TODO: On Python 3.10 an aiohttp total timeout escapes as asyncio.TimeoutError, not TransportError.
            # For it, aiohttp raises asyncio.TimeoutError, which on 3.10 is not the built-in TimeoutError.
            # Catch asyncio.TimeoutError, which is the built-in TimeoutError from 3.11.
            # Source: https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.ServerTimeoutError
            except (aiohttp.ClientError, TimeoutError) as error:
                # aiohttp wraps request-body errors in a connection error.
                cause = error.__cause__
                if isinstance(cause, (TransportError, ProtocolError)):
                    raise cause from error
                raise TransportError("network_error", "protected HTTP request failed") from error
            driver: CheckedStream | None = None
            try:
                _check_outer(outer)
                if not response_right:
                    raise TransportError("network_error", "request ended before its protected END")
                driver = CheckedStream(
                    response_right[0].into_opener(), outer.content.iter_chunked(64 * 1024), _close_outer(outer)
                )
                await driver.start()
                filtered = filter_response_headers((field.name, field.value) for field in driver.headers)
                response = HPKEStreamResponse(
                    driver,
                    driver.status,
                    ((field.name, field.value) for field in filtered),
                    target,
                    method.upper(),
                    self._streams,
                )
                self._streams.add(response)
                return response
            except BaseException:
                if driver is not None:
                    await driver.aclose()
                else:
                    outer.close()
                raise
        finally:
            # TODO: A cancel can raise "RuntimeError: Already borrowed", not CancelledError, and skip the cleanup below.
            # aiohttp cancels its body writer task but does not wait, so sealer.push can still run in a worker thread.
            # PyO3 then refuses this second borrow. Many cancels during an upload get this error, also with small parts:
            # the writer often waits for the worker that seals a record, and runs the other pushes on the event loop.
            # Close the sealer only after the writer task ends. Source: https://pyo3.rs/v0.30.1/free-threading.html
            sealer.close()
            for right in response_right:
                right.close()
            if payload is not None:
                await payload.close()

    async def _discover_client(self) -> tuple[Client, KeyLease]:
        source = self._source
        if source is None:
            raise StateError("client has no discovered endpoint")
        lease = await source.get_key()
        client = make_discovered_client(lease.server_key, self._psk, self._psk_id, self._limits)
        return client, lease

    def _resolve(self, value: str | URL) -> URL:
        candidate = URL(value)
        if not candidate.is_absolute():
            raise TransportError("invalid_target", "protected requests require an absolute HTTPS URL")
        if candidate.scheme != "https" or candidate.user is not None or candidate.password is not None:
            raise TransportError(
                "invalid_target",
                "protected requests require an HTTPS URL without embedded credentials",
            )
        return candidate.with_fragment(None)


class HPKEStreamResponse:
    """Checked head and one context-owned aiohttp body reader.

    ``mode`` is ``"sse"`` or ``"finite"``. The wrong reader or a second reader
    raises ``StateError``.
    """

    def __init__(
        self,
        driver: CheckedStream,
        status: int,
        headers: Iterable[tuple[str, str]],
        url: URL,
        method: str,
        registry: set[HPKEStreamResponse],
    ) -> None:
        fields = CIMultiDict[str]()
        for name, value in headers:
            fields.add(name, value)
        self._driver = driver
        self._registry = registry
        self.status = status
        self.headers = CIMultiDictProxy(fields)
        self.url = url
        self.method = method
        self.mode = driver.mode

    async def read(self) -> bytes:
        """Return finite body bytes after END and outer EOF pass."""
        return await self._driver.read()

    async def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield each checked SSE block.

        Full iteration checks END and outer EOF. A later read can fail after
        earlier blocks were yielded.
        """
        async for block in self._driver.iter_sse():
            yield block

    async def aclose(self) -> None:
        """Close the live outer reply and native opener."""
        self._registry.discard(self)
        await self._driver.aclose()


def _check_outer(response: aiohttp.ClientResponse) -> None:
    validate_outer_response(
        response.status,
        response.headers.getall("content-type", ()),
        response.headers.getall("content-encoding", ()),
    )


def _close_outer(response: aiohttp.ClientResponse) -> Callable[[], Awaitable[None]]:
    async def close() -> None:
        response.close()

    return close


async def _request_chunks(
    source: bytes | AsyncIterable[bytes] | aiohttp.payload.Payload,
) -> AsyncGenerator[bytes, None]:
    if isinstance(source, aiohttp.payload.Payload):
        # An aiohttp payload can only write to a writer. This queue turns its writes into an iterator.
        queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue(maxsize=1)

        class Writer:
            async def write(self, part: bytes) -> None:
                # The payload can use its buffer again after this call.
                await queue.put(_as_bytes(part))

        async def produce() -> None:
            try:
                await source.write(cast(Any, Writer()))
            except Exception as error:  # noqa: BLE001
                await queue.put(error)
            else:
                await queue.put(None)

        producer = asyncio.create_task(produce())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
            await producer
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
    elif isinstance(source, bytes):
        yield source
    else:
        async for chunk in source:
            yield chunk


def _encode_body(data: object, json: object) -> tuple[bytes, str | None]:
    if data is not None and json is not None:
        raise ValueError("data and json are mutually exclusive")
    content_type: str | None = None
    if json is not None:
        body = json_module.dumps(json, ensure_ascii=False, separators=(",", ":")).encode()
        content_type = "application/json"
    elif data is None:
        body = b""
    elif isinstance(data, (bytes, bytearray)):
        body = bytes(data)
    elif isinstance(data, str):
        body = data.encode()
        content_type = "text/plain; charset=utf-8"
    elif isinstance(data, Mapping):
        body = urlencode(cast(Mapping[str, Any], data), doseq=True).encode()
        content_type = "application/x-www-form-urlencoded"
    else:
        raise TypeError("data must be buffered bytes, text, a form mapping, or an async bytes iterable")
    return body, content_type


def _charset(content_type: str | None) -> str | None:
    if content_type is None:
        return None
    # TODO: text() gives the wrong charset for a quoted parameter such as note="a;charset=latin-1".
    # This split on ";" ignores quoted strings, so it can read a charset from inside a quoted value.
    # Parse the field with email.message, as HTTPX does. Source: https://www.rfc-editor.org/rfc/rfc9110#section-5.6.6
    for parameter in content_type.split(";")[1:]:
        name, separator, value = parameter.partition("=")
        if separator and name.strip().lower() == "charset":
            return value.strip().strip('"')
    return None


def _json_content_type_matches(actual: str, expected: str) -> bool:
    if actual == expected:
        return True
    if expected != "application/json" or not actual.startswith("application/"):
        return False
    subtype = actual.removeprefix("application/")
    return len(subtype) > len("+json") and subtype.endswith("+json")


def _reason_phrase(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return ""


__all__ = ["DiscoveredEndpoint", "HPKEClientSession", "HPKEResponse", "HPKEStreamResponse"]
