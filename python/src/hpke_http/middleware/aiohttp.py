"""aiohttp client adapter for checked finite replies, live SSE replies, and sockets."""

from __future__ import annotations

import asyncio
import json as json_module
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Iterable,
    Mapping,
    Sequence,
)
from functools import partial
from http import HTTPStatus
from typing import Any, Self, cast
from urllib.parse import urlencode
from weakref import WeakSet

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from hpke_http.middleware._aiohttp_socket import (
    HPKEWebSocket,
    HPKEWebSocketRefusedError,
    SocketContextManager,
    connect_outer,
    open_socket,
)
from hpke_http.middleware._client import (
    DEFAULT_GET_TIMEOUT_S,
    DEFAULT_LIMITS,
    POST_FIELDS,
    CheckedReply,
    ClientCore,
    Closable,
    EndpointCore,
    OuterReply,
    reject_options,
)
from hpke_http.middleware._discovery import start
from hpke_http.middleware._exchange import CheckedStream, StreamContext
from hpke_http.middleware._socket import OUTER_OK, SocketCore
from hpke_http.protocol import (
    Header,
    Limits,
    OpenSocket,
    SocketHead,
    StateError,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError, filter_request_headers, media_type

_CLIENT_ERROR_STATUS = 400
# Options that add credentials, cookies, or request defaults to the outer requests. A client middleware, a trace
# hook, and a request class can add credentials; a middleware can also send the one-use sealed body again.
# Source: https://docs.aiohttp.org/en/stable/client_advanced.html#client-middleware
_FORBIDDEN_OPTIONS = {
    "auth",
    "base_url",
    "cookie_jar",
    "cookies",
    "headers",
    "middlewares",
    "request_class",
    "trace_configs",
}
# An aiohttp total timeout raises the built-in TimeoutError.
# Source: https://docs.aiohttp.org/en/stable/client_reference.html#aiohttp.ServerTimeoutError
_NETWORK_ERRORS = (TimeoutError, aiohttp.ClientError)
_NO_TIMEOUT = aiohttp.ClientTimeout(total=None)
DEFAULT_OPEN_TIMEOUT_S = 30.0


async def _refuse_redirect(
    request: aiohttp.ClientRequest, handler: aiohttp.ClientHandlerType
) -> aiohttp.ClientResponse:
    """Stop at a redirect of a WebSocket handshake, because ``ws_connect`` has no option for this."""
    response = await handler(request)
    if response.status in range(300, 400) and "upgrade" in request.headers:
        response.close()
        raise TransportError(
            "outer_status",
            f"protected endpoint returned outer status {response.status} for a WebSocket",
            status_code=response.status,
        )
    return response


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


class HPKEEndpoint(EndpointCore):
    """One HTTPS endpoint of the service: its server key and one aiohttp session.

    Give one of ``trusted_roots`` and ``pinned_key``. ``trusted_roots`` holds the
    root public keys of the service as PEM text: the endpoint gets the server key
    with a GET, and uses only a key that one of them signed. ``pinned_key`` is the
    server public key file as PEM text: the endpoint uses it with no GET, no
    signature check, and no end date. ``get_timeout_s`` limits one key GET, in
    seconds. ``timeout`` limits the protected POST of each call that has no
    ``timeout`` of its own. Set connector, proxy, and session options here. Make
    this endpoint inside a running event loop, and share it among the clients of
    that loop. A cancelled caller does not stop a key GET needed by other callers.

    Raises:
        TransportError: ``invalid_target`` for a wrong endpoint URL.
        ProtocolError: ``invalid_configuration`` for a wrong root key or a wrong pinned key.
        TypeError: For both or neither of ``trusted_roots`` and ``pinned_key``, or an empty root list.
        ValueError: For a ``get_timeout_s`` that is not positive and finite, or an option that
            adds credentials, cookies, headers, client middlewares, trace hooks, a request
            class, or a base URL.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        trusted_roots: Sequence[str] | None = None,
        pinned_key: str | None = None,
        get_timeout_s: float = DEFAULT_GET_TIMEOUT_S,
        connector: aiohttp.BaseConnector | None = None,
        **session_options: Any,
    ) -> None:
        reject_options(session_options, _FORBIDDEN_OPTIONS)
        # First, so that an error leaves no open HTTP client.
        super().__init__(endpoint, trusted_roots, pinned_key, get_timeout_s)
        self._http = aiohttp.ClientSession(
            connector=connector,
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            middlewares=(_refuse_redirect,),
            **session_options,
        )
        self._replies: WeakSet[aiohttp.ClientResponse] = WeakSet()

    _network_errors = _NETWORK_ERRORS

    async def _get(self, headers: dict[str, str]) -> OuterReply:
        return await self._send("GET", URL(self._url), headers, None, _NO_TIMEOUT)

    async def _send(
        self,
        method: str,
        url: URL,
        headers: dict[str, str],
        body: AsyncIterator[bytes] | None,
        timeout: aiohttp.ClientTimeout,  # noqa: ASYNC109
    ) -> OuterReply:
        response = await self._http.request(
            method,
            url,
            data=body,
            headers=headers,
            allow_redirects=False,
            auth=None,
            auto_decompress=False,
            raise_for_status=False,
            timeout=timeout,
        )
        self._replies.add(response)

        async def close() -> None:
            response.close()

        return OuterReply(
            response.status,
            response.headers.getall("content-type", ()),
            response.headers.getall("content-encoding", ()),
            response.content.iter_chunked(64 * 1024),
            close,
        )

    async def _close_http(self) -> None:
        # A close of the session does not wake a task that reads an open reply.
        for reply in tuple(self._replies):
            reply.close()
        await self._http.close()

    async def close(self) -> None:
        """Stop new calls and close the outer session.

        A call that has not sent its POST raises ``StateError``. A call that waits for its
        reply, and an open live reply, raise ``TransportError`` with ``network_error``. An
        open socket is lost, with code 1006 on both sides.
        """
        await self._shutdown()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()


class HPKEClientSession(ClientCore[HPKEEndpoint, str | URL, _RequestContextManager]):
    """Protect aiohttp requests and WebSockets with one PSK through one endpoint.

    The ``HPKEEndpoint`` gives the server key and owns the outer session: set
    its connector and session options on it. Request URLs must have the origin
    of the endpoint, or ``target_origin`` if you set it. This is a supported
    subset, not a drop-in ``ClientSession``. Every body is protected.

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
    ) -> None:
        self._configure(endpoint, psk, psk_id, target_origin, limits)
        self._http = endpoint._http  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        self._send = endpoint._send  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        self._endpoint = URL(endpoint.endpoint)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()

    @property
    def closed(self) -> bool:
        """Return whether this client is closed."""
        return self._closed

    async def close(self) -> None:
        """Stop new calls, close the open replies and sockets, and drop the PSK. The endpoint stays open.

        A call that waits for its reply raises ``StateError`` when the reply comes. The app may
        have run that request. An open socket ends with no Close, so both sides get code 1006.
        """
        await self._close_calls()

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
        """Open a reply with ``async with`` after its head passes, or the whole of a finite reply.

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

    def ws_connect(
        self,
        url: str | URL,
        *,
        protocols: Iterable[str] = (),
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
        open_timeout_s: float = DEFAULT_OPEN_TIMEOUT_S,
    ) -> SocketContextManager:
        """Open a protected socket: ``async with client.ws_connect(url) as socket``.

        The scheme is ``wss`` or ``https``. ``protocols`` and ``headers``, such
        as ``origin``, go to the app inside. ``open_timeout_s`` limits the time
        after the key GET until the answer of the app. The library does not
        connect again after the end.

        Raises:
            HPKEWebSocketRefusedError: If the app or the server refuses the
                socket with a reply. It is an ``aiohttp.WSServerHandshakeError``.
            TransportError: For target, key GET, network, and outer WebSocket errors.
            TimeoutError: If the key GET or the open takes longer than its limit.
            ProtocolError: For a bad head or a bad answer.
            StateError: If the client or the endpoint is closed.
        """
        return SocketContextManager(self._connect(url, tuple(protocols), params, headers, open_timeout_s))

    async def _connect(
        self,
        url: str | URL,
        protocols: tuple[str, ...],
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        open_timeout_s: float,
    ) -> HPKEWebSocket:
        target = URL(url)
        target = self._resolve(target.with_scheme("https") if target.scheme == "wss" else target)
        if params is not None:
            target = target.update_query(params)
        self._check("GET", str(target))
        fields = filter_request_headers(CIMultiDict[str](headers or ()).items())
        if protocols:
            fields = (*fields, Header("sec-websocket-protocol", ", ".join(protocols)))
        head = SocketHead(target.raw_authority, target.raw_path_qs, fields)
        # The key comes first: the server waits only a short time for the first message.
        client, lease = await self._make_client()
        try:
            async with asyncio.timeout(open_timeout_s):
                try:
                    outer = await connect_outer(self._http, self._endpoint)
                except asyncio.CancelledError:
                    self._explain_cancel()
                    raise
                try:
                    self._check_open()
                    (opening, first), _ = await start(
                        client, lease, self._make_client, lambda client: client.connect(head)
                    )
                    try:
                        answer = await open_socket(outer, opening, first)
                    finally:
                        opening.close()
                    self._check_open()
                    if not isinstance(answer, OpenSocket):
                        raise HPKEWebSocketRefusedError(target, answer)
                except BaseException:
                    await outer.close(OUTER_OK)
                    raise
        finally:
            client.close()
        socket = HPKEWebSocket(SocketCore(outer, answer.reader, answer.writer), outer, answer.headers, target)
        self._streams.add(socket)
        socket.on_end(self._streams.discard)
        return socket

    def _explain_cancel(self) -> None:
        """Raise ``StateError`` if a close of the endpoint, and not the app, cancelled this task.

        aiohttp cancels a call that waits for a free connection when its session closes.
        """
        task = asyncio.current_task()
        if task is not None and not task.cancelling():
            self._source.check_open()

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
            TimeoutError: If the key GET takes longer than ``get_timeout_s``.
            ProtocolError: For protected-message failures. A request body or a
                response over its limit gives ``limit_exceeded``.
            StateError: If the client or the endpoint is closed, or the reply is SSE.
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

    async def _request(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        data: object,
        json: object,
        timeout: aiohttp.ClientTimeout | None,  # noqa: ASYNC109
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

    async def _open_stream(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        data: object,
        json: object,
        timeout: aiohttp.ClientTimeout | None,  # noqa: ASYNC109
        live: bool,
    ) -> HPKEStreamResponse:
        target = self._resolve(url)
        if params is not None:
            target = target.update_query(params)
        source_backed = isinstance(data, (aiohttp.FormData, AsyncIterable))
        if source_backed and json is not None:
            raise ValueError("data and json are mutually exclusive")
        body, default_content_type = (b"", None) if source_backed else _encode_body(data, json)
        fields = CIMultiDict[str](headers or ())
        if default_content_type is not None and "content-type" not in fields:
            fields["content-type"] = default_content_type
        payload: aiohttp.payload.Payload | None = None
        # Before the form: a call that fails here must not use up the form or close the files of the caller.
        self._head(method, str(target), target.raw_authority, target.raw_path_qs, fields.items())
        client, lease = await self._make_client()
        try:
            if isinstance(data, aiohttp.FormData):
                payload = data()
                payload_content_type = payload.headers.get("Content-Type")
                if payload_content_type is not None:
                    if "content-type" in fields and fields["content-type"] != payload_content_type:
                        raise ValueError("content-type does not match the form boundary")
                    fields["content-type"] = payload_content_type
            head = self._head(method, str(target), target.raw_authority, target.raw_path_qs, fields.items())
            source: bytes | AsyncIterable[bytes] | aiohttp.payload.Payload = (
                payload if payload is not None else cast(AsyncIterable[bytes], data) if source_backed else body
            )
            chosen_timeout = timeout or self._http.timeout
            if live and timeout is None:
                session_timeout = self._http.timeout
                chosen_timeout = aiohttp.ClientTimeout(
                    total=None,
                    connect=session_timeout.connect,
                    sock_connect=session_timeout.sock_connect,
                    sock_read=None,
                )

            async def send(body: AsyncIterator[bytes]) -> OuterReply:
                try:
                    return await self._send("POST", self._endpoint, POST_FIELDS, body, chosen_timeout)
                except asyncio.CancelledError:
                    self._explain_cancel()
                    raise
                except _NETWORK_ERRORS as error:
                    raise TransportError("network_error", "protected HTTP request failed") from error

            driver, checked = await self._exchange(client, lease, head, _request_chunks(source), send)
        finally:
            client.close()
            if payload is not None:
                await payload.close()
        return HPKEStreamResponse(
            driver,
            driver.reply.status,
            ((field.name, field.value) for field in checked),
            target,
            method.upper(),
            self._streams,
        )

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


class HPKEStreamResponse(CheckedReply):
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
        registry: set[Closable],
    ) -> None:
        super().__init__(driver, registry)
        fields = CIMultiDict[str]()
        for name, value in headers:
            fields.add(name, value)
        self.status = status
        self.headers = CIMultiDictProxy(fields)
        self.url = url
        self.method = method


async def _request_chunks(
    source: bytes | AsyncIterable[bytes] | aiohttp.payload.Payload,
) -> AsyncGenerator[bytes, None]:
    if isinstance(source, aiohttp.payload.Payload):
        # An aiohttp payload can only write to a writer. This queue turns its writes into an iterator.
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        free = asyncio.Semaphore(1)

        class Writer:
            async def write(self, part: bytes) -> None:
                # The payload can use its buffer again after this call.
                await free.acquire()
                queue.put_nowait(_as_bytes(part))

        producer = asyncio.create_task(source.write(cast(Any, Writer())))
        producer.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (part := await queue.get()) is not None:
                free.release()
                yield part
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


__all__ = [
    "HPKEClientSession",
    "HPKEEndpoint",
    "HPKEResponse",
    "HPKEStreamResponse",
    "HPKEWebSocket",
    "HPKEWebSocketRefusedError",
]
