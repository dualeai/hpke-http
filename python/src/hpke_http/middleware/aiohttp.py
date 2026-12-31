"""aiohttp client adapter for checked finite replies, live SSE replies, and sockets."""

from __future__ import annotations

import asyncio
import json as json_module
import re
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import aclosing, asynccontextmanager
from contextvars import ContextVar
from email.message import Message
from functools import partial
from http import HTTPStatus
from types import AsyncGeneratorType
from typing import Any, Self, cast
from urllib.parse import urlencode
from weakref import WeakKeyDictionary

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from hpke_http.middleware._aiohttp_socket import (
    AwaitableContext,
    HPKEWebSocket,
    HPKEWebSocketRefusedError,
    connect_outer,
    open_socket,
)
from hpke_http.middleware._client import (
    DEFAULT_GET_TIMEOUT_S,
    POST_FIELDS,
    CheckedReply,
    ClientCore,
    Closable,
    EndpointCore,
    OuterReply,
    reject_options,
)
from hpke_http.middleware._discovery import start
from hpke_http.middleware._exchange import CheckedStream
from hpke_http.middleware._native_async import INLINE_LEN, cancel_and_wait
from hpke_http.middleware._socket import OUTER_OK, SocketCore
from hpke_http.protocol import (
    DEFAULT_LIMITS,
    Header,
    Limits,
    OpenSocket,
    ProtocolError,
    SocketHead,
    StateError,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError, filter_request_headers, media_type

_CLIENT_ERROR_STATUS = 400
# How long a close of the endpoint waits for the cleanup of the body sources. A cleanup can wait without end.
_CLEANUP_TIMEOUT_S = 10.0
# The ends of the uploads that run this code. A source can close its endpoint, and that close must not wait for the
# source. There are more than one if a source sends a call that has a source of its own.
_uploads_around: ContextVar[tuple[asyncio.Future[Any], ...]] = ContextVar("_uploads_around", default=())
# RFC 6455, section 4.1: a subprotocol is a token. A comma would make two of one.
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
# Options that add credentials, cookies, or request defaults to the outer requests. A client middleware, a trace
# hook, and a request class can add credentials; a middleware can also send the one-use sealed body again.
# Source: https://docs.aiohttp.org/en/stable/client_advanced.html#client-middleware
# With ``connector_owner=False``, a close of the session does not end the calls in flight.
_FORBIDDEN_OPTIONS = {
    "auth",
    "base_url",
    "connector_owner",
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
    """A whole checked reply, with a part of the API of ``aiohttp.ClientResponse``.

    The body is in memory. So there is no ``content`` stream, and ``release()`` and
    ``close()`` do nothing. There is also no redirect history and no cookie.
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
        self.status = status
        self.headers = CIMultiDictProxy(CIMultiDict[str](headers))
        self._body = body
        self.url = url
        self.method = method
        self.reason = _reason_phrase(status)

    @property
    def ok(self) -> bool:
        """Return whether the status is below 400."""
        return self.status < _CLIENT_ERROR_STATUS

    @property
    def closed(self) -> bool:
        """Always ``True``: the whole reply is here already."""
        return True

    @property
    def content_type(self) -> str:
        """The media type in lowercase, with no parameters."""
        return media_type(self.headers.get("content-type"))

    async def read(self) -> bytes:
        """Return the whole checked body."""
        return self._body

    async def text(self, encoding: str | None = None, errors: str = "strict") -> str:
        """Return the body as text. The default ``encoding`` is the charset of the reply, or else UTF-8."""
        selected = encoding or _charset(self.headers.get("content-type", "")) or "utf-8"
        return self._body.decode(selected, errors)

    async def json(
        self,
        *,
        encoding: str | None = None,
        loads: Any = json_module.loads,
        content_type: str | None = "application/json",
    ) -> Any:
        """Return the body as JSON.

        Another media type than ``content_type`` raises ``aiohttp.ContentTypeError``. The
        default also takes ``application/*+json``. With ``None`` there is no check.
        """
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
        """The URL and the method of the app request, for the errors of aiohttp. It has no headers."""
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
        """Do nothing: the outer reply is already released."""

    def close(self) -> None:
        """Do nothing: the outer reply is already closed."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        self.release()


class HPKEEndpoint(EndpointCore):
    """One HTTPS endpoint of the service: its server key and one aiohttp session.

    Give one of ``trusted_roots`` and ``pinned_key``. ``trusted_roots`` holds the
    root public keys of the service as PEM text: the endpoint gets the server key
    with a GET, and uses only a key that one of them signed. ``pinned_key`` is the
    server public key file as PEM text: the endpoint uses it with no GET, no
    signature check, and no end date. ``get_timeout_s`` limits one key GET, in
    seconds. ``timeout`` limits the protected POST of each call that has no
    ``timeout`` of its own. Set connector, proxy, and session options here. The
    endpoint closes its connector, so do not share a connector. Make this endpoint
    inside a running event loop, and share it among the clients of that loop. A
    cancelled caller does not stop a key GET needed by other callers.

    Raises:
        TransportError: ``invalid_target`` for a wrong endpoint URL.
        ProtocolError: ``invalid_configuration`` for a wrong root key or a wrong pinned key.
        TypeError: For both or neither of ``trusted_roots`` and ``pinned_key``, or an empty root list.
        ValueError: For a ``get_timeout_s`` that is not positive and finite, or an option that
            adds credentials, cookies, headers, client middlewares, trace hooks, a request
            class, or a base URL, or that keeps the connections open after a close.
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
        # Each reply that _close_reply() did not close yet, with the body of its request.
        self._replies: WeakKeyDictionary[aiohttp.ClientResponse, AsyncGenerator[bytes, None] | None] = (
            WeakKeyDictionary()
        )
        # close() waits for these: one future for each body source that runs, and the tasks of _end_body().
        self._uploads: set[asyncio.Future[Any]] = set()

    _network_errors = _NETWORK_ERRORS

    async def _get(self, headers: dict[str, str]) -> OuterReply:
        return await self._send("GET", URL(self._url), headers, None, _NO_TIMEOUT)

    async def _send(
        self,
        method: str,
        url: URL,
        headers: dict[str, str],
        body: AsyncGenerator[bytes, None] | None,
        timeout: aiohttp.ClientTimeout,  # noqa: ASYNC109
    ) -> OuterReply:
        try:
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
        except BaseException:
            self._end_body(body)
            raise
        self._replies[response] = body

        async def close() -> None:
            self._close_reply(response)

        return OuterReply(
            response.status,
            response.headers.getall("content-type", ()),
            response.headers.getall("content-encoding", ()),
            response.content.iter_chunked(64 * 1024),
            close,
        )

    def _close_reply(self, reply: aiohttp.ClientResponse) -> None:
        """Close one reply and the body of its request, with one cancel of the upload task at most.

        aiohttp cancels this task at the end of a reply, and each ``ClientResponse.close()`` cancels it again. An
        async iterable runs in this task, so a second cancel would stop its cleanup.
        NOTE: Use this method for each reply of ``_send()``, and not ``close()`` or ``release()`` of aiohttp.
        Source: https://github.com/aio-libs/aiohttp/blob/v3.14.5/aiohttp/client_reqrep.py#L871
        """
        if not reply.closed:
            reply.close()
        else:
            # What ClientResponse.close() does more: later reads fail, and the upload task does not keep the connection.
            reply.content.set_exception(aiohttp.ClientConnectionError("Connection closed"))
            if reply.connection is not None:
                reply.connection.close()
        # Forget the reply: the endpoint can close in the same loop turn, and a second aclose() of the body would fail.
        self._end_body(self._replies.pop(reply, None))

    def _end_body(self, body: AsyncGenerator[bytes, None] | None) -> None:
        """Close a body that waits between two parts, in a task of its own.

        If the upload task waits for the network, its cancel does not reach the body. Python then closes the body only
        when it frees it, and the error that the caller gets can hold it for long. If the upload task waits for the
        source, its cancel ends the body, and there is nothing to do here.
        """
        # A body that already ended has no frame.
        if isinstance(body, AsyncGeneratorType) and body.ag_frame and not body.ag_running:
            closing = asyncio.create_task(body.aclose())
            self._uploads.add(closing)
            closing.add_done_callback(self._uploads.discard)

    async def _track_source(self, chunks: AsyncGenerator[bytes, None]) -> AsyncGenerator[bytes, None]:
        """Yield ``chunks``. A close of this endpoint waits for the end of their source."""
        ended = asyncio.get_running_loop().create_future()
        self._uploads.add(ended)
        around = (*_uploads_around.get(), ended)
        _uploads_around.set(around)
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            # The task of _end_body() can run this end, and it has a context of its own.
            _uploads_around.set(around)
            try:
                await chunks.aclose()
            finally:
                self._uploads.discard(ended)
                ended.set_result(None)

    async def _close_http(self) -> None:
        # A close of the session does not wake a task that reads an open reply.
        for reply in tuple(self._replies):
            self._close_reply(reply)
        await self._http.close()
        # A program often ends just after this close, and asyncio.run() then cancels each task that still runs.
        # A close inside a source waits for no upload: two sources that close this endpoint would wait for each other.
        if self._uploads and self._uploads.isdisjoint(_uploads_around.get()):
            await asyncio.wait(tuple(self._uploads), timeout=_CLEANUP_TIMEOUT_S)

    async def close(self) -> None:
        """Stop new calls, and close the outer session and its connector.

        A call that has not sent its POST raises ``StateError``. A call that waits for its
        reply, and an open live reply, raise ``TransportError`` with ``network_error``. An
        open socket is lost, with code 1006 on both sides.

        The close waits up to 10 seconds for the cleanup of async body sources. It can
        miss a source in a form. A close inside a source does not wait.
        """
        await self._shutdown()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()


class HPKEClientSession(ClientCore[HPKEEndpoint, str | URL, AwaitableContext[HPKEResponse]]):
    """Send protected aiohttp requests and WebSockets with one PSK through one endpoint.

    Set the connector and session options on the ``HPKEEndpoint``. The URL of a
    request must have the origin of the endpoint, or ``target_origin`` if you set it.
    The client removes transport fields, such as ``Connection`` and ``Host``, and
    encrypts the other fields and each body. It does not follow redirects. It has only
    a part of the API of ``aiohttp.ClientSession``.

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
        self._track_source = endpoint._track_source  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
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

    @asynccontextmanager
    async def stream(
        self,
        method: str,
        url: str | URL,
        *,
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
        data: object = None,
        json: object = None,
        timeout: aiohttp.ClientTimeout | None = None,  # noqa: ASYNC109
    ) -> AsyncGenerator[HPKEStreamResponse, None]:
        """Open a reply with ``async with``.

        An SSE reply opens after the checks of its head, and a finite reply after all
        its checks. Without ``timeout=`` there is no total or read timeout. Read
        the body once: use ``iter_sse()`` if ``mode`` is ``"sse"``, or ``read()`` if it
        is ``"finite"``.
        """
        opening = self._open_stream(
            method, url, params=params, headers=headers, data=data, json=json, timeout=timeout, live=True
        )
        async with aclosing(await opening) as reply:
            yield reply

    def ws_connect(
        self,
        url: str | URL,
        *,
        protocols: Iterable[str] = (),
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None = None,
        open_timeout_s: float = DEFAULT_OPEN_TIMEOUT_S,
    ) -> AwaitableContext[HPKEWebSocket]:
        """Open a protected socket: ``async with client.ws_connect(url) as socket``.

        You can also use it with ``await`` or ``asyncio.create_task()``: then close the
        socket yourself.

        The scheme is ``wss`` or ``https``. ``protocols`` and ``headers``, such
        as ``origin``, go to the app inside. ``open_timeout_s`` limits the time
        after the key GET until the answer of the app. The library does not
        connect again after the end.

        Raises:
            HPKEWebSocketRefusedError: If the app or the server refuses the
                socket with a reply. It is an ``aiohttp.WSServerHandshakeError``.
            TransportError: For a wrong URL, and for a fault of the key GET or the outer
                WebSocket. See its ``code``.
            TimeoutError: If the key GET or the opening takes longer than its limit.
            ProtocolError: If a check of the engine fails, also for a field or a
                subprotocol that is not valid.
            StateError: If the client or the endpoint is closed.
        """
        if isinstance(protocols, str):
            # A string is an iterable of strings too, so a type checker does not find this.
            raise TypeError("protocols must be a list of names")
        return AwaitableContext(self._connect(url, tuple(protocols), params, headers, open_timeout_s))

    async def _connect(
        self,
        url: str | URL,
        protocols: tuple[str, ...],
        params: Mapping[str, str | int | float] | None,
        headers: Mapping[str, str] | Iterable[tuple[str, str]] | None,
        open_timeout_s: float,
    ) -> HPKEWebSocket:
        target = URL(url).with_fragment(None)
        if target.scheme == "wss":
            target = target.with_scheme("https")
        if params is not None:
            target = target.update_query(params)
        self._check("GET", str(target))
        fields = filter_request_headers(CIMultiDict[str](headers or ()).items())
        if len(set(protocols)) != len(protocols) or not all(map(_TOKEN.fullmatch, protocols)):
            raise ProtocolError("invalid_configuration", "each subprotocol must be a token, and occur once")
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
    ) -> AwaitableContext[HPKEResponse]:
        """Send one protected request. Use it with ``await``, ``async with``, or ``asyncio.create_task()``.

        The URL must be absolute HTTPS, with no credentials in it. ``data`` is bytes,
        text, a form mapping, ``aiohttp.FormData``, or an async iterable of bytes. The
        client closes an async generator that it began to read. ``json`` is a value to
        send as JSON. You get an :class:`HPKEResponse` after the whole reply passes its
        checks. The app may have run the request even if this call fails.

        Raises:
            TransportError: For a wrong URL, and for a fault of the key GET, the POST,
                or the outer reply. See its ``code``.
            TimeoutError: If the key GET takes longer than ``get_timeout_s``.
            ProtocolError: If a check of the engine fails. A request body or a reply
                over its limit gives ``limit_exceeded``.
            StateError: If the client or the endpoint is closed, or the reply is SSE.
        """
        open_stream = partial(
            self._open_stream,
            method,
            url,
            params=params,
            headers=headers,
            data=data,
            json=json,
            timeout=timeout,
            live=False,
        )
        return AwaitableContext(_read_finite(open_stream))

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
        target = URL(url).with_fragment(None)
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
        head = self._head(method, str(target), target.raw_authority, target.raw_path_qs, fields.items())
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

            async def send(body: AsyncGenerator[bytes, None]) -> OuterReply:
                try:
                    return await self._send("POST", self._endpoint, POST_FIELDS, body, chosen_timeout)
                except asyncio.CancelledError:
                    self._explain_cancel()
                    raise
                except _NETWORK_ERRORS as error:
                    raise TransportError("network_error", "protected HTTP request failed") from error

            chunks = _request_chunks(source)
            if source_backed:
                chunks = self._track_source(chunks)
            driver, checked = await self._exchange(client, lease, head, chunks, send)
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


class HPKEStreamResponse(CheckedReply):
    """A reply of ``stream()``: its checked head, and its body, which you read one time.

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
        self.status = status
        self.headers = CIMultiDictProxy(CIMultiDict[str](headers))
        self.url = url
        self.method = method


async def _read_finite(open_stream: Callable[[], Awaitable[HPKEStreamResponse]]) -> HPKEResponse:
    # The argument is a function, not a coroutine. Python warns about a coroutine that never starts, so a call that is
    # cancelled before its start would give a warning.
    async with aclosing(await open_stream()) as stream:
        if stream.mode == "sse":
            raise StateError("use stream() for an SSE reply")
        return HPKEResponse(
            status=stream.status,
            headers=stream.headers.items(),
            body=await stream.read(),
            url=stream.url,
            method=stream.method,
        )


async def _request_chunks(
    source: bytes | AsyncIterable[bytes] | aiohttp.payload.Payload,
) -> AsyncGenerator[bytes, None]:
    if isinstance(source, aiohttp.payload.Payload):
        # An aiohttp payload can only write to a writer. This queue turns its writes into an iterator.
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        free = asyncio.Semaphore(1)
        held: list[bytes] = []
        size = 0

        class Writer:
            async def write(self, part: bytes) -> None:
                # A form has many parts of a few bytes, and each part of an upload has a cost of its own. So join them.
                # The payload can use its buffer again after this call.
                nonlocal size
                held.append(_as_bytes(part))
                size += len(held[-1])
                if size >= INLINE_LEN:
                    await free.acquire()
                    queue.put_nowait(b"".join(held))
                    held.clear()
                    size = 0

        producer = asyncio.create_task(source.write(cast(Any, Writer())))
        producer.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (part := await queue.get()) is not None:
                free.release()
                yield part
            await producer
            if held:
                yield b"".join(held)
        finally:
            # A cancel of this task during the wait must not stop the cleanup of the source.
            # NOTE: If the source waits at a ``yield``, the cancel of the producer does not reach it. Only Python can
            # close it then, because aiohttp keeps it in a private field. A close of the endpoint does not wait for it.
            if (cancel := await cancel_and_wait(producer)) is not None:
                raise cancel
    elif isinstance(source, bytes):
        yield source
    else:
        chunks = aiter(source)
        try:
            async for chunk in chunks:
                yield chunk
        finally:
            # A loop that ends early leaves a generator open. Close nothing else: the caller can use another iterator,
            # such as an open file, after the call.
            if isinstance(chunks, AsyncGenerator):
                await chunks.aclose()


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


def _charset(content_type: str) -> str | None:
    field = Message()
    field["content-type"] = content_type
    return field.get_content_charset()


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
