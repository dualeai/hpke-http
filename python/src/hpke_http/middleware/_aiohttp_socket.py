"""The protected socket of the aiohttp client."""

from __future__ import annotations

import asyncio
import json as json_module
from collections.abc import Callable, Coroutine, Generator, Iterable
from contextlib import AbstractAsyncContextManager, suppress
from types import TracebackType
from typing import Any, Self, TypeVar

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from hpke_http import _native
from hpke_http.middleware._native_async import cancel_and_wait
from hpke_http.middleware._socket import CUT, OUTER_FAULT, OUTER_OK, SocketCore, SocketEndedError
from hpke_http.protocol import (
    Header,
    OpenSocket,
    ProtocolError,
    Response,
    SocketOpening,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError, filter_response_headers

# The wait for the outer Close of the server. In a normal end, the server closes first and there is no wait.
_OUTER_CLOSE_S = 1.0
# The outer close codes that a server sends before its answer: PROTOCOL.md, "Socket".
_FAILED = 1011
_FAULTS = range(4400, 4500)
_OpenedT = TypeVar("_OpenedT", bound=AbstractAsyncContextManager[Any])


class OuterWebSocket:
    """The outer WebSocket of aiohttp."""

    def __init__(self, socket: aiohttp.ClientWebSocketResponse[bool]) -> None:
        self._socket = socket

    async def receive(self) -> bytes | None:
        """Return the next message, or ``None`` after the end. A text message gives ``b""``."""
        message = await self._socket.receive()
        if message.type is aiohttp.WSMsgType.BINARY:
            return _as_bytes(message.data)
        # aiohttp answers a ping itself. Each other type is an end, also an outer message that is too long.
        return b"" if message.type is aiohttp.WSMsgType.TEXT else None

    async def send(self, message: bytes) -> None:
        """Send one binary message. aiohttp raises an ``OSError`` after the end."""
        await self._socket.send_bytes(message)

    async def close(self, code: int) -> None:
        """Close the WebSocket. After its end, this does nothing."""
        await self._socket.close(code=code)

    @property
    def code(self) -> int | None:
        """The close code of the server."""
        return self._socket.close_code


async def connect_outer(session: aiohttp.ClientSession, endpoint: URL) -> OuterWebSocket:
    """Open the outer WebSocket. It holds no field, cookie, or credential of the app."""
    try:
        socket = await session.ws_connect(
            endpoint,
            protocols=(_native.SOCKET_PROTOCOL,),
            # aiohttp makes this class with the old names of attrs, and pyright does not see its parameters.
            timeout=aiohttp.ClientWSTimeout(ws_close=_OUTER_CLOSE_S),  # pyright: ignore[reportCallIssue]
            # aiohttp refuses a message of exactly this size too.
            max_msg_size=_native.MAX_SERVER_MESSAGE + 1,
        )
    except aiohttp.ClientResponseError as error:
        raise TransportError(
            "outer_status",
            f"protected endpoint returned outer status {error.status} for a WebSocket",
            status_code=error.status,
        ) from error
    except (aiohttp.ClientError, TimeoutError) as error:
        raise TransportError("network_error", "protected WebSocket failed") from error
    outer = OuterWebSocket(socket)
    if socket.protocol != _native.SOCKET_PROTOCOL:
        await outer.close(OUTER_OK)
        raise TransportError("outer_subprotocol", f"protected endpoint must select {_native.SOCKET_PROTOCOL}")
    return outer


async def open_socket(outer: OuterWebSocket, opening: SocketOpening, first: bytes) -> OpenSocket | Response:
    """Send the first message and read the answer. The caller closes the outer socket after an error."""
    try:
        await outer.send(first)
        answer = await outer.receive()
    except (aiohttp.ClientError, SocketEndedError) as error:
        raise TransportError("network_error", "protected WebSocket failed") from error
    if answer is None:
        if (code := outer.code) == _FAILED or code in _FAULTS:
            raise TransportError(
                "outer_closed", f"protected endpoint closed the WebSocket with code {code}", close_code=code
            )
        raise TransportError("network_error", "protected WebSocket ended before its answer")
    try:
        return opening.read(answer)
    except ProtocolError:
        await outer.close(OUTER_FAULT)
        raise


class HPKEWebSocketRefusedError(aiohttp.WSServerHandshakeError):
    """The app or the server refused the socket with a whole reply.

    ``status`` and ``headers`` are those of the reply inside, and ``body`` has
    its bytes. The app may have done work before it refused the socket.
    """

    def __init__(self, url: URL, reply: Response) -> None:
        fields = _fields(reply.headers)
        request = aiohttp.RequestInfo(url, "GET", CIMultiDictProxy(CIMultiDict[str]()), url)
        super().__init__(request, (), status=reply.status, message="the socket was refused", headers=fields)
        self.body = reply.body


class HPKEWebSocket:
    """An open protected socket with the main methods of ``aiohttp.ClientWebSocketResponse``.

    ``headers`` holds the checked fields of the answer. The library answers and
    sends pings itself. One task can receive while others send.

    A lost socket has the ``close_code`` 1006, and ``async for`` ends for it as
    for a normal close. So compare ``close_code`` if this matters. A server ends
    a socket with code 1001 before it is one hour old: then open a new one.
    """

    def __init__(self, core: SocketCore, outer: OuterWebSocket, headers: Iterable[Header], url: URL) -> None:
        self._core = core
        self._outer = outer
        self._running = asyncio.create_task(core.run())
        self._end_given = False
        self.headers = _fields(headers)
        self.url = url

    @property
    def protocol(self) -> str | None:
        """The subprotocol that the app chose, or ``None``."""
        return self.headers.get("sec-websocket-protocol")

    @property
    def closed(self) -> bool:
        """Return whether the outer connection is closed too."""
        return self._running.done()

    @property
    def close_code(self) -> int | None:
        """The code of the Close from the server, 1005 for a Close with no code, or 1006 for a lost socket."""
        return None if self._core.result is None else self._core.result.code

    async def send_str(self, data: str) -> None:
        """Send one text message. A cancelled call sends nothing of it.

        Raises:
            aiohttp.ClientConnectionResetError: After the end, or after a Close of one side.
        """
        if not isinstance(data, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"data must be str, not {type(data).__name__}")
        await self._send(data)

    async def send_bytes(self, data: bytes) -> None:
        """Send one binary message, as :meth:`send_str` does."""
        await self._send(_as_bytes(data))

    async def send_json(self, data: Any, *, dumps: Callable[[Any], str] = json_module.dumps) -> None:
        """Send ``data`` as JSON in one text message."""
        await self.send_str(dumps(data))

    async def _send(self, message: str | bytes) -> None:
        try:
            await self._core.send(message)
        except SocketEndedError as error:
            raise aiohttp.ClientConnectionResetError(str(error)) from None

    async def receive(self, timeout: float | None = None) -> aiohttp.WSMessage:  # noqa: ASYNC109
        """Return the next message: ``TEXT``, ``BINARY``, one ``CLOSE``, and then ``CLOSED``.

        A lost socket, and a socket after your :meth:`close`, give only
        ``CLOSED``. A cancel, or the ``TimeoutError`` after ``timeout`` seconds,
        loses no message.
        """
        if self._end_given:
            return _CLOSED
        async with asyncio.timeout(timeout):
            message = await self._core.receive()
        if isinstance(message, str):
            return aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, message, "")
        if isinstance(message, bytes):
            return aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, message, "")
        await self._ended()
        # A cancel above gives the end again in the next call.
        self._end_given = True
        if message.code == CUT:
            return _CLOSED
        return aiohttp.WSMessage(aiohttp.WSMsgType.CLOSE, message.code, message.reason)

    async def receive_str(self, *, timeout: float | None = None) -> str:  # noqa: ASYNC109
        """Return the next text message. Each other message raises ``aiohttp.WSMessageTypeError``."""
        return (await self._receive(aiohttp.WSMsgType.TEXT, timeout)).data

    async def receive_bytes(self, *, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        """Return the next binary message. Each other message raises ``aiohttp.WSMessageTypeError``."""
        return (await self._receive(aiohttp.WSMsgType.BINARY, timeout)).data

    async def receive_json(
        self,
        *,
        loads: Callable[[str], Any] = json_module.loads,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> Any:
        """Return the JSON value of the next text message."""
        return loads(await self.receive_str(timeout=timeout))

    async def _receive(self, kind: aiohttp.WSMsgType, seconds: float | None) -> aiohttp.WSMessage:
        message = await self.receive(seconds)
        if message.type is not kind:
            raise aiohttp.WSMessageTypeError(f"received {message.type.name}, not {kind.name}")
        return message

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> aiohttp.WSMessage:
        message = await self.receive()
        if message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
            raise StopAsyncIteration
        return message

    async def close(self, *, code: int = 1000, message: bytes = b"") -> bool:
        """Send a Close after the messages that wait, and wait for the Close of the server.

        ``message`` is the reason as UTF-8, with at most 123 bytes. The call ends
        also if the server takes no message for 80 seconds, or sends no Close for 10
        seconds after this one. Then :attr:`close_code` is 1006, and the server may
        not have all messages. After the call, :meth:`receive` gives no message that
        arrived before. Return ``False`` if the socket was closed before.

        Raises:
            ProtocolError: ``invalid_configuration`` for a code that no side can send, or a long reason.
        """
        if self._running.done():
            return False
        self._core.close(code, message.decode())
        await self._ended()
        # As in aiohttp, the app asked for the end, so receive() does not report it.
        self._end_given = True
        return True

    async def _ended(self) -> None:
        """Wait for the end of the outer connection. A cancel does not stop it."""
        await asyncio.wait((self._running,))
        # A lost connection is no error here. A fault of this library is one.
        if not self._running.cancelled():
            self._running.result()

    async def aclose(self) -> None:
        """Drop the connection with no Close, for the end of the client."""
        cancel = await cancel_and_wait(self._running)
        with suppress(OSError):
            await self._outer.close(OUTER_OK)
        if cancel is not None:
            raise cancel

    def on_end(self, forget: Callable[[HPKEWebSocket], object]) -> None:
        """Call ``forget`` with this object after the end."""
        self._running.add_done_callback(lambda _: forget(self))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()


class AwaitableContext(Coroutine[Any, Any, _OpenedT]):
    """A reply or a socket that ``await`` gives, and that ``async with`` also closes, as in aiohttp.

    It is a coroutine too, because ``asyncio.create_task()`` and ``asyncio.TaskGroup`` take nothing else. As with each
    coroutine, use it one time.
    """

    def __init__(self, coroutine: Coroutine[Any, Any, _OpenedT]) -> None:
        self._coroutine = coroutine

    def send(self, value: Any) -> Any:
        return self._coroutine.send(value)

    def throw(self, *error: Any) -> Any:
        try:
            return self._coroutine.throw(*error)
        finally:
            # A cancel comes in here, and its error holds this frame. Without this line, the body of the call stays
            # until the garbage collector runs: see run_native.
            del error

    def close(self) -> None:
        self._coroutine.close()

    def __await__(self) -> Generator[Any, None, _OpenedT]:
        return self._coroutine.__await__()

    async def __aenter__(self) -> _OpenedT:
        self._opened = await self._coroutine
        return self._opened

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        await self._opened.__aexit__(kind, error, trace)


_CLOSED = aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None)


def _fields(headers: Iterable[Header]) -> CIMultiDictProxy[str]:
    checked = filter_response_headers((field.name, field.value) for field in headers)
    return CIMultiDictProxy(CIMultiDict[str]((field.name, field.value) for field in checked))


__all__ = [
    "AwaitableContext",
    "HPKEWebSocket",
    "HPKEWebSocketRefusedError",
    "OuterWebSocket",
    "connect_outer",
    "open_socket",
]
