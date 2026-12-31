"""The two ends of a protected socket on ASGI: the WebSocket of the host, and the one that the app sees."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress

from starlette.types import Message, Receive, Send

from hpke_http.middleware._native_async import Turn, cancel_and_wait
from hpke_http.middleware._socket import CUT, OUTER_FAULT, OUTER_OK, SocketCore, SocketEndedError
from hpke_http.protocol import (
    AdmittedSocket,
    Header,
    SocketClose,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import decode_headers, filter_response_headers

_LOGGER = logging.getLogger(__name__)

# Close codes of RFC 6455, section 7.4.1.
_NORMAL = 1000
_APP_FAILED = 1011


class HostSocket:
    """The outer WebSocket, after its accept."""

    def __init__(self, receive: Receive, send: Send) -> None:
        self._receive = receive
        self._send = send
        self._next: asyncio.Future[Message] | None = None
        self._ended = False

    async def peek(self) -> None:
        """Wait until :meth:`receive` has something to give. A cancel loses no message."""
        if self._next is None:
            self._next = asyncio.ensure_future(self._receive())
        await asyncio.wait((self._next,))

    async def receive(self) -> bytes | None:
        """Return the next message, or ``None`` after the end. A text message gives ``b""``."""
        if self._ended:
            return None
        if self._next is None:
            message = await self._receive()
        else:
            await self.peek()
            message = self._next.result()
            self._next = None
        if message["type"] == "websocket.disconnect":
            self._ended = True
            return None
        return _as_bytes(message.get("bytes") or b"")

    async def send(self, message: bytes) -> None:
        """Send one binary message."""
        await self._pass({"type": "websocket.send", "bytes": message})

    async def close(self, code: int) -> None:
        """Close the WebSocket. After its end, this does nothing."""
        if not self._ended:
            self._ended = True
            await self._pass({"type": "websocket.close", "code": code})

    async def _pass(self, message: Message) -> None:
        # ASGI 2.4 asks for an OSError if the peer left, but some hosts raise another error.
        # Source: https://asgi.readthedocs.io/en/latest/specs/www.html#disconnected-client-send-exception
        try:
            await self._send(message)
        except Exception as error:
            raise SocketEndedError("the socket is lost") from error

    async def refuse(self, reply: bytes | None, code: int) -> None:
        """Send the protected reply, if there is one, and close the WebSocket."""
        with suppress(OSError):
            if reply is not None:
                await self.send(reply)
            await self.close(code)

    async def release(self) -> None:
        """Stop a receive that still waits."""
        if self._next is not None and (cancel := await cancel_and_wait(self._next)) is not None:
            raise cancel


class AppSocket:
    """The WebSocket that the app sees. The app answers first, and then :meth:`run` moves its messages."""

    def __init__(self, admitted: AdmittedSocket, outer: HostSocket) -> None:
        self._admitted = admitted
        self._outer = outer
        self._connecting = True
        # The open socket, or the reply that refuses it. A cancelled future: the client left before the answer.
        self._answer: asyncio.Future[SocketCore | bytes] = asyncio.get_running_loop().create_future()
        # The start and the body of a refusal that the app writes.
        self._refusal: tuple[int, tuple[Header, ...]] | None = None
        self._body = bytearray()
        self._turn = Turn()

    def _core(self) -> SocketCore | None:
        if not self._answer.done() or self._answer.cancelled():
            return None
        answer = self._answer.result()
        return answer if isinstance(answer, SocketCore) else None

    async def receive(self) -> Message:
        """Give the next ASGI event to the app."""
        if self._connecting:
            self._connecting = False
            return {"type": "websocket.connect"}
        if not self._answer.done():
            # A cancel of this call does not cancel the answer.
            await asyncio.wait((self._answer,))
        # Nothing below suspends while messages wait in the queue, or after the end. So let the other tasks run here:
        # the message is still in the queue, and a cancel loses none.
        await self._turn.used(0)
        core = self._core()
        message = SocketClose(CUT) if core is None else await core.receive()
        match message:
            case SocketClose(code, reason):
                return {"type": "websocket.disconnect", "code": code, "reason": reason}
            case str():
                return {"type": "websocket.receive", "text": message}
            case _:
                return {"type": "websocket.receive", "bytes": message}

    async def send(self, message: Message) -> None:
        """Take one ASGI event of the app."""
        core = self._core()
        match message["type"]:
            case "websocket.send" if core is not None:
                text = message.get("text")
                await core.send(_as_bytes(message["bytes"]) if text is None else text)
            case "websocket.close" if core is not None:
                core.close(message.get("code", _NORMAL), message.get("reason") or "")
            case _ if core is None and self._answer.done():
                raise SocketEndedError("the socket is closed")
            case "websocket.accept" if core is None:
                self._accept(message)
            case "websocket.close":
                self._answer.set_result(self._admitted.refuse(403))
            case "websocket.http.response.start" if core is None and self._refusal is None:
                headers = filter_response_headers(decode_headers(message.get("headers") or ()))
                self._refusal = int(message["status"]), headers
            case "websocket.http.response.body" if self._refusal is not None:
                self._body += _as_bytes(message.get("body", b""))
                if not message.get("more_body", False):
                    self._answer.set_result(self._admitted.refuse(*self._refusal, bytes(self._body)))
            case _:
                raise RuntimeError("application emitted an invalid ASGI WebSocket sequence")

    def _accept(self, message: Message) -> None:
        headers = filter_response_headers(decode_headers(message.get("headers") or ()))
        if subprotocol := message.get("subprotocol"):
            headers = (*headers, Header("sec-websocket-protocol", subprotocol))
        reader, writer, first = self._admitted.accept(headers)
        self._answer.set_result(SocketCore(self._outer, reader, writer, first=first))

    async def run(self) -> None:
        """Send the answer of the app. Then move the messages until the socket ends."""
        early = asyncio.create_task(self._outer.peek())
        try:
            await asyncio.wait((self._answer, early), return_when=asyncio.FIRST_COMPLETED)
        finally:
            early.cancel()
        if not self._answer.done():
            self._answer.cancel()
            # The client left, or it sent a message before the answer, which is a fault.
            if await self._outer.receive() is not None:
                await self._outer.refuse(None, OUTER_FAULT)
            return
        answer = self._answer.result()
        if isinstance(answer, SocketCore):
            await answer.run()
        else:
            await self._outer.refuse(answer, OUTER_OK)

    def finish(self, *, failed: bool) -> None:
        """End the socket, because the app ended."""
        if not self._answer.done():
            if not failed:
                # The app raised no error that the host could log, so nothing else shows this refusal.
                _LOGGER.error("refused a call with status 500: the app gave no answer to a WebSocket")
            self._answer.set_result(self._admitted.refuse(500))
        elif (core := self._core()) is not None:
            core.close(_APP_FAILED if failed else _NORMAL)


__all__ = ["AppSocket", "HostSocket"]
