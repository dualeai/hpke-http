"""One open socket on asyncio, for both sides: the messages, the Close, and the timers of PROTOCOL.md, "Socket"."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
from typing import Protocol

from hpke_http import _native
from hpke_http.middleware._native_async import Turn, cancel_and_wait
from hpke_http.protocol import (
    SocketClose,
    SocketFaultError,
    SocketPing,
    SocketPong,
    SocketReader,
    SocketTooLong,
    SocketWriter,
)

# About this many bytes wait in each direction. One message always fits.
_QUEUE_LEN = 1024 * 1024
# What a message costs in a queue, next to its bytes.
_MESSAGE_COST = 1024

# Close codes of RFC 6455, section 7.4.1. The last two are never sent.
GOING_AWAY = 1001
TOO_LONG = 1009
NO_CODE = 1005
CUT = 1006
# Outer close codes.
OUTER_OK = 1000
OUTER_FAILED = 1011
OUTER_FAULT = 4400
OUTER_TIMEOUT = 4408


class OuterSocket(Protocol):
    """The WebSocket that carries the encrypted messages. It raises ``OSError`` when the connection is lost."""

    async def receive(self) -> bytes | None:
        """Return the next message, or ``None`` after the end. A text message, which is a fault, gives ``b""``."""
        ...

    async def send(self, message: bytes) -> None:
        """Send one binary message."""
        ...

    async def close(self, code: int) -> None:
        """Close the WebSocket. After its end, this does nothing."""
        ...


class SocketEndedError(OSError):
    """The socket is closed or lost, so it sends no more messages."""


def silence_secs() -> int:
    """Return the time after which a silent peer is lost: one quiet time before each ping, and one after the last."""
    return _native.SOCKET_PING_SECS * (_native.SOCKET_PINGS + 1)


def ending_secs() -> int:
    """Return the longest end of a socket: the Close of this side, the one of the peer, and the outer close."""
    return 3 * _native.SOCKET_CLOSE_SECS


def _cost(message: str | bytes) -> int:
    return len(message) + _MESSAGE_COST


class _Queue:
    """The messages of one direction that wait."""

    def __init__(self) -> None:
        # There is a message, or something else that the reader of the queue looks at.
        self.ready = asyncio.Event()
        self._room = asyncio.Event()
        self._messages: deque[str | bytes] = deque()
        self._size = 0
        self._refuses = False

    async def put(self, message: str | bytes) -> bool:
        """Wait for room. Return ``False`` if the queue takes no more. A cancelled call puts nothing."""
        while self._size >= _QUEUE_LEN and not self._refuses:
            self._room.clear()
            await self._room.wait()
        if not self._refuses:
            self._messages.append(message)
            self._size += _cost(message)
            self.ready.set()
        return not self._refuses

    def pop(self) -> str | bytes | None:
        """Return the next message. With none, the caller can wait for :attr:`ready`."""
        if not self._messages:
            self.ready.clear()
            return None
        message = self._messages.popleft()
        self._size -= _cost(message)
        self._room.set()
        return message

    def refuse(self) -> None:
        """Take no more. The messages in the queue stay."""
        self._refuses = True
        self._room.set()


class SocketCore:
    """An open socket. The owner runs :meth:`run`, and the app uses the other methods in the same event loop.

    One task reads and one writes. The reader never waits for a write, so two sides that both send much cannot
    block each other. It waits only for an app that does not take its messages.

    A peer that does not read can block the writer, so the writer cannot end the socket then. Two more tasks do
    this: one looks for a silent peer, and one for a Close that cannot go out.
    """

    def __init__(
        self, outer: OuterSocket, reader: SocketReader, writer: SocketWriter, *, first: bytes | None = None
    ) -> None:
        """Take the two directions. ``first`` is the first message of a server. A client has none."""
        self._outer = outer
        self._reader = reader
        self._writer = writer
        self._server = first is not None
        self._first = first
        self._incoming = _Queue()
        self._outgoing = _Queue()
        # The message that is not sent to its end, and where it goes on.
        self._open: tuple[str | bytes, int] | None = None
        self._pong: bytes | None = None
        # The last message was a pong or a ping, so a message of the app goes first now.
        self._controlled = False
        self._ping = False
        # The Close of this side. It goes out after the messages, or at once.
        self._end: tuple[int | None, str] | None = None
        self._hurry = False
        # How the socket ended, for the app.
        self._result: SocketClose | None = None
        self._outer_code = OUTER_OK
        self._heard = 0.0
        self._pings = 0
        # The reader waits for the app, so it cannot hear the peer.
        self._full = False
        # The time limit of a Close that waits behind messages counts from here. The event says that the limit changed.
        self._since = 0.0
        self._closing = asyncio.Event()

    @property
    def result(self) -> SocketClose | None:
        """How the peer ended the socket. Code 1005 is a Close with no code, and 1006 is a lost socket."""
        return self._result

    async def send(self, message: str | bytes) -> None:
        """Take a message. A cancelled call sends nothing of it.

        Raises:
            SocketEndedError: after the end, or after a Close of one side.
            UnicodeEncodeError: for a text with a lone surrogate, which has no UTF-8 form.
        """
        if isinstance(message, str) and not message.isascii():
            # The writer would fail later, and end the socket for an error of this one call.
            message.encode()
        if not await self._outgoing.put(message):
            raise SocketEndedError("the socket is closed")

    async def receive(self) -> str | bytes | SocketClose:
        """Return the next message, or :attr:`result` after the last one. A cancelled call loses no message."""
        while (message := self._incoming.pop()) is None:
            if self._result is not None:
                return self._result
            await self._incoming.ready.wait()
        return message

    def close(self, code: int | None, reason: str = "") -> None:
        """Send a Close after the messages that :meth:`send` took. The first Close counts.

        If the peer takes no message for :func:`silence_secs`, the socket ends as a lost one.

        Raises:
            ProtocolError: ``invalid_configuration`` for a code that no side can send, and for a long reason.
        """
        SocketWriter.check_end(code, reason)
        self._finish(code, reason, hurry=False)

    def _finish(self, code: int | None, reason: str = "", *, hurry: bool = True) -> None:
        """Decide to close. The first Close counts, and a second call gives it no more time.

        An app that closes wants its messages out, so each one gets the time of a silent peer. In a ``hurry``, the
        messages that wait do not go out, and the Close must be out after the close time. This also replaces a longer
        limit that runs already.
        """
        if self._end is None or (hurry and not self._hurry):
            self._since = asyncio.get_running_loop().time()
            self._closing.set()
        if self._end is None:
            self._end = code, reason
        self._hurry = self._hurry or hurry
        self._outgoing.refuse()
        self._outgoing.ready.set()
        # From now on, the reader looks only for the Close of the peer.
        self._incoming.refuse()

    def _ended(self, result: SocketClose) -> None:
        if self._result is None:
            self._result = result
        self._outgoing.refuse()
        self._incoming.refuse()
        self._incoming.ready.set()

    async def run(self) -> None:
        """Move the messages until both sides sent a Close or the socket is lost. Then close the outer socket."""
        loop = asyncio.get_running_loop()
        self._heard = loop.time()
        look = asyncio.create_task(self._look_for_silence())
        stuck = asyncio.create_task(self._look_for_a_stuck_close())
        life = None
        if self._server:
            # The socket is closed within its hour, also if each wait of the end is long.
            life = loop.call_later(_native.SOCKET_LIFETIME_SECS - ending_secs(), self._finish, GOING_AWAY)
        reading, writing = asyncio.create_task(self._read()), asyncio.create_task(self._write())
        both = {reading, writing}
        error: BaseException | None = None
        try:
            await asyncio.wait({*both, look, stuck}, return_when=asyncio.FIRST_COMPLETED)
            if not look.done() and not stuck.done():
                # One side sent its Close. An error ends the wait.
                await asyncio.wait(both, timeout=_native.SOCKET_CLOSE_SECS, return_when=asyncio.FIRST_EXCEPTION)
            done = [task for task in both if task.done()]
            error = next(filter(None, (task.exception() for task in done)), None)
            if error is None and len(done) < len(both) and self._outer_code == OUTER_OK:
                self._outer_code = OUTER_TIMEOUT
        finally:
            if life is not None:
                life.cancel()
            try:
                cancel = await cancel_and_wait(*both, look, stuck)
            finally:
                self._ended(SocketClose(CUT))
                self._reader.close()
                self._writer.close()
            if cancel is not None:
                raise cancel
        await self._close_outer(error)

    async def _close_outer(self, error: BaseException | None) -> None:
        # An OSError is a lost connection. Another error is a fault of this library.
        fault = None if isinstance(error, OSError) else error
        if fault is not None:
            self._outer_code = OUTER_FAILED
        # NOTE: TimeoutError is an OSError.
        if error is None and self._outer_code == OUTER_OK and not self._server:
            # RFC 6455, section 7.1.1: the server closes first. It sends no message after its Close.
            with suppress(OSError):
                async with asyncio.timeout(_native.SOCKET_CLOSE_SECS):
                    if await self._outer.receive() is not None:
                        self._outer_code = OUTER_FAULT
        with suppress(OSError):
            async with asyncio.timeout(_native.SOCKET_CLOSE_SECS):
                await self._outer.close(self._outer_code)
        if fault is not None:
            raise fault

    async def _read(self) -> None:
        loop, turn = asyncio.get_running_loop(), Turn()
        while True:
            message = await self._outer.receive()
            if message is None:
                raise SocketEndedError("the socket is lost")
            self._heard, self._pings = loop.time(), 0
            try:
                event = self._reader.read(message)
            except SocketFaultError as fault:
                self._outer_code = OUTER_FAULT
                self._finish(fault.close_code)
                return
            match event:
                case None | SocketPong():
                    pass
                case SocketPing(data):
                    # RFC 6455, section 5.5.3: a pong for the last ping is enough.
                    self._pong = data
                    self._outgoing.ready.set()
                case SocketTooLong():
                    self._finish(TOO_LONG)
                case SocketClose(code, reason):
                    self._ended(SocketClose(NO_CODE if code is None else code, reason))
                    self._finish(code)
                    return
                case _:
                    self._full = True
                    await self._incoming.put(event)
                    self._full = False
                    self._heard = loop.time()
            self._check_keys()
            await turn.used(len(message))

    async def _write(self) -> None:
        """Send until the Close is out."""
        loop, turn = asyncio.get_running_loop(), Turn()
        if self._first is not None:
            await self._outer.send(self._first)
        while True:
            if self._end is not None and (self._hurry or self._current() is None):
                await self._outer.send(self._writer.end(*self._end))
                return
            message = self._next()
            if message is None:
                await self._outgoing.ready.wait()
                continue
            await self._outer.send(message)
            if not self._hurry:
                # The peer reads. In a hurry, this gives no more time, so that the end has a fixed limit.
                self._since = loop.time()
            self._check_keys()
            await turn.used(len(message))

    def _current(self) -> tuple[str | bytes, int] | None:
        """Return the message of the app that goes out now. If none is open, take the next one."""
        if self._open is None and (message := self._outgoing.pop()) is not None:
            self._open = message, 0
        return self._open

    def _next(self) -> bytes | None:
        """Seal a pong, a ping, or the next frame of the app. A control frame can go between two frames."""
        # Pongs and pings must not hold back the messages of the app, so two never go out before one that waits.
        if not self._controlled or self._current() is None:
            self._controlled = True
            if self._pong is not None:
                data, self._pong = self._pong, None
                return self._writer.pong(data)
            if self._ping:
                self._ping = False
                return self._writer.ping(b"")
        if (current := self._current()) is None:
            return None
        self._controlled = False
        message, at = current
        sealed, following = self._writer.send(message, at)
        self._open = None if following is None else (message, following)
        return sealed

    def _check_keys(self) -> None:
        """End the socket before a key reaches its limit. The client then opens a new one."""
        if self._server and self._end is None and (self._reader.near_limit() or self._writer.near_limit()):
            self._finish(GOING_AWAY)

    async def _look_for_silence(self) -> None:
        """Send a ping after a quiet time. End if nothing comes after the last ping."""
        loop, quiet_s = asyncio.get_running_loop(), _native.SOCKET_PING_SECS
        while True:
            # The time that the app needs is no silence of the peer.
            idle = 0.0 if self._full else loop.time() - self._heard
            if idle < quiet_s:
                await asyncio.sleep(quiet_s - idle)
                continue
            if self._pings == _native.SOCKET_PINGS:
                return
            self._pings += 1
            self._ping = True
            self._outgoing.ready.set()
            await asyncio.sleep(quiet_s)

    async def _look_for_a_stuck_close(self) -> None:
        """End if this side decided to close, but its Close cannot go out, because the peer takes no message.

        A peer that sends is not silent, so nothing else ends the socket then.
        """
        loop = asyncio.get_running_loop()
        await self._closing.wait()
        while True:
            self._closing.clear()
            # A healthy peer stops its reads while its app is slow, so the close time is too short for it.
            limit_s = _native.SOCKET_CLOSE_SECS if self._hurry else silence_secs()
            left_s = self._since + limit_s - loop.time()
            if left_s <= 0:
                return
            with suppress(TimeoutError):
                async with asyncio.timeout(left_s):
                    await self._closing.wait()
