"""Shared request writer and response reader for HTTPX and aiohttp."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from hpke_http.middleware._native_async import INLINE_LEN, run_native
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.protocol import (
    STREAM_DATA_LEN,
    CheckedRecord,
    Header,
    ProtectedRequest,
    ProtocolError,
    Response,
    ResponseOpener,
    StateError,
    StreamRequestSealer,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError


@dataclass(slots=True)
class RequestEnd:
    """How the body of one request ended: its response right, or its error."""

    right: ProtectedRequest | None = None
    error: Exception | None = None


async def seal_request(
    sealer: StreamRequestSealer,
    first: bytes,
    chunks: AsyncGenerator[bytes, None],
    lease: KeyLease | None,
    outcome: RequestEnd,
    check_open: Callable[[], None],
) -> AsyncIterator[bytes]:
    """Yield START, the DATA frames of the clear chunks, and END of one request. Keep how it ended in ``outcome``."""
    try:
        check_open()
        if lease is not None and not lease.valid():
            raise TransportError("discovery_expired", "key lifetime ended before protected POST")
        yield first
        # The writer holds these clear bytes. It seals a DATA record when it holds STREAM_DATA_LEN bytes.
        held = 0
        async with aclosing(chunks):
            async for chunk in chunks:
                check_open()
                data = _as_bytes(chunk)
                offset = 0
                while offset < len(data):
                    part = data[offset : offset + STREAM_DATA_LEN]
                    if held + len(part) < STREAM_DATA_LEN:
                        # Let other tasks run between parts, as the wait for a worker thread did.
                        await asyncio.sleep(0)
                        used, frame = sealer.push(part)
                    else:
                        used, frame = await run_native(sealer.push, part)
                    offset += used
                    held = 0 if frame is not None else held + used
                    if frame is not None:
                        yield frame
        end, right = sealer.finish() if held <= INLINE_LEN else await run_native(sealer.finish)
        outcome.right = right
        yield end
    except Exception as error:
        # aiohttp hides an error of the body in an error of its own.
        outcome.error = error
        raise
    finally:
        sealer.close()


class _Closable(Protocol):
    async def aclose(self) -> None: ...


_StreamT = TypeVar("_StreamT", bound=_Closable)


class StreamContext(Generic[_StreamT]):
    """Open a reply in ``async with`` and close it after the block."""

    def __init__(self, open_stream: Callable[[], Awaitable[_StreamT]]) -> None:
        self._open_stream = open_stream
        self._stream: _StreamT | None = None

    async def __aenter__(self) -> _StreamT:
        self._stream = await self._open_stream()
        return self._stream

    async def __aexit__(self, *_exc_info: object) -> None:
        if self._stream is not None:
            await self._stream.aclose()


class CheckedStream:
    """Own a raw HTTP body and one native response opener."""

    def __init__(
        self,
        opener: ResponseOpener,
        chunks: AsyncIterator[bytes],
        close_outer: Callable[[], Awaitable[None]],
    ) -> None:
        self._opener = opener
        self._chunks = chunks
        self._close_outer = close_outer
        self._pending = b""
        self._offset = 0
        self._closed = False
        self._claimed = False
        self._finite: Response | None = None
        self.status = 0
        self.headers: tuple[Header, ...] = ()
        self.mode = ""

    async def start(self) -> None:
        """Read until the first checked START record."""
        record = await self._next_record()
        if record is None or record.kind != "start":
            raise ProtocolError("malformed_envelope", "response START is missing")
        self.status = record.status
        self.headers = record.headers
        self.mode = record.mode

    async def _next_record(self) -> CheckedRecord | None:
        if self._closed:
            raise StateError("response stream is closed")
        while True:
            while self._offset < len(self._pending):
                used, record = self._opener.feed(self._pending, self._offset)
                self._offset += used
                if record is not None:
                    return record
            self._pending = b""
            self._offset = 0
            try:
                chunk = await anext(self._chunks)
            except StopAsyncIteration:
                self._finite = self._opener.finish_eof()
                return None
            except (ProtocolError, TransportError):
                raise
            except Exception as error:
                if self._closed:
                    raise StateError("response stream is closed") from error
                raise TransportError("network_error", "protected HTTP response failed") from error
            self._pending = bytes(chunk)

    async def read(self) -> bytes:
        """Check finite DATA, END, and true outer body EOF."""
        if self.mode != "finite":
            raise StateError("read() requires a finite response")
        if self._claimed:
            raise StateError("response body already has a reader")
        self._claimed = True
        while await self._next_record() is not None:
            pass
        if self._finite is None:
            raise ProtocolError("malformed_envelope", "finite response body is missing")
        return self._finite.body

    async def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield one checked clear SSE block at a time."""
        if self.mode != "sse":
            raise StateError("iter_sse() requires an SSE response")
        if self._claimed:
            raise StateError("response body already has a reader")
        self._claimed = True
        while (record := await self._next_record()) is not None:
            if record.kind == "data":
                yield record.block

    async def aclose(self) -> None:
        """Close without claiming a checked END or body EOF."""
        if self._closed:
            return
        self._closed = True
        self._opener.close()
        await self._close_outer()
