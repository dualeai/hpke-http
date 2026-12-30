"""The request body writer and the reply reader that HTTPX and aiohttp share."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, cast

from hpke_http.middleware._native_async import INLINE_LEN, run_native
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.protocol import (
    ProtocolError,
    RequestWriter,
    Response,
    ResponseHead,
    ResponsePart,
    ResponseReader,
    SseSplitter,
    StateError,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import TransportError

# The clear bytes of one call of the writer. It bounds the memory of the call, and the wait of a cancel.
_PUSH_LEN = 256 * 1024


@dataclass(slots=True)
class UploadError:
    """The error that ended the body of one request, if there is one."""

    error: Exception | None = None


async def write_request(
    writer: RequestWriter,
    first: bytes,
    chunks: AsyncGenerator[bytes, None],
    lease: KeyLease,
    failure: UploadError,
    check_open: Callable[[], None],
) -> AsyncIterator[bytes]:
    """Yield the protected bytes of one request. Keep the error that ends them in ``failure``."""
    try:
        check_open()
        if not lease.valid():
            raise TransportError("discovery_expired", "key lifetime ended before protected POST")
        yield first
        async with aclosing(chunks):
            async for chunk in chunks:
                check_open()
                data = _as_bytes(chunk)
                for offset in range(0, len(data), _PUSH_LEN):
                    part = data[offset : offset + _PUSH_LEN]
                    if len(part) <= INLINE_LEN:
                        # Let other tasks run between parts, as the wait for a worker thread does.
                        await asyncio.sleep(0)
                        yield writer.push(part)
                    else:
                        yield await run_native(writer.push, part)
        yield writer.finish()
    except Exception as error:
        # aiohttp hides an error of the body in an error of its own.
        failure.error = error
        raise
    finally:
        writer.close()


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
    """Own a raw HTTP body and the native reader of its reply."""

    def __init__(
        self,
        reader: ResponseReader,
        chunks: AsyncIterator[bytes],
        close_outer: Callable[[], Awaitable[None]],
        max_event_len: int,
    ) -> None:
        self._reader = reader
        self._chunks = chunks
        self._close_outer = close_outer
        self._max_event_len = max_event_len
        self._parts: Iterator[ResponsePart] = iter(())
        self._ended = False
        self._closed = False
        self._claimed = False
        self.reply: ResponseHead | Response = ResponseHead(0)

    @property
    def mode(self) -> str:
        """Return ``"finite"`` for a whole reply, or ``"sse"``."""
        return "finite" if isinstance(self.reply, Response) else "sse"

    async def start(self) -> None:
        """Read the head of an SSE reply, or a whole finite reply."""
        # The first part of each reply is one of these two, and a cut reply raises an error.
        self.reply = cast("ResponseHead | Response", await self._next_part())

    async def _next_part(self) -> ResponsePart | None:
        while True:
            if self._closed:
                raise StateError("response stream is closed")
            for part in self._parts:
                return part
            if self._ended:
                return None
            try:
                self._parts = self._reader.feed(bytes(await anext(self._chunks)))
            except StopAsyncIteration:
                self._parts = self._reader.finish()
                self._ended = True
            except (ProtocolError, TransportError):
                raise
            except Exception as error:
                if self._closed:
                    raise StateError("response stream is closed") from error
                raise TransportError("network_error", "protected HTTP response failed") from error

    def _claim(self) -> None:
        if self._claimed:
            raise StateError("response body already has a reader")
        self._claimed = True

    async def read(self) -> bytes:
        """Return the body of a finite reply."""
        if not isinstance(self.reply, Response):
            raise StateError("read() requires a finite response")
        if self._closed:
            raise StateError("response stream is closed")
        self._claim()
        return self.reply.body

    async def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield one whole checked event at a time."""
        if isinstance(self.reply, Response):
            raise StateError("iter_sse() requires an SSE response")
        self._claim()
        splitter = SseSplitter(self._max_event_len)
        while (part := await self._next_part()) is not None:
            data = cast("bytes", part)
            offset = 0
            while offset < len(data):
                used, event = splitter.feed(data, offset)
                offset += used
                if event is not None:
                    yield event

    async def aclose(self) -> None:
        """Close without a check of the end of the reply."""
        if self._closed:
            return
        self._closed = True
        self._reader.close()
        await self._close_outer()
