"""The request body writer and the reply reader that HTTPX2 and aiohttp share."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import cast

from hpke_http.middleware._native_async import INLINE_LEN, Turn, run_native
from hpke_http.middleware._shared_key import KeyLease
from hpke_http.protocol import (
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
# A body in memory up to this size goes out as one whole request, and the HTTPX2 client joins small parts up to it.
PUSH_LEN = 256 * 1024


@dataclass(slots=True)
class UploadError:
    """The error that ended the body of one request, if there is one."""

    error: Exception | None = None


async def write_request(
    writer: RequestWriter | None,
    first: bytes,
    chunks: AsyncGenerator[bytes, None],
    lease: KeyLease,
    failure: UploadError,
    check_open: Callable[[], None],
) -> AsyncGenerator[bytes, None]:
    """Yield the protected bytes of one request. Keep the error that ends them in ``failure``.

    Without a ``writer``, ``first`` is the whole request, and ``chunks`` is not read.
    """
    try:
        check_open()
        if not lease.valid():
            raise TransportError("discovery_expired", "the lease of the server key ended before the POST")
        yield first
        if writer is None:
            return
        turn = Turn()
        async with aclosing(chunks):
            async for chunk in chunks:
                check_open()
                data = _as_bytes(chunk)
                for offset in range(0, len(data), PUSH_LEN):
                    part = data[offset : offset + PUSH_LEN]
                    if len(part) <= INLINE_LEN:
                        await turn.used(len(part))
                        yield writer.push(part)
                    else:
                        yield await run_native(writer.push, part)
        yield writer.finish()
    except Exception as error:
        # aiohttp hides an error of the body in an error of its own.
        failure.error = error
        raise
    finally:
        if writer is not None:
            writer.close()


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
                raise StateError("the reply is closed")
            for part in self._parts:
                return part
            if self._ended:
                return None
            try:
                chunk = await anext(self._chunks)
            except StopAsyncIteration:
                self._parts = self._reader.finish()
                self._ended = True
            except Exception as error:
                if self._closed:
                    raise StateError("the reply is closed") from error
                raise TransportError("network_error", "protected HTTP response failed") from error
            else:
                self._parts = self._reader.feed(bytes(chunk))

    def _claim(self) -> None:
        if self._claimed:
            raise StateError("the body of the reply already has a reader")
        self._claimed = True

    async def read(self) -> bytes:
        """Return the body of a finite reply."""
        if not isinstance(self.reply, Response):
            raise StateError("read() needs a finite reply: use iter_sse()")
        if self._closed:
            raise StateError("the reply is closed")
        self._claim()
        return self.reply.body

    async def iter_sse(self) -> AsyncIterator[bytes]:
        """Yield one whole checked event at a time."""
        if isinstance(self.reply, Response):
            raise StateError("iter_sse() needs an SSE reply: use read()")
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
