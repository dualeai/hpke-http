"""Cancel a call as asyncio does, and as anyio does. Both run on the asyncio loop: the library does not support trio."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, Generic, Literal, NoReturn, TypeVar

import anyio
import pytest

_T = TypeVar("_T")

Canceller = Literal["asyncio", "anyio", "both"]
with_each_canceller = pytest.mark.parametrize("canceller", ["asyncio", "anyio", "both"])


class CancelledCall(Generic[_T]):
    """Run a call in a task of its own, for a test that cancels it while it must wait.

    asyncio sends one cancel, as a host that stops a request does. An anyio scope, such as that of BaseHTTPMiddleware or
    anyio.fail_after, sends its cancel again on each loop turn while the task waits with no shield. With ``both``, the
    scope cancels first, and then the host stops the call during its wait.
    """

    def __init__(self, call: Coroutine[Any, Any, _T]) -> None:
        self._scope = anyio.CancelScope()
        self.task = asyncio.create_task(self._run(call))

    async def _run(self, call: Coroutine[Any, Any, _T]) -> _T | None:
        with self._scope:
            return await call
        return None

    async def cancel(self, canceller: Canceller) -> None:
        """Cancel the call, and check after each cancel that it waits and lets the loop sleep."""
        if canceller != "asyncio":
            self._scope.cancel()
            await self._check_that_it_waits()
        if canceller != "anyio":
            self.task.cancel()
            await self._check_that_it_waits()

    async def _check_that_it_waits(self) -> None:
        # A wait that only starts again after each cancel gets about 200 of them from anyio here. The loop then never
        # sleeps, and a worker thread can wait long for the GIL. The count needs no clock: a time limit finds this only
        # by chance.
        for _ in range(200):
            await asyncio.sleep(0)
        assert not self.task.done(), "the call did not wait"
        assert self.task.cancelling() < 10, "the call got a cancel on each loop turn"

    async def was_cancelled(self) -> bool:
        """Wait for the end of the call. Return whether the cancel came out of it, and raise its error if it has one.

        A time limit that cancels would hang here, because the call waits through cancels.
        """
        done, _pending = await asyncio.wait({self.task}, timeout=5)
        assert done, "the call did not end"
        if self.task.cancelled():
            return True
        self.task.result()
        return self._scope.cancelled_caught


class SlowEnd:
    """Work that needs time to end after a cancel. A second cancel stops its cleanup, and ``cleaned_up`` stays false."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()
        self.cleaned_up = False

    async def wait(self) -> NoReturn:
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            await self.release.wait()
            self.cleaned_up = True
            raise
        raise AssertionError("unreachable")
