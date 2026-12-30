"""Run bounded native work without blocking an async transport's event loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from contextvars import copy_context
from typing import Any, TypeVar, cast

_T = TypeVar("_T")

# Native work on this many bytes or fewer takes less time than a move to a worker thread. Measured on an Apple Silicon
# Mac: 11 us to seal a reply of 16 KiB, and 36 us for an empty job in a worker thread.
# NOTE: Native work that does not use run_native does not suspend the task, so a cancel takes effect at the next await
# that suspends, not at a thread hop. asyncio raises CancelledError only where a task waits. Results, errors, and order
# stay the same. A loop of such work needs an await that suspends to let a cancel in: use Turn.
# Source: https://docs.python.org/3/library/asyncio-task.html#task-cancellation
INLINE_LEN = 16 * 1024
# A task that never has to wait lets the other tasks run after this many bytes.
_TURN_LEN = 256 * 1024
# What one step costs in a turn, next to its bytes.
_STEP_COST = 1024


async def run_native(operation: Callable[..., _T], *args: object, **kwargs: object) -> _T:
    """Wait for native work to finish before cancellation can close its state.

    A cancel waits for the worker thread, then raises the first CancelledError. A job that has not started is
    cancelled at once. The worker's result or error is then dropped: a result that has ``close()`` (or a tuple of
    such results) is closed, as nobody else gets it.
    """
    context = copy_context()
    # The worker or a cancel takes it first: the job runs, or it never runs.
    claim = threading.Lock()

    def invoke() -> _T | None:
        if not claim.acquire(blocking=False):
            return None
        return context.run(operation, *args, **kwargs)

    future = asyncio.get_running_loop().run_in_executor(None, invoke)
    cancel: asyncio.CancelledError | None = None
    # NOTE: asyncio.wait does not cancel the future and does not raise its error. asyncio.shield on Python 3.14.0 to
    # 3.14.8 logs an error of the worker after a cancel. Source: https://github.com/python/cpython/issues/156321
    while not future.done():
        try:
            await asyncio.wait((future,))
        except asyncio.CancelledError as error:
            cancel = cancel or error
            if claim.acquire(blocking=False):
                future.cancel()
                break
    if cancel is None:
        return cast("_T", future.result())
    # Read the error, so that asyncio does not log it: the cancel wins.
    if not future.cancelled() and future.exception() is None:
        discard(future.result())
    raise cancel


class Turn:
    """Lets the other tasks run from time to time. A loop of small steps can go on without a wait, again and again."""

    def __init__(self) -> None:
        self._left = _TURN_LEN

    async def used(self, size: int) -> None:
        """Count one step of ``size`` bytes. The task waits for one loop turn when the turn is used up."""
        self._left -= size + _STEP_COST
        if self._left <= 0:
            self._left = _TURN_LEN
            await asyncio.sleep(0)


async def cancel_and_wait(*tasks: asyncio.Future[Any]) -> asyncio.CancelledError | None:
    """Cancel the tasks and wait until all end, also when this task gets more cancels.

    Return the first cancel of this task during the wait, or None. An anyio cancel scope sends a cancel on each loop
    turn, so one plain wait would end before the tasks end.
    Source: https://anyio.readthedocs.io/en/stable/cancellation.html#differences-between-asyncio-and-anyio-cancellation-semantics
    """
    for task in tasks:
        task.cancel()
    cancel: asyncio.CancelledError | None = None
    while not all(task.done() for task in tasks):
        try:
            await asyncio.wait(tasks)
        except asyncio.CancelledError as error:
            cancel = cancel or error
    for task in tasks:
        if not task.cancelled():
            # The call reports its own error. Mark this one as read, so that asyncio does not log it.
            task.exception()
    return cancel


def discard(result: object) -> None:
    """Close a worker result that the caller does not use. It can hold key material."""
    items: tuple[object, ...] = cast("tuple[object, ...]", result) if isinstance(result, tuple) else (result,)
    for item in items:
        close = getattr(item, "close", None)
        if callable(close):
            close()
