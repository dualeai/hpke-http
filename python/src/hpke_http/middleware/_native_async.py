"""Run native work without blocking the event loop, and wait for work that a cancel must not cut."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Collection, Coroutine
from contextlib import AbstractContextManager, nullcontext
from contextvars import copy_context
from functools import partial
from typing import Any, TypeVar, cast

# anyio is optional, because aiohttp does not need it. Without anyio, no anyio scope can send a cancel.
_shielded: Callable[[], AbstractContextManager[object]]
try:
    from anyio import CancelScope
except ImportError:
    _shielded = nullcontext
else:
    _shielded = partial(CancelScope, shield=True)

_T = TypeVar("_T")

# Native work on this many bytes or fewer takes less time than a move to a worker thread. Measured on an Apple Silicon
# Mac: 11 us to seal a reply of 16 KiB, and 36 us for an empty job in a worker thread.
# KEEP_GIL_LEN in native/src/lib.rs has the same value: change both.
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
            await _wait_all((future,), cancelled=cancel is not None)
        except asyncio.CancelledError as error:
            cancel = cancel or error
            if claim.acquire(blocking=False):
                future.cancel()
                break
    try:
        if cancel is None:
            return cast("_T", future.result())
        # Read the error, so that asyncio does not log it: the cancel wins.
        if not future.cancelled() and future.exception() is None:
            discard(future.result())
        raise cancel
    finally:
        # The error holds this frame and the frames of the callers. If this frame also holds the error, they all stay
        # until the garbage collector runs. For a refused request, they hold the PSK and the receive of the host. If the
        # server did not read the whole body, Granian before 2.8.6 then blocks the connection.
        # Source: https://github.com/emmett-framework/granian/commit/819b07ea47ce4efb01fd6f2f44196a388d44cc9f
        del future, cancel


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
    """Cancel the tasks once and wait until all end, also when this task gets cancels of its own.

    Return the first cancel of this task during the wait, or None. The caller must raise it after its own cleanup,
    unless it raises another cancel already.
    NOTE: Do not use task.cancel() with asyncio.gather for this. A cancel of the gather cancels the tasks again, which
    stops their cleanup.
    """
    for task in tasks:
        task.cancel()
    cancel = await _wait_through_cancels(tasks)
    for task in tasks:
        if not task.cancelled():
            # The call reports its own error. Mark this one as read, so that asyncio does not log it.
            task.exception()
    return cancel


async def finish(operation: Coroutine[Any, Any, None]) -> None:
    """Run ``operation`` to its end, also when this task gets cancels. Then raise the first cancel.

    Use it for a close that cannot run again after a cancel stops it. The operation runs in a task of its own that gets
    no cancel, so no time limit of the caller can end it. With a cancel, an error of the operation is dropped.
    """
    task = asyncio.create_task(operation)
    cancel = await _wait_through_cancels((task,))
    try:
        if cancel is None:
            return task.result()
        if not task.cancelled():
            task.exception()  # Read it, so that asyncio does not log it.
        raise cancel
    finally:
        del task, cancel  # As in run_native: the error holds this frame.


async def _wait_through_cancels(tasks: Collection[asyncio.Future[Any]]) -> asyncio.CancelledError | None:
    """Wait until all end. Return the first cancel of this task during the wait, or None."""
    cancel: asyncio.CancelledError | None = None
    try:
        while not all(task.done() for task in tasks):
            try:
                await _wait_all(tasks, cancelled=cancel is not None)
            except asyncio.CancelledError as error:
                cancel = cancel or error
        return cancel
    finally:
        del cancel  # As in run_native: the error holds this frame.


async def _wait_all(futures: Collection[asyncio.Future[Any]], *, cancelled: bool) -> None:
    """Wait until all end. ``cancelled`` says that this task got a cancel before, and waits again.

    An anyio cancel scope sends its cancel again on each loop turn, but not into a shielded scope. Without the shield,
    the loop never sleeps, and a worker thread can wait long for the GIL. Measured on Linux with 32 SSE events in one
    job: the median end of a cancelled call was 33 ms, and 0.6 ms with the shield.
    The first wait has no shield, because the shield would also keep the first cancel of the scope out. A plain cancel
    of the task goes through the shield, so the caller needs its loop in both cases.
    NOTE: The shield covers this task only. If the scope is around an asyncio.gather, an asyncio.TaskGroup, or a task
    that waits for this one, anyio can still run on each loop turn until this wait ends. No code in this task can stop
    that.
    Source: https://anyio.readthedocs.io/en/stable/cancellation.html#differences-between-asyncio-and-anyio-cancellation-semantics
    """
    with _shielded() if cancelled else nullcontext():
        await asyncio.wait(futures)


def discard(result: object) -> None:
    """Close a worker result that the caller does not use. It can hold key material."""
    items: tuple[object, ...] = cast("tuple[object, ...]", result) if isinstance(result, tuple) else (result,)
    for item in items:
        close = getattr(item, "close", None)
        if callable(close):
            close()
