"""Run bounded native work without blocking an async transport's event loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from contextvars import copy_context
from typing import TypeVar, cast

_T = TypeVar("_T")

# Native work on this many bytes or fewer takes less time than a move to a worker thread.
# NOTE: Native work that does not use run_native does not suspend the task, so a cancel takes effect at the next await
# that suspends, not at a thread hop. asyncio raises CancelledError only where a task waits. Results, errors, and order
# stay the same. A loop of such work needs an await that suspends, such as asyncio.sleep(0), to let a cancel in.
# Source: https://docs.python.org/3/library/asyncio-task.html#task-cancellation
INLINE_LEN = 1024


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
        except asyncio.CancelledError as error:  # noqa: PERF203 - a cancel can repeat while the worker runs
            cancel = cancel or error
            if claim.acquire(blocking=False):
                future.cancel()
                break
    if cancel is None:
        return cast("_T", future.result())
    # Read the error, so that asyncio does not log it: the cancel wins.
    if not future.cancelled() and future.exception() is None:
        _discard(future.result())
    raise cancel


def _discard(result: object) -> None:
    """Close a worker result that the cancelled caller never gets. It can hold key material."""
    items: tuple[object, ...] = cast("tuple[object, ...]", result) if isinstance(result, tuple) else (result,)
    for item in items:
        close = getattr(item, "close", None)
        if callable(close):
            close()
