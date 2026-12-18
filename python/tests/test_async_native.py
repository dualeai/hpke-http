"""run_native waits for its worker thread on a cancel, and a job that has not started never runs."""

from __future__ import annotations

import asyncio
import gc
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event
from typing import Any

import pytest

from hpke_http.middleware._native_async import run_native


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure"])
async def test_native_work_finishes_before_cancellation_is_delivered(outcome: str) -> None:
    started = Event()
    release = Event()

    def native_work() -> int:
        started.set()
        assert release.wait(timeout=3)
        if outcome == "failure":
            raise ValueError("worker failed after cancellation")
        return 7

    task = asyncio.create_task(run_native(native_work))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_native_work_returns_and_reports_errors() -> None:
    assert await run_native(lambda: 7) == 7

    def add(left: int, *, right: int) -> int:
        return left + right

    assert await run_native(add, 3, right=4) == 7

    marker: ContextVar[str] = ContextVar("native-worker-marker")
    token = marker.set("caller")
    try:
        assert await run_native(marker.get) == "caller"
    finally:
        marker.reset(token)

    def fail() -> int:
        raise ValueError("worker failed")

    with pytest.raises(ValueError, match="worker failed"):
        await run_native(fail)


class _Panic(BaseException):
    """Like pyo3's PanicException: a BaseException, not an Exception."""


class _Closable:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_a_result_after_a_cancel_is_closed() -> None:
    started = Event()
    release = Event()
    first = _Closable()
    second = _Closable()

    def native_work() -> tuple[bytes, _Closable, _Closable]:
        started.set()
        assert release.wait(timeout=3)
        return b"sealed", first, second

    task = asyncio.create_task(run_native(native_work))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert first.closed
    assert second.closed


@pytest.mark.asyncio
async def test_a_cancel_keeps_its_first_message() -> None:
    started = Event()
    release = Event()

    def native_work() -> int:
        started.set()
        assert release.wait(timeout=3)
        return 7

    async def call() -> str:
        try:
            await run_native(native_work)
        except asyncio.CancelledError as error:
            return str(error)
        return "returned"

    task = asyncio.create_task(call())
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel("first")
        await asyncio.sleep(0)
        task.cancel("second")
        await asyncio.sleep(0)
    finally:
        release.set()
    assert await asyncio.wait_for(task, 1) == "first"


@pytest.mark.asyncio
async def test_a_worker_error_after_a_cancel_is_dropped_and_never_logged() -> None:
    # The cancel wins, also over a worker BaseException. Python logs "Future exception was never retrieved" when a
    # future with an unread error is freed. The cancelled task holds the worker's future, so drop the task first,
    # then look.
    started = Event()
    release = Event()

    def native_work() -> int:
        started.set()
        assert release.wait(timeout=3)
        raise _Panic("worker panicked")

    loop = asyncio.get_running_loop()
    logged: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: logged.append(context))
    try:
        task = asyncio.create_task(run_native(native_work))
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait({task})
        assert task.cancelled()
        del task
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert logged == []


class _SlowStart(ThreadPoolExecutor):
    """A worker takes the job, then waits before it runs it: the window between a pool's queue and the job's start."""

    def __init__(self, taken: Event, go: Event) -> None:
        super().__init__(max_workers=1)
        self.taken, self.go = taken, go

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        def late() -> Any:
            self.taken.set()
            assert self.go.wait(timeout=3)
            return fn(*args, **kwargs)

        return super().submit(late)


@pytest.mark.asyncio
async def test_a_cancel_drops_a_job_that_a_worker_took_but_did_not_start() -> None:
    # A cancel must not wait for a job that has not started, and that job must never run.
    taken = Event()
    go = Event()
    executor = _SlowStart(taken, go)
    asyncio.get_running_loop().set_default_executor(executor)
    ran: list[str] = []
    task = asyncio.create_task(run_native(ran.append, "taken"))
    await asyncio.sleep(0)  # the task submits the job
    try:
        assert taken.wait(1)  # a worker took the job
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    finally:
        go.set()
    executor.shutdown(wait=True)  # the worker ran the job, which lost the claim to the cancel
    assert ran == []
