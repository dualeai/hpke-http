"""Hold worker-thread calls of the library, to check what runs while a native call is in flight."""

from __future__ import annotations

import faulthandler
import gc
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest


class WorkerGate:
    """Hold each call of one function until release, and record each close while a call is held.

    Wrap only a function that runs in a worker thread: a held call on the event loop thread stops the loop. The check
    needs no timing: the call waits for ``release``.
    """

    def __init__(self) -> None:
        self.inside = threading.Event()
        self.release = threading.Event()
        self.held: list[object] = []
        self.results: list[object] = []
        self.closed: list[object] = []
        self.closes_inside: list[str] = []

    def hold(self, function: Callable[..., Any]) -> Callable[..., Any]:
        def held(*args: Any, **kwargs: Any) -> Any:
            self.held.append(args[0])
            self.inside.set()
            try:
                assert self.release.wait(5)
                return function(*args, **kwargs)
            finally:
                self.inside.clear()

        return held

    def hold_after(self, function: Callable[..., Any]) -> Callable[..., Any]:
        """Like hold, but wait after the call returned: the native work is done, the result is not delivered yet."""

        def held(*args: Any, **kwargs: Any) -> Any:
            result = function(*args, **kwargs)
            self.results.append(result)
            self.inside.set()
            try:
                assert self.release.wait(5)
                return result
            finally:
                self.inside.clear()

        return held

    def watch(self, name: str, close: Callable[..., Any]) -> Callable[..., Any]:
        def watched(*args: Any, **kwargs: Any) -> Any:
            if self.inside.is_set():
                self.closes_inside.append(name)
            self.closed.append(args[0])
            return close(*args, **kwargs)

        return watched


@contextmanager
def this_thread_keeps_the_gil() -> Generator[None, None, None]:
    """Keep the GIL in this thread until it blocks: another thread then cannot leave a native call before that.

    With a very long switch interval, a thread gives up the GIL only when it blocks or detaches. If this block does
    not end in 30 s, for example because a call blocks while it holds the GIL, a watchdog prints all stacks and ends
    the process. Garbage collection stops for this short time: a finalizer can block and so give up the GIL.
    """
    previous = sys.getswitchinterval()
    gc_was_on = gc.isenabled()
    faulthandler.dump_traceback_later(30, exit=True)
    gc.disable()
    sys.setswitchinterval(1000.0)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)
        if gc_was_on:
            gc.enable()
        faulthandler.cancel_dump_traceback_later()


@dataclass(frozen=True, slots=True)
class NativeCall:
    """One long native call of an object, and a second short call of the same object."""

    item: Any
    work: Callable[[], object]
    again: Callable[[], object]


def during_native_call(make: Callable[[], NativeCall], action: Callable[[NativeCall], object]) -> tuple[object, object]:
    """Run the work of a new case in a thread, and ``action`` in this thread while the work is in its native call.

    Return what the action and the work returned or raised. Skip if no attempt had the overlap: a miss needs the OS to
    wake this thread after the native call ended, which happens only on a busy machine.
    """
    # Only with the GIL, a thread that keeps it stops the other one at its next attach.
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if callable(is_gil_enabled) and not is_gil_enabled():
        pytest.skip("the overlap rule needs the GIL")
    # Run the path once: one-time work (an import, a first coverage check) can block the worker.
    make().work()
    for _ in range(100):
        outcome = _one_attempt(make(), action)
        if outcome is not None:
            return outcome
        time.sleep(0.005)
    pytest.skip("the action never started inside the native call")


def _one_attempt(case: NativeCall, action: Callable[[NativeCall], object]) -> tuple[object, object] | None:
    entered = threading.Event()
    outcome: list[object] = []

    def worker() -> None:
        entered.set()
        try:
            outcome.append(case.work())
        except BaseException as error:  # noqa: BLE001 - the test inspects it
            outcome.append(error)

    thread = threading.Thread(target=worker)
    acted: object = None
    with this_thread_keeps_the_gil():
        thread.start()
        entered.wait()
        # The worker kept the GIL from entered.set() to its detach, so this thread runs only after that. No outcome
        # means that the work is still inside the native call, and it cannot return before this thread blocks.
        inside = not outcome
        if inside:
            try:
                acted = action(case)
            except BaseException as error:  # noqa: BLE001 - the test inspects it
                acted = error
    thread.join(5)
    assert not thread.is_alive()
    return (acted, outcome[0]) if inside else None
