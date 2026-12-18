"""Hold worker-thread calls of the library, to check what runs while a native call is in flight."""

from __future__ import annotations

import faulthandler
import gc
import inspect
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from types import CodeType, FrameType
from typing import Any

import pytest

from hpke_http import StateError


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


Work = Callable[[], object]
Action = Callable[[], object]
# Optional third item of make(): True while the native call holds the object's state (for example a `consumed`
# getter). It finds a miss that the error text cannot show: a method with no facade check of its own gives the same
# native text for a close before the call and for a close during it.
Busy = Callable[[], bool]


def during_native_call(make: Callable[[], tuple[Work, Action] | tuple[Work, Action, Busy]]) -> tuple[object, object]:
    """Run work() in a new thread, and action() in this thread while work() is inside its native call.

    Return what action() and work() returned or raised. Skip if no attempt had the overlap: a miss needs the OS to
    wake this thread after the native call ended, which happens only on a busy machine.
    """
    # Only with the GIL, a thread that keeps it stops the other one at its next attach.
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if callable(is_gil_enabled) and not is_gil_enabled():
        pytest.skip("the overlap rule needs the GIL")
    # Run the path once: one-time work (an import, a first coverage check) can block the worker.
    make()[0]()
    for _ in range(100):
        made = make()
        outcome = _one_attempt(made[0], made[1], made[2] if len(made) == 3 else None)
        if outcome is not None:
            return outcome
        time.sleep(0.005)
    pytest.skip("the action never started inside the native call")


def _one_attempt(work: Work, action: Action, busy: Busy | None) -> tuple[object, object] | None:
    entered = threading.Event()
    outcome: list[object] = []

    def worker() -> None:
        entered.set()
        try:
            outcome.append(work())
        except BaseException as error:  # noqa: BLE001 - the test inspects it
            outcome.append(error)

    thread = threading.Thread(target=worker)
    acted: object = None
    with this_thread_keeps_the_gil():
        thread.start()
        entered.wait()
        # The worker kept the GIL from entered.set() to its detach, so this thread runs only after that. No outcome
        # means that work() is still inside the native call, and it cannot return before this thread blocks.
        inside = not outcome and (busy is None or busy())
        if inside:
            try:
                acted = action()
            except BaseException as error:  # noqa: BLE001 - the test inspects it
                acted = error
    thread.join(5)
    assert not thread.is_alive()
    # The facade raises StateError() with its default text for an object closed before the call: no overlap. The
    # native code gives its own text for a close that came during the call.
    if not inside or (isinstance(outcome[0], StateError) and str(outcome[0]) == str(StateError())):
        return None
    return acted, outcome[0]


def close_before_each_step(
    function: Callable[..., Any],
    make: Callable[[], tuple[Work, Action]],
    allowed: tuple[type[BaseException], ...] = (StateError,),
) -> int:
    """Run a fresh ``call`` once for each bytecode step of ``function``, with ``close()`` just before that step.

    ``make()`` gives a fresh ``(call, close)`` pair over real objects. ``call()`` must run ``function``; it must give
    a result or an ``allowed`` error, as when another thread calls ``close()`` at that point. ``close()`` must not
    raise: its error fails the check, whatever ``allowed`` holds. Return the number of steps.
    """
    code = getattr(function, "__func__", function).__code__
    step = 0
    while _close_at_step(code, step, *make(), allowed):
        step += 1
    assert step > 0, "the call never ran the function"
    return step


def _close_at_step(
    code: CodeType, step: int, call: Work, close: Action, allowed: tuple[type[BaseException], ...]
) -> bool:
    """Run ``call()`` with ``close()`` just before bytecode step ``step`` of ``code``. Return whether it ran there.

    A trace function runs with no trace of its own, so ``close()`` runs whole between two steps.
    """
    seen = 0
    fired = False
    close_errors: list[BaseException] = []

    def on_step(_frame: FrameType, event: str, _arg: object) -> Any:
        nonlocal seen, fired
        if event == "opcode" and not fired:
            if seen == step:
                fired = True
                try:
                    close()
                except BaseException as error:  # noqa: BLE001 - raised after the call, so that allowed cannot hide it
                    close_errors.append(error)
                return None
            seen += 1
        return on_step

    def on_call(frame: FrameType, _event: str, _arg: object) -> Any:
        if frame.f_code is not code:
            return None
        frame.f_trace_opcodes = True
        frame.f_trace = on_step
        return on_step

    # Python 3.12 gives opcode events only if a frame asked for them before settrace().
    # Source: https://docs.python.org/3.12/library/sys.html#sys.settrace
    here = inspect.currentframe()
    if here is not None:
        here.f_trace_opcodes = True
    previous = sys.gettrace()  # keep the tracer of coverage
    sys.settrace(on_call)
    try:
        call()
    except allowed:
        pass
    finally:
        sys.settrace(previous)
    if close_errors:
        raise close_errors[0]
    return fired
