"""Check that the library lets an object go at once, not only when the garbage collector runs.

A test keeps only a weak reference to the object. An error holds each frame of its traceback, so in a reference cycle it
keeps all that these frames hold. A log record holds its error too, and pytest stores each record: raise the level of
the logger for such a test.
"""

from __future__ import annotations

import asyncio
import gc
import weakref
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any


@contextmanager
def without_the_collector() -> Generator[None, None, None]:
    """Keep the garbage collector off, so that a reference cycle stays."""
    gc_was_on = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if gc_was_on:
            gc.enable()


async def is_freed(held: weakref.ref[Any]) -> bool:
    """Tell if the object goes away within a second or a little more.

    It can take a moment: the worker thread drops the error of its job only after the task got it.
    """
    for _ in range(1000):
        if held() is None:
            return True
        await asyncio.sleep(0.001)
    return False
