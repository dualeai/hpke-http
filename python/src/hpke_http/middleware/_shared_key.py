"""One key lease and one key GET for one outer endpoint."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from hpke_http.middleware._native_async import cancel_and_wait
from hpke_http.protocol import ServerKey, StateError
from hpke_http.transport import TransportError

# The key GET that this code runs in. A task that the GET starts has it too, which asyncio.current_task() does not show.
_get_around: ContextVar[asyncio.Task[Any] | None] = ContextVar("hpke_http_key_get", default=None)


@dataclass(frozen=True, slots=True)
class KeyLease:
    """One server key and its lease. The key record sets the lease; that of a pinned key does not end.

    The lease starts before the key GET. Call ``valid()`` just before you use the
    key, because the lease can end at any time.
    """

    server_key: ServerKey
    _started_monotonic: float = field(repr=False)
    _started_wall: float = field(repr=False)
    _expired: bool = field(default=False, init=False, repr=False)

    def valid(self) -> bool:
        """Return whether the key is usable now. After the lease or the end date, the result stays ``False``."""
        if self._expired:
            return False
        use_for_s, expires_at = self.server_key.use_for_s, self.server_key.expires_at
        if use_for_s is None or expires_at is None:
            return True
        wall = time.time()
        if (
            time.monotonic() - self._started_monotonic >= use_for_s
            or wall - self._started_wall >= use_for_s
            or wall >= expires_at
        ):
            object.__setattr__(self, "_expired", True)
            return False
        return True


class SharedKey:
    """Keep one checked key and share one GET among callers on one event loop. ``pinned`` needs no GET."""

    def __init__(
        self,
        fetch: Callable[[], Awaitable[ServerKey]],
        *,
        get_timeout_s: float,
        pinned: ServerKey | None = None,
    ) -> None:
        if not math.isfinite(get_timeout_s) or get_timeout_s <= 0:
            raise ValueError("key GET timeout must be positive and finite")
        self._fetch = fetch
        self._get_timeout_s = get_timeout_s
        self._key = None if pinned is None else KeyLease(pinned, 0.0, 0.0)
        self._task: asyncio.Task[KeyLease] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False

    def check_loop(self) -> None:
        """Bind to the first event loop, and refuse each other one."""
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif loop is not self._loop:
            raise StateError("endpoint belongs to another event loop")

    def check_open(self) -> None:
        """Raise ``StateError`` after a close."""
        if self._closed:
            raise StateError("endpoint is closed")

    async def get(self) -> KeyLease:
        """Return a live lease, with one GET for all cold callers."""
        self.check_loop()
        self.check_open()
        key = self._key
        if key is not None and key.valid():
            return key
        task = self._task
        if task is None:
            task = asyncio.create_task(self._load())
            # Read the error, so that asyncio does not log it when no caller waits.
            task.add_done_callback(lambda done: done.cancelled() or done.exception())
            self._task = task
        # A cancel of this caller ends its wait only. Only aclose() cancels the GET.
        await asyncio.wait((task,))
        # A GET can ignore its cancel, and then give a key or an error of its own. After a close, neither counts.
        if self._closed or task.cancelled():
            raise StateError("endpoint is closed")
        return task.result()

    async def _load(self) -> KeyLease:
        _get_around.set(asyncio.current_task())
        started_monotonic = time.monotonic()
        started_wall = time.time()
        try:
            try:
                async with asyncio.timeout(self._get_timeout_s):
                    server_key = await self._fetch()
            except TimeoutError as error:
                raise TimeoutError("key GET timed out") from error
            key = KeyLease(server_key, started_monotonic, started_wall)
            if not key.valid():
                raise TransportError("discovery_response", "the lease of the server key ended during the key GET")
            self._key = key
            return key
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def aclose(self) -> None:
        """Stop new callers, cancel the GET, and wait until the GET ends.

        A cancel of this close does not end the wait. A GET that does not end gets a second cancel at its time limit,
        if the limit comes in a later loop turn than the close. A close inside the GET neither waits for it nor
        cancels it.
        """
        self.check_loop()
        if self._closed:
            return
        self._closed = True
        self._key = None
        task = self._task
        if task is None:
            return
        if _get_around.get() is task:
            # A custom HTTP transport closes the endpoint inside the GET. A wait for the GET would not end. A cancel
            # would stop the close of the HTTP client, which comes next, and leave connections open.
            return
        # A cancel of this close must not cancel the GET again: that would stop its cleanup.
        cancel = await cancel_and_wait(task)
        self._task = None
        if cancel is not None:
            raise cancel


__all__ = ["KeyLease", "SharedKey"]
