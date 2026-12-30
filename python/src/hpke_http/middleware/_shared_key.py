"""One key lease and one key GET for one outer endpoint."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from hpke_http.protocol import ServerKey, StateError
from hpke_http.transport import TransportError


@dataclass(frozen=True, slots=True)
class KeyLease:
    """One checked server key. Its signed record sets the lease.

    The source starts the lease before GET. Call ``valid()`` when you use
    the key, since the lease can end after this object is returned.
    """

    server_key: ServerKey
    _started_monotonic: float = field(repr=False)
    _started_wall: float = field(repr=False)
    _expired: bool = field(default=False, init=False, repr=False)

    def valid(self) -> bool:
        """Return whether the key is usable now. After the lease or the end date, the result stays ``False``."""
        if self._expired:
            return False
        use_for_s = self.server_key.use_for_s or 0
        wall = time.time()
        if (
            time.monotonic() - self._started_monotonic >= use_for_s
            or wall - self._started_wall >= use_for_s
            or wall >= (self.server_key.expires_at or 0)
        ):
            object.__setattr__(self, "_expired", True)
            return False
        return True


@dataclass(frozen=True, slots=True)
class FixedLease(KeyLease):
    """The lease of a pinned key. It has no record, so it does not end."""

    def valid(self) -> bool:
        """Return ``True``: a pinned key has no lease time and no end date."""
        return True


class SharedKey:
    """Keep one checked key and share one GET among callers on one event loop."""

    def __init__(
        self,
        fetch: Callable[[], Awaitable[ServerKey]],
        *,
        get_timeout_s: float,
    ) -> None:
        if not math.isfinite(get_timeout_s) or get_timeout_s <= 0:
            raise ValueError("key GET timeout must be positive and finite")
        self._fetch = fetch
        self._get_timeout_s = get_timeout_s
        self._key: KeyLease | None = None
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
        if task.cancelled():
            raise StateError("endpoint is closed")
        return task.result()

    async def _load(self) -> KeyLease:
        started_monotonic = time.monotonic()
        started_wall = time.time()
        try:
            try:
                server_key = await asyncio.wait_for(self._fetch(), self._get_timeout_s)
            except TimeoutError as error:
                raise TimeoutError("key GET timed out") from error
            key = KeyLease(server_key, started_monotonic, started_wall)
            if not key.valid():
                raise TransportError("discovery_response", "key GET consumed its lifetime")
            self._key = key
            return key
        finally:
            if self._task is asyncio.current_task():
                self._task = None

    async def aclose(self) -> None:
        """Stop new callers and the source-owned GET task."""
        self.check_loop()
        if self._closed:
            return
        self._closed = True
        self._key = None
        task = self._task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._task = None


__all__ = ["FixedLease", "KeyLease", "SharedKey"]
