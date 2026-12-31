"""Key leases and shared GET tasks at the async boundary."""

from __future__ import annotations

import asyncio
import gc
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import pytest

from hpke_http import ServerKey, StateError, TransportError
from hpke_http.middleware import aiohttp as aiohttp_adapter
from hpke_http.middleware import httpx2 as httpx2_adapter
from hpke_http.middleware._shared_key import KeyLease, SharedKey
from hpke_http.testing import make_local_keys
from tests.cancelled_call import CancelledCall, Canceller, SlowEnd, with_each_canceller
from tests.local_keys import record_body


def _key(*, use_for_s: int = 60) -> ServerKey:
    keys = make_local_keys(use_for_s=use_for_s)
    return ServerKey.from_record(record_body(keys), [keys.root_public_key])


def test_lease_stays_expired_after_wall_clock_moves_back(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    lease = KeyLease(_key(), now[0], now[1])
    assert lease.valid()
    with pytest.raises(FrozenInstanceError):
        lease.server_key = _key()  # pyright: ignore[reportAttributeAccessIssue]
    now[1] += 61
    assert not lease.valid()
    now[1] -= 61
    assert not lease.valid()


def test_lease_ends_at_the_end_date_of_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    key = _key(use_for_s=1_000_000)
    assert key.expires_at is not None
    now = [time.monotonic(), key.expires_at - 1.0]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )
    lease = KeyLease(key, now[0], now[1])
    assert lease.valid()
    now[1] += 1
    assert not lease.valid()


@pytest.mark.asyncio
async def test_failed_get_clears_singleflight_for_next_caller() -> None:
    calls = 0

    async def fetch() -> ServerKey:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TransportError("discovery_network", "GET failed")
        return _key()

    source = SharedKey(fetch, get_timeout_s=1)
    try:
        with pytest.raises(TransportError, match="GET failed"):
            await source.get()
        assert (await source.get()).server_key.key_id == 0
        assert (await source.get()).server_key.key_id == 0
        assert calls == 2
    finally:
        await source.aclose()


@pytest.mark.asyncio
async def test_slow_get_cannot_return_an_expired_key(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [time.monotonic(), time.time()]
    monkeypatch.setattr(
        "hpke_http.middleware._shared_key.time",
        SimpleNamespace(monotonic=lambda: now[0], time=lambda: now[1]),
    )

    async def fetch() -> ServerKey:
        now[0] += 1.05
        now[1] += 1.05
        return _key(use_for_s=1)

    source = SharedKey(fetch, get_timeout_s=2)
    try:
        with pytest.raises(TransportError) as captured:
            await source.get()
        assert captured.value.code == "discovery_response"
    finally:
        await source.aclose()


@pytest.mark.parametrize("library", ["aiohttp", "httpx2"])
def test_a_bad_get_timeout_makes_no_http_client(library: str, monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []

    def record(*_args: object, **_options: object) -> None:
        made.append(library)

    roots = [make_local_keys().root_public_key]
    with pytest.raises(ValueError, match="positive and finite"):
        if library == "aiohttp":
            monkeypatch.setattr(aiohttp_adapter.aiohttp, "ClientSession", record)
            aiohttp_adapter.HPKEEndpoint("https://example.com/protected", trusted_roots=roots, get_timeout_s=0)
        else:
            monkeypatch.setattr(httpx2_adapter.httpx2, "AsyncClient", record)
            httpx2_adapter.HPKEEndpoint("https://example.com/protected", trusted_roots=roots, get_timeout_s=0)
    assert made == []


@pytest.mark.asyncio
async def test_a_failed_get_with_no_caller_is_not_logged() -> None:
    logged: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: logged.append(context))
    release = asyncio.Event()

    async def fetch() -> ServerKey:
        await release.wait()
        raise TransportError("discovery_network", "key GET failed")

    source = SharedKey(fetch, get_timeout_s=10)
    caller = asyncio.create_task(source.get())
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    await asyncio.sleep(0.01)
    gc.collect()
    assert logged == []
    await source.aclose()


@with_each_canceller
@pytest.mark.asyncio
async def test_a_cancelled_close_lets_the_get_clean_up(canceller: Canceller) -> None:
    get = SlowEnd()  # as an HTTP client that gives its connection back
    source = SharedKey(get.wait, get_timeout_s=10)
    caller = asyncio.create_task(source.get())
    await asyncio.wait_for(get.started.wait(), 1)
    closing = CancelledCall(source.aclose())
    await asyncio.wait_for(get.cancelled.wait(), 1)
    await closing.cancel(canceller)
    get.release.set()
    assert await closing.was_cancelled()
    assert get.cleaned_up
    with pytest.raises(StateError, match="endpoint is closed"):
        await asyncio.wait_for(caller, 1)


@pytest.mark.asyncio
async def test_the_time_limit_of_the_get_ends_a_close_that_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    get = SlowEnd()  # nothing releases it
    source = SharedKey(get.wait, get_timeout_s=10)
    caller = asyncio.create_task(source.get())
    await asyncio.wait_for(get.started.wait(), 1)
    closing = asyncio.create_task(source.aclose())
    await asyncio.wait_for(get.cancelled.wait(), 1)
    # Move the clock of the loop to the time limit. A short real limit could end in the loop turn of the close, and the
    # GET would then get one cancel for the two.
    loop = asyncio.get_running_loop()
    now = loop.time
    monkeypatch.setattr(loop, "time", lambda: now() + 10)
    # A time limit that cancels would hang here, because the close waits through cancels.
    done, _pending = await asyncio.wait({closing}, timeout=2)
    assert done
    with pytest.raises(StateError, match="endpoint is closed"):
        await asyncio.wait_for(caller, 1)


@pytest.mark.parametrize("ignored_cancel", ["key", "error"])
@pytest.mark.asyncio
async def test_a_get_that_ignores_the_cancel_of_a_close_gives_nothing(ignored_cancel: str) -> None:
    started = asyncio.Event()

    async def fetch() -> ServerKey:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if ignored_cancel == "error":
                raise TransportError("discovery_network", "key GET failed") from None
        return _key()

    source = SharedKey(fetch, get_timeout_s=10)
    caller = asyncio.create_task(source.get())
    await asyncio.wait_for(started.wait(), 1)
    await source.aclose()
    with pytest.raises(StateError, match="endpoint is closed"):
        await asyncio.wait_for(caller, 1)


@pytest.mark.parametrize("task", ["own", "child"])
@pytest.mark.asyncio
async def test_a_close_inside_the_get_neither_waits_for_it_nor_cancels_it(task: str) -> None:
    after_close: list[bool] = []

    async def fetch() -> ServerKey:
        # As a custom HTTP transport that closes its endpoint.
        if task == "child":
            done, _pending = await asyncio.wait({asyncio.create_task(source.aclose())}, timeout=1)
            assert done
        else:
            # The first step must end the close. With an await here, a close that waits for its own task would hang.
            with pytest.raises(StopIteration):
                source.aclose().send(None)
        await asyncio.sleep(0)  # the endpoint closes its HTTP client in this time, and a cancel would stop that
        after_close.append(True)
        return _key()

    source = SharedKey(fetch, get_timeout_s=10)
    with pytest.raises(StateError, match="endpoint is closed"):
        await source.get()
    assert after_close == [True]
