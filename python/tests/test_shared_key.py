"""Key leases and shared GET tasks at the async boundary."""

from __future__ import annotations

import asyncio
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from hpke_http import ServerKey, StateError, TransportError
from hpke_http.middleware._shared_key import KeyLease, SharedKey
from hpke_http.testing import make_local_keys
from tests.local_keys import record_body


def _key(*, use_for_s: int = 60) -> ServerKey:
    keys = make_local_keys(b"key", use_for_s=use_for_s)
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
        assert (await source.get()).server_key.key_id == b"key"
        assert (await source.get()).server_key.key_id == b"key"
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


@pytest.mark.asyncio
async def test_source_close_stops_one_shared_get() -> None:
    entered = asyncio.Event()

    async def fetch() -> ServerKey:
        entered.set()
        await asyncio.Event().wait()
        raise AssertionError("GET did not stop")

    source = SharedKey(fetch, get_timeout_s=10)
    first = asyncio.create_task(source.get())
    second = asyncio.create_task(source.get())
    await entered.wait()
    await source.aclose()
    for caller in (first, second):
        with pytest.raises(asyncio.CancelledError):
            await caller
    with pytest.raises(StateError):
        await source.get()


@pytest.mark.asyncio
async def test_a_key_get_timeout_is_a_transport_error_on_each_python() -> None:
    # On Python 3.10, wait_for raises asyncio.TimeoutError, which is not the built-in TimeoutError there.
    async def fetch() -> ServerKey:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    source = SharedKey(fetch, get_timeout_s=0.05)
    with pytest.raises(TransportError) as captured:
        await source.get()
    assert captured.value.code == "discovery_network"
    assert isinstance(captured.value.__cause__, asyncio.TimeoutError)
