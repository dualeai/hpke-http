"""Key leases and shared GET tasks at the async boundary."""

from __future__ import annotations

import asyncio
import gc
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from typing import Any

import pytest

from hpke_http import ServerKey, TransportError
from hpke_http.middleware import aiohttp as aiohttp_adapter
from hpke_http.middleware import httpx as httpx_adapter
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


@pytest.mark.parametrize("library", ["aiohttp", "httpx"])
def test_a_bad_get_timeout_makes_no_http_client(library: str, monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[str] = []

    def record(*_args: object, **_options: object) -> None:
        made.append(library)

    roots = [make_local_keys(b"timeout-key").root_public_key]
    with pytest.raises(ValueError, match="positive and finite"):
        if library == "aiohttp":
            monkeypatch.setattr(aiohttp_adapter.aiohttp, "ClientSession", record)
            aiohttp_adapter.HPKEEndpoint("https://example.com/protected", trusted_roots=roots, get_timeout_s=0)
        else:
            monkeypatch.setattr(httpx_adapter.httpx, "AsyncClient", record)
            httpx_adapter.HPKEEndpoint("https://example.com/protected", trusted_roots=roots, get_timeout_s=0)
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
