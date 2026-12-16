"""Keys in memory for tests and local demos. Never use them in a service."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from hpke_http.keys import generate_root_key_pair, sign_key_record
from hpke_http.protocol import generate_key_pair

_LIFE_S = 3600


@dataclass(frozen=True, slots=True)
class LocalKeys:
    """One root and one signed server key as PEM text.

    The key record ends after one hour. The root private key is not here, so
    nobody can sign another key with this root.
    """

    root_public_key: str = field(repr=False)
    server_private_key: str = field(repr=False)
    server_public_key: str = field(repr=False)
    key_record: str = field(repr=False)


def make_local_keys(key_id: bytes = b"local-test", *, use_for_s: int = 60) -> LocalKeys:
    """Make a new root, a server key, and its signed key record.

    ``use_for_s`` is the time in seconds for which a client keeps the key.
    """
    root = generate_root_key_pair()
    server = generate_key_pair(key_id)
    record = sign_key_record(
        root.private_key, server.public_key, expires_at=int(time.time()) + _LIFE_S, use_for_s=use_for_s
    )
    return LocalKeys(root.public_key, server.private_key, server.public_key, record)


__all__ = ["LocalKeys", "make_local_keys"]
