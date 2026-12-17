"""Key values that more than one test file uses."""

from base64 import b64decode

from hpke_http.testing import LocalKeys, make_local_keys

# One root for tests that stop before the key signature matters.
UNUSED_ROOT = make_local_keys().root_public_key


def pem_body(text: str) -> bytes:
    """Decode one PEM text without the native engine."""
    return b64decode("".join(text.splitlines()[1:-1]))


def record_body(keys: LocalKeys) -> bytes:
    """Return the body of a key GET: the key record without its PEM text."""
    return pem_body(keys.key_record)
