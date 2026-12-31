"""The writer of the hpke-http/6 vectors (tests/ohttp_v6.py), checked without the engine.

First the published vectors, byte for byte: RFC 9458 appendix A, chunked OHTTP appendix A, RFC 9292 figure 9, and
RFC 9180 appendix A.1.2 (PSK mode). Then the PSK-mode vector of the KEM, from pull request 63 of the hpke-pq
repository (draft-ietf-hpke-pq-05 has no PSK-mode vector). Then the frozen files: the writer still makes them. The
Rust tests read the same files with the engine.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tests import ohttp_v6 as v6

RFC = json.loads((v6.VECTORS / "ohttp-rfc.json").read_text())
PROTOCOL = json.loads((v6.VECTORS / "protocol-v6.json").read_text())
DISCOVERY = json.loads((v6.VECTORS / "key-discovery-v4.json").read_text())


def _hex(value: str) -> bytes:
    return bytes.fromhex(value)


def _cut(message: bytes, sizes: list[int]) -> list[bytes]:
    """Cut a message as a published example does."""
    parts: list[bytes] = []
    for size in sizes:
        parts.append(message[:size])
        message = message[size:]
    return parts


def _rfc_exchange(name: str) -> tuple[dict[str, Any], v6.Context, bytes]:
    vector = RFC[name]
    config = _hex(vector["key_config"])
    shared_secret, enc = v6.x25519_encap(config[3:35], _hex(vector["sk_e"]))
    assert enc == _hex(vector["pk_e"])
    header = v6.request_header(config[0], v6.RFC_SUITE, None)
    info = vector["request_label"].encode() + b"\x00" + header
    assert info == _hex(vector["info"])
    return vector, v6.key_schedule(v6.RFC_SUITE, shared_secret, info), header + enc


def _rfc_response_keys(vector: dict[str, Any], sender: v6.Context, enc: bytes) -> tuple[bytes, v6.ResponseKeys]:
    nonce = _hex(vector["salt"])[32:]
    keys = v6.ResponseKeys.derive(sender, vector["response_label"].encode(), enc, nonce)
    names = ("secret", "prk", "key", "nonce")
    assert (keys.secret, keys.prk, keys.key, keys.nonce) == tuple(_hex(vector[name]) for name in names)
    return nonce, keys


def test_rfc9458_appendix_a() -> None:
    vector, sender, prefix = _rfc_exchange("rfc9458")
    assert prefix + sender.seal(b"", _hex(vector["request"])) == _hex(vector["encapsulated_request"])
    nonce, keys = _rfc_response_keys(vector, sender, prefix[7:])
    sealed = nonce + AESGCM(keys.key).encrypt(keys.nonce, _hex(vector["response"]), b"")
    assert sealed == _hex(vector["encapsulated_response"])


def test_chunked_ohttp_appendix_a() -> None:
    vector, sender, prefix = _rfc_exchange("chunked_ohttp")
    chunks = v6.seal_chunks(sender, _cut(_hex(vector["request"]), vector["request_split"]))
    assert prefix + b"".join(chunks) == _hex(vector["encapsulated_request"])
    nonce, keys = _rfc_response_keys(vector, sender, prefix[7:])
    assert [keys.chunk_nonce(index).hex() for index in range(3)] == vector["chunk_nonces"]
    chunks = keys.seal(_cut(_hex(vector["response"]), vector["response_split"]))
    assert nonce + b"".join(chunks) == _hex(vector["encapsulated_response"])


def test_rfc9292_figure_9() -> None:
    fields = [
        ("user-agent", "curl/7.16.3 libcurl/7.16.3 OpenSSL/0.9.7l zlib/1.2.3"),
        ("host", "www.example.com"),
        ("accept-language", "en, mi"),
    ]
    figure = _hex(RFC["binary_http"]["figure_9_indeterminate_length_request"])
    # The writer adds no padding. The figure has 10 bytes of it.
    assert v6.encode_request("GET", "", "/hello.txt", fields, b"") + bytes(10) == figure


def _check_hpke(vector: dict[str, Any], suite: v6.Suite, shared_secret: bytes) -> None:
    assert shared_secret == _hex(vector["shared_secret"])
    context = v6.key_schedule(suite, shared_secret, *(_hex(vector[name]) for name in ("info", "psk", "psk_id")))
    names = ("key", "base_nonce", "exporter_secret")
    assert (context.key, context.base_nonce, context.exporter_secret) == tuple(_hex(vector[name]) for name in names)
    for encryption in vector["encryptions"]:
        context.seq = encryption.get("seq", context.seq)
        assert context.seal(_hex(encryption["aad"]), _hex(encryption["pt"])) == _hex(encryption["ct"])
    for export in vector["exports"]:
        assert context.export(_hex(export["exporter_context"]), export["L"]) == _hex(export["exported_value"])


def test_rfc9180_appendix_a12_psk_mode() -> None:
    vector = RFC["rfc9180_psk"]
    shared_secret, enc = v6.x25519_encap(_hex(vector["pkRm"]), _hex(vector["skEm"]))
    assert enc == _hex(vector["enc"])
    _check_hpke(vector, v6.RFC_SUITE, shared_secret)


def test_hpke_pq_pull_request_63_psk_vector() -> None:
    corpus = json.loads((v6.VECTORS / "mlkem1024-p384.json").read_text())
    vector = next(entry for entry in corpus["hpke"] if entry["mode"] == 1)
    key = v6.HybridKey.from_seed(_hex(vector["skRm"]))
    assert key.public == _hex(vector["pkRm"])
    _check_hpke(vector, v6.SUITE, v6.hybrid_decap(key, _hex(vector["enc"])))


@pytest.mark.parametrize("name", [case["name"] for case in PROTOCOL["cases"]])
def test_the_writer_makes_each_frozen_case_again(name: str) -> None:
    case = next(case for case in PROTOCOL["cases"] if case["name"] == name)
    key, enc = v6.HybridKey.from_seed(_hex(PROTOCOL["server_private_seed"])), _hex(case["enc"])
    again = v6.exchange(
        key,
        [_hex(part) for part in case["request_plaintexts"]],
        [_hex(part) for part in case["response_plaintexts"]],
        channel=case["use"] == "channel",
        encap=(v6.hybrid_decap(key, enc), enc),
        response_nonce=_hex(case["response_nonce"]),
    )
    assert again == {field: case[field] for field in again}


def _without(entry: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name not in names}


def test_the_frozen_files_have_the_tables_of_the_writer() -> None:
    """All that is not random. A change of a table with no new files fails here."""
    protocol, discovery = json.loads(json.dumps(v6.make_vectors(DISCOVERY)))
    tables = ("requests", "replies", "socket_streams")
    for table in tables:
        for made, frozen in zip(protocol[table], PROTOCOL[table], strict=True):
            sealed = ("encapsulated_request", "encapsulated_response", "messages")
            assert _without(made, *sealed) == _without(frozen, *sealed)
    for made, frozen in zip(protocol["cases"], PROTOCOL["cases"], strict=True):
        assert (made["name"], made["use"], made["now"]) == (frozen["name"], frozen["use"], frozen["now"])
        for side in ("request", "response"):
            # The bytes of coded content depend on the version of zstd.
            assert _without(made[side], "content") == _without(frozen[side], "content")
    assert _without(protocol, "cases", *tables) == _without(PROTOCOL, "cases", *tables)
    signed = ("record", "long_record", "key_record_pem")
    assert _without(discovery, *signed) == _without(DISCOVERY, *signed)
