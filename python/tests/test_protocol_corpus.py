"""Check the frozen vectors with another cryptography library.

This file does not test hpke-http and does not import it. It proves that the
vectors follow PROTOCOL.md. The Rust tests then run the engine on the same
vectors.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PublicKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM1024PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF, HKDFExpand
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

CORPUS = Path(__file__).resolve().parents[2] / "rust/hpke-http/tests/vectors/protocol-v4.json"
HPKE_SUITE = b"HPKE\x00\x51\x00\x02\x00\x02"
KEM_ID = b"\x00\x51"
KEYS = CORPUS.with_name("key-discovery-v3.json")
SIGNATURE_NAME = b"COMPSIG-MLDSA87-ECDSA-P384-SHA512"


def _hex(value: str) -> bytes:
    return bytes.fromhex(value)


def _extract(salt: bytes, value: bytes) -> bytes:
    return HKDF.extract(hashes.SHA384(), salt, value)


def _expand(key: bytes, info: bytes, size: int) -> bytes:
    return HKDFExpand(hashes.SHA384(), size, info).derive(key)


def _labeled_extract(salt: bytes, label: bytes, value: bytes, suite: bytes) -> bytes:
    return _extract(salt, b"HPKE-v1" + suite + label + value)


def _labeled_expand(key: bytes, label: bytes, info: bytes, size: int, suite: bytes) -> bytes:
    return _expand(key, size.to_bytes(2, "big") + b"HPKE-v1" + suite + label + info, size)


def _pem_body(text: str) -> bytes:
    return base64.b64decode("".join(text.splitlines()[1:-1]))


def _private(encoded: bytes) -> tuple[MLKEM1024PrivateKey, ec.EllipticCurvePrivateKey, bytes]:
    assert encoded[:2] == KEM_ID
    assert len(encoded) == 34
    expanded = hashlib.shake_256(encoded[2:]).digest(112)
    pq = MLKEM1024PrivateKey.from_seed_bytes(expanded[:64])
    traditional = ec.derive_private_key(int.from_bytes(expanded[64:], "big"), ec.SECP384R1())
    point = traditional.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    return pq, traditional, pq.public_key().public_bytes_raw() + point


def _decapsulate(encoded: bytes, enc: bytes) -> tuple[bytes, bytes]:
    pq, traditional, public = _private(encoded)
    point = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), enc[1568:])
    parts = pq.decapsulate(enc[:1568]) + traditional.exchange(ec.ECDH(), point)
    return hashlib.sha3_256(parts + enc[1568:] + public[1568:] + b"MLKEM1024-P384").digest(), public


def _vector(value: bytes) -> bytes:
    assert len(value) < 64, "the vectors need only the one-byte length"
    return bytes([len(value)]) + value


def _fields(fields: list[list[str]]) -> bytes:
    return b"".join(_vector(name.encode("ascii")) + _vector(value.encode("ascii")) for name, value in fields)


def _schedule(shared_secret: bytes, psk: bytes, psk_id: bytes, info: bytes) -> tuple[bytes, bytes, bytes]:
    context = (
        b"\x01"
        + _labeled_extract(b"", b"psk_id_hash", psk_id, HPKE_SUITE)
        + _labeled_extract(b"", b"info_hash", info, HPKE_SUITE)
    )
    secret = _labeled_extract(shared_secret, b"secret", psk, HPKE_SUITE)
    return (
        _labeled_expand(secret, b"key", context, 32, HPKE_SUITE),
        _labeled_expand(secret, b"base_nonce", context, 12, HPKE_SUITE),
        _labeled_expand(secret, b"exp", context, 48, HPKE_SUITE),
    )


def _records(
    key: bytes, base_nonce: bytes, prefix: bytes, label: bytes, plain: list[bytes]
) -> tuple[str, list[dict[str, object]]]:
    wire = bytearray(prefix)
    records: list[dict[str, object]] = []
    for sequence, plaintext in enumerate(plain):
        nonce = base_nonce[:4] + bytes(
            left ^ right for left, right in zip(base_nonce[4:], sequence.to_bytes(8, "big"), strict=True)
        )
        length = len(plaintext) + 16
        aad = label + prefix + sequence.to_bytes(8, "big") + length.to_bytes(4, "big")
        ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
        frame = length.to_bytes(4, "big") + ciphertext
        wire.extend(frame)
        records.append(
            {
                "sequence": sequence,
                "nonce": nonce.hex(),
                "aad": aad.hex(),
                "plaintext": plaintext.hex(),
                "ciphertext": ciphertext.hex(),
                "frame": frame.hex(),
            }
        )
    return wire.hex(), records


def _response_records(
    response_secret: bytes, enc: bytes, server_nonce: bytes, plain: list[bytes]
) -> tuple[str, dict[str, object]]:
    salt = enc + server_nonce
    prk = _extract(salt, response_secret)
    key = _expand(prk, b"hpke-http/4 response key", 32)
    base_nonce = _expand(prk, b"hpke-http/4 response nonce", 12)
    prefix = b"HHRP\x04" + server_nonce
    wire, records = _records(key, base_nonce, prefix, b"hpke-http/4 response record\x00", plain)
    return wire, {"key": key.hex(), "base_nonce": base_nonce.hex(), "prefix": prefix.hex(), "records": records}


def _request(
    source: dict[str, Any], message: dict[str, Any], head: dict[str, Any], data: list[bytes]
) -> tuple[str, dict[str, Any]]:
    """Build one request from the keys in ``source``, and ``enc`` and the time in ``message``."""
    enc = _hex(message["enc"])
    shared_secret, recipient_public = _decapsulate(_hex(source["recipient_private_key"]), enc)
    assert recipient_public.hex() == source["recipient_public_key"]
    key_id = _hex(source["recipient_key_id"])
    psk_id = _hex(source["psk_id"])
    header = (
        b"HHRQ\x04"
        + bytes((len(key_id), len(psk_id)))
        + b"\x00\x51\x00\x02\x00\x02"
        + int(message["issued_at_unix_s"]).to_bytes(8, "big")
        + key_id
        + psk_id
    )
    info = b"message/hpke-http request\x00v4\x00" + header
    key, base_nonce, exporter_secret = _schedule(shared_secret, _hex(source["psk"]), psk_id, info)
    start = (
        b"\x01"
        + _vector(head["method"].encode("ascii"))
        + _vector(head["authority"].encode("ascii"))
        + _vector(head["path"].encode("ascii"))
        + _vector(_fields(head["headers"]))
    )
    plain = [start, *data, b"\x03"]
    wire, records = _records(key, base_nonce, header, b"hpke-http/4 request record\x00", plain)
    return (header + enc).hex() + wire[len(header.hex()) :], {
        "header": header.hex(),
        "enc": enc.hex(),
        "shared_secret": shared_secret.hex(),
        "request_key": key.hex(),
        "request_base_nonce": base_nonce.hex(),
        "request_records": records,
        "exporter_secret": exporter_secret.hex(),
        "replay_id": hashlib.sha256(b"hpke-http/replay\x00v4\x00" + header + enc).hexdigest(),
    }


def _derive(source: dict[str, Any]) -> dict[str, object]:
    body = _hex(source["request"]["body"])
    data = [b"\x02\x00" + body[:8], b"\x02\x00" + body[8:]]
    request_wire, parts = _request(source, source, source["request"], data)
    enc = _hex(parts["enc"])
    response_secret = _labeled_expand(
        _hex(parts["exporter_secret"]), b"sec", b"message/hpke-http response\x00v4", 48, HPKE_SUITE
    )
    finite = source["response"]
    finite_plain = [
        b"\x01" + int(finite["status"]).to_bytes(2, "big") + _fields(finite["headers"]),
        b"\x02\x00" + _hex(finite["body"]),
        b"\x03",
    ]
    sse = source["sse_response"]
    sse_plain = [
        b"\x01" + int(sse["status"]).to_bytes(2, "big") + _fields(sse["headers"]),
        *(b"\x02\x00" + _hex(block) for block in sse["blocks"]),
        b"\x03",
    ]
    finite_wire, finite_parts = _response_records(response_secret, enc, _hex(source["response_nonce"]), finite_plain)
    sse_wire, sse_parts = _response_records(response_secret, enc, _hex(source["sse_response_nonce"]), sse_plain)
    return {
        "request_envelope": request_wire,
        "response_envelope": finite_wire,
        "sse_response_envelope": sse_wire,
        "intermediates": {
            **parts,
            "response_secret": response_secret.hex(),
            "finite_response": finite_parts,
            "sse_response": sse_parts,
        },
    }


def test_v4_corpus_matches_independent_cryptography() -> None:
    source = json.loads(CORPUS.read_text())
    assert source["schema"] == "hpke-http-protocol-corpus/4"
    assert source["protocol"] == "hpke-http/4"
    assert source["generator"] == "independent-python-cryptography/4"
    for name, expected in _derive(source).items():
        assert source[name] == expected


def test_v3_key_record_matches_independent_cryptography() -> None:
    """Build each field and check both signatures of RFC 10073 without the native engine."""
    source = json.loads(KEYS.read_text())
    corpus = json.loads(CORPUS.read_text())
    key_id = _hex(source["key_id"])
    public = b"HHKD\x03" + KEM_ID + bytes([len(key_id)]) + key_id + _hex(corpus["recipient_public_key"])
    assert source["public_key"] == corpus["recipient_public_key"]
    assert _pem_body(source["server_private_key_pem"]) == _hex(corpus["recipient_private_key"])
    assert _pem_body(source["server_public_key_pem"]) == public
    assert _pem_body(source["key_record_pem"]) == _hex(source["record"])
    root = _pem_body(source["root_public_key_pem"])[-(2592 + 97) :]
    pq = MLDSA87PublicKey.from_public_bytes(root[:2592])
    traditional = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), root[2592:])
    context = b"hpke-http/4 key record"
    for name, use_for_s in (("record", source["use_for_s"]), ("long_record", source["long_use_for_s"])):
        record = _hex(source[name])
        signed = public + source["expires_at"].to_bytes(8, "big") + use_for_s.to_bytes(4, "big")
        assert record.startswith(signed)
        signature = record[len(signed) :]
        message = (
            b"CompositeAlgorithmSignatures2025"
            + SIGNATURE_NAME
            + bytes([len(context)])
            + context
            + hashlib.sha512(signed).digest()
        )
        pq.verify(signature[:4627], message, SIGNATURE_NAME)
        traditional.verify(signature[4627:], message, ec.ECDSA(hashes.SHA384()))


def test_v4_zstd_record_matches_independent_cryptography() -> None:
    source = json.loads(CORPUS.read_text())
    compressed = source["compressed_request"]
    zstd_frame = _hex(compressed["zstd_frame"])
    assert zstd_frame.startswith(b"\x28\xb5\x2f\xfd")
    assert len(zstd_frame) < compressed["clear_body_size"]
    envelope, parts = _request(source, compressed, compressed["head"], [b"\x02\x01" + zstd_frame])
    assert envelope == compressed["envelope"]
    for name in ("header", "request_key", "request_base_nonce"):
        assert parts[name] == compressed[name]
    for actual, expected in zip(parts["request_records"], compressed["records"], strict=True):
        for field in ("sequence", "nonce", "aad", "plaintext", "frame"):
            assert actual[field] == expected[field]
