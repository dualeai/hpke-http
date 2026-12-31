"""The writer of the hpke-http/6 test vectors. It is independent of the engine.

It follows PROTOCOL.md and the texts that it names: RFC 9180 (HPKE), RFC 9458 (Oblivious HTTP),
draft-ietf-ohai-chunked-ohttp-08 (chunked OHTTP), RFC 9292 (Binary HTTP), RFC 6455 (WebSocket frames) and
RFC 10073 (the composite signature). It uses the cryptography package and the standard library. It never imports
the engine.

It has no reader. The tables below give the result of each vector, as PROTOCOL.md says it. The Rust tests show that
the engine gives the same result.

To make the vector files again: ``cd python && uv run python -m tests.ohttp_v6``. The files then change, because
ML-KEM encapsulation and the signatures are random.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import json
import os
import struct
import sys
from dataclasses import dataclass
from email.utils import formatdate
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, x25519
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey
from cryptography.hazmat.primitives.asymmetric.mlkem import MLKEM1024PrivateKey, MLKEM1024PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

if TYPE_CHECKING:
    from collections.abc import Callable

# compression.zstd of Python 3.14, or its backport before 3.14. Typed as Any: the type checker sees one of the two.
zstd: Any = importlib.import_module("compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd")

VECTORS = Path(__file__).resolve().parents[2] / "rust/hpke-http/tests/vectors"

PROTOCOL = "hpke-http/6"
REQUEST_LABEL = b"hpke-http/6 request"
RESPONSE_LABEL = b"hpke-http/6 response"
CHANNEL_REQUEST_LABEL = b"hpke-http/6 channel request"
CHANNEL_RESPONSE_LABEL = b"hpke-http/6 channel response"
KEY_RECORD_CONTEXT = b"hpke-http/6 key record"
SIGNATURE_LABEL = b"COMPSIG-MLDSA87-ECDSA-P384-SHA512"
SIGNATURE_PREFIX = b"CompositeAlgorithmSignatures2025"
PROBLEM_DATE = "https://iana.org/assignments/http-problem-types#date"
# RFC 9110, section 7.6.1, with the fields that this format also refuses. PROTOCOL.md gives the list.
REFUSED_FIELDS = frozenset(
    {
        "connection",
        "expect",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authentication-info",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
MAX_HEAD_LEN = 48 * 1024
MAX_CHUNK_LEN = 64 * 1024
PAST_S = 330
FUTURE_S = 30


# RFC 9000, section 16: the shortest form.
def varint(value: int) -> bytes:
    for size, tag in ((1, 0), (2, 0x40), (4, 0x80), (8, 0xC0)):
        if value < 1 << (8 * size - 2):
            return (value | tag << (8 * size - 8)).to_bytes(size, "big")
    raise ValueError("varint too large")


def vec(value: bytes) -> bytes:
    return varint(len(value)) + value


# RFC 5869, with HMAC of the standard library.
def extract(hash_name: str, salt: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt or bytes(hashlib.new(hash_name).digest_size), ikm, hash_name).digest()


def expand(hash_name: str, prk: bytes, info: bytes, size: int) -> bytes:
    out, block, counter = b"", b"", 1
    while len(out) < size:
        block = hmac.new(prk, block + info + bytes([counter]), hash_name).digest()
        out += block
        counter += 1
    return out[:size]


@dataclass(frozen=True)
class Suite:
    kem_id: int
    kdf_id: int
    aead_id: int
    hash_name: str
    nk: int
    nn: int
    nh: int
    kem_hash: str
    n_secret: int

    @property
    def suite_id(self) -> bytes:
        return b"HPKE" + struct.pack(">HHH", self.kem_id, self.kdf_id, self.aead_id)

    @property
    def kem_suite_id(self) -> bytes:
        return b"KEM" + struct.pack(">H", self.kem_id)

    @property
    def ids(self) -> bytes:
        return struct.pack(">HHH", self.kem_id, self.kdf_id, self.aead_id)


# RFC 9458, appendix A: DHKEM(X25519, HKDF-SHA256), HKDF-SHA256, AES-128-GCM.
RFC_SUITE = Suite(0x0020, 0x0001, 0x0001, "sha256", 16, 12, 32, "sha256", 32)
# This format: MLKEM1024-P384, HKDF-SHA384, AES-256-GCM.
SUITE = Suite(0x0051, 0x0002, 0x0002, "sha384", 32, 12, 48, "sha3_256", 32)


def labeled_extract(suite: Suite, suite_id: bytes, salt: bytes, label: bytes, ikm: bytes) -> bytes:
    return extract(suite.hash_name, salt, b"HPKE-v1" + suite_id + label + ikm)


def labeled_expand(suite: Suite, suite_id: bytes, prk: bytes, label: bytes, info: bytes, size: int) -> bytes:
    return expand(suite.hash_name, prk, struct.pack(">H", size) + b"HPKE-v1" + suite_id + label + info, size)


# RFC 9180, section 4.1, for the RFC 9458 vectors.
def x25519_encap(pk_r: bytes, sk_e: bytes) -> tuple[bytes, bytes]:
    ephemeral = x25519.X25519PrivateKey.from_private_bytes(sk_e)
    enc = ephemeral.public_key().public_bytes_raw()
    dh = ephemeral.exchange(x25519.X25519PublicKey.from_public_bytes(pk_r))
    suite = RFC_SUITE
    eae_prk = labeled_extract(suite, suite.kem_suite_id, b"", b"eae_prk", dh)
    return labeled_expand(suite, suite.kem_suite_id, eae_prk, b"shared_secret", enc + pk_r, suite.n_secret), enc


# MLKEM1024-P384: draft-ietf-hpke-pq-05 and draft-irtf-cfrg-concrete-hybrid-kems-04, as PROTOCOL.md gives them.
PQ_LEN = 1568
POINT_LEN = 97
PUBLIC_KEY_LEN = PQ_LEN + POINT_LEN
P384_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFC7634D81F4372DDF581A0DB248B0A77AECEC196ACCC52973


@dataclass(frozen=True)
class HybridKey:
    pq: MLKEM1024PrivateKey
    ec: ec.EllipticCurvePrivateKey
    public: bytes

    @classmethod
    def from_seed(cls, seed: bytes) -> HybridKey:
        if len(seed) != 32:
            raise ValueError("seed")
        expanded = hashlib.shake_256(seed).digest(112)
        scalar = int.from_bytes(expanded[64:], "big")
        if not 0 < scalar < P384_ORDER:
            raise ValueError("scalar")
        pq = MLKEM1024PrivateKey.from_seed_bytes(expanded[:64])
        traditional = ec.derive_private_key(scalar, ec.SECP384R1())
        public = pq.public_key().public_bytes_raw() + _point(traditional.public_key())
        return cls(pq, traditional, public)


def _point(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def _p384(encoded: bytes) -> ec.EllipticCurvePublicKey:
    # Only the uncompressed form. from_encoded_point checks that the point is on the curve.
    if len(encoded) != POINT_LEN or encoded[0] != 4:
        raise ValueError("point")
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), encoded)


def _combine(pq_secret: bytes, ec_secret: bytes, ec_ct: bytes, ec_pk: bytes) -> bytes:
    return hashlib.sha3_256(pq_secret + ec_secret + ec_ct + ec_pk + b"MLKEM1024-P384").digest()


def hybrid_encap(public: bytes) -> tuple[bytes, bytes]:
    if len(public) != PUBLIC_KEY_LEN:
        raise ValueError("public key")
    pq_secret, pq_ct = MLKEM1024PublicKey.from_public_bytes(public[:PQ_LEN]).encapsulate()
    ephemeral = ec.generate_private_key(ec.SECP384R1())
    ec_secret = ephemeral.exchange(ec.ECDH(), _p384(public[PQ_LEN:]))
    ec_ct = _point(ephemeral.public_key())
    return _combine(pq_secret, ec_secret, ec_ct, public[PQ_LEN:]), pq_ct + ec_ct


def hybrid_decap(key: HybridKey, enc: bytes) -> bytes:
    if len(enc) != PUBLIC_KEY_LEN:
        raise ValueError("enc")
    pq_secret = key.pq.decapsulate(enc[:PQ_LEN])
    ec_secret = key.ec.exchange(ec.ECDH(), _p384(enc[PQ_LEN:]))
    return _combine(pq_secret, ec_secret, enc[PQ_LEN:], key.public[PQ_LEN:])


# RFC 9180, sections 5.1 to 5.3.
@dataclass
class Context:
    suite: Suite
    key: bytes
    base_nonce: bytes
    exporter_secret: bytes
    seq: int = 0

    def _nonce(self) -> bytes:
        return bytes(a ^ b for a, b in zip(self.base_nonce, self.seq.to_bytes(self.suite.nn, "big"), strict=True))

    def seal(self, aad: bytes, plaintext: bytes) -> bytes:
        ciphertext = AESGCM(self.key).encrypt(self._nonce(), plaintext, aad)
        self.seq += 1
        return ciphertext

    def export(self, exporter_context: bytes, size: int) -> bytes:
        return labeled_expand(self.suite, self.suite.suite_id, self.exporter_secret, b"sec", exporter_context, size)


def key_schedule(suite: Suite, shared_secret: bytes, info: bytes, psk: bytes = b"", psk_id: bytes = b"") -> Context:
    if bool(psk) != bool(psk_id):
        raise ValueError("PSK inputs")
    mode = 1 if psk else 0
    sid = suite.suite_id
    context = (
        bytes([mode])
        + labeled_extract(suite, sid, b"", b"psk_id_hash", psk_id)
        + labeled_extract(suite, sid, b"", b"info_hash", info)
    )
    secret = labeled_extract(suite, sid, shared_secret, b"secret", psk)
    return Context(
        suite,
        labeled_expand(suite, sid, secret, b"key", context, suite.nk),
        labeled_expand(suite, sid, secret, b"base_nonce", context, suite.nn),
        labeled_expand(suite, sid, secret, b"exp", context, suite.nh),
    )


# RFC 9458, section 3.1: one suite.
def key_config(key_id: int, suite: Suite, public: bytes) -> bytes:
    return (
        bytes([key_id]) + struct.pack(">H", suite.kem_id) + public + struct.pack(">HHH", 4, suite.kdf_id, suite.aead_id)
    )


# RFC 9458, section 4.1; the PSK ID field is ours (PROTOCOL.md).
def request_header(key_id: int, suite: Suite, psk_id: bytes | None) -> bytes:
    header = bytes([key_id]) + suite.ids
    return header if psk_id is None else header + vec(psk_id)


# chunked-08, section 6.1.
def seal_chunks(context: Context, plaintexts: list[bytes]) -> list[bytes]:
    *middle, last = plaintexts
    return [*(vec(context.seal(b"", part)) for part in middle), varint(0) + context.seal(b"final", last)]


# RFC 9458, section 4.4, and chunked-08, section 6.2.
@dataclass
class ResponseKeys:
    secret: bytes
    prk: bytes
    key: bytes
    nonce: bytes

    @classmethod
    def derive(cls, context: Context, label: bytes, enc: bytes, response_nonce: bytes) -> ResponseKeys:
        suite = context.suite
        secret = context.export(label, max(suite.nn, suite.nk))
        prk = extract(suite.hash_name, enc + response_nonce, secret)
        return cls(
            secret,
            prk,
            expand(suite.hash_name, prk, b"key", suite.nk),
            expand(suite.hash_name, prk, b"nonce", suite.nn),
        )

    def chunk_nonce(self, index: int) -> bytes:
        return bytes(a ^ b for a, b in zip(self.nonce, index.to_bytes(len(self.nonce), "big"), strict=True))

    def seal(self, plaintexts: list[bytes]) -> list[bytes]:
        *middle, last = plaintexts
        key = AESGCM(self.key)
        chunks = [vec(key.encrypt(self.chunk_nonce(index), part, b"")) for index, part in enumerate(middle)]
        return [*chunks, varint(0) + key.encrypt(self.chunk_nonce(len(middle)), last, b"final")]


# RFC 9292. The writer uses the indeterminate-length form with no padding.
Fields = list[tuple[str, str]]


def _field_section(fields: Fields) -> bytes:
    return b"".join(vec(name.encode()) + vec(value.encode()) for name, value in fields) + varint(0)


def request_head(method: str, authority: str, path: str, fields: Fields) -> bytes:
    control = b"".join(vec(part.encode()) for part in (method, "https", authority, path))
    return varint(2) + control + _field_section(fields)


def response_head(status: int, fields: Fields) -> bytes:
    return varint(3) + varint(status) + _field_section(fields)


def content_chunk(data: bytes) -> bytes:
    if not data:
        raise ValueError("empty content chunk")
    return vec(data)


END = varint(0) + varint(0)  # end of content, then an empty trailer section


def encode_request(method: str, authority: str, path: str, fields: Fields, content: bytes) -> bytes:
    return request_head(method, authority, path, fields) + (content_chunk(content) if content else b"") + END


def encode_response(status: int, fields: Fields, content: bytes) -> bytes:
    return response_head(status, fields) + (content_chunk(content) if content else b"") + END


def encode_known_request(method: str, authority: str, path: str, fields: Fields, content: bytes) -> bytes:
    """The known-length form (RFC 9292, section 3.1, framing indicator 0), with an empty trailer section."""
    control = b"".join(vec(part.encode()) for part in (method, "https", authority, path))
    section = b"".join(vec(name.encode()) + vec(value.encode()) for name, value in fields)
    return varint(0) + control + vec(section) + vec(content) + vec(b"")


# RFC 8878, sections 3.1.1 and 3.1.2.
_ZSTD_MAGIC = bytes.fromhex("28b52ffd")


def zstd_raw_frame(data: bytes, *, window_descriptor: int | None = None, sized: bool = False) -> bytes:
    """One frame of one raw block (RFC 8878, section 3.1.1.2.2). No compressor chooses its bytes."""
    block = ((len(data) << 3) | 1).to_bytes(3, "little") + data
    size = len(data).to_bytes(4, "little")
    if window_descriptor is None:  # a single segment: the window is the content size
        return _ZSTD_MAGIC + bytes([0xA0]) + size + block
    if sized:  # with its content size: zstd can decode the whole frame before it looks at the window
        return _ZSTD_MAGIC + bytes([0x80, window_descriptor]) + size + block
    return _ZSTD_MAGIC + bytes([0x00, window_descriptor]) + block


def zstd_rle_frame(blocks: int) -> bytes:
    """A single segment of ``blocks`` RLE blocks of 128 KiB zero bytes, 4 bytes each (RFC 8878, section 3.1.1.2.2)."""
    block_len = 1 << 17
    headers = [(block_len << 3 | 1 << 1 | (index == blocks - 1)).to_bytes(3, "little") for index in range(blocks)]
    return _ZSTD_MAGIC + bytes([0xA0]) + (blocks * block_len).to_bytes(4, "little") + b"\x00".join([*headers, b""])


def http_date(unix_s: int) -> str:
    """IMF-fixdate of RFC 9110, section 5.6.7."""
    return formatdate(unix_s, usegmt=True)


# RFC 6455, section 5.2. Client frames carry a mask key (section 5.3).
def _masked(payload: bytes, mask: bytes) -> bytes:
    return bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))


def ws_frame(opcode: int, payload: bytes, mask: bytes | None, *, fin: bool = True) -> bytes:
    size = len(payload)
    length = bytes([size]) if size < 126 else b"\x7e" + size.to_bytes(2, "big")
    head = bytes([(0x80 if fin else 0) | opcode, (0x80 if mask else 0) | length[0]]) + length[1:]
    return head + payload if mask is None else head + mask + _masked(payload, mask)


def ws_close(code: int, reason: bytes, mask: bytes | None) -> bytes:
    return ws_frame(8, code.to_bytes(2, "big") + reason, mask)


# The content of the date refusal, byte for byte: the two members of RFC 9458, section 6.5.2, in that order.
DATE_PROBLEM = f'{{"type":"{PROBLEM_DATE}","title":"date field in request outside of acceptable range"}}'.encode()


# RFC 10073: id-MLDSA87-ECDSA-P384-SHA512.
def composite_message(message: bytes, context: bytes) -> bytes:
    return SIGNATURE_PREFIX + SIGNATURE_LABEL + bytes([len(context)]) + context + hashlib.sha512(message).digest()


def root_private(pem: str) -> tuple[MLDSA87PrivateKey, ec.EllipticCurvePrivateKey]:
    """Read the RFC 10073 PKCS#8 key: the ML-DSA seed, then a SEC 1 P-384 key."""
    der = pem_body(pem)
    inner = der[-96:]
    seed, sec1 = inner[:32], inner[32:]
    if sec1[5:7] != b"\x04\x30":
        raise ValueError("root key")
    scalar = int.from_bytes(sec1[7:55], "big")
    return MLDSA87PrivateKey.from_seed_bytes(seed), ec.derive_private_key(scalar, ec.SECP384R1())


def sign_record(fields: bytes, pem: str) -> bytes:
    pq, traditional = root_private(pem)
    message = composite_message(fields, KEY_RECORD_CONTEXT)
    return pq.sign(message, SIGNATURE_LABEL) + traditional.sign(message, ec.ECDSA(hashes.SHA384()))


def pem_body(text: str) -> bytes:
    return base64.b64decode("".join(text.strip().splitlines()[1:-1]))


def pem(label: str, data: bytes) -> str:
    body = base64.b64encode(data).decode()
    lines = [body[at : at + 64] for at in range(0, len(body), 64)]
    return "\n".join([f"-----BEGIN {label}-----", *lines, f"-----END {label}-----", ""])


# Making the vectors.
NOW = 1_800_000_000
AUTHORITY = "api.example.test"
KEY_ID = 7
PSK = hashlib.sha384(b"hpke-http/6 test PSK").digest()  # 48 bytes that look random, the same in each run
PSK_ID = b"tenant-42"
# RFC 6455, section 5.3: a new mask key for each client frame.
CLIENT_MASKS = (bytes.fromhex("37fa213d"), bytes.fromhex("9c0b5ea1"))


def _hex(data: bytes) -> str:
    return data.hex()


def _fields_json(fields: Fields) -> list[list[str]]:
    return [[name, value] for name, value in fields]


def exchange(
    key: HybridKey,
    request_plaintexts: list[bytes],
    response_plaintexts: list[bytes],
    *,
    channel: bool = False,
    encap: tuple[bytes, bytes] | None = None,
    response_nonce: bytes | None = None,
) -> dict[str, object]:
    """Seal one case of protocol-v6.json. Its shared secret with its enc, and its response nonce, give it again."""
    header = request_header(KEY_ID, SUITE, PSK_ID)
    label = CHANNEL_REQUEST_LABEL if channel else REQUEST_LABEL
    info = label + b"\x00" + header
    shared_secret, enc = encap or hybrid_encap(key.public)
    sender = key_schedule(SUITE, shared_secret, info, PSK, PSK_ID)
    request_chunks = seal_chunks(sender, request_plaintexts)
    nonce = response_nonce or os.urandom(32)
    keys = ResponseKeys.derive(sender, CHANNEL_RESPONSE_LABEL if channel else RESPONSE_LABEL, enc, nonce)
    response_chunks = keys.seal(response_plaintexts)
    return {
        "header": _hex(header),
        "info": _hex(info),
        "enc": _hex(enc),
        "shared_secret": _hex(shared_secret),
        "key": _hex(sender.key),
        "base_nonce": _hex(sender.base_nonce),
        "exporter_secret": _hex(sender.exporter_secret),
        "replay_id": _hex(hashlib.sha256(enc).digest()),
        "request_plaintexts": [_hex(part) for part in request_plaintexts],
        # Joined, the plaintexts give the Binary HTTP message, and the chunks give the HTTP body. On a socket, each
        # chunk is one outer message.
        "request_chunks": [_hex(header + enc + request_chunks[0]), *(_hex(chunk) for chunk in request_chunks[1:])],
        "response_nonce": _hex(nonce),
        "response_secret": _hex(keys.secret),
        "response_prk": _hex(keys.prk),
        "response_key": _hex(keys.key),
        "response_base_nonce": _hex(keys.nonce),
        "response_plaintexts": [_hex(part) for part in response_plaintexts],
        "response_chunks": [_hex(nonce + response_chunks[0]), *(_hex(chunk) for chunk in response_chunks[1:])],
    }


def _zstd_stream(parts: list[bytes]) -> list[bytes]:
    """A finite body: one zstd frame, flushed after each part so that it can go out at once. The last item ends it."""
    compressor = zstd.ZstdCompressor(level=3)
    out = [compressor.compress(part) + compressor.flush(zstd.ZstdCompressor.FLUSH_BLOCK) for part in parts]
    return [*out, compressor.flush(zstd.ZstdCompressor.FLUSH_FRAME)]


def _sse_case(key: HybridKey, name: str, date: str, events: list[bytes], frames: list[bytes]) -> dict[str, object]:
    fields = [("date", date), ("accept", "text/event-stream")]
    reply_fields = [("content-type", "text/event-stream"), ("cache-control", "no-store"), ("content-encoding", "zstd")]
    plaintexts = [response_head(200, reply_fields)]
    for frame in frames:
        chunk = content_chunk(frame)
        plaintexts += [chunk[at : at + MAX_CHUNK_LEN] for at in range(0, len(chunk), MAX_CHUNK_LEN)]
    case: dict[str, object] = {"name": name, "use": "http", "now": NOW}
    case["request"] = {
        "method": "GET",
        "authority": AUTHORITY,
        "path": "/v6/events",
        "fields": _fields_json(fields),
        "content": "",
    }
    case["response"] = {
        "status": 200,
        "fields": _fields_json(reply_fields),
        "events_sha256": [hashlib.sha256(event).hexdigest() for event in events],
    }
    request = encode_request("GET", AUTHORITY, "/v6/events", fields, b"")
    # With no event, one empty frame: zstd content has one or more frames (RFC 8878, section 3.1).
    end = END if frames else content_chunk(zstd.compress(b"", level=3)) + END
    return case | exchange(key, [request], [*plaintexts, end])


def _zstd_events(events: list[bytes]) -> list[bytes]:
    """SSE: one zstd frame for each event (RFC 8878, section 3.1), so that no event compresses against another."""
    return [zstd.compress(event, level=3) for event in events]


def make_vectors(keys: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Make the vectors with the root key and the server seed of a key file (key-discovery-v4.json)."""
    seed = pem_body(keys["server_private_key_pem"])[2:]
    key = HybridKey.from_seed(seed)
    config = key_config(KEY_ID, SUITE, key.public)
    date = http_date(NOW)
    cases: list[dict[str, object]] = []

    # A finite call: one final chunk each way.
    fields = [("date", date), ("content-type", "application/json"), ("accept", "application/json")]
    body = b'{"name":"Ada"}'
    reply_fields = [("content-type", "application/json"), ("cache-control", "no-store")]
    reply = b'{"id":"item-1"}'
    request = encode_request("POST", AUTHORITY, "/v6/items?limit=2", fields, body)
    response = encode_response(201, reply_fields, reply)
    case: dict[str, object] = {"name": "finite", "use": "http", "now": NOW}
    case["request"] = {
        "method": "POST",
        "authority": AUTHORITY,
        "path": "/v6/items?limit=2",
        "fields": _fields_json(fields),
        "content": _hex(body),
    }
    case["response"] = {"status": 201, "fields": _fields_json(reply_fields), "content": _hex(reply)}
    case |= exchange(key, [request], [response])
    cases.append(case)

    # An upload in three chunks, with a zstd body: the head, one content chunk, and the final chunk.
    upload = b"a" * 4096
    first, last, end = _zstd_stream([upload[:2048], upload[2048:]])
    fields = [("date", date), ("content-type", "application/octet-stream"), ("content-encoding", "zstd")]
    head = request_head("PUT", AUTHORITY, "/v6/upload", fields)
    plaintexts = [head, content_chunk(first), content_chunk(last) + content_chunk(end) + END]
    response = encode_response(204, [], b"")
    case: dict[str, object] = {"name": "upload", "use": "http", "now": NOW}
    case["request"] = {
        "method": "PUT",
        "authority": AUTHORITY,
        "path": "/v6/upload",
        "fields": _fields_json(fields),
        "content": _hex(first + last + end),
        "decoded_content": _hex(upload),
    }
    case["response"] = {"status": 204, "fields": [], "content": ""}
    case |= exchange(key, plaintexts, [response])
    cases.append(case)

    # An SSE reply: one zstd frame for each event, in its own chunk. The final chunk only ends the message.
    events = [b": ready\n\n", b"id: 1\ndata: hello\n\n", b"data: " + b"x" * 300 + b"\n\n"]
    cases.append(_sse_case(key, "sse", date, events, _zstd_events(events)))
    # A frame that is longer than a chunk goes on in the next chunk; the next frame starts a new one. The long frame has
    # one raw block, so that its size does not depend on a compressor.
    events = [b"data: " + b"x" * MAX_CHUNK_LEN + b"\n\n", b"data: end\n\n"]
    cases.append(_sse_case(key, "sse-long-event", date, events, [zstd_raw_frame(events[0]), *_zstd_events(events[1:])]))

    cases.append(_sse_case(key, "sse-no-event", date, [], []))

    # A socket: an extended CONNECT inside (RFC 8441), then one RFC 6455 frame in each later chunk.
    fields = [
        (":protocol", "websocket"),
        ("date", date),
        ("sec-websocket-version", "13"),
        ("sec-websocket-protocol", "chat"),
        ("origin", "https://app.example.test"),
    ]
    head = request_head("CONNECT", AUTHORITY, "/v6/socket", fields)
    client_frames = [ws_frame(1, b"hello", CLIENT_MASKS[0]), ws_close(1000, b"done", CLIENT_MASKS[1])]
    client = [head, content_chunk(client_frames[0]), content_chunk(client_frames[1]) + END]
    reply_fields = [("sec-websocket-protocol", "chat")]
    server_frames = [ws_frame(1, b"hello back", None), ws_close(1000, b"done", None)]
    server = [response_head(200, reply_fields), content_chunk(server_frames[0]), content_chunk(server_frames[1]) + END]
    case: dict[str, object] = {"name": "socket", "use": "channel", "now": NOW}
    case["request"] = {
        "method": "CONNECT",
        "authority": AUTHORITY,
        "path": "/v6/socket",
        "fields": _fields_json(fields),
        "frames": [_hex(frame) for frame in client_frames],
    }
    case["response"] = {
        "status": 200,
        "fields": _fields_json(reply_fields),
        "frames": [_hex(frame) for frame in server_frames],
    }
    case |= exchange(key, client, server, channel=True)
    cases.append(case)

    protocol = {
        "schema": "hpke-http-protocol-vectors/6",
        "protocol": PROTOCOL,
        "generator": "independent-python-cryptography/6",
        "suite": {"kem_id": SUITE.kem_id, "kdf_id": SUITE.kdf_id, "aead_id": SUITE.aead_id},
        "labels": {
            "request": REQUEST_LABEL.decode(),
            "response": RESPONSE_LABEL.decode(),
            "channel_request": CHANNEL_REQUEST_LABEL.decode(),
            "channel_response": CHANNEL_RESPONSE_LABEL.decode(),
        },
        "server_private_seed": _hex(seed),
        "key_id": KEY_ID,
        "public_key": _hex(key.public),
        "key_config": _hex(config),
        "psk": _hex(PSK),
        "psk_id": _hex(PSK_ID),
        "cases": cases,
        "requests": _make_requests(key, date),
        "replies": _make_replies(cases[0]),
        "socket_streams": _make_socket_streams(key),
    }
    discovery = _make_key_record(keys, config)
    return protocol, discovery


def _sealed_messages(
    key: HybridKey,
    parts: list[tuple[bytes, bool]],
    *,
    header: bytes | None = None,
    psk: bytes = PSK,
    psk_id: bytes = PSK_ID,
    channel: bool = False,
    encap: tuple[bytes, bytes] | None = None,
) -> list[bytes]:
    """Seal (plaintext, final) pairs with no check, for bad vectors too. The first item starts with hdr and enc."""
    header = header or request_header(KEY_ID, SUITE, psk_id)
    shared_secret, enc = encap or hybrid_encap(key.public)
    label = CHANNEL_REQUEST_LABEL if channel else REQUEST_LABEL
    context = key_schedule(SUITE, shared_secret, label + b"\x00" + header, psk, psk_id)
    first, *later = [
        varint(0) + context.seal(b"final", plaintext) if final else vec(context.seal(b"", plaintext))
        for plaintext, final in parts
    ]
    return [header + enc + first, *later]


def _without_length(chunk: bytes) -> bytes:
    """Drop the varint in front of a sealed chunk."""
    return chunk[1 << (chunk[0] >> 6) :]


def _as_final(sealed: bytes, start: int = 0) -> bytes:
    """Mark a sealed chunk as the final one, as an attacker who cuts a message can. It starts at ``start``."""
    return sealed[:start] + varint(0) + _without_length(sealed[start:])


def _wide(value: int) -> bytes:
    """A varint in 8 bytes, whatever its value."""
    return (value | 3 << 62).to_bytes(8, "big")


# The response nonce of each encapsulated refusal, so that its bytes are fixed.
REFUSAL_NONCE = bytes(range(32))
CONNECT_FIELDS = [(":protocol", "websocket"), ("date", http_date(NOW)), ("sec-websocket-version", "13")]


def _filler(make: Callable[[str], bytes], size: int) -> str:
    """Give the text that makes a message of exactly ``size`` bytes."""
    guess = size // 2 + 20_000  # any length with the same varint width
    return "a" * (guess + size - len(make("a" * guess)))


def _filled(make: Callable[[str], bytes], size: int) -> bytes:
    return make(_filler(make, size))


# The results of a request, for the table.
def _plain(status: int) -> dict[str, Any]:
    return {"result": "plain", "status": status}


def _closed(code: int) -> dict[str, Any]:
    return {"result": "close", "close_code": code}


def _refused(status: int, *fields: tuple[str, str], content: bytes = b"") -> dict[str, Any]:
    reply = {"fields": _fields_json([*fields]), "content": _hex(content)}
    return {"result": "encapsulated", "status": status, "reply": reply}


def _bad_date(now: int = NOW, content: bytes = DATE_PROBLEM) -> dict[str, Any]:
    problem = ("content-type", "application/problem+json")
    return _refused(400, ("date", http_date(now)), problem, content=content) | {"now": now}


def _admitted(
    fields: Fields | None = None,
    content: bytes = b"",
    *,
    method: str = "GET",
    authority: str = AUTHORITY,
    path: str = "/v6/items",
) -> dict[str, Any]:
    """What the app gets."""
    request: dict[str, object] = {"method": method, "authority": authority, "path": path}
    request["fields"] = _fields_json(fields or [("date", http_date(NOW))])
    request["decoded_content_sha256"] = hashlib.sha256(content).hexdigest()
    return {"result": "admitted", "request": request}


def _seal_refusal(key: HybridKey, request: bytes, status: int, reply: dict[str, Any], *, channel: bool) -> bytes:
    """Seal the reply that refuses a request. Its keys come from the enc of the request."""
    header = request_header(KEY_ID, SUITE, PSK_ID)
    enc = request[len(header) :][:PUBLIC_KEY_LEN]
    label = CHANNEL_REQUEST_LABEL if channel else REQUEST_LABEL
    context = key_schedule(SUITE, hybrid_decap(key, enc), label + b"\x00" + header, PSK, PSK_ID)
    keys = ResponseKeys.derive(context, CHANNEL_RESPONSE_LABEL if channel else RESPONSE_LABEL, enc, REFUSAL_NONCE)
    plaintext = encode_response(status, reply["fields"], bytes.fromhex(reply["content"]))
    return REFUSAL_NONCE + b"".join(keys.seal([plaintext]))


def _make_requests(key: HybridKey, date: str) -> list[dict[str, object]]:
    """Requests with their result. One server reads them in this order, with one replay store."""
    header = request_header(KEY_ID, SUITE, PSK_ID)
    # The two obsolete forms of NOW (RFC 9110, section 5.6.7).
    rfc850, asctime = "Friday, 15-Jan-27 08:00:00 GMT", "Fri Jan 15 08:00:00 2027"
    old, too_new = http_date(NOW - PAST_S), http_date(NOW + FUTURE_S + 1)

    def get(
        *fields: tuple[str, str], authority: str = AUTHORITY, method: str = "GET", path: str = "/v6/items"
    ) -> bytes:
        return encode_request(method, authority, path, [("date", date), *fields], b"")

    def dated(*dates: str) -> bytes:
        return encode_request("GET", AUTHORITY, "/v6/items", [("date", value) for value in dates], b"")

    def post(content: bytes, *fields: tuple[str, str], when: str = date) -> bytes:
        return encode_request("POST", AUTHORITY, "/v6/items", [("date", when), *fields], content)

    def sealed(*plaintexts: bytes, **options: Any) -> bytes:
        *middle, last = plaintexts
        return b"".join(_sealed_messages(key, [*((part, False) for part in middle), (last, True)], **options))

    short_enc = bytes([KEY_ID, 0, 0x20, 0, 1, 0, 1]) + vec(PSK_ID) + bytes(32) + varint(0) + bytes(40)
    good = get()
    head = request_head("GET", AUTHORITY, "/v6/items", [("date", date)])
    zstd_field = ("content-encoding", "zstd")
    body = b"one body of a request"
    coded = zstd.compress(body, level=3)
    skippable = bytes.fromhex("502a4d1800000000")
    prefix_len = len(header) + PUBLIC_KEY_LEN
    stream = _sealed_messages(key, [(head, False), (END, False)])
    big_part = content_chunk(bytes(MAX_CHUNK_LEN + 1 - len(head) - 4))
    bad_length = sealed(post(b"abc", ("content-length", "03")))
    # Each length, and the framing indicator, in the widest form. The chunks too.
    parts = [b"GET", b"https", AUTHORITY.encode(), b"/v6/items", b"date", date.encode()]
    wide_head = _wide(2) + b"".join(_wide(len(part)) + part for part in parts) + _wide(0)
    wide_tail = _wide(len(body)) + body + _wide(0) * 2
    narrow_first, narrow_last = _sealed_messages(key, [(wide_head, False), (wide_tail, True)])
    first_chunk = _without_length(narrow_first[prefix_len:])
    wide = narrow_first[:prefix_len] + _wide(len(first_chunk)) + first_chunk + _wide(0) + narrow_last[1:]
    changed_first, changed_later = bytearray(sealed(good)), bytearray(sealed(head, END))
    changed_first[-1] ^= 1
    changed_later[-1] ^= 1
    http_scheme = varint(2) + b"".join(vec(part) for part in (b"GET", b"http", AUTHORITY.encode(), b"/"))
    known = encode_known_request("POST", AUTHORITY, "/v6/items", [("date", date)], b"one")
    no_name = encode_known_request("GET", AUTHORITY, "/v6/items", [("date", date), ("", "a")], b"")
    encap = hybrid_encap(key.public)
    once, too_old, other_authority = sealed(good), sealed(dated(old)), sealed(get(authority="other.example.test"))
    other_coding = sealed(post(body, ("content-encoding", "gzip")))
    long_field = _filler(lambda text: get(("x-fill", text)), MAX_HEAD_LEN + 2)
    long_body = _filler(lambda text: post(text.encode()), MAX_CHUNK_LEN).encode()
    entries: list[tuple[str, bytes, dict[str, Any]]] = [
        # Step 1.
        ("short header", header[:5], _plain(400)),
        ("empty PSK ID", bytes([KEY_ID]) + SUITE.ids + varint(0), _plain(400)),
        ("PSK ID of 256 bytes", sealed(good, psk_id=b"p" * 256), _plain(400)),
        ("no chunk", header + bytes(PUBLIC_KEY_LEN), _plain(400)),
        ("other suite with an enc of 32 bytes", short_enc, _plain(400)),
        ("chunk of 65,537 bytes", sealed(_filled(lambda text: post(text.encode()), MAX_CHUNK_LEN + 1)), _plain(400)),
        ("chunk of 65,537 bytes that is not final", sealed(head + big_part, END), _plain(400)),
        # Step 2.
        (
            "chunk 0 shorter than the tag",
            header + sealed(good)[len(header) :][:PUBLIC_KEY_LEN] + bytes(16),
            _plain(422),
        ),
        ("unknown key ID", sealed(good, header=request_header(KEY_ID + 1, SUITE, PSK_ID)), _plain(422)),
        ("unknown PSK ID", sealed(good, psk_id=b"tenant-43"), _plain(422)),
        ("unknown PSK ID of 255 bytes", sealed(good, psk_id=b"p" * 255), _plain(422)),
        ("other suite", sealed(good, header=bytes([KEY_ID, 0, 0x51, 0, 2, 0, 1]) + vec(PSK_ID)), _plain(422)),
        ("wrong PSK", sealed(good, psk=bytes(48)), _plain(422)),
        ("changed tag", bytes(changed_first), _plain(422)),
        ("empty non-final chunk 0", sealed(b"", good), _plain(422)),
        ("request at the socket label", sealed(good, channel=True), _plain(422)),
        ("chunk 0 that is not final, sent as final", _as_final(stream[0], prefix_len), _plain(422)),
        # Step 3.
        ("framing indicator 1", sealed(varint(1) + known[1:]), _refused(400)),
        ("framing indicator 3", sealed(varint(3) + good[1:]), _refused(400)),
        ("no date", sealed(dated()), _refused(400)),
        ("two date fields", sealed(dated(date, date)), _refused(400)),
        ("http scheme", sealed(http_scheme + _field_section([("date", date)]) + END), _refused(400)),
        (
            "head of 49,153 bytes",
            sealed(_filled(lambda text: get(("x-fill", text)), MAX_HEAD_LEN + 3)),
            _refused(400),
        ),
        ("head in two chunks", sealed(head[:12], head[12:] + END), _refused(400)),
        ("empty field name in the known-length form", sealed(no_name), _refused(400)),
        (
            ":protocol in HTTP",
            sealed(encode_request("GET", AUTHORITY, "/v6/items", [(":protocol", "websocket"), ("date", date)], b"")),
            _refused(400),
        ),
        ("uppercase field name", sealed(get(("Accept", "*/*"))), _refused(400)),
        ("space before a value", sealed(get(("accept", " */*"))), _refused(400)),
        ("space after a value", sealed(get(("accept", "*/* "))), _refused(400)),
        (
            "byte 0x80 in a value",
            sealed(get(("accept", "a\x80")).replace(b"\x03a\xc2\x80", b"\x02a\x80")),
            _refused(400),
        ),
        ("content-length with a leading zero", bad_length, _refused(400)),
        ("content-length with a leading zero, sent again", bad_length, _refused(400)),
        ("two content-length fields", sealed(post(b"abc", *[("content-length", "3")] * 2)), _refused(400)),
        ("other content coding", other_coding, _refused(400)),
        ("other content coding, sent again", other_coding, _refused(400)),
        ("two content codings", sealed(post(coded, zstd_field, zstd_field)), _refused(400)),
        ("bad head and an old date", sealed(post(body, ("content-encoding", "gzip"), when=old)), _refused(400)),
        *((f"method {name}", sealed(get(method=name)), _refused(400)) for name in ("CONNECT", "TRACE", "get")),
        *((f"field {name}", sealed(get((name, "a"))), _refused(400)) for name in sorted(REFUSED_FIELDS)),
        *(
            (f"authority {name!r}", sealed(get(authority=name)), _refused(400))
            for name in (
                "",
                "user@api.example.test",
                "api.example.test:",
                "a:65536",
                "01.2.3.4",
                "1.2.3.256",
                "::1",
                "%61pi.example.test",
            )
        ),
        *(
            (f"path {name!r}", sealed(get(path=name)), _refused(400))
            for name in (
                "",
                "*",
                "v6",
                "/a#b",
                "/a\\b",
                "/a b",
                "/%zz",
                "/%2F",
                "/%5C",
                "/%FF",
                "/%00",
                "/%7F",
                "/a/../b",
                "/%2e",
            )
        ),
        # Step 4.
        ("unreadable date", sealed(dated("yesterday")), _bad_date()),
        # A parser that carries over reads each of these as the time of its entry.
        ("date with day 46", sealed(dated("Fri, 46 Dec 2026 08:00:00 GMT")), _bad_date()),
        ("date of 30 February", sealed(dated("Tue, 30 Feb 2027 08:00:00 GMT")), _bad_date(1_803_974_400)),  # 2 March
        ("date with hour 24", sealed(dated("Thu, 14 Jan 2027 24:00:00 GMT")), _bad_date(1_799_971_200)),  # 15 January
        ("date with hour 32", sealed(dated("Thu, 14 Jan 2027 32:00:00 GMT")), _bad_date()),
        ("date with minute 60", sealed(dated("Fri, 15 Jan 2027 07:60:00 GMT")), _bad_date()),
        ("date with second 60", sealed(dated("Fri, 15 Jan 2027 07:59:60 GMT")), _bad_date()),
        (
            "date with second 60 at 23:59",
            sealed(dated("Thu, 31 Dec 2026 23:59:60 GMT")),
            _bad_date(1_798_761_600),  # 1 January
        ),
        ("date with another day name", sealed(dated("Mon, 15 Jan 2027 08:00:00 GMT")), _bad_date()),
        (
            "rfc850 date with another day name",
            sealed(dated("Thursday, 15-Jan-27 08:00:00 GMT")),
            _bad_date(),
        ),
        ("date too old", too_old, _bad_date()),
        ("date too old, sent again", too_old, _bad_date()),
        ("date too new", sealed(dated(too_new)), _bad_date()),
        (
            "HEAD and an old date",
            sealed(encode_request("HEAD", AUTHORITY, "/v6/items", [("date", old)], b"")),
            _bad_date(content=b""),
        ),
        (
            "other authority and an old date",
            sealed(encode_request("GET", "other.example.test", "/", [("date", old)], b"")),
            _bad_date(),
        ),
        # Steps 5 and 6.
        ("first use", once, _admitted()),
        ("replay", once, _refused(409)),
        ("one enc", sealed(good, encap=encap), _admitted()),
        ("the same enc with other content", sealed(post(body), encap=encap), _refused(409)),
        ("other authority", other_authority, _refused(421)),
        ("other authority, sent again", other_authority, _refused(409)),
        (
            "the same authority with port 443",
            sealed(get(authority=AUTHORITY + ":443")),
            _admitted(authority=AUTHORITY + ":443"),
        ),
        (
            "the same authority with port 00443",
            sealed(get(authority=AUTHORITY + ":00443")),
            _admitted(authority=AUTHORITY + ":00443"),
        ),
        (
            "the same authority in capitals",
            sealed(get(authority=AUTHORITY.upper())),
            _admitted(authority=AUTHORITY.upper()),
        ),
        ("the same authority with port 0", sealed(get(authority=AUTHORITY + ":0")), _refused(421)),
        ("the same authority with port 8443", sealed(get(authority=AUTHORITY + ":8443")), _refused(421)),
        ("an IPv6 address as authority", sealed(get(authority="[::1]:8443")), _refused(421)),
        # Step 7.
        ("trailers", sealed(head + varint(0) + _field_section([("x-trailer", "1")])), _refused(400)),
        ("content-length that is not the length", sealed(post(b"abc", ("content-length", "5"))), _refused(400)),
        ("content-length of 2^64 + 3", sealed(post(b"abc", ("content-length", str(2**64 + 3)))), _refused(400)),
        ("nonzero padding", sealed(good + b"\x00\x01"), _refused(400)),
        ("message cut in its content", sealed(post(body)[:-10]), _refused(400)),
        ("content with no end", sealed(head + content_chunk(body)), _refused(400)),
        (
            "later chunk of 65,537 bytes",
            sealed(head, content_chunk(bytes(MAX_CHUNK_LEN - 3)), END),
            _refused(400),
        ),
        ("later chunk that is not final, sent as final", stream[0] + _as_final(stream[1]), _refused(400)),
        ("later chunk changed", bytes(changed_later), _refused(400)),
        ("later chunk changed, sent again", bytes(changed_later), _refused(409)),
        ("empty later chunk", sealed(head, b"", END), _refused(400)),
        ("no final chunk", _sealed_messages(key, [(head, False)])[0], _refused(400)),
        ("content that is not zstd", sealed(post(body, zstd_field)), _refused(400)),
        ("zstd with no frame", sealed(get(zstd_field)), _refused(400)),
        ("zstd frame that is cut", sealed(post(coded[:-3], zstd_field)), _refused(400)),
        (
            "skippable zstd frame",
            sealed(post(skippable + coded, zstd_field)),
            _refused(400),
        ),
        (
            "zstd window of 9 MiB",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x69), zstd_field)),
            _refused(400),
        ),
        (
            "zstd window of 9 MiB with a content size",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x69, sized=True), zstd_field)),
            _refused(400),
        ),
        ("skippable zstd frame after a good one", sealed(post(coded + skippable, zstd_field)), _refused(400)),
        (
            "zstd window of 9 MiB in a second frame",
            sealed(post(coded + zstd_raw_frame(body, window_descriptor=0x69), zstd_field)),
            _refused(400),
        ),
        ("zstd window of 9 MiB in a single segment", sealed(post(zstd_rle_frame(72), zstd_field)), _refused(400)),
        (
            "content-length of the decoded content",
            sealed(post(coded, zstd_field, ("content-length", str(len(body))))),
            _refused(400),
        ),
        # Step 8.
        *((f"method {name}", sealed(get(method=name)), _admitted(method=name)) for name in sorted(METHODS)),
        ("OPTIONS *", sealed(get(method="OPTIONS", path="*")), _admitted(method="OPTIONS", path="*")),
        (
            "path with escapes and a query",
            sealed(get(path="/a%20b/%C3%A9?q=/../%2F%FF")),
            _admitted(path="/a%20b/%C3%A9?q=/../%2F%FF"),
        ),
        (
            "date at the future limit",
            sealed(dated(http_date(NOW + FUTURE_S))),
            _admitted([("date", http_date(NOW + FUTURE_S))]),
        ),
        (
            "date at the past limit",
            sealed(dated(http_date(NOW - PAST_S + 1))),
            _admitted([("date", http_date(NOW - PAST_S + 1))]),
        ),
        ("rfc850 date", sealed(dated(rfc850)), _admitted([("date", rfc850)])),
        ("asctime date", sealed(dated(asctime)), _admitted([("date", asctime)])),
        (
            "field values with a tab and with no byte",
            sealed(get(("x-tab", "a\tb"), ("x-empty", ""))),
            _admitted([("date", date), ("x-tab", "a\tb"), ("x-empty", "")]),
        ),
        ("lengths in 8 bytes", wide, _admitted(content=body)),
        ("PSK ID length in two bytes", sealed(good, header=header[:7] + b"\x40" + header[7:]), _admitted()),
        ("known-length request", sealed(known), _admitted(content=b"one", method="POST")),
        ("message that ends after its head", sealed(head), _admitted()),
        (
            "message that ends after its content",
            sealed(head + content_chunk(body) + varint(0)),
            _admitted(content=body),
        ),
        ("empty final chunk", sealed(post(body), b""), _admitted(content=body, method="POST")),
        (
            "content-length",
            sealed(post(b"abc", ("content-length", "3"))),
            _admitted([("date", date), ("content-length", "3")], b"abc", method="POST"),
        ),
        ("padding", sealed(good + bytes(20)), _admitted()),
        (
            "head of 49,152 bytes",
            sealed(get(("x-fill", long_field))),
            _admitted([("date", date), ("x-fill", long_field)]),
        ),
        ("chunk of 65,536 bytes", sealed(post(long_body)), _admitted(content=long_body, method="POST")),
        (
            "coded content-length",
            sealed(post(coded, zstd_field, ("content-length", str(len(coded))))),
            _admitted(content=body, method="POST"),
        ),
        (
            "content coding in capitals",
            sealed(post(coded, ("content-encoding", "ZSTD"))),
            _admitted(content=body, method="POST"),
        ),
        ("two zstd frames", sealed(post(coded + coded, zstd_field)), _admitted(content=body + body, method="POST")),
        (
            "zstd window of 8 MiB",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x68), zstd_field)),
            _admitted(content=body, method="POST"),
        ),
    ]

    def socket(
        fields: Fields, *, method: str = "CONNECT", authority: str = AUTHORITY, final: bool = False, more: bytes = b""
    ) -> bytes:
        plaintext = request_head(method, authority, "/v6/socket", fields) + more
        return _sealed_messages(key, [(plaintext, final)], channel=True)[0]

    protocol, now_field, version = CONNECT_FIELDS
    version_8 = ("sec-websocket-version", "8")
    connect, elsewhere = socket(CONNECT_FIELDS), socket(CONNECT_FIELDS, authority="other.example.test")
    known_connect = encode_known_request("CONNECT", AUTHORITY, "/v6/socket", CONNECT_FIELDS, b"")[:-2]  # head only
    text_frame = content_chunk(ws_frame(1, b"hello", CLIENT_MASKS[0]))
    # Each is the first message of a socket.
    channel_entries: list[tuple[str, bytes, dict[str, Any]]] = [
        ("socket with a short header", header[:5], _closed(4400)),
        ("socket with two chunks in one message", connect + varint(17) + bytes(17), _closed(4400)),
        (
            "socket request at the HTTP label",
            _sealed_messages(key, [(request_head("CONNECT", AUTHORITY, "/v6/socket", CONNECT_FIELDS), False)])[0],
            _closed(4422),
        ),
        ("socket with a final chunk 0", socket(CONNECT_FIELDS, final=True), _refused(400)),
        ("socket with a frame in chunk 0", socket(CONNECT_FIELDS, more=text_frame), _refused(400)),
        ("socket with a whole message in chunk 0", socket(CONNECT_FIELDS, more=END), _refused(400)),
        (
            "socket head in the known-length form",
            _sealed_messages(key, [(known_connect, False)], channel=True)[0],
            _refused(400),
        ),
        ("GET with :protocol on a socket", socket(CONNECT_FIELDS, method="GET"), _refused(400)),
        ("socket without :protocol", socket([now_field, version]), _refused(400)),
        ("socket with two :protocol fields", socket([protocol, *CONNECT_FIELDS]), _refused(400)),
        ("socket with :protocol after another field", socket([now_field, protocol, version]), _refused(400)),
        ("socket with another :protocol", socket([(":protocol", "chat"), now_field, version]), _refused(400)),
        (
            "socket with another pseudo-field",
            socket([protocol, (":path", "/"), now_field, version]),
            _refused(400),
        ),
        ("socket with no date", socket([protocol, version]), _refused(400)),
        ("socket without sec-websocket-version", socket([protocol, now_field]), _refused(400)),
        ("socket with two sec-websocket-version fields", socket([*CONNECT_FIELDS, version_8]), _refused(400)),
        (
            "socket with sec-websocket-version 8",
            socket([protocol, now_field, version_8]),
            _refused(400, ("sec-websocket-version", "13")),
        ),
        ("socket with version 8 and no date", socket([protocol, version_8]), _refused(400)),
        (
            "socket with version 8 and an old date",
            socket([protocol, ("date", old), version_8]),
            _refused(400, ("sec-websocket-version", "13")),
        ),
        ("socket with an old date", socket([protocol, ("date", old), version]), _bad_date()),
        ("socket with a date too new", socket([protocol, ("date", too_new), version]), _bad_date()),
        ("socket with content-length", socket([*CONNECT_FIELDS, ("content-length", "0")]), _refused(400)),
        ("socket with a content coding", socket([*CONNECT_FIELDS, zstd_field]), _refused(400)),
        ("socket with another authority", elsewhere, _refused(421)),
        ("socket with another authority, sent again", elsewhere, _refused(409)),
        ("socket", connect, _admitted(CONNECT_FIELDS, method="CONNECT", path="/v6/socket")),
        ("socket, sent again", connect, _refused(409)),
    ]
    out: list[dict[str, object]] = []
    for use, group in (("http", entries), ("channel", channel_entries)):
        for name, data, want in group:
            entry: dict[str, Any] = {"name": name, "use": use, "now": NOW, "encapsulated_request": _hex(data)}
            entry |= want
            if name.startswith("head of"):
                entry["max_header_bytes"] = MAX_HEAD_LEN  # the engine setting that shows the limit of the head
            if "reply" in want:
                reply = _seal_refusal(key, data, want["status"], want["reply"], channel=use == "channel")
                entry |= {"response_nonce": _hex(REFUSAL_NONCE), "encapsulated_response": _hex(reply)}
            out.append(entry)
    return out


def _make_replies(case: dict[str, object]) -> list[dict[str, object]]:
    """Replies for the client reader, all to the request of the finite case."""
    enc = bytes.fromhex(str(case["enc"]))
    context = Context(SUITE, b"", b"", bytes.fromhex(str(case["exporter_secret"])))
    plain, sse = ("content-type", "text/plain"), ("content-type", "text/event-stream")
    coding = ("content-encoding", "zstd")
    body = b"one body of a reply"
    coded, skippable = zstd.compress(body, level=3), bytes.fromhex("502a4d1800000000")
    head = response_head(200, [plain])
    whole_head = head[1:]  # with no framing indicator
    whole = encode_response(200, [plain], body)
    early = varint(103) + _field_section([("link", "</a.css>")])
    bare = varint(100) + _field_section([]) + varint(199) + _field_section([("x-a", "b")])
    known = varint(1) + varint(200) + vec(vec(b"content-type") + vec(b"text/plain")) + vec(body) + vec(b"")

    def reply(status: int, content: bytes, *fields: tuple[str, str]) -> list[bytes]:
        return [encode_response(status, list(fields), content)]

    def length(value: object) -> tuple[str, str]:
        return "content-length", str(value)

    def full_head(size: int) -> bytes:
        """A reply of exactly ``size`` head bytes, most of them in three informational responses."""
        hints = [varint(103) + _field_section([("link", "a" * 16_000)])] * 2
        return _filled(
            lambda text: varint(3) + b"".join(hints) + varint(103) + _field_section([("link", text)]) + whole_head, size
        )

    def windowed(**options: Any) -> list[bytes]:
        return reply(200, zstd_raw_frame(body, window_descriptor=0x69, **options), coding)

    second_window = coded + zstd_raw_frame(body, window_descriptor=0x69)

    def accepted(content: bytes, *fields: tuple[str, str], status: int = 200, live: bool = False) -> dict[str, object]:
        """What the app gets."""
        reply: dict[str, object] = {"status": status, "fields": _fields_json([*fields])}
        return reply | {"decoded_content": _hex(content), "sse": live}

    # name, method, plaintexts of the chunks, and what the app gets, or None for a reply that the client refuses
    good, size = accepted(body, plain), length(len(body))
    capitals = (sse[0], "Text/Event-Stream; a=b")
    entries: list[tuple[str, str, list[bytes], dict[str, object] | None]] = [
        ("one chunk", "GET", [whole], good),
        ("three chunks", "GET", [head, content_chunk(body), END], good),
        ("content chunk over two chunks", "GET", [head, content_chunk(body)[:7], content_chunk(body)[7:] + END], good),
        ("known-length form", "GET", [known], good),
        ("informational reply first", "GET", [varint(3) + early + whole[1:]], good),
        ("ends after its status", "GET", [varint(3) + varint(200)], accepted(b"")),
        ("ends after its head", "GET", [head], accepted(b"", plain)),
        ("ends after its content", "GET", [head + content_chunk(body) + varint(0)], good),
        ("informational replies 100 and 199", "GET", [varint(3) + bare + whole[1:]], good),
        ("head of 49,152 bytes", "GET", [full_head(MAX_HEAD_LEN), END], accepted(b"", plain)),
        ("empty final chunk", "GET", [whole, b""], good),
        ("content-length", "GET", reply(200, body, plain, size), accepted(body, plain, size)),
        ("padding", "GET", [whole + bytes(9)], good),
        ("coded content-length", "GET", reply(200, coded, plain, coding, length(len(coded))), good),
        ("HEAD with content-length", "HEAD", reply(200, b"", plain, length(9)), accepted(b"", plain, length(9))),
        ("304 with content-length", "GET", reply(304, b"", length(9)), accepted(b"", length(9), status=304)),
        ("205 with content-length 0", "GET", reply(205, b"", length(0)), accepted(b"", length(0), status=205)),
        ("SSE with a parameter and capitals", "GET", reply(200, body, capitals), accepted(body, capitals, live=True)),
        # With this type, but not SSE.
        ("event stream with status 201", "GET", reply(201, body, sse), accepted(body, sse, status=201)),
        ("event stream with content-length", "GET", reply(200, body, sse, size), accepted(body, sse, size)),
        ("event stream for HEAD", "HEAD", reply(200, b"", sse), accepted(b"", sse)),
        ("event stream with status 204", "GET", reply(204, b"", sse), accepted(b"", sse, status=204)),
        ("head in two chunks", "GET", [head[:9], head[9:] + END], None),
        ("head of 49,153 bytes", "GET", [full_head(MAX_HEAD_LEN + 1), END], None),
        ("chunk of 65,537 bytes", "GET", [head, content_chunk(bytes(MAX_CHUNK_LEN - 3)), END], None),
        ("content with no end", "GET", [head + content_chunk(body)], None),
        ("chunk 0 with the status only", "GET", [varint(3) + varint(200), whole[3:]], None),
        ("chunk 0 with an informational reply only", "GET", [varint(3) + early, whole[1:]], None),
        ("empty chunk that is not final", "GET", [head, b"", content_chunk(body) + END], None),
        ("trailers", "GET", [head + varint(0) + _field_section([("x-trailer", "1")])], None),
        ("nonzero padding", "GET", [whole + b"\x01"], None),
        ("framing indicator 2", "GET", [encode_request("GET", AUTHORITY, "/", [], b"")], None),
        ("status 99", "GET", reply(99, b"", plain), None),
        ("status 600", "GET", reply(600, b"", plain), None),
        ("refused field", "GET", reply(200, body, ("connection", "close")), None),
        (
            "refused field in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([("te", "a")]) + whole[1:]],
            None,
        ),
        (
            "field name in capitals in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([("Link", "a")]) + whole[1:]],
            None,
        ),
        (
            "content-length in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([length(5)]) + whole[1:]],
            None,
        ),
        ("two content-type fields", "GET", reply(200, body, plain, sse), None),
        ("pseudo-field", "GET", reply(200, body, (":status", "200")), None),
        ("content-length that is not the length", "GET", reply(200, body, length(5)), None),
        ("content-length of the decoded content", "GET", reply(200, coded, coding, length(len(body))), None),
        ("content-length with a leading zero", "GET", reply(200, body, length("019")), None),
        ("other content coding", "GET", reply(200, body, ("content-encoding", "gzip")), None),
        ("zstd frame that is cut", "GET", reply(200, coded[:-3], coding), None),
        ("skippable zstd frame", "GET", reply(200, skippable + coded, coding), None),
        ("skippable zstd frame after a good one", "GET", reply(200, coded + skippable, coding), None),
        ("zstd with no frame", "GET", reply(200, b"", coding), None),
        ("zstd window of 9 MiB", "GET", windowed(), None),
        ("zstd window of 9 MiB with a content size", "GET", windowed(sized=True), None),
        ("zstd window of 9 MiB in a second frame", "GET", reply(200, second_window, coding), None),
        ("HEAD with content", "HEAD", reply(200, body, plain), None),
        ("HEAD with a content coding", "HEAD", reply(200, b"", coding), None),
        ("HEAD with content-length 05", "HEAD", reply(200, b"", length("05")), None),
        ("304 with content", "GET", reply(304, body), None),
        ("304 with a content coding", "GET", reply(304, b"", coding), None),
        ("304 with content-length 05", "GET", reply(304, b"", length("05")), None),
        ("205 with content", "GET", reply(205, body), None),
        ("204 with content", "GET", reply(204, body), None),
        ("204 with content-length", "GET", reply(204, b"", length(0)), None),
        ("204 with a content coding", "GET", reply(204, b"", coding), None),
        ("205 with content-length 1", "GET", reply(205, b"", length(1)), None),
        ("205 with a content coding", "GET", reply(205, b"", coding), None),
        ("204 to HEAD with content-length", "HEAD", reply(204, b"", length(0)), None),
        ("205 to HEAD with content-length 1", "HEAD", reply(205, b"", length(1)), None),
    ]
    out: list[dict[str, object]] = []

    def add(name: str, method: str, chunks: list[bytes], want: dict[str, object] | None, nonce: bytes) -> None:
        entry: dict[str, object] = {"name": name, "case": case["name"], "method": method}
        entry["encapsulated_response"] = _hex(nonce + b"".join(chunks))
        if name.startswith("head of"):
            entry["max_header_bytes"] = MAX_HEAD_LEN
        out.append(entry | ({"result": "refused"} if want is None else {"result": "accepted", "reply": want}))

    for name, method, plaintexts, want in entries:
        nonce = hashlib.sha256(name.encode()).digest()
        keys = ResponseKeys.derive(context, RESPONSE_LABEL, enc, nonce)
        add(name, method, keys.seal(plaintexts), want, nonce)
    # Faults in the chunks of one good reply.
    nonce = hashlib.sha256(b"chunks").digest()
    keys = ResponseKeys.derive(context, RESPONSE_LABEL, enc, nonce)
    first, second, third, last = keys.seal([head, content_chunk(body), content_chunk(body), END])
    for name, chunks in (
        ("no final chunk", [first, second, third]),
        ("cut after its head, which is sent as final", [_as_final(first)]),
        ("two chunks change places", [first, third, second, last]),
        ("one chunk is missing", [first, third, last]),
        ("one bit changes", [first, second[:-1] + bytes([second[-1] ^ 1]), third, last]),
        ("bytes after the final chunk", [first, second, third, last, b"\x00"]),
        ("final chunk that is not marked as final", [first, second, third, vec(last[1:]), varint(0)]),
    ):
        add(name, "GET", chunks, None, nonce)
    return out


def _make_socket_streams(key: HybridKey) -> list[dict[str, object]]:
    """The messages of a client, from the first one on. ``fault_at`` counts messages from 0."""
    head = request_head("CONNECT", AUTHORITY, "/v6/socket", CONNECT_FIELDS)
    one, two = CLIENT_MASKS
    text, close = content_chunk(ws_frame(1, b"hello", one)), content_chunk(ws_close(1000, b"done", two))
    end = (close + END, True)
    last_frame = ws_close(1000, b"done", two)

    def raw(frame: bytes) -> tuple[bytes, bool]:
        return content_chunk(frame), False

    def closing(payload: bytes) -> tuple[bytes, bool]:
        return content_chunk(ws_frame(8, payload, one)) + END, True

    hello = ws_frame(1, b"hello", one)
    in_2_bytes, in_8_bytes = b"\x81\xfe\x00\x05" + hello[2:], b"\x81\xff" + bytes(7) + b"\x05" + hello[2:]
    word = "h\u00e9".encode()  # 3 bytes
    closed: dict[str, object] = {"result": "closed"}
    cut: dict[str, object] = {"result": "cut"}

    def fault(at: int, close_code: int | None = 1002) -> dict[str, object]:
        """Give the number of the bad message, and the code of the Close that answers it, if one can still go out."""
        found: dict[str, object] = {"result": "fault", "fault_at": at}
        return found if close_code is None else found | {"inner_close_code": close_code}

    entries: list[tuple[str, list[tuple[bytes, bool]], dict[str, object]]] = [
        ("text, then close", [(text, False), end], closed),
        ("close only", [end], closed),
        ("close with no code", [(content_chunk(ws_frame(8, b"", one)) + END, True)], closed),
        ("ping and pong", [raw(ws_frame(9, b"a", one)), raw(ws_frame(10, b"a", two)), end], closed),
        (
            "one message in three frames, with a ping inside",
            [
                raw(ws_frame(2, b"a", one, fin=False)),
                raw(ws_frame(0, b"b", two, fin=False)),
                raw(ws_frame(9, b"", one)),
                raw(ws_frame(0, b"c", two)),
                end,
            ],
            closed,
        ),
        ("frame with a two-byte length", [raw(ws_frame(2, bytes(300), one)), end], closed),
        ("close with code 1014 and no reason", [closing(b"\x03\xf6")], closed),
        ("close with code 4999 and a UTF-8 reason", [closing(b"\x13\x87" + word)], closed),
        (
            "text cut inside a character, over two frames",
            [raw(ws_frame(1, word[:2], one, fin=False)), raw(ws_frame(0, word[2:], two)), end],
            closed,
        ),
        ("binary that is not UTF-8", [raw(ws_frame(2, b"\xff", one)), end], closed),
        ("text, then binary that is not UTF-8", [(text, False), raw(ws_frame(2, b"\xff", one)), end], closed),
        ("close inside a message in fragments", [raw(ws_frame(1, b"a", one, fin=False)), end], closed),
        (
            "close chunk with lengths in 8 bytes",
            [(_wide(len(last_frame)) + last_frame + _wide(0) * 2, True)],
            closed,
        ),
        ("no close", [(text, False)], cut),
        ("frame with no mask", [raw(ws_frame(1, b"hello", None)), end], fault(1)),
        *((f"reserved bit {bit}", [raw(bytes([0x81 | 0x80 >> bit]) + hello[1:]), end], fault(1)) for bit in (1, 2, 3)),
        ("reserved opcode 3", [raw(ws_frame(3, b"hello", one)), end], fault(1)),
        ("reserved opcode 11", [raw(ws_frame(11, b"hello", one)), end], fault(1)),
        ("frame length of 5 in two bytes", [raw(in_2_bytes), end], fault(1)),
        ("frame length of 5 in eight bytes", [raw(in_8_bytes), end], fault(1)),
        ("ping of 126 bytes", [raw(ws_frame(9, bytes(126), one)), end], fault(1)),
        ("ping in fragments", [raw(ws_frame(9, b"a", one, fin=False)), end], fault(1)),
        ("close with one byte", [closing(b"a")], fault(1)),
        *(
            (f"close with code {code}", [closing(code.to_bytes(2, "big"))], fault(1))
            for code in (0, 999, 1004, 1005, 1006, 1015, 2999, 5000)
        ),
        ("close with a reason that is not UTF-8", [closing(b"\x03\xe8\xff")], fault(1)),
        ("text that is not UTF-8", [raw(ws_frame(1, b"\xff", one)), end], fault(1, 1007)),
        ("fragment that is not UTF-8", [raw(ws_frame(1, b"\xff", one, fin=False)), end], fault(1, 1007)),
        (
            "text that ends inside a character",
            [raw(ws_frame(1, word, one, fin=False)), raw(ws_frame(0, word[:2], two)), end],
            fault(2, 1007),
        ),
        ("continuation with no start", [raw(ws_frame(0, b"a", one)), end], fault(1)),
        ("new message in a message", [raw(ws_frame(1, b"a", one, fin=False)), (text, False), end], fault(2)),
        ("part of a frame", [(content_chunk(ws_frame(1, b"hello", one)[:-1]), False), end], fault(1)),
        ("two frames in one content chunk", [raw(ws_frame(1, b"a", one) + ws_frame(1, b"b", two)), end], fault(1)),
        ("two content chunks in one chunk", [(text + text, False), end], fault(1)),
        ("no frame", [(varint(0), False), end], fault(1)),
        ("close in a chunk that is not final", [(close, False), (END, True)], fault(1)),
        ("final chunk with no close", [(text + END, True)], fault(1)),
        ("final chunk with trailers", [(close + varint(0) + _field_section([("a", "b")]), True)], fault(1)),
        ("final chunk with no end of content", [(close, True)], fault(1)),
        ("final chunk with no trailer section", [(close + varint(0), True)], fault(1)),
        ("final chunk with padding", [(close + END + b"\x00", True)], fault(1)),
        ("a message after the close", [end, (text, False)], fault(2, None)),
    ]
    out: list[dict[str, object]] = []

    def add(name: str, messages: list[bytes], want: dict[str, object]) -> None:
        out.append({"name": name, "now": NOW, "messages": [_hex(message) for message in messages]} | want)

    for name, parts, want in entries:
        add(name, _sealed_messages(key, [(head, False), *parts], channel=True), want)
    good = _sealed_messages(key, [(head, False), (text, False), (text, False), end], channel=True)
    changed = good[1][:-1] + bytes([good[1][-1] ^ 1])
    add("one bit changes", [good[0], changed, *good[2:]], fault(1))
    add("two messages change places", [good[0], good[2], good[1], good[3]], fault(1))
    add("two chunks in one message", [good[0], good[1] + good[2], good[3]], fault(1))
    first, last = _sealed_messages(key, [(head, False), (close + END, False)], channel=True)
    add("close in a chunk that is not final, sent as final", [first, _as_final(last)], fault(1))
    return out


def _make_key_record(keys: dict[str, str], config: bytes) -> dict[str, object]:
    seed = pem_body(keys["server_private_key_pem"])
    expires_at = 10_000_000_000
    records: dict[str, bytes] = {}
    for name, use_for_s in (("record", 60), ("long_record", 257)):
        signed = b"HHKD\x04" + config + struct.pack(">QI", expires_at, use_for_s)
        records[name] = signed + sign_record(signed, keys["root_private_key_pem"])
    return {
        "schema": "hpke-http-key-discovery/4",
        "generator": "independent-python-cryptography/6",
        "key_id": KEY_ID,
        "key_config": _hex(config),
        "expires_at": expires_at,
        "use_for_s": 60,
        "record": _hex(records["record"]),
        "long_use_for_s": 257,
        "long_record": _hex(records["long_record"]),
        "root_private_key_pem": keys["root_private_key_pem"],
        "root_public_key_pem": keys["root_public_key_pem"],
        "server_private_key_pem": pem("HPKE-HTTP SERVER PRIVATE KEY", seed),
        "server_public_key_pem": pem("HPKE-HTTP SERVER PUBLIC KEY", config),
        "key_record_pem": pem("HPKE-HTTP KEY RECORD", records["record"]),
    }


def main() -> None:
    # The same root key and server seed each time: only the random parts change.
    keys = json.loads((VECTORS / "key-discovery-v4.json").read_text())
    protocol, discovery = make_vectors(keys)
    (VECTORS / "protocol-v6.json").write_text(json.dumps(protocol, indent=1) + "\n")
    (VECTORS / "key-discovery-v4.json").write_text(json.dumps(discovery, indent=1) + "\n")


if __name__ == "__main__":
    main()
