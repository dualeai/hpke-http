"""An independent implementation of hpke-http/6, for the test vectors only.

It follows PROTOCOL.md and the texts that it names: RFC 9180 (HPKE), RFC 9458 (Oblivious HTTP),
draft-ietf-ohai-chunked-ohttp-08 (chunked OHTTP), RFC 9292 (Binary HTTP), RFC 6455 (WebSocket frames) and
RFC 10073 (the composite signature). It uses the cryptography package and the standard library. It never imports
the engine, so it can check the engine.

To make the vector files again: ``cd python && uv run python -m tests.ohttp_v6``. The files then change, because
ML-KEM encapsulation and the signatures are random. The tests check the frozen files.
"""

from __future__ import annotations

import base64
import calendar
import codecs
import hashlib
import hmac
import importlib
import ipaddress
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, x25519
from cryptography.hazmat.primitives.asymmetric.mldsa import MLDSA87PrivateKey, MLDSA87PublicKey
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
TOKEN = frozenset(b"abcdefghijklmnopqrstuvwxyz0123456789!#$%&'*+-.^_`|~")
MAX_HEAD_LEN = 48 * 1024
MAX_CHUNK_LEN = 64 * 1024
MAX_SEALED_CHUNK_LEN = MAX_CHUNK_LEN + 16  # with the AEAD tag
MAX_WINDOW_LEN = 1 << 23  # RFC 9659, section 3
PAST_S = 330
FUTURE_S = 30


class MalformedError(ValueError):
    """The bytes do not follow the format."""


# RFC 9000, section 16. A reader accepts a longer form than needed (RFC 9292, section 3).
def varint(value: int) -> bytes:
    for size, tag in ((1, 0), (2, 0x40), (4, 0x80), (8, 0xC0)):
        if value < 1 << (8 * size - 2):
            return (value | tag << (8 * size - 8)).to_bytes(size, "big")
    raise ValueError("varint too large")


def vec(value: bytes) -> bytes:
    return varint(len(value)) + value


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0

    def done(self) -> bool:
        return self.at == len(self.data)

    def take(self, size: int) -> bytes:
        if self.at + size > len(self.data):
            raise MalformedError("short")
        value = self.data[self.at : self.at + size]
        self.at += size
        return value

    def varint(self) -> int:
        if self.done():
            raise MalformedError("short")
        size = 1 << (self.data[self.at] >> 6)
        return int.from_bytes(self.take(size), "big") & ((1 << (8 * size - 2)) - 1)

    def vector(self) -> bytes:
        return self.take(self.varint())

    def rest(self) -> bytes:
        return self.take(len(self.data) - self.at)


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
def _x25519_shared(suite: Suite, dh: bytes, enc: bytes, pk_r: bytes) -> bytes:
    eae_prk = labeled_extract(suite, suite.kem_suite_id, b"", b"eae_prk", dh)
    return labeled_expand(suite, suite.kem_suite_id, eae_prk, b"shared_secret", enc + pk_r, suite.n_secret)


def x25519_encap(pk_r: bytes, sk_e: bytes) -> tuple[bytes, bytes]:
    ephemeral = x25519.X25519PrivateKey.from_private_bytes(sk_e)
    enc = ephemeral.public_key().public_bytes_raw()
    dh = ephemeral.exchange(x25519.X25519PublicKey.from_public_bytes(pk_r))
    return _x25519_shared(RFC_SUITE, dh, enc, pk_r), enc


def x25519_decap(sk_r: bytes, enc: bytes) -> bytes:
    private = x25519.X25519PrivateKey.from_private_bytes(sk_r)
    dh = private.exchange(x25519.X25519PublicKey.from_public_bytes(enc))
    return _x25519_shared(RFC_SUITE, dh, enc, private.public_key().public_bytes_raw())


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
            raise MalformedError("seed")
        expanded = hashlib.shake_256(seed).digest(112)
        scalar = int.from_bytes(expanded[64:], "big")
        if not 0 < scalar < P384_ORDER:
            raise MalformedError("scalar")
        pq = MLKEM1024PrivateKey.from_seed_bytes(expanded[:64])
        traditional = ec.derive_private_key(scalar, ec.SECP384R1())
        public = pq.public_key().public_bytes_raw() + _point(traditional.public_key())
        return cls(pq, traditional, public)


def _point(key: ec.EllipticCurvePublicKey) -> bytes:
    return key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)


def _p384(encoded: bytes) -> ec.EllipticCurvePublicKey:
    # Only the uncompressed form. from_encoded_point checks that the point is on the curve.
    if len(encoded) != POINT_LEN or encoded[0] != 4:
        raise MalformedError("point")
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP384R1(), encoded)


def _combine(pq_secret: bytes, ec_secret: bytes, ec_ct: bytes, ec_pk: bytes) -> bytes:
    return hashlib.sha3_256(pq_secret + ec_secret + ec_ct + ec_pk + b"MLKEM1024-P384").digest()


def hybrid_encap(public: bytes) -> tuple[bytes, bytes]:
    if len(public) != PUBLIC_KEY_LEN:
        raise MalformedError("public key")
    pq_secret, pq_ct = MLKEM1024PublicKey.from_public_bytes(public[:PQ_LEN]).encapsulate()
    ephemeral = ec.generate_private_key(ec.SECP384R1())
    ec_secret = ephemeral.exchange(ec.ECDH(), _p384(public[PQ_LEN:]))
    ec_ct = _point(ephemeral.public_key())
    return _combine(pq_secret, ec_secret, ec_ct, public[PQ_LEN:]), pq_ct + ec_ct


def hybrid_decap(key: HybridKey, enc: bytes) -> bytes:
    if len(enc) != PUBLIC_KEY_LEN:
        raise MalformedError("enc")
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

    def open(self, aad: bytes, ciphertext: bytes) -> bytes:
        plaintext = AESGCM(self.key).decrypt(self._nonce(), ciphertext, aad)
        self.seq += 1
        return plaintext

    def export(self, exporter_context: bytes, size: int) -> bytes:
        return labeled_expand(self.suite, self.suite.suite_id, self.exporter_secret, b"sec", exporter_context, size)


def key_schedule(suite: Suite, shared_secret: bytes, info: bytes, psk: bytes = b"", psk_id: bytes = b"") -> Context:
    if bool(psk) != bool(psk_id):
        raise MalformedError("PSK inputs")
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


# chunked-08, section 6.1. ``check=False`` makes bad vectors only.
def seal_chunks(context: Context, plaintexts: list[bytes], *, check: bool = True) -> list[bytes]:
    *middle, last = plaintexts
    chunks: list[bytes] = []
    for plaintext in middle:
        if check and not plaintext:
            raise MalformedError("empty non-final chunk")
        chunks.append(vec(context.seal(b"", plaintext)))
    return [*chunks, varint(0) + context.seal(b"final", last)]


def next_chunk(reader: Reader) -> tuple[bool, bytes]:
    """Read one (final, ciphertext) pair. The final chunk runs to the end of the body (chunked-08, section 4)."""
    size = reader.varint()
    final = size == 0
    ciphertext = reader.rest() if final else reader.take(size)
    if len(ciphertext) > MAX_SEALED_CHUNK_LEN:
        raise MalformedError("chunk too large")
    return final, ciphertext


def split_chunks(body: bytes) -> list[tuple[bool, bytes]]:
    """Split a body into (final, ciphertext) pairs."""
    reader, chunks = Reader(body), list[tuple[bool, bytes]]()
    while True:
        final, ciphertext = next_chunk(reader)
        chunks.append((final, ciphertext))
        if final:
            return chunks


def checked_chunk(final: bool, plaintext: bytes) -> bytes:  # noqa: FBT001
    """chunked-08, section 6: a non-final chunk with no data is a decryption error."""
    if not final and not plaintext:
        raise MalformedError("empty non-final chunk")
    return plaintext


def open_chunks(context: Context, body: bytes) -> list[bytes]:
    return [
        checked_chunk(final, context.open(b"final" if final else b"", ciphertext))
        for final, ciphertext in split_chunks(body)
    ]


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

    def seal(self, plaintexts: list[bytes], *, check: bool = True) -> list[bytes]:
        *middle, last = plaintexts
        out: list[bytes] = []
        for index, plaintext in enumerate(middle):
            if check and not plaintext:
                raise MalformedError("empty non-final chunk")
            out.append(vec(AESGCM(self.key).encrypt(self.chunk_nonce(index), plaintext, b"")))
        return [*out, varint(0) + AESGCM(self.key).encrypt(self.chunk_nonce(len(middle)), last, b"final")]

    def open(self, body: bytes) -> list[bytes]:
        return [
            checked_chunk(
                final, AESGCM(self.key).decrypt(self.chunk_nonce(index), ciphertext, b"final" if final else b"")
            )
            for index, (final, ciphertext) in enumerate(split_chunks(body))
        ]


# RFC 9292. The writer uses the indeterminate-length form with no padding.
Fields = list[tuple[str, str]]


@dataclass
class Message:
    fields: Fields
    content: bytes = b""
    trailers: Fields = field(default_factory=list[tuple[str, str]])
    method: str = ""
    scheme: str = ""
    authority: str = ""
    path: str = ""
    status: int = 0
    informational: list[tuple[int, Fields]] = field(default_factory=list[tuple[int, Fields]])


def _field_section(fields: Fields) -> bytes:
    return b"".join(vec(name.encode()) + vec(value.encode()) for name, value in fields) + varint(0)


def request_head(method: str, authority: str, path: str, fields: Fields) -> bytes:
    control = b"".join(vec(part.encode()) for part in (method, "https", authority, path))
    return varint(2) + control + _field_section(fields)


def response_head(status: int, fields: Fields) -> bytes:
    return varint(3) + varint(status) + _field_section(fields)


def content_chunk(data: bytes) -> bytes:
    if not data:
        raise MalformedError("empty content chunk")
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


def _read_fields(reader: Reader, *, known: bool, may_end: bool = True) -> Fields:
    if reader.done():
        if not may_end:
            raise MalformedError("the chunk cuts the head")
        return []  # truncated: RFC 9292, section 3.8
    section = Reader(reader.vector()) if known else reader
    fields: Fields = []
    while not section.done():
        name_len = section.varint()
        if name_len == 0:
            if known:
                raise MalformedError("empty field name")
            return fields
        name = section.take(name_len)
        fields.append((name.decode("latin-1"), section.vector().decode("latin-1")))
    if not known:
        raise MalformedError("field section has no end")
    return fields


def _read_head(reader: Reader, *, may_end: bool = True) -> tuple[Message, bool]:
    """Read the control data and the header section of either form. Return the message and whether its form is known."""
    framing = reader.varint()
    if framing > 3:
        raise MalformedError("framing indicator")
    known = framing in (0, 1)
    message = Message(fields=[])
    if framing in (0, 2):
        message.method, message.scheme, message.authority, message.path = (
            reader.vector().decode("latin-1") for _ in range(4)
        )
    else:
        while True:
            status = reader.varint()
            if 100 <= status < 200:
                message.informational.append((status, _read_fields(reader, known=known, may_end=False)))
                continue
            if not 200 <= status < 600:
                raise MalformedError("status")
            message.status = status
            break
    message.fields = _read_fields(reader, known=known, may_end=may_end)
    return message, known


def decode(data: bytes) -> Message:
    """Read one Binary HTTP message of either form, with truncation and padding (RFC 9292, section 3)."""
    reader = Reader(data)
    message, known = _read_head(reader)
    if not reader.done():
        if known:
            message.content = reader.vector()
        else:
            parts: list[bytes] = []
            while (size := reader.varint()) != 0:
                parts.append(reader.take(size))
            message.content = b"".join(parts)
    message.trailers = _read_fields(reader, known=known)
    if any(reader.rest()):
        raise MalformedError("padding")
    return message


def decode_head(chunk: bytes, *, final: bool, request: bool, channel: bool = False) -> Message:
    """Read the head of a message from its chunk 0. Only a message with no later chunk can end before its fields."""
    reader = Reader(chunk)
    message, known = _read_head(reader, may_end=final)
    if bool(message.status) == request:
        raise MalformedError("framing indicator")
    if channel and (known or not reader.done()):
        raise MalformedError("chunk 0 of a socket holds the head only, in the indeterminate-length form")
    if reader.at > MAX_HEAD_LEN:
        raise MalformedError("head too large")
    return message


# The checks of this format on the message inside (PROTOCOL.md).
def check_fields(fields: Fields, *, connect: bool) -> None:
    seen_regular = False
    for name, value in fields:
        if name.startswith(":"):
            if not connect or name != ":protocol" or seen_regular:
                raise MalformedError("pseudo-field")
            continue
        seen_regular = True
        if not name or any(byte not in TOKEN for byte in name.encode()) or name in REFUSED_FIELDS:
            raise MalformedError("field name")
        if value != value.strip(" \t") or any(not (char == "\t" or " " <= char <= "~") for char in value):
            raise MalformedError("field value")


def values(fields: Fields, name: str) -> list[str]:
    return [value for field_name, value in fields if field_name == name]


def app_fields(fields: Fields) -> Fields:
    """The fields that the app gets: after zstd, without the two that describe the coded content."""
    if not values(fields, "content-encoding"):
        return fields
    return [(name, value) for name, value in fields if name not in ("content-encoding", "content-length")]


_SUB_DELIMS = r"!$&'()*+,;="
_REG_NAME = re.compile(rf"[A-Za-z0-9\-._~{_SUB_DELIMS}]+")  # with no percent escape
_IP_FUTURE = re.compile(rf"[vV][0-9A-Fa-f]+\.[A-Za-z0-9\-._~{_SUB_DELIMS}:]+")


def origin(authority: str) -> tuple[str, int]:
    """Check an authority (RFC 3986, section 3.2, and the stricter rules of PROTOCOL.md).

    Return its host and port in the normal form of RFC 9110, section 4.2.3: without case, with port 443 as the default.
    """
    literal = re.fullmatch(r"\[([^\[\]]*)\](?::([0-9]+))?", authority)
    named = re.fullmatch(r"([^:\[\]]+)(?::([0-9]+))?", authority)
    match = literal or named
    if match is None or int(match[2] or 0) > 65535:
        raise MalformedError("authority")
    host = match[1]
    try:
        if literal:
            if not _IP_FUTURE.fullmatch(host):
                if "%" in host:
                    raise MalformedError("zone in an address")
                host = ipaddress.IPv6Address(host).compressed
        elif not _REG_NAME.fullmatch(host):
            raise MalformedError("authority")
        elif set(host) <= set("0123456789.") and len(host.split(".")) == 4:
            ipaddress.IPv4Address(host)  # it refuses a leading zero
    except ipaddress.AddressValueError as error:
        raise MalformedError("address") from error
    return host.lower(), int(match[2] or 443)


def check_path(method: str, path: str) -> None:
    if path == "*" and method == "OPTIONS":
        return
    if not path.startswith("/") or not re.fullmatch(r"(?:[!-~](?<![%#\\])|%[0-9A-Fa-f]{2})+", path):
        raise MalformedError("path")
    before_query = path.partition("?")[0]
    if re.search(r"%2[Ff]", before_query):
        raise MalformedError("encoded slash")
    try:
        decoded = re.sub(rb"%([0-9A-Fa-f]{2})", lambda m: bytes([int(m[1], 16)]), before_query.encode()).decode()
    except UnicodeDecodeError as error:
        raise MalformedError("path is not UTF-8") from error
    if any(char < " " or char in "\x7f\\" for char in decoded):
        raise MalformedError("control byte or backslash in the path")
    if {".", ".."} & set(decoded.split("/")):
        raise MalformedError("dot segment")


def check_request_head(head: Message, *, channel: bool) -> None:
    """Step 3: all that the head alone shows."""
    if head.scheme != "https":
        raise MalformedError("scheme")
    if (head.method == "CONNECT") != channel or (not channel and head.method not in METHODS):
        raise MalformedError("method")
    origin(head.authority)
    check_path(head.method, head.path)
    check_fields(head.fields, connect=channel)
    if len(values(head.fields, "date")) != 1:
        raise MalformedError("date")
    if channel:
        if values(head.fields, ":protocol") != ["websocket"]:  # RFC 8441, section 4: single valued
            raise MalformedError("protocol")
        if len(values(head.fields, "sec-websocket-version")) != 1:
            raise MalformedError("sec-websocket-version")
        if values(head.fields, "content-length") or values(head.fields, "content-encoding"):
            raise MalformedError("a socket has no content-length and no content coding")
    check_content_fields(head.fields)


def check_content_fields(fields: Fields) -> None:
    """The one content coding, and the form of content-length: one decimal with no leading zero."""
    codings, lengths = values(fields, "content-encoding"), values(fields, "content-length")
    if codings and [coding.lower() for coding in codings] != ["zstd"]:  # RFC 9110, section 8.4.1: without case
        raise MalformedError("content coding")
    if lengths and (len(lengths) != 1 or not re.fullmatch(r"0|[1-9][0-9]*", lengths[0])):
        raise MalformedError("content-length")


def read_content(message: Message) -> bytes:
    """Check the content against its fields, and decode it."""
    lengths = values(message.fields, "content-length")
    if lengths and int(lengths[0]) != len(message.content):
        raise MalformedError("content-length")
    if not values(message.fields, "content-encoding"):
        return message.content
    frames = zstd_frames(message.content)
    if not frames:
        raise MalformedError("no zstd frame")
    return b"".join(zstd_decode(frame) for frame in frames)


# RFC 8878, sections 3.1.1 and 3.1.2.
_ZSTD_MAGIC = bytes.fromhex("28b52ffd")


def zstd_frames(data: bytes) -> list[bytes]:
    """Split content into zstd frames. Refuse a skippable frame, a dictionary, and a window over 8 MiB."""
    reader, frames = Reader(data), list[bytes]()
    while not reader.done():
        start = reader.at
        if reader.take(4) != _ZSTD_MAGIC:
            raise MalformedError("not a zstd frame")
        descriptor = reader.take(1)[0]
        single = bool(descriptor & 0x20)
        window = 0
        if not single:
            exponent, mantissa = divmod(reader.take(1)[0], 8)
            window = (1 << (10 + exponent)) + (1 << (10 + exponent)) // 8 * mantissa
        dictionary = reader.take((0, 1, 2, 4)[descriptor & 3])
        size_len = (1 if single else 0, 2, 4, 8)[descriptor >> 6]
        size = int.from_bytes(reader.take(size_len), "little") + (256 if size_len == 2 else 0)
        if any(dictionary) or (size if single else window) > MAX_WINDOW_LEN:
            raise MalformedError("dictionary or window")
        last = 0
        while not last:
            header = int.from_bytes(reader.take(3), "little")
            last, kind, block_len = header & 1, header >> 1 & 3, header >> 3
            reader.take(1 if kind == 1 else block_len)
        reader.take(4 if descriptor & 4 else 0)
        frames.append(data[start : reader.at])
    return frames


def zstd_decode(frame: bytes) -> bytes:
    try:
        return zstd.decompress(frame)
    except zstd.ZstdError as error:
        raise MalformedError("zstd") from error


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


_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def http_date(unix_s: int) -> str:
    """IMF-fixdate of RFC 9110, section 5.6.7, with fixed English names."""
    t = time.gmtime(unix_s)
    clock = f"{t.tm_hour:02d}:{t.tm_min:02d}:{t.tm_sec:02d}"
    return f"{_DAYS[t.tm_wday]}, {t.tm_mday:02d} {_MONTHS[t.tm_mon - 1]} {t.tm_year} {clock} GMT"


_CLOCK = r"([0-9]{2}):([0-9]{2}):([0-9]{2})"
_MONTH = "|".join(_MONTHS)
_DATE_FORMS = (
    # Each gives day, month, year and the clock, by name.
    rf"(?:{'|'.join(_DAYS)}), (?P<d>[0-9]{{2}}) (?P<m>{_MONTH}) (?P<y>[0-9]{{4}}) (?P<c>{_CLOCK}) GMT",
    r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day, "
    rf"(?P<d>[0-9]{{2}})-(?P<m>{_MONTH})-(?P<y>[0-9]{{2}}) (?P<c>{_CLOCK}) GMT",
    rf"(?:{'|'.join(_DAYS)}) (?P<m>{_MONTH}) (?P<d>[0-9 ][0-9]) (?P<c>{_CLOCK}) (?P<y>[0-9]{{4}})",
)


def parse_http_date(text: str, now: int) -> int:
    """Read the three forms of RFC 9110, section 5.6.7. Raise MalformedError for anything else."""
    match = next(filter(None, (re.fullmatch(form, text) for form in _DATE_FORMS)), None)
    if match is None:
        raise MalformedError("date")
    day, month, year = int(match["d"]), _MONTHS.index(match["m"]) + 1, int(match["y"])
    if len(match["y"]) == 2:  # rfc850-date: a date over 50 years ahead is in the past century
        year += 2000
        if year > time.gmtime(now).tm_year + 50:
            year -= 100
    hour, minute, second = (int(part) for part in match["c"].split(":"))
    if year < 1970 or not 1 <= day <= calendar.monthrange(year, month)[1] or max(minute, second) > 59 or hour > 23:
        raise MalformedError("date")
    if not text.startswith(_DAYS[calendar.weekday(year, month, day)]):
        raise MalformedError("day name")
    return calendar.timegm((year, month, day, hour, minute, second, 0, 0, 0))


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


def ws_unframe(data: bytes, *, from_client: bool) -> tuple[int, bool, bytes]:
    """Read exactly one frame. Return its opcode, its FIN bit, and its clear payload."""
    reader = Reader(data)
    first, second = reader.take(2)
    opcode, fin, size = first & 0x0F, bool(first & 0x80), second & 0x7F
    if first & 0x70 or opcode not in (0, 1, 2, 8, 9, 10):
        raise MalformedError("frame")
    if size >= 126:
        width = 2 if size == 126 else 8
        size = int.from_bytes(reader.take(width), "big")
        if size < (126 if width == 2 else 1 << 16):  # section 5.2: the shortest length form
            raise MalformedError("frame length")
    if opcode >= 8 and (not fin or size > 125):  # section 5.5
        raise MalformedError("control frame")
    # Section 5.1: a client masks each frame, and a server masks none.
    if bool(second & 0x80) != from_client:
        raise MalformedError("mask")
    mask = reader.take(4) if from_client else None
    payload = reader.take(size)
    if not reader.done():
        raise MalformedError("more than one frame")
    payload = payload if mask is None else _masked(payload, mask)
    if opcode == 8:
        check_close(payload)
    return opcode, fin, payload


def check_close(payload: bytes) -> None:
    """Section 5.5.1: no body, or a code of section 7.4 that an endpoint can send and a UTF-8 reason."""
    code = int.from_bytes(payload[:2], "big")
    known = 1000 <= code <= 1014 and code not in (1004, 1005, 1006)  # 1012 to 1014 are in the IANA registry
    if payload and (len(payload) == 1 or not (known or 3000 <= code <= 4999)):
        raise MalformedError("close code")
    try:
        payload[2:].decode()
    except UnicodeDecodeError as error:
        raise MalformedError("close reason") from error


class TextError(MalformedError):
    """A text message that is not UTF-8: Close 1007 (RFC 6455, sections 7.4.1 and 8.1). Each other fault is 1002."""


class SocketReader:
    """The chunks after chunk 0 in one direction of a socket: one frame each, and the Close frame in the final one."""

    def __init__(self, *, from_client: bool) -> None:
        self.from_client = from_client
        self.in_message = False
        self.ended = False
        self.text: codecs.IncrementalDecoder | None = None  # of the text message that is open

    def read(self, plaintext: bytes, *, final: bool) -> tuple[int, bool, bytes]:
        reader = Reader(plaintext)
        frame = ws_unframe(reader.vector(), from_client=self.from_client)
        opcode, fin, payload = frame
        if final and (reader.varint(), reader.varint()) != (0, 0):
            raise MalformedError("the end of the content, then no trailers")
        if not reader.done():
            raise MalformedError("more than one content chunk, or padding")
        if self.ended or (opcode == 8) != final:
            raise MalformedError("the Close frame and the final chunk go together")
        if opcode < 8:  # section 5.4: a continuation follows a frame with no FIN, and nothing else does
            if (opcode == 0) != self.in_message:
                raise MalformedError("fragment")
            self.in_message = not fin
            if opcode:
                self.text = codecs.getincrementaldecoder("utf-8")() if opcode == 1 else None
            if self.text:
                try:
                    self.text.decode(payload, final=fin)
                except UnicodeDecodeError as error:
                    raise TextError("text") from error
        self.ended = final
        return frame


# The server steps of PROTOCOL.md, in their order.
@dataclass(frozen=True)
class Reply:
    """An encapsulated reply: a Binary HTTP response in one final chunk (RFC 9458, section 5.2)."""

    context: Context
    label: bytes
    enc: bytes
    status: int
    fields: Fields
    content: bytes = b""

    def seal(self, response_nonce: bytes) -> bytes:
        keys = ResponseKeys.derive(self.context, self.label, self.enc, response_nonce)
        return response_nonce + b"".join(keys.seal([encode_response(self.status, self.fields, self.content)]))


@dataclass(frozen=True)
class Admitted:
    """A request that passed the steps: for a socket the head only, and the context that opens the later chunks."""

    context: Context
    head: Message  # with the fields that the app gets
    content: bytes = b""


# The content of the date refusal, byte for byte: the two members of RFC 9458, section 6.5.2, in that order.
DATE_PROBLEM = f'{{"type":"{PROBLEM_DATE}","title":"date field in request outside of acceptable range"}}'.encode()


@dataclass
class Server:
    """The result is ("plain", status), ("close", outer code) on a socket, or ("encapsulated", Reply).

    A request that passes gives ("admitted", Admitted).
    """

    keys: dict[int, HybridKey]
    psks: dict[bytes, bytes]
    authority: str | None = None
    replay: set[bytes] = field(default_factory=set[bytes])

    def accept(self, body: bytes, now: int, *, channel: bool = False) -> tuple[str, object]:  # noqa: PLR0911, PLR0912
        """Read an HTTP body, or the first message of a socket."""

        def plain(status: int) -> tuple[str, object]:
            return ("close", 4400 if status == 400 else 4422) if channel else ("plain", status)

        # Step 1: hdr, enc and chunk 0 only. A streaming server has not read the later chunks yet.
        reader = Reader(body)
        try:
            key_id = reader.take(1)[0]
            ids = reader.take(6)
            psk_id = reader.vector()
            if not 1 <= len(psk_id) <= 255:
                raise MalformedError("PSK ID")
            header = body[: reader.at]  # as sent, with the varint width of the client
            enc = reader.take(PUBLIC_KEY_LEN)
            final, ciphertext = next_chunk(reader)
            rest = reader.rest()
            if channel and rest:
                raise MalformedError("one outer message holds one chunk")
        except MalformedError:
            return plain(400)
        # Step 2.
        key, psk = self.keys.get(key_id), self.psks.get(psk_id)
        if key is None or psk is None or ids != SUITE.ids:
            return plain(422)
        label = CHANNEL_REQUEST_LABEL if channel else REQUEST_LABEL
        try:
            context = key_schedule(SUITE, hybrid_decap(key, enc), label + b"\x00" + header, psk, psk_id)
            first = checked_chunk(final, context.open(b"final" if final else b"", ciphertext))
        except (MalformedError, InvalidTag, ValueError):
            return plain(422)
        response_label = CHANNEL_RESPONSE_LABEL if channel else RESPONSE_LABEL

        def reply(status: int, fields: Fields, content: bytes = b"") -> tuple[str, object]:
            return "encapsulated", Reply(context, response_label, enc, status, fields, content)

        # Step 3: the head in chunk 0.
        try:
            head = decode_head(first, final=final, request=True, channel=channel)
            check_request_head(head, channel=channel)
            if channel and final:
                raise MalformedError("a socket request goes on after chunk 0")
        except MalformedError:
            return reply(400, [])
        if channel and values(head.fields, "sec-websocket-version") != ["13"]:
            # RFC 6455, section 4.4: name the version that the server supports.
            return reply(400, [("sec-websocket-version", "13")])
        # Step 4.
        try:
            issued = parse_http_date(values(head.fields, "date")[0], now)
        except MalformedError:
            issued = None
        if issued is None or not (issued <= now + FUTURE_S and now < issued + PAST_S):
            return reply(400, [("date", http_date(now)), ("content-type", "application/problem+json")], DATE_PROBLEM)
        # Step 5.
        replay_id = hashlib.sha256(enc).digest()
        if replay_id in self.replay:
            return reply(409, [])
        self.replay.add(replay_id)
        # Step 6.
        if self.authority is not None and origin(head.authority) != origin(self.authority):
            return reply(421, [])
        if channel:
            return "admitted", Admitted(context, head)
        # Step 7: the later chunks, the final chunk, and the whole message.
        try:
            later = [
                checked_chunk(is_final, context.open(b"final" if is_final else b"", sealed))
                for is_final, sealed in ([] if final else split_chunks(rest))
            ]
            message = decode(first + b"".join(later))
            if message.trailers:
                raise MalformedError("trailers")
            content = read_content(message)
            return "admitted", Admitted(context, replace(head, fields=app_fields(head.fields)), content)
        except (MalformedError, InvalidTag):
            return reply(400, [])


# The client side of PROTOCOL.md.
def read_reply(keys: ResponseKeys, body: bytes, method: str) -> tuple[Message, bytes, bool]:
    """Read the bytes after response_nonce, or raise.

    Return the reply as the app gets it, its decoded content, and whether it is SSE.
    """
    chunks = split_chunks(body)
    plaintexts = keys.open(body)
    head = decode_head(plaintexts[0], final=chunks[0][0], request=False)
    message = decode(b"".join(plaintexts))
    if message.trailers:
        raise MalformedError("trailers")
    check_fields(head.fields, connect=False)
    for _, fields in head.informational:
        check_fields(fields, connect=False)
        if values(fields, "content-length"):  # RFC 9110, section 8.6
            raise MalformedError("content-length in an informational response")
    lengths, status = values(head.fields, "content-length"), head.status
    media_types = [value.partition(";")[0].strip(" \t").lower() for value in values(head.fields, "content-type")]
    if len(media_types) > 1:
        raise MalformedError("two content-type fields")
    sse = media_types == ["text/event-stream"] and status == 200 and method != "HEAD" and not lengths
    check_content_fields(head.fields)
    if method == "HEAD" or status in (204, 205, 304):
        allowed = {204: [], 205: ["0"]}.get(status, lengths)
        if message.content or values(head.fields, "content-encoding") or not set(lengths) <= set(allowed):
            raise MalformedError("a reply with no content")
        return message, b"", sse
    return replace(message, fields=app_fields(message.fields)), read_content(message), sse


# RFC 10073: id-MLDSA87-ECDSA-P384-SHA512.
def composite_message(message: bytes, context: bytes) -> bytes:
    return SIGNATURE_PREFIX + SIGNATURE_LABEL + bytes([len(context)]) + context + hashlib.sha512(message).digest()


def root_private(pem: str) -> tuple[MLDSA87PrivateKey, ec.EllipticCurvePrivateKey]:
    """Read the RFC 10073 PKCS#8 key: the ML-DSA seed, then a SEC 1 P-384 key."""
    der = pem_body(pem)
    inner = der[-96:]
    seed, sec1 = inner[:32], inner[32:]
    if sec1[5:7] != b"\x04\x30":
        raise MalformedError("root key")
    scalar = int.from_bytes(sec1[7:55], "big")
    return MLDSA87PrivateKey.from_seed_bytes(seed), ec.derive_private_key(scalar, ec.SECP384R1())


def root_public(pem: str) -> tuple[MLDSA87PublicKey, ec.EllipticCurvePublicKey]:
    raw = pem_body(pem)[-(2592 + POINT_LEN) :]
    return MLDSA87PublicKey.from_public_bytes(raw[:2592]), _p384(raw[2592:])


def sign_record(fields: bytes, pem: str) -> bytes:
    pq, traditional = root_private(pem)
    message = composite_message(fields, KEY_RECORD_CONTEXT)
    return pq.sign(message, SIGNATURE_LABEL) + traditional.sign(message, ec.ECDSA(hashes.SHA384()))


def verify_record(record: bytes, pem: str) -> tuple[bytes, int, int]:
    """Check the signature and return (key_config, expires_at, use_for_s)."""
    if record[:5] != b"HHKD\x04":
        raise MalformedError("record")
    config_len = 1 + 2 + PUBLIC_KEY_LEN + 2 + 4
    signed_len = 5 + config_len + 8 + 4
    signed, signature = record[:signed_len], record[signed_len:]
    pq, traditional = root_public(pem)
    message = composite_message(signed, KEY_RECORD_CONTEXT)
    pq.verify(signature[:4627], message, SIGNATURE_LABEL)
    traditional.verify(signature[4627:], message, ec.ECDSA(hashes.SHA384()))
    expires_at, use_for_s = struct.unpack(">QI", signed[5 + config_len :])
    return signed[5 : 5 + config_len], expires_at, use_for_s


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


def _exchange(
    key: HybridKey,
    request_plaintexts: list[bytes],
    response_plaintexts: list[bytes],
    *,
    channel: bool = False,
    response_nonce: bytes | None = None,
) -> dict[str, object]:
    header = request_header(KEY_ID, SUITE, PSK_ID)
    label = CHANNEL_REQUEST_LABEL if channel else REQUEST_LABEL
    info = label + b"\x00" + header
    shared_secret, enc = hybrid_encap(key.public)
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
    # With no event, one empty frame: zstd content has one or more frames (RFC 8878, section 3).
    end = END if frames else content_chunk(zstd.compress(b"", level=3)) + END
    return case | _exchange(key, [request], [*plaintexts, end])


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
    case |= _exchange(key, [request], [response])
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
    case |= _exchange(key, plaintexts, [response])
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
    case |= _exchange(key, client, server, channel=True)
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


def _as_final(sealed: bytes, start: int = 0) -> bytes:
    """Mark a sealed chunk as the final one, as an attacker who cuts a message can. It starts at ``start``."""
    reader = Reader(sealed[start:])
    reader.varint()
    return sealed[:start] + varint(0) + reader.rest()


def _wide(value: int) -> bytes:
    """A varint in 8 bytes, whatever its value."""
    return (value | 3 << 62).to_bytes(8, "big")


# The response nonce of each encapsulated refusal, so that its bytes are fixed.
REFUSAL_NONCE = bytes(range(32))
CONNECT_FIELDS = [(":protocol", "websocket"), ("date", http_date(NOW)), ("sec-websocket-version", "13")]


def _filled(make: Callable[[str], bytes], size: int) -> bytes:
    """Make a message of exactly ``size`` bytes with a text of the right length."""
    guess = size // 2 + 20_000  # any length with the same varint width
    return make("a" * (guess + size - len(make("a" * guess))))


def _make_requests(key: HybridKey, date: str) -> list[dict[str, object]]:
    """Requests with their result. One server reads them in this order, with one replay store."""
    header = request_header(KEY_ID, SUITE, PSK_ID)
    gmt = time.gmtime(NOW)
    clock = f"{gmt.tm_hour:02d}:{gmt.tm_min:02d}:{gmt.tm_sec:02d}"
    weekday = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[gmt.tm_wday]
    rfc850 = f"{weekday}, {gmt.tm_mday:02d}-{_MONTHS[gmt.tm_mon - 1]}-{gmt.tm_year % 100:02d} {clock} GMT"
    asctime = f"{_DAYS[gmt.tm_wday]} {_MONTHS[gmt.tm_mon - 1]} {gmt.tm_mday:2d} {clock} {gmt.tm_year}"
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
    first_chunk = Reader(narrow_first[prefix_len:]).vector()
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
    entries: list[tuple[str, bytes, str, int]] = [
        # Step 1.
        ("short header", header[:5], "plain", 400),
        ("empty PSK ID", bytes([KEY_ID]) + SUITE.ids + varint(0), "plain", 400),
        ("PSK ID of 256 bytes", sealed(good, psk_id=b"p" * 256), "plain", 400),
        ("no chunk", header + bytes(PUBLIC_KEY_LEN), "plain", 400),
        ("other suite with an enc of 32 bytes", short_enc, "plain", 400),
        ("chunk of 65,537 bytes", sealed(_filled(lambda text: post(text.encode()), MAX_CHUNK_LEN + 1)), "plain", 400),
        ("chunk of 65,537 bytes that is not final", sealed(head + big_part, END), "plain", 400),
        # Step 2.
        (
            "chunk 0 shorter than the tag",
            header + sealed(good)[len(header) :][:PUBLIC_KEY_LEN] + bytes(16),
            "plain",
            422,
        ),
        ("unknown key ID", sealed(good, header=request_header(KEY_ID + 1, SUITE, PSK_ID)), "plain", 422),
        ("unknown PSK ID", sealed(good, psk_id=b"tenant-43"), "plain", 422),
        ("unknown PSK ID of 255 bytes", sealed(good, psk_id=b"p" * 255), "plain", 422),
        ("other suite", sealed(good, header=bytes([KEY_ID, 0, 0x51, 0, 2, 0, 1]) + vec(PSK_ID)), "plain", 422),
        ("wrong PSK", sealed(good, psk=bytes(48)), "plain", 422),
        ("changed tag", bytes(changed_first), "plain", 422),
        ("empty non-final chunk 0", sealed(b"", good), "plain", 422),
        ("request at the socket label", sealed(good, channel=True), "plain", 422),
        ("chunk 0 that is not final, sent as final", _as_final(stream[0], prefix_len), "plain", 422),
        # Step 3.
        ("framing indicator 1", sealed(varint(1) + known[1:]), "encapsulated", 400),
        ("framing indicator 3", sealed(varint(3) + good[1:]), "encapsulated", 400),
        ("no date", sealed(dated()), "encapsulated", 400),
        ("two date fields", sealed(dated(date, date)), "encapsulated", 400),
        ("http scheme", sealed(http_scheme + _field_section([("date", date)]) + END), "encapsulated", 400),
        (
            "head of 49,153 bytes",
            sealed(_filled(lambda text: get(("x-fill", text)), MAX_HEAD_LEN + 3)),
            "encapsulated",
            400,
        ),
        ("head in two chunks", sealed(head[:12], head[12:] + END), "encapsulated", 400),
        ("empty field name in the known-length form", sealed(no_name), "encapsulated", 400),
        (
            ":protocol in HTTP",
            sealed(encode_request("GET", AUTHORITY, "/v6/items", [(":protocol", "websocket"), ("date", date)], b"")),
            "encapsulated",
            400,
        ),
        ("uppercase field name", sealed(get(("Accept", "*/*"))), "encapsulated", 400),
        ("space before a value", sealed(get(("accept", " */*"))), "encapsulated", 400),
        ("space after a value", sealed(get(("accept", "*/* "))), "encapsulated", 400),
        (
            "byte 0x80 in a value",
            sealed(get(("accept", "a\x80")).replace(b"\x03a\xc2\x80", b"\x02a\x80")),
            "encapsulated",
            400,
        ),
        ("content-length with a leading zero", bad_length, "encapsulated", 400),
        ("content-length with a leading zero, sent again", bad_length, "encapsulated", 400),
        ("two content-length fields", sealed(post(b"abc", *[("content-length", "3")] * 2)), "encapsulated", 400),
        ("other content coding", other_coding, "encapsulated", 400),
        ("other content coding, sent again", other_coding, "encapsulated", 400),
        ("two content codings", sealed(post(coded, zstd_field, zstd_field)), "encapsulated", 400),
        ("bad head and an old date", sealed(post(body, ("content-encoding", "gzip"), when=old)), "encapsulated", 400),
        *((f"method {name}", sealed(get(method=name)), "encapsulated", 400) for name in ("CONNECT", "TRACE", "get")),
        *((f"field {name}", sealed(get((name, "a"))), "encapsulated", 400) for name in sorted(REFUSED_FIELDS)),
        *(
            (f"authority {name!r}", sealed(get(authority=name)), "encapsulated", 400)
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
            (f"path {name!r}", sealed(get(path=name)), "encapsulated", 400)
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
        ("unreadable date", sealed(dated("yesterday")), "encapsulated", 400),
        # A parser that carries over reads each of these as the time of its entry.
        ("date with day 46", sealed(dated("Fri, 46 Dec 2026 08:00:00 GMT")), "encapsulated", 400),
        ("date of 30 February", sealed(dated("Tue, 30 Feb 2027 08:00:00 GMT")), "encapsulated", 400),
        ("date with hour 24", sealed(dated("Thu, 14 Jan 2027 24:00:00 GMT")), "encapsulated", 400),
        ("date with hour 32", sealed(dated("Thu, 14 Jan 2027 32:00:00 GMT")), "encapsulated", 400),
        ("date with minute 60", sealed(dated("Fri, 15 Jan 2027 07:60:00 GMT")), "encapsulated", 400),
        ("date with second 60", sealed(dated("Fri, 15 Jan 2027 07:59:60 GMT")), "encapsulated", 400),
        ("date with second 60 at 23:59", sealed(dated("Thu, 31 Dec 2026 23:59:60 GMT")), "encapsulated", 400),
        ("date with another day name", sealed(dated("Mon, 15 Jan 2027 08:00:00 GMT")), "encapsulated", 400),
        (
            "rfc850 date with another day name",
            sealed(dated("Thursday, 15-Jan-27 08:00:00 GMT")),
            "encapsulated",
            400,
        ),
        ("date too old", too_old, "encapsulated", 400),
        ("date too old, sent again", too_old, "encapsulated", 400),
        ("date too new", sealed(dated(too_new)), "encapsulated", 400),
        (
            "other authority and an old date",
            sealed(encode_request("GET", "other.example.test", "/", [("date", old)], b"")),
            "encapsulated",
            400,
        ),
        # Steps 5 and 6.
        ("first use", once, "admitted", 200),
        ("replay", once, "encapsulated", 409),
        ("one enc", sealed(good, encap=encap), "admitted", 200),
        ("the same enc with other content", sealed(post(body), encap=encap), "encapsulated", 409),
        ("other authority", other_authority, "encapsulated", 421),
        ("other authority, sent again", other_authority, "encapsulated", 409),
        ("the same authority with port 443", sealed(get(authority=AUTHORITY + ":443")), "admitted", 200),
        ("the same authority with port 00443", sealed(get(authority=AUTHORITY + ":00443")), "admitted", 200),
        ("the same authority in capitals", sealed(get(authority=AUTHORITY.upper())), "admitted", 200),
        ("the same authority with port 0", sealed(get(authority=AUTHORITY + ":0")), "encapsulated", 421),
        ("the same authority with port 8443", sealed(get(authority=AUTHORITY + ":8443")), "encapsulated", 421),
        ("an IPv6 address as authority", sealed(get(authority="[::1]:8443")), "encapsulated", 421),
        # Step 7.
        ("trailers", sealed(head + varint(0) + _field_section([("x-trailer", "1")])), "encapsulated", 400),
        ("content-length that is not the length", sealed(post(b"abc", ("content-length", "5"))), "encapsulated", 400),
        ("content-length of 2^64 + 3", sealed(post(b"abc", ("content-length", str(2**64 + 3)))), "encapsulated", 400),
        ("nonzero padding", sealed(good + b"\x00\x01"), "encapsulated", 400),
        ("message cut in its content", sealed(post(body)[:-10]), "encapsulated", 400),
        ("content with no end", sealed(head + content_chunk(body)), "encapsulated", 400),
        (
            "later chunk of 65,537 bytes",
            sealed(head, content_chunk(bytes(MAX_CHUNK_LEN - 3)), END),
            "encapsulated",
            400,
        ),
        ("later chunk that is not final, sent as final", stream[0] + _as_final(stream[1]), "encapsulated", 400),
        ("later chunk changed", bytes(changed_later), "encapsulated", 400),
        ("later chunk changed, sent again", bytes(changed_later), "encapsulated", 409),
        ("empty later chunk", sealed(head, b"", END), "encapsulated", 400),
        ("no final chunk", _sealed_messages(key, [(head, False)])[0], "encapsulated", 400),
        ("content that is not zstd", sealed(post(body, zstd_field)), "encapsulated", 400),
        ("zstd with no frame", sealed(get(zstd_field)), "encapsulated", 400),
        ("zstd frame that is cut", sealed(post(coded[:-3], zstd_field)), "encapsulated", 400),
        (
            "skippable zstd frame",
            sealed(post(skippable + coded, zstd_field)),
            "encapsulated",
            400,
        ),
        (
            "zstd window of 9 MiB",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x69), zstd_field)),
            "encapsulated",
            400,
        ),
        (
            "zstd window of 9 MiB with a content size",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x69, sized=True), zstd_field)),
            "encapsulated",
            400,
        ),
        ("skippable zstd frame after a good one", sealed(post(coded + skippable, zstd_field)), "encapsulated", 400),
        (
            "zstd window of 9 MiB in a second frame",
            sealed(post(coded + zstd_raw_frame(body, window_descriptor=0x69), zstd_field)),
            "encapsulated",
            400,
        ),
        ("zstd window of 9 MiB in a single segment", sealed(post(zstd_rle_frame(72), zstd_field)), "encapsulated", 400),
        (
            "content-length of the decoded content",
            sealed(post(coded, zstd_field, ("content-length", str(len(body))))),
            "encapsulated",
            400,
        ),
        # Step 8.
        *((f"method {name}", sealed(get(method=name)), "admitted", 200) for name in sorted(METHODS)),
        ("OPTIONS *", sealed(get(method="OPTIONS", path="*")), "admitted", 200),
        ("path with escapes and a query", sealed(get(path="/a%20b/%C3%A9?q=/../%2F%FF")), "admitted", 200),
        ("date at the future limit", sealed(dated(http_date(NOW + FUTURE_S))), "admitted", 200),
        ("date at the past limit", sealed(dated(http_date(NOW - PAST_S + 1))), "admitted", 200),
        ("rfc850 date", sealed(dated(rfc850)), "admitted", 200),
        ("asctime date", sealed(dated(asctime)), "admitted", 200),
        ("field values with a tab and with no byte", sealed(get(("x-tab", "a\tb"), ("x-empty", ""))), "admitted", 200),
        ("lengths in 8 bytes", wide, "admitted", 200),
        ("PSK ID length in two bytes", sealed(good, header=header[:7] + b"\x40" + header[7:]), "admitted", 200),
        ("known-length request", sealed(known), "admitted", 200),
        ("message that ends after its head", sealed(head), "admitted", 200),
        ("message that ends after its content", sealed(head + content_chunk(body) + varint(0)), "admitted", 200),
        ("empty final chunk", sealed(post(body), b""), "admitted", 200),
        ("content-length", sealed(post(b"abc", ("content-length", "3"))), "admitted", 200),
        ("padding", sealed(good + bytes(20)), "admitted", 200),
        (
            "head of 49,152 bytes",
            sealed(_filled(lambda text: get(("x-fill", text)), MAX_HEAD_LEN + 2)),
            "admitted",
            200,
        ),
        ("chunk of 65,536 bytes", sealed(_filled(lambda text: post(text.encode()), MAX_CHUNK_LEN)), "admitted", 200),
        ("coded content-length", sealed(post(coded, zstd_field, ("content-length", str(len(coded))))), "admitted", 200),
        ("content coding in capitals", sealed(post(coded, ("content-encoding", "ZSTD"))), "admitted", 200),
        ("two zstd frames", sealed(post(coded + coded, zstd_field)), "admitted", 200),
        (
            "zstd window of 8 MiB",
            sealed(post(zstd_raw_frame(body, window_descriptor=0x68), zstd_field)),
            "admitted",
            200,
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
    channel_entries: list[tuple[str, bytes, str, int]] = [
        ("socket with a short header", header[:5], "close", 4400),
        ("socket with two chunks in one message", connect + varint(17) + bytes(17), "close", 4400),
        (
            "socket request at the HTTP label",
            _sealed_messages(key, [(request_head("CONNECT", AUTHORITY, "/v6/socket", CONNECT_FIELDS), False)])[0],
            "close",
            4422,
        ),
        ("socket with a final chunk 0", socket(CONNECT_FIELDS, final=True), "encapsulated", 400),
        ("socket with a frame in chunk 0", socket(CONNECT_FIELDS, more=text_frame), "encapsulated", 400),
        ("socket with a whole message in chunk 0", socket(CONNECT_FIELDS, more=END), "encapsulated", 400),
        (
            "socket head in the known-length form",
            _sealed_messages(key, [(known_connect, False)], channel=True)[0],
            "encapsulated",
            400,
        ),
        ("GET with :protocol on a socket", socket(CONNECT_FIELDS, method="GET"), "encapsulated", 400),
        ("socket without :protocol", socket([now_field, version]), "encapsulated", 400),
        ("socket with two :protocol fields", socket([protocol, *CONNECT_FIELDS]), "encapsulated", 400),
        ("socket with :protocol after another field", socket([now_field, protocol, version]), "encapsulated", 400),
        ("socket with another :protocol", socket([(":protocol", "chat"), now_field, version]), "encapsulated", 400),
        (
            "socket with another pseudo-field",
            socket([protocol, (":path", "/"), now_field, version]),
            "encapsulated",
            400,
        ),
        ("socket with no date", socket([protocol, version]), "encapsulated", 400),
        ("socket without sec-websocket-version", socket([protocol, now_field]), "encapsulated", 400),
        ("socket with two sec-websocket-version fields", socket([*CONNECT_FIELDS, version_8]), "encapsulated", 400),
        ("socket with sec-websocket-version 8", socket([protocol, now_field, version_8]), "encapsulated", 400),
        ("socket with version 8 and no date", socket([protocol, version_8]), "encapsulated", 400),
        ("socket with version 8 and an old date", socket([protocol, ("date", old), version_8]), "encapsulated", 400),
        ("socket with an old date", socket([protocol, ("date", old), version]), "encapsulated", 400),
        ("socket with a date too new", socket([protocol, ("date", too_new), version]), "encapsulated", 400),
        ("socket with content-length", socket([*CONNECT_FIELDS, ("content-length", "0")]), "encapsulated", 400),
        ("socket with a content coding", socket([*CONNECT_FIELDS, zstd_field]), "encapsulated", 400),
        ("socket with another authority", elsewhere, "encapsulated", 421),
        ("socket with another authority, sent again", elsewhere, "encapsulated", 409),
        ("socket", connect, "admitted", 200),
        ("socket, sent again", connect, "encapsulated", 409),
    ]
    server = Server({KEY_ID: key}, {PSK_ID: PSK}, authority=AUTHORITY)
    clocks = {
        "date with second 60 at 23:59": 1_798_761_600,  # 1 January
        "date with hour 24": 1_799_971_200,  # 15 January
        "date of 30 February": 1_803_974_400,  # 2 March
    }
    out: list[dict[str, object]] = []
    for use, group in (("http", entries), ("channel", channel_entries)):
        for name, data, result, status in group:
            now = clocks.get(name, NOW)
            got, detail = server.accept(data, now, channel=use == "channel")
            found = detail.status if isinstance(detail, Reply) else 200 if isinstance(detail, Admitted) else detail
            if (got, found) != (result, status):
                raise AssertionError(f"{name}: {got} {found}")
            entry: dict[str, object] = {"name": name, "use": use, "now": now, "encapsulated_request": _hex(data)}
            entry["result"] = result
            if name.startswith("head of"):
                entry["max_header_bytes"] = MAX_HEAD_LEN  # the engine setting that shows the limit of the head
            if isinstance(detail, Admitted):
                entry["request"] = _request_json(detail)
            else:
                entry["close_code" if result == "close" else "status"] = status
            if isinstance(detail, Reply):
                entry["response_nonce"] = _hex(REFUSAL_NONCE)
                entry["encapsulated_response"] = _hex(detail.seal(REFUSAL_NONCE))
                entry["reply"] = {"fields": _fields_json(detail.fields), "content": _hex(detail.content)}
            out.append(entry)
    return out


def _request_json(admitted: Admitted) -> dict[str, object]:
    head = admitted.head
    return {
        "method": head.method,
        "authority": head.authority,
        "path": head.path,
        "fields": _fields_json(head.fields),
        "decoded_content_sha256": hashlib.sha256(admitted.content).hexdigest(),
    }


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
    # name, method, plaintexts of the chunks, whether the client accepts the reply
    entries: list[tuple[str, str, list[bytes], bool]] = [
        ("one chunk", "GET", [whole], True),
        ("three chunks", "GET", [head, content_chunk(body), END], True),
        ("content chunk over two chunks", "GET", [head, content_chunk(body)[:7], content_chunk(body)[7:] + END], True),
        ("known-length form", "GET", [known], True),
        ("informational reply first", "GET", [varint(3) + early + whole[1:]], True),
        ("ends after its status", "GET", [varint(3) + varint(200)], True),
        ("ends after its head", "GET", [head], True),
        ("ends after its content", "GET", [head + content_chunk(body) + varint(0)], True),
        ("informational replies 100 and 199", "GET", [varint(3) + bare + whole[1:]], True),
        ("head of 49,152 bytes", "GET", [full_head(MAX_HEAD_LEN), END], True),
        ("empty final chunk", "GET", [whole, b""], True),
        ("content-length", "GET", reply(200, body, plain, length(len(body))), True),
        ("padding", "GET", [whole + bytes(9)], True),
        ("coded content-length", "GET", reply(200, coded, plain, coding, length(len(coded))), True),
        ("HEAD with content-length", "HEAD", reply(200, b"", plain, length(9)), True),
        ("304 with content-length", "GET", reply(304, b"", length(9)), True),
        ("205 with content-length 0", "GET", reply(205, b"", length(0)), True),
        ("SSE with a parameter and capitals", "GET", reply(200, body, (sse[0], "Text/Event-Stream; a=b")), True),
        # With this type, but not SSE.
        ("event stream with status 201", "GET", reply(201, body, sse), True),
        ("event stream with content-length", "GET", reply(200, body, sse, length(len(body))), True),
        ("event stream for HEAD", "HEAD", reply(200, b"", sse), True),
        ("event stream with status 204", "GET", reply(204, b"", sse), True),
        ("head in two chunks", "GET", [head[:9], head[9:] + END], False),
        ("head of 49,153 bytes", "GET", [full_head(MAX_HEAD_LEN + 1), END], False),
        ("chunk of 65,537 bytes", "GET", [head, content_chunk(bytes(MAX_CHUNK_LEN - 3)), END], False),
        ("content with no end", "GET", [head + content_chunk(body)], False),
        ("chunk 0 with the status only", "GET", [varint(3) + varint(200), whole[3:]], False),
        ("chunk 0 with an informational reply only", "GET", [varint(3) + early, whole[1:]], False),
        ("empty chunk that is not final", "GET", [head, b"", content_chunk(body) + END], False),
        ("trailers", "GET", [head + varint(0) + _field_section([("x-trailer", "1")])], False),
        ("nonzero padding", "GET", [whole + b"\x01"], False),
        ("framing indicator 2", "GET", [encode_request("GET", AUTHORITY, "/", [], b"")], False),
        ("status 99", "GET", reply(99, b"", plain), False),
        ("status 600", "GET", reply(600, b"", plain), False),
        ("refused field", "GET", reply(200, body, ("connection", "close")), False),
        (
            "refused field in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([("te", "a")]) + whole[1:]],
            False,
        ),
        (
            "field name in capitals in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([("Link", "a")]) + whole[1:]],
            False,
        ),
        (
            "content-length in an informational reply",
            "GET",
            [varint(3) + varint(103) + _field_section([length(5)]) + whole[1:]],
            False,
        ),
        ("two content-type fields", "GET", reply(200, body, plain, sse), False),
        ("pseudo-field", "GET", reply(200, body, (":status", "200")), False),
        ("content-length that is not the length", "GET", reply(200, body, length(5)), False),
        ("content-length of the decoded content", "GET", reply(200, coded, coding, length(len(body))), False),
        ("content-length with a leading zero", "GET", reply(200, body, length("019")), False),
        ("other content coding", "GET", reply(200, body, ("content-encoding", "gzip")), False),
        ("zstd frame that is cut", "GET", reply(200, coded[:-3], coding), False),
        ("skippable zstd frame", "GET", reply(200, skippable + coded, coding), False),
        ("skippable zstd frame after a good one", "GET", reply(200, coded + skippable, coding), False),
        ("zstd with no frame", "GET", reply(200, b"", coding), False),
        ("zstd window of 9 MiB", "GET", windowed(), False),
        ("zstd window of 9 MiB with a content size", "GET", windowed(sized=True), False),
        ("zstd window of 9 MiB in a second frame", "GET", reply(200, second_window, coding), False),
        ("HEAD with content", "HEAD", reply(200, body, plain), False),
        ("HEAD with a content coding", "HEAD", reply(200, b"", coding), False),
        ("HEAD with content-length 05", "HEAD", reply(200, b"", length("05")), False),
        ("304 with content", "GET", reply(304, body), False),
        ("304 with a content coding", "GET", reply(304, b"", coding), False),
        ("304 with content-length 05", "GET", reply(304, b"", length("05")), False),
        ("205 with content", "GET", reply(205, body), False),
        ("204 with content", "GET", reply(204, body), False),
        ("204 with content-length", "GET", reply(204, b"", length(0)), False),
        ("204 with a content coding", "GET", reply(204, b"", coding), False),
        ("205 with content-length 1", "GET", reply(205, b"", length(1)), False),
        ("205 with a content coding", "GET", reply(205, b"", coding), False),
        ("204 to HEAD with content-length", "HEAD", reply(204, b"", length(0)), False),
        ("205 to HEAD with content-length 1", "HEAD", reply(205, b"", length(1)), False),
    ]
    out: list[dict[str, object]] = []

    def add(name: str, method: str, chunks: list[bytes], *, accepted: bool, nonce: bytes) -> None:
        keys = ResponseKeys.derive(context, RESPONSE_LABEL, enc, nonce)
        entry: dict[str, object] = {"name": name, "case": case["name"], "method": method}
        entry["encapsulated_response"] = _hex(nonce + b"".join(chunks))
        if name.startswith("head of"):
            entry["max_header_bytes"] = MAX_HEAD_LEN
        try:
            message, content, sse = read_reply(keys, b"".join(chunks), method)
            entry["reply"] = {
                "status": message.status,
                "fields": _fields_json(message.fields),
                "decoded_content": _hex(content),
                "sse": sse,
            }
        except (MalformedError, InvalidTag):
            pass
        entry["result"] = "accepted" if "reply" in entry else "refused"
        if ("reply" in entry) != accepted:
            raise AssertionError(name)
        out.append(entry)

    for name, method, plaintexts, accepted in entries:
        nonce = hashlib.sha256(name.encode()).digest()
        keys = ResponseKeys.derive(context, RESPONSE_LABEL, enc, nonce)
        add(name, method, keys.seal(plaintexts, check=False), accepted=accepted, nonce=nonce)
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
        add(name, "GET", chunks, accepted=False, nonce=nonce)
    return out


def read_socket(server: Server, messages: list[bytes], now: int) -> tuple[str, int | None, int | None]:
    """Read the messages of a client. Return "closed", "cut", or "fault".

    A fault has the number of the bad message, and the code of the Close frame that answers it, if the server has not
    sent its final chunk yet.
    """
    result, admitted = server.accept(messages[0], now, channel=True)
    if not isinstance(admitted, Admitted):
        raise MalformedError(result)
    stream = SocketReader(from_client=True)
    for index, message in enumerate(messages[1:], 1):
        try:
            reader = Reader(message)
            final, sealed = next_chunk(reader)
            if not reader.done():
                raise MalformedError("one outer message holds one chunk")
            stream.read(admitted.context.open(b"final" if final else b"", sealed), final=final)
        except (MalformedError, InvalidTag) as error:
            code = 1007 if isinstance(error, TextError) else 1002
            return "fault", index, None if stream.ended else code
    return "closed" if stream.ended else "cut", None, None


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
    entries: list[tuple[str, list[tuple[bytes, bool]], str, int | None]] = [
        ("text, then close", [(text, False), end], "closed", None),
        ("close only", [end], "closed", None),
        ("close with no code", [(content_chunk(ws_frame(8, b"", one)) + END, True)], "closed", None),
        ("ping and pong", [raw(ws_frame(9, b"a", one)), raw(ws_frame(10, b"a", two)), end], "closed", None),
        (
            "one message in three frames, with a ping inside",
            [
                raw(ws_frame(2, b"a", one, fin=False)),
                raw(ws_frame(0, b"b", two, fin=False)),
                raw(ws_frame(9, b"", one)),
                raw(ws_frame(0, b"c", two)),
                end,
            ],
            "closed",
            None,
        ),
        ("frame with a two-byte length", [raw(ws_frame(2, bytes(300), one)), end], "closed", None),
        ("close with code 1014 and no reason", [closing(b"\x03\xf6")], "closed", None),
        ("close with code 4999 and a UTF-8 reason", [closing(b"\x13\x87" + word)], "closed", None),
        (
            "text cut inside a character, over two frames",
            [raw(ws_frame(1, word[:2], one, fin=False)), raw(ws_frame(0, word[2:], two)), end],
            "closed",
            None,
        ),
        ("binary that is not UTF-8", [raw(ws_frame(2, b"\xff", one)), end], "closed", None),
        ("text, then binary that is not UTF-8", [(text, False), raw(ws_frame(2, b"\xff", one)), end], "closed", None),
        ("close inside a message in fragments", [raw(ws_frame(1, b"a", one, fin=False)), end], "closed", None),
        (
            "close chunk with lengths in 8 bytes",
            [(_wide(len(last_frame)) + last_frame + _wide(0) * 2, True)],
            "closed",
            None,
        ),
        ("no close", [(text, False)], "cut", None),
        ("frame with no mask", [raw(ws_frame(1, b"hello", None)), end], "fault", 1),
        *(
            (f"reserved bit {bit}", [raw(bytes([0x81 | 0x80 >> bit]) + hello[1:]), end], "fault", 1)
            for bit in (1, 2, 3)
        ),
        ("reserved opcode 3", [raw(ws_frame(3, b"hello", one)), end], "fault", 1),
        ("reserved opcode 11", [raw(ws_frame(11, b"hello", one)), end], "fault", 1),
        ("frame length of 5 in two bytes", [raw(in_2_bytes), end], "fault", 1),
        ("frame length of 5 in eight bytes", [raw(in_8_bytes), end], "fault", 1),
        ("ping of 126 bytes", [raw(ws_frame(9, bytes(126), one)), end], "fault", 1),
        ("ping in fragments", [raw(ws_frame(9, b"a", one, fin=False)), end], "fault", 1),
        ("close with one byte", [closing(b"a")], "fault", 1),
        *(
            (f"close with code {code}", [closing(code.to_bytes(2, "big"))], "fault", 1)
            for code in (0, 999, 1004, 1005, 1006, 1015, 2999, 5000)
        ),
        ("close with a reason that is not UTF-8", [closing(b"\x03\xe8\xff")], "fault", 1),
        ("text that is not UTF-8", [raw(ws_frame(1, b"\xff", one)), end], "fault", 1),
        ("fragment that is not UTF-8", [raw(ws_frame(1, b"\xff", one, fin=False)), end], "fault", 1),
        (
            "text that ends inside a character",
            [raw(ws_frame(1, word, one, fin=False)), raw(ws_frame(0, word[:2], two)), end],
            "fault",
            2,
        ),
        ("continuation with no start", [raw(ws_frame(0, b"a", one)), end], "fault", 1),
        ("new message in a message", [raw(ws_frame(1, b"a", one, fin=False)), (text, False), end], "fault", 2),
        ("part of a frame", [(content_chunk(ws_frame(1, b"hello", one)[:-1]), False), end], "fault", 1),
        ("two frames in one content chunk", [raw(ws_frame(1, b"a", one) + ws_frame(1, b"b", two)), end], "fault", 1),
        ("two content chunks in one chunk", [(text + text, False), end], "fault", 1),
        ("no frame", [(varint(0), False), end], "fault", 1),
        ("close in a chunk that is not final", [(close, False), (END, True)], "fault", 1),
        ("final chunk with no close", [(text + END, True)], "fault", 1),
        ("final chunk with trailers", [(close + varint(0) + _field_section([("a", "b")]), True)], "fault", 1),
        ("final chunk with no end of content", [(close, True)], "fault", 1),
        ("final chunk with no trailer section", [(close + varint(0), True)], "fault", 1),
        ("final chunk with padding", [(close + END + b"\x00", True)], "fault", 1),
        ("a message after the close", [end, (text, False)], "fault", 2),
    ]
    out: list[dict[str, object]] = []

    def add(name: str, messages: list[bytes], result: str, fault_at: int | None) -> None:
        server = Server({KEY_ID: key}, {PSK_ID: PSK}, authority=AUTHORITY)
        *got, close_code = read_socket(server, messages, NOW)
        if got != [result, fault_at]:
            raise AssertionError(f"{name}: {got}")
        entry: dict[str, object] = {"name": name, "now": NOW, "messages": [_hex(message) for message in messages]}
        entry["result"] = result
        if fault_at is not None:
            entry["fault_at"] = fault_at
        if close_code is not None:
            entry["inner_close_code"] = close_code
        out.append(entry)

    for name, parts, result, fault_at in entries:
        add(name, _sealed_messages(key, [(head, False), *parts], channel=True), result, fault_at)
    good = _sealed_messages(key, [(head, False), (text, False), (text, False), end], channel=True)
    changed = good[1][:-1] + bytes([good[1][-1] ^ 1])
    add("one bit changes", [good[0], changed, *good[2:]], "fault", 1)
    add("two messages change places", [good[0], good[2], good[1], good[3]], "fault", 1)
    add("two chunks in one message", [good[0], good[1] + good[2], good[3]], "fault", 1)
    first, last = _sealed_messages(key, [(head, False), (close + END, False)], channel=True)
    add("close in a chunk that is not final, sent as final", [first, _as_final(last)], "fault", 1)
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
