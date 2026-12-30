"""The hpke-http/6 vectors, checked with the independent program of tests/ohttp_v6.py and without the engine.

First the published vectors, byte for byte: RFC 9458 appendix A, chunked OHTTP appendix A, RFC 9292 figures 8,
9 and 11, and RFC 9180 appendix A.1.2 (PSK mode). Then the PSK-mode vector of the KEM, from pull request 63 of the
hpke-pq repository (draft-ietf-hpke-pq-05 has no PSK-mode vector). Then the frozen protocol-v6.json and
key-discovery-v4.json, and the same checks on vectors that the program makes now.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, cast

import pytest
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from tests import ohttp_v6 as v6

RFC = json.loads((v6.VECTORS / "ohttp-rfc.json").read_text())
PROTOCOL = json.loads((v6.VECTORS / "protocol-v6.json").read_text())
DISCOVERY = json.loads((v6.VECTORS / "key-discovery-v4.json").read_text())


def _hex(value: str) -> bytes:
    return bytes.fromhex(value)


def _rfc_exchange(name: str) -> tuple[dict[str, Any], v6.Context, bytes]:
    vector = RFC[name]
    config = _hex(vector["key_config"])
    pk_r = config[3:35]
    shared_secret, enc = v6.x25519_encap(pk_r, _hex(vector["sk_e"]))
    assert enc == _hex(vector["pk_e"])
    assert v6.x25519_decap(_hex(vector["sk_r"]), enc) == shared_secret
    header = v6.request_header(config[0], v6.RFC_SUITE, None)
    info = vector["request_label"].encode() + b"\x00" + header
    assert info == _hex(vector["info"])
    return vector, v6.key_schedule(v6.RFC_SUITE, shared_secret, info), header + enc


def test_rfc9458_appendix_a() -> None:
    vector, sender, prefix = _rfc_exchange("rfc9458")
    encapsulated = prefix + sender.seal(b"", _hex(vector["request"]))
    assert encapsulated == _hex(vector["encapsulated_request"])
    nonce = _hex(vector["salt"])[32:]
    keys = v6.ResponseKeys.derive(sender, vector["response_label"].encode(), prefix[7:], nonce)
    assert (keys.secret, keys.prk, keys.key, keys.nonce) == tuple(
        _hex(vector[name]) for name in ("secret", "prk", "key", "nonce")
    )
    sealed = nonce + AESGCM(keys.key).encrypt(keys.nonce, _hex(vector["response"]), b"")
    assert sealed == _hex(vector["encapsulated_response"])


def test_chunked_ohttp_appendix_a() -> None:
    vector, sender, prefix = _rfc_exchange("chunked_ohttp")
    request, at = _hex(vector["request"]), 0
    parts: list[bytes] = []
    for size in vector["request_split"]:
        parts.append(request[at : at + size])
        at += size
    assert prefix + b"".join(v6.seal_chunks(sender, parts)) == _hex(vector["encapsulated_request"])
    nonce = _hex(vector["salt"])[32:]
    keys = v6.ResponseKeys.derive(sender, vector["response_label"].encode(), prefix[7:], nonce)
    assert (keys.secret, keys.prk, keys.key, keys.nonce) == tuple(
        _hex(vector[name]) for name in ("secret", "prk", "key", "nonce")
    )
    assert [keys.chunk_nonce(index).hex() for index in range(3)] == vector["chunk_nonces"]
    response, at = _hex(vector["response"]), 0
    parts = []
    for size in vector["response_split"]:
        parts.append(response[at : at + size])
        at += size
    assert nonce + b"".join(keys.seal(parts)) == _hex(vector["encapsulated_response"])
    assert keys.open(_hex(vector["encapsulated_response"])[16:]) == parts


def test_binary_http_figures() -> None:
    figures = RFC["binary_http"]
    known = v6.decode(_hex(figures["figure_8_known_length_request"]))
    padded = v6.decode(_hex(figures["figure_9_indeterminate_length_request"]))
    assert known == padded
    assert (known.method, known.scheme, known.authority, known.path) == ("GET", "https", "", "/hello.txt")
    assert [name for name, _ in known.fields] == ["user-agent", "host", "accept-language"]
    # The writer sends the same message with no padding: figure 9 without its 10 zero bytes.
    written = v6.encode_request(known.method, known.authority, known.path, known.fields, known.content)
    assert written == _hex(figures["figure_9_indeterminate_length_request"])[:-10]
    response = v6.decode(_hex(figures["figure_11_indeterminate_length_response"]))
    assert [status for status, _ in response.informational] == [102, 103]
    assert response.status == 200
    assert response.content == b"Hello World! My content includes a trailing CRLF.\r\n"
    informational = b"".join(v6.varint(status) + v6._field_section(fields) for status, fields in response.informational)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    written = v6.varint(3) + informational + v6.encode_response(200, response.fields, response.content)[1:]
    assert written == _hex(figures["figure_11_indeterminate_length_response"])
    # RFC 9458, appendix A: known-length messages cut after the control data (RFC 9292, section 3.8).
    request = v6.decode(_hex(RFC["rfc9458"]["request"]))
    assert (request.method, request.scheme, request.authority, request.path, request.fields) == (
        "GET",
        "https",
        "example.com",
        "/",
        [],
    )
    assert (v6.decode(_hex(RFC["rfc9458"]["response"])).status, request.content, request.trailers) == (200, b"", [])


def test_rfc9180_appendix_a12_psk_mode() -> None:
    vector = RFC["rfc9180_psk"]
    shared_secret, enc = v6.x25519_encap(_hex(vector["pkRm"]), _hex(vector["skEm"]))
    assert (enc, shared_secret) == (_hex(vector["enc"]), _hex(vector["shared_secret"]))
    assert v6.x25519_decap(_hex(vector["skRm"]), enc) == shared_secret
    context = v6.key_schedule(
        v6.RFC_SUITE, shared_secret, _hex(vector["info"]), _hex(vector["psk"]), _hex(vector["psk_id"])
    )
    assert (context.key, context.base_nonce, context.exporter_secret) == tuple(
        _hex(vector[name]) for name in ("key", "base_nonce", "exporter_secret")
    )
    for encryption in vector["encryptions"]:
        context.seq = encryption["seq"]
        assert context.seal(_hex(encryption["aad"]), _hex(encryption["pt"])) == _hex(encryption["ct"])
    for export in vector["exports"]:
        assert context.export(_hex(export["exporter_context"]), export["L"]) == _hex(export["exported_value"])


@pytest.mark.parametrize(
    "data",
    [
        "04",  # framing indicator 4
        "0203474554",  # cut inside the control data
        "02034745540568747470730000016100",  # cut inside the field section
        "0203474554056874747073000000000001",  # nonzero padding
        "020347455405687474707300000005616263",  # cut inside the content
    ],
)
def test_binary_http_refuses_broken_messages(data: str) -> None:
    with pytest.raises(v6.MalformedError):
        v6.decode(_hex(data))


def test_hpke_pq_pull_request_63_psk_vector() -> None:
    corpus = json.loads((v6.VECTORS / "mlkem1024-p384.json").read_text())
    vector = next(entry for entry in corpus["hpke"] if entry["mode"] == 1)
    key = v6.HybridKey.from_seed(_hex(vector["skRm"]))
    assert key.public == _hex(vector["pkRm"])
    shared_secret = v6.hybrid_decap(key, _hex(vector["enc"]))
    assert shared_secret == _hex(vector["shared_secret"])
    context = v6.key_schedule(
        v6.SUITE, shared_secret, _hex(vector["info"]), _hex(vector["psk"]), _hex(vector["psk_id"])
    )
    assert (context.key, context.base_nonce, context.exporter_secret) == tuple(
        _hex(vector[name]) for name in ("key", "base_nonce", "exporter_secret")
    )
    for encryption in vector["encryptions"]:
        assert context.seal(_hex(encryption["aad"]), _hex(encryption["pt"])) == _hex(encryption["ct"])
    for export in vector["exports"]:
        exported = context.export(_hex(export["exporter_context"]), export["L"])
        assert exported == _hex(export["exported_value"])


def _check_case(protocol: dict[str, Any], case: dict[str, Any]) -> None:
    """Make each byte of one case again from its inputs, the server seed, and its enc."""
    key = v6.HybridKey.from_seed(_hex(protocol["server_private_seed"]))
    channel = case["use"] == "channel"
    header = v6.request_header(protocol["key_id"], v6.SUITE, _hex(protocol["psk_id"]))
    label = v6.CHANNEL_REQUEST_LABEL if channel else v6.REQUEST_LABEL
    assert _hex(case["header"]) == header
    assert _hex(case["info"]) == label + b"\x00" + header
    enc = _hex(case["enc"])
    shared_secret = v6.hybrid_decap(key, enc)
    assert shared_secret == _hex(case["shared_secret"])
    assert hashlib.sha256(enc).digest() == _hex(case["replay_id"])
    receiver = v6.key_schedule(
        v6.SUITE, shared_secret, _hex(case["info"]), _hex(protocol["psk"]), _hex(protocol["psk_id"])
    )
    assert (receiver.key, receiver.base_nonce, receiver.exporter_secret) == tuple(
        _hex(case[name]) for name in ("key", "base_nonce", "exporter_secret")
    )
    request_plaintexts = [_hex(part) for part in case["request_plaintexts"]]
    body = b"".join(_hex(chunk) for chunk in case["request_chunks"])
    assert body[: len(header) + v6.PUBLIC_KEY_LEN] == header + enc
    assert v6.open_chunks(receiver, body[len(header) + v6.PUBLIC_KEY_LEN :]) == request_plaintexts
    sender = v6.key_schedule(
        v6.SUITE, shared_secret, _hex(case["info"]), _hex(protocol["psk"]), _hex(protocol["psk_id"])
    )
    resealed = b"".join(v6.seal_chunks(sender, request_plaintexts))
    assert header + enc + resealed == body

    response_label = v6.CHANNEL_RESPONSE_LABEL if channel else v6.RESPONSE_LABEL
    nonce = _hex(case["response_nonce"])
    keys = v6.ResponseKeys.derive(receiver, response_label, enc, nonce)
    assert (keys.secret, keys.prk, keys.key, keys.nonce) == tuple(
        _hex(case[name]) for name in ("response_secret", "response_prk", "response_key", "response_base_nonce")
    )
    response_plaintexts = [_hex(part) for part in case["response_plaintexts"]]
    sealed = b"".join(_hex(chunk) for chunk in case["response_chunks"])
    assert nonce + b"".join(keys.seal(response_plaintexts)) == sealed
    assert keys.open(sealed[32:]) == response_plaintexts

    request, response = v6.decode(b"".join(request_plaintexts)), v6.decode(b"".join(response_plaintexts))
    expected = case["request"]
    assert (request.method, request.scheme, request.authority, request.path) == (
        expected["method"],
        "https",
        expected["authority"],
        expected["path"],
    )
    assert request.fields == [tuple(pair) for pair in expected["fields"]]
    v6.check_request_head(request, channel=channel)
    assert (response.status, response.fields) == (
        case["response"]["status"],
        [tuple(pair) for pair in case["response"]["fields"]],
    )
    assert request.trailers == response.trailers == []
    if channel:
        # Each chunk after the head holds one Binary HTTP content chunk, and that holds one RFC 6455 frame.
        assert [v6.Reader(part).vector().hex() for part in request_plaintexts[1:]] == expected["frames"]
        assert [v6.Reader(part).vector().hex() for part in response_plaintexts[1:]] == case["response"]["frames"]
        for frames, from_client in ((expected["frames"], True), (case["response"]["frames"], False)):
            assert v6.ws_unframe(_hex(frames[-1]), from_client=from_client) == (8, True, b"\x03\xe8done")
            stream = v6.SocketReader(from_client=from_client)
            plaintexts = request_plaintexts if from_client else response_plaintexts
            for part in plaintexts[1:]:
                stream.read(part, final=part is plaintexts[-1])
            assert stream.ended
            with pytest.raises(v6.MalformedError, match="mask"):
                v6.ws_unframe(_hex(frames[0]), from_client=not from_client)
        masks = {_hex(frame)[2:6] for frame in expected["frames"]}
        assert len(masks) == len(expected["frames"])  # RFC 6455, section 5.3: a new mask key for each frame
        assert request.content == b"".join(_hex(frame) for frame in expected["frames"])
        return
    assert request.content == _hex(expected["content"])
    if "decoded_content" in expected:
        assert v6.read_content(request) == _hex(expected["decoded_content"])
    message, content, sse = v6.read_reply(keys, sealed[32:], expected["method"])
    assert message == dataclasses.replace(response, fields=v6.app_fields(response.fields))
    assert sse == ("events_sha256" in case["response"])
    if "events_sha256" not in case["response"]:
        assert content == _hex(case["response"]["content"])
        return
    # Each event is one zstd frame. It starts a chunk, and no chunk has bytes of two frames.
    frames, chunks = v6.zstd_frames(response.content), list(response_plaintexts[1:-1])
    if not case["response"]["events_sha256"]:  # no event: one empty frame in the final chunk
        assert (len(frames), chunks, content) == (1, [], b"")
        return
    assert response_plaintexts[-1] == v6.END
    for frame, digest in zip(frames, case["response"]["events_sha256"], strict=True):
        assert hashlib.sha256(v6.zstd_decode(frame)).hexdigest() == digest
        left = v6.content_chunk(frame)
        while left:
            assert left.startswith(chunks[0])
            left = left[len(chunks.pop(0)) :]
    assert not chunks


def _server(protocol: dict[str, Any]) -> v6.Server:
    key = v6.HybridKey.from_seed(_hex(protocol["server_private_seed"]))
    psks = {_hex(protocol["psk_id"]): _hex(protocol["psk"])}
    return v6.Server({protocol["key_id"]: key}, psks, authority=v6.AUTHORITY)


def _check_requests(protocol: dict[str, Any]) -> None:
    server = _server(protocol)
    for entry in protocol["requests"]:
        body, channel, name = _hex(entry["encapsulated_request"]), entry["use"] == "channel", entry["name"]
        result, detail = server.accept(body, entry["now"], channel=channel)
        assert result == entry["result"], name
        if isinstance(detail, v6.Admitted):
            head, expected = detail.head, entry["request"]
            assert (head.method, head.authority, head.path, head.fields) == (
                expected["method"],
                expected["authority"],
                expected["path"],
                [tuple(pair) for pair in expected["fields"]],
            ), name
            assert hashlib.sha256(detail.content).hexdigest() == expected["decoded_content_sha256"], name
        elif isinstance(detail, v6.Reply):
            reply = entry["reply"]
            assert (detail.status, detail.fields, detail.content) == (
                entry["status"],
                [tuple(pair) for pair in reply["fields"]],
                _hex(reply["content"]),
            ), name
            # The reply bytes, with the frozen response nonce.
            assert detail.seal(_hex(entry["response_nonce"])).hex() == entry["encapsulated_response"], name
        else:
            assert detail == entry["status" if result == "plain" else "close_code"], name


def _check_replies(protocol: dict[str, Any]) -> None:
    for entry in protocol["replies"]:
        case = next(case for case in protocol["cases"] if case["name"] == entry["case"])
        context = v6.Context(v6.SUITE, b"", b"", _hex(case["exporter_secret"]))
        sealed = _hex(entry["encapsulated_response"])
        keys = v6.ResponseKeys.derive(context, v6.RESPONSE_LABEL, _hex(case["enc"]), sealed[:32])
        if entry["result"] == "refused":
            with pytest.raises((InvalidTag, v6.MalformedError)):
                v6.read_reply(keys, sealed[32:], entry["method"])
            continue
        message, content, sse = v6.read_reply(keys, sealed[32:], entry["method"])
        expected = entry["reply"]
        assert (message.status, message.fields, content, sse) == (
            expected["status"],
            [tuple(pair) for pair in expected["fields"]],
            _hex(expected["decoded_content"]),
            expected["sse"],
        ), entry["name"]


def _check_socket_streams(protocol: dict[str, Any]) -> None:
    for entry in protocol["socket_streams"]:
        messages = [_hex(message) for message in entry["messages"]]
        got = v6.read_socket(_server(protocol), messages, entry["now"])
        assert got == (entry["result"], entry.get("fault_at"), entry.get("inner_close_code")), entry["name"]


@pytest.mark.parametrize("name", [case["name"] for case in PROTOCOL["cases"]])
def test_each_frozen_case_matches_the_independent_program(name: str) -> None:
    assert PROTOCOL["schema"] == "hpke-http-protocol-vectors/6"
    assert PROTOCOL["protocol"] == v6.PROTOCOL
    assert PROTOCOL["generator"] == "independent-python-cryptography/6"
    key = v6.HybridKey.from_seed(_hex(PROTOCOL["server_private_seed"]))
    assert v6.key_config(PROTOCOL["key_id"], v6.SUITE, key.public) == _hex(PROTOCOL["key_config"])
    _check_case(PROTOCOL, next(case for case in PROTOCOL["cases"] if case["name"] == name))


def test_each_frozen_request_has_its_result() -> None:
    results = {(entry["use"], entry["result"], entry.get("status")) for entry in PROTOCOL["requests"]}
    assert results == {
        ("http", "plain", 400),
        ("http", "plain", 422),
        ("http", "encapsulated", 400),
        ("http", "encapsulated", 409),
        ("http", "encapsulated", 421),
        ("http", "admitted", None),
        ("channel", "close", None),
        ("channel", "encapsulated", 400),
        ("channel", "encapsulated", 409),
        ("channel", "encapsulated", 421),
        ("channel", "admitted", None),
    }
    _check_requests(PROTOCOL)


def test_each_frozen_reply_has_its_result() -> None:
    assert {entry["result"] for entry in PROTOCOL["replies"]} == {"accepted", "refused"}
    _check_replies(PROTOCOL)


def test_each_frozen_socket_stream_has_its_result() -> None:
    results = {(entry["result"], entry.get("inner_close_code")) for entry in PROTOCOL["socket_streams"]}
    # A fault after the final chunk of the server gets no Close frame.
    assert results == {("closed", None), ("cut", None), ("fault", None), ("fault", 1002), ("fault", 1007)}
    _check_socket_streams(PROTOCOL)


def test_the_frozen_key_record_matches_the_independent_program() -> None:
    assert DISCOVERY["schema"] == "hpke-http-key-discovery/4"
    assert DISCOVERY["key_config"] == PROTOCOL["key_config"]
    for name, use_for_s in (("record", DISCOVERY["use_for_s"]), ("long_record", DISCOVERY["long_use_for_s"])):
        record = _hex(DISCOVERY[name])
        assert v6.verify_record(record, DISCOVERY["root_public_key_pem"]) == (
            _hex(DISCOVERY["key_config"]),
            DISCOVERY["expires_at"],
            use_for_s,
        )
    assert v6.pem_body(DISCOVERY["key_record_pem"]) == _hex(DISCOVERY["record"])
    assert v6.pem_body(DISCOVERY["server_public_key_pem"]) == _hex(DISCOVERY["key_config"])
    assert v6.pem_body(DISCOVERY["server_private_key_pem"]) == b"\x00\x51" + _hex(PROTOCOL["server_private_seed"])
    # A changed byte breaks the signature.
    changed = bytearray(_hex(DISCOVERY["record"]))
    changed[40] ^= 1
    with pytest.raises(InvalidSignature):
        v6.verify_record(bytes(changed), DISCOVERY["root_public_key_pem"])


def test_the_program_makes_vectors_that_its_checks_accept() -> None:
    protocol, discovery = v6.make_vectors(DISCOVERY)
    for case in cast("list[dict[str, Any]]", protocol["cases"]):
        _check_case(protocol, case)
    _check_requests(protocol)
    _check_replies(protocol)
    _check_socket_streams(protocol)
    record = _hex(cast("str", discovery["record"]))
    assert v6.verify_record(record, DISCOVERY["root_public_key_pem"])[0] == _hex(cast("str", protocol["key_config"]))


@pytest.mark.parametrize(
    ("text", "unix_s"),
    [
        ("Sun, 06 Nov 1994 08:49:37 GMT", 784111777),
        ("Sunday, 06-Nov-94 08:49:37 GMT", 784111777),
        ("Sun Nov  6 08:49:37 1994", 784111777),
    ],
)
def test_the_three_date_forms_of_rfc9110_give_one_time(text: str, unix_s: int) -> None:
    assert v6.parse_http_date(text, v6.NOW) == unix_s
    assert v6.http_date(unix_s) == "Sun, 06 Nov 1994 08:49:37 GMT"
