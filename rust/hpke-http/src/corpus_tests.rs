//! Known-answer checks against frozen protocol data cross-checked independently.
#![allow(clippy::unwrap_used)]
use serde_json::Value;

use crate::{
    Error, HeaderField, Limits, Method, ReplayRequest, Request, Response, ResponseMode, Server,
    crypto::tests::without_entropy,
    engine::{OpenedWhole, open_whole_at},
};

const CORPUS: &str = include_str!("../tests/vectors/protocol-v4.json");
const KEYS: &str = include_str!("../tests/vectors/key-discovery-v3.json");

pub(crate) fn hex(value: &Value) -> Vec<u8> {
    let text = value.as_str().unwrap();
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

fn text(value: &Value) -> Vec<u8> {
    value.as_str().unwrap().into()
}

fn corpus() -> Value {
    serde_json::from_str(CORPUS).unwrap()
}

/// The corpus and the key files have the same server key.
fn open(corpus: &Value, envelope: &Value, issued_at: &Value) -> (ReplayRequest, OpenedWhole) {
    let keys: Value = serde_json::from_str(KEYS).unwrap();
    let [private, public] = ["server_private_key_pem", "server_public_key_pem"]
        .map(|name| keys[name].as_str().unwrap());
    let server = Server::new(private, public, Limits::default()).unwrap();
    let wire = hex(envelope);
    let start = server.stream_start_length(&wire).unwrap().unwrap();
    let preparsed = server.preparse_stream(&wire[..start]).unwrap();
    assert_eq!(preparsed.credential.psk_id, hex(&corpus["psk_id"]));
    let (psk, now) = (hex(&corpus["psk"]), issued_at.as_u64().unwrap());
    let opened = open_whole_at(&server, &wire, &psk, now).unwrap();
    (opened.replay, opened)
}

fn open_request(corpus: &Value) -> (ReplayRequest, OpenedWhole) {
    open(
        corpus,
        &corpus["request_envelope"],
        &corpus["issued_at_unix_s"],
    )
}

fn headers(message: &Value) -> Vec<HeaderField> {
    let fields = message["headers"].as_array().unwrap();
    fields
        .iter()
        .map(|field| HeaderField {
            name: text(&field[0]),
            value: text(&field[1]),
        })
        .collect()
}

fn status(message: &Value) -> u16 {
    message["status"].as_u64().unwrap().try_into().unwrap()
}

fn response(corpus: &Value) -> Response {
    let response = &corpus["response"];
    Response {
        status: status(response),
        headers: headers(response),
        body: hex(&response["body"]),
    }
}

#[test]
fn rust_server_opens_frozen_request_and_matches_response() {
    let corpus = corpus();
    assert_eq!(corpus["schema"], "hpke-http-protocol-corpus/4");
    assert_eq!(corpus["protocol"], crate::PROTOCOL_ID);
    assert_eq!(corpus["generator"], "independent-python-cryptography/4");

    let (replay, opened) = open_request(&corpus);
    assert_eq!(replay.id[..], hex(&corpus["intermediates"]["replay_id"]));
    let request = &corpus["request"];
    assert_eq!(request["method"], "POST");
    let expected = Request {
        method: Method::Post,
        authority: text(&request["authority"]),
        path: text(&request["path"]),
        headers: headers(request),
        body: hex(&request["body"]),
    };
    assert_eq!(opened.request, expected);

    let expected = response(&corpus);
    let nonce = hex(&corpus["response_nonce"]).try_into().unwrap();
    let (mut sealer, mut wire) = opened
        .response
        .into_sealer_with_nonce(expected.status, expected.headers, &nonce)
        .unwrap();
    assert_eq!(sealer.head_mode(), ResponseMode::Finite);
    wire.extend(sealer.seal_finite_body(&expected.body).unwrap().unwrap());
    wire.extend(sealer.finish().unwrap());
    assert_eq!(wire, hex(&corpus["response_envelope"]));
}

#[test]
fn rust_sse_writer_matches_frozen_records() {
    let corpus = corpus();
    let sse = &corpus["sse_response"];
    let nonce = hex(&corpus["sse_response_nonce"]).try_into().unwrap();
    let (mut sealer, mut wire) = open_request(&corpus)
        .1
        .response
        .into_sealer_with_nonce(status(sse), headers(sse), &nonce)
        .unwrap();
    for block in sse["blocks"].as_array().unwrap() {
        wire.extend(sealer.seal_sse_block(&hex(block)).unwrap());
    }
    wire.extend(sealer.finish().unwrap());
    assert_eq!(wire, hex(&corpus["sse_response_envelope"]));
}

#[test]
fn rust_server_opens_independent_zstd_data_record() {
    let corpus = corpus();
    let compressed = &corpus["compressed_request"];
    let frame = hex(&compressed["zstd_frame"]);
    assert!(frame.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]));
    assert_eq!(
        hex(&compressed["records"][1]["plaintext"]),
        [&[2, 1], &frame[..]].concat()
    );
    let (_, opened) = open(
        &corpus,
        &compressed["envelope"],
        &compressed["issued_at_unix_s"],
    );
    assert_eq!(opened.request.body, vec![b'a'; 4096]);
    assert_eq!(opened.request.path, b"/v4/compressed");
}

#[test]
fn a_failed_random_source_gives_no_reply() {
    let corpus = corpus();
    let (_, opened) = open_request(&corpus);
    let response = response(&corpus);
    let reply = without_entropy(|| opened.response.protect_finite(&response));
    assert_eq!(reply.err(), Some(Error::EntropyUnavailable));
}
