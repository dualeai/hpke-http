//! The client and the server against protocol-v6.json, and against each other.
#![allow(clippy::unwrap_used)]
use std::{collections::HashSet, sync::LazyLock};

use serde_json::Value;
use zeroize::Zeroizing;

use crate::{
    Admitted, Authenticated, Client, Error, HeaderField, Limits, Method, Refusal, RequestHead,
    RequestReader, Response, ResponseHead, ResponsePart, ResponseReader, Server, ServerKey,
    StartReader,
    crypto::{Active, Backend, tests::without_entropy},
    envelope::ReplySecret,
    pem::{self, KeyFileKind},
    public_key_from_private,
    vectors::hex,
};

pub(crate) const NOW: u64 = 1_800_000_000;
/// Sizes of the body parts: single bytes, small parts, and the whole body.
const CUTS: [usize; 3] = [1, 7, usize::MAX];

pub(crate) static VECTORS: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../tests/vectors/protocol-v6.json")).unwrap()
});

pub(crate) fn list<'a>(value: &'a Value, name: &str) -> &'a [Value] {
    value[name].as_array().unwrap()
}

pub(crate) fn text(value: &Value) -> &[u8] {
    value.as_str().unwrap().as_bytes()
}

pub(crate) fn status(value: &Value) -> u16 {
    value["status"].as_u64().unwrap().try_into().unwrap()
}

pub(crate) fn fields(value: &Value) -> Vec<HeaderField> {
    list(value, "fields")
        .iter()
        .map(|field| HeaderField {
            name: text(&field[0]).to_vec(),
            value: text(&field[1]).to_vec(),
        })
        .collect()
}

pub(crate) fn headers(fields: &[(&str, &str)]) -> Vec<HeaderField> {
    fields
        .iter()
        .map(|(name, value)| HeaderField {
            name: (*name).into(),
            value: (*value).into(),
        })
        .collect()
}

/// Bytes that zstd cannot make shorter.
pub(crate) fn noise(size: usize) -> Vec<u8> {
    (0_u32..)
        .flat_map(|number| Active::sha256(&[&number.to_be_bytes()]))
        .take(size)
        .collect()
}

fn limits(entry: &Value) -> Limits {
    let default = Limits::default();
    let max_header_bytes = entry["max_header_bytes"]
        .as_u64()
        .map_or(default.max_header_bytes, |size| size.try_into().unwrap());
    Limits {
        max_header_bytes,
        ..default
    }
}

/// The private key file and the public key file of a seed.
pub(crate) fn key_files(seed: &[u8], key_id: u8) -> (String, String) {
    let private = pem::encode(KeyFileKind::ServerPrivate, &[&[0, 0x51], seed].concat());
    let public = public_key_from_private(&private, key_id).unwrap();
    (private.to_string(), public)
}

/// A client and a server with the key and the PSK of the vectors.
pub(crate) fn pair(limits: Limits) -> (Client, Server) {
    let key_id = u8::try_from(VECTORS["key_id"].as_u64().unwrap()).unwrap();
    let (private, public) = key_files(&hex(&VECTORS["server_private_seed"]), key_id);
    let (psk, psk_id) = (hex(&VECTORS["psk"]), hex(&VECTORS["psk_id"]));
    let key = ServerKey::pinned(&public).unwrap();
    (
        Client::new(key, psk, psk_id, limits).unwrap(),
        Server::new(&private, &public, limits).unwrap(),
    )
}

/// Steps 1 to 4 for a body in parts of `cut` bytes. Gives the bytes after the start too.
fn authenticate<'a>(
    server: &Server,
    body: &'a [u8],
    cut: usize,
    now: u64,
    nonce: [u8; 32],
) -> Result<(Authenticated, &'a [u8]), Refusal> {
    let (mut reader, mut rest) = (StartReader::default(), body);
    let start = loop {
        if rest.is_empty() {
            break reader.finish()?;
        }
        let (mut part, later) = rest.split_at(rest.len().min(cut));
        let start = reader.feed(&mut part)?;
        rest = &rest[rest.len() - later.len() - part.len()..];
        if let Some(start) = start {
            break start;
        }
        assert_eq!(part, b"");
    };
    let psk = (start.psk_id() == hex(&VECTORS["psk_id"])).then(|| hex(&VECTORS["psk"]));
    let source = || Ok((now, Zeroizing::new(nonce)));
    Ok((
        server.authenticate_with(start, psk.as_deref(), source)?,
        rest,
    ))
}

/// Steps 1 to 5, with a replay store that has no entry.
fn admit<'a>(server: &Server, body: &'a [u8], cut: usize) -> (Admitted, &'a [u8]) {
    let (start, rest) = authenticate(server, body, cut, NOW, [7; 32]).unwrap();
    let admitted = start.admit_with(true, || Ok(NOW));
    (admitted.map_err(|refusal| refusal.error).unwrap(), rest)
}

fn read_request(reader: &mut RequestReader, body: &[u8], cut: usize) -> Result<Vec<u8>, Error> {
    let mut clear = Vec::new();
    for mut part in body.chunks(cut) {
        while let Some(part) = reader.feed(&mut part)? {
            clear.extend(part);
        }
        assert_eq!(part, b"");
    }
    while let Some(part) = reader.finish()? {
        clear.extend(part);
    }
    Ok(clear)
}

/// The head of an SSE reply, the clear bytes of an SSE reply, and a finite reply.
type Parts = (Option<ResponseHead>, Vec<u8>, Option<Response>);

fn read_reply(reader: &mut ResponseReader, body: &[u8], cut: usize) -> Result<Parts, Error> {
    let mut parts: Parts = (None, Vec::new(), None);
    let mut take = |part, ended: bool| match part {
        ResponsePart::Head(head) => assert!(parts.0.replace(head).is_none()),
        ResponsePart::Sse(part) => {
            assert!(parts.0.is_some() && !part.is_empty());
            parts.1.extend(part);
        }
        // Not before the end of the body.
        ResponsePart::Finite(response) => assert!(ended && parts.2.replace(response).is_none()),
    };
    for mut input in body.chunks(cut) {
        while let Some(part) = reader.feed(&mut input)? {
            take(part, false);
        }
        assert_eq!(input, b"");
    }
    while let Some(part) = reader.finish()? {
        take(part, true);
    }
    assert_eq!(reader.finish(), Ok(None));
    assert_ne!(parts.0.is_some(), parts.2.is_some());
    Ok(parts)
}

fn read_finite(reader: &mut ResponseReader, body: &[u8], cut: usize) -> Response {
    read_reply(reader, body, cut).unwrap().2.unwrap()
}

/// The status and, if the refusal is a protected reply, its bytes.
type Answer = (u16, Option<Vec<u8>>);

/// Steps 1 to 7. The host does step 6, so here the vector gives its result, and the tests of each host
/// check its rule.
fn serve(
    server: &Server,
    stored: &mut HashSet<[u8; 32]>,
    entry: &Value,
    cut: usize,
) -> Result<(RequestHead, Vec<u8>), Answer> {
    let body = hex(&entry["encapsulated_request"]);
    let now = entry["now"].as_u64().unwrap();
    let nonce = entry
        .get("response_nonce")
        .map_or([0; 32], |nonce| hex(nonce).try_into().unwrap());
    let refused = |refusal: Refusal| (refusal.status, refusal.reply);
    let (start, rest) = authenticate(server, &body, cut, now, nonce).map_err(refused)?;
    let accepted = stored.insert(start.replay_id);
    let Admitted {
        head,
        mut reader,
        right,
    } = start.admit_with(accepted, || Ok(now)).map_err(refused)?;
    let refuse = |status| {
        let reply = right.protect(status, &[], b"").map_err(Error::from);
        (status, Some(reply.unwrap()))
    };
    if entry["status"] == 421 {
        return Err(refuse(421));
    }
    match read_request(&mut reader, rest, cut) {
        Ok(content) => Ok((head, content)),
        Err(_) => Err(refuse(400)),
    }
}

#[test]
fn the_server_gives_each_frozen_request_its_result() {
    for cut in CUTS {
        let mut stored = HashSet::new();
        for entry in list(&VECTORS, "requests") {
            if entry["use"] != "http" {
                continue;
            }
            let name = &entry["name"];
            let (_, server) = pair(limits(entry));
            let result = match serve(&server, &mut stored, entry, cut) {
                Ok((head, content)) => {
                    let expected = &entry["request"];
                    assert_eq!(head.method.as_bytes(), text(&expected["method"]), "{name}");
                    assert_eq!(head.authority, text(&expected["authority"]), "{name}");
                    assert_eq!(head.path, text(&expected["path"]), "{name}");
                    assert_eq!(head.headers, fields(expected), "{name}");
                    let digest = hex(&expected["decoded_content_sha256"]);
                    assert_eq!(Active::sha256(&[&content])[..], digest, "{name}");
                    "admitted"
                }
                Err((code, reply)) => {
                    assert_eq!(code, status(entry), "{name} {cut}");
                    if let Some(reply) = &reply {
                        assert_eq!(*reply, hex(&entry["encapsulated_response"]), "{name}");
                    }
                    if reply.is_some() {
                        "encapsulated"
                    } else {
                        "plain"
                    }
                }
            };
            assert_eq!(result, entry["result"], "{name} {cut}");
        }
    }
}

fn reply_reader(case: &Value, method: &[u8], limits: Limits) -> ResponseReader {
    let secret = ReplySecret {
        secret: Zeroizing::new(hex(&case["response_secret"]).try_into().unwrap()),
        enc: hex(&case["enc"]),
    };
    ResponseReader::new(secret, Method::from_bytes(method).unwrap(), limits)
}

#[test]
fn the_client_gives_each_frozen_reply_its_result() {
    for entry in list(&VECTORS, "replies") {
        let (name, body) = (&entry["name"], hex(&entry["encapsulated_response"]));
        let mut cases = list(&VECTORS, "cases").iter();
        let case = cases.find(|case| case["name"] == entry["case"]).unwrap();
        for cut in CUTS {
            let mut reader = reply_reader(case, text(&entry["method"]), limits(entry));
            let result = read_reply(&mut reader, &body, cut);
            if entry["result"] == "refused" {
                assert!(result.is_err(), "{name} {cut}");
                assert!(reader.finish().is_err(), "{name} {cut}");
                continue;
            }
            let (head, mut clear, finite) = result.unwrap();
            let expected = &entry["reply"];
            assert_eq!(expected["sse"], head.is_some(), "{name}");
            let head = finite.map_or_else(
                || head.unwrap(),
                |response| {
                    clear = response.body;
                    ResponseHead {
                        status: response.status,
                        headers: response.headers,
                    }
                },
            );
            assert_eq!(head.status, status(expected), "{name}");
            assert_eq!(head.headers, fields(expected), "{name}");
            assert_eq!(clear, hex(&expected["decoded_content"]), "{name}");
        }
    }
}

#[test]
fn both_sides_read_the_frozen_exchanges() {
    let joined =
        |case: &Value, name: &str| -> Vec<u8> { list(case, name).iter().flat_map(hex).collect() };
    for case in list(&VECTORS, "cases") {
        if case["use"] != "http" {
            continue;
        }
        let (_, server) = pair(Limits::default());
        let body = joined(case, "request_chunks");
        for cut in CUTS {
            let nonce = hex(&case["response_nonce"]).try_into().unwrap();
            let (start, rest) = authenticate(&server, &body, cut, NOW, nonce).unwrap();
            assert_eq!(start.replay_id[..], hex(&case["replay_id"]));
            assert_eq!(start.retain_until, NOW + 330);
            let Ok(mut request) = start.admit_with(true, || Ok(NOW + 329)) else {
                unreachable!()
            };
            let expected = &case["request"];
            let content = read_request(&mut request.reader, rest, cut).unwrap();
            let decoded = expected.get("decoded_content");
            assert_eq!(content, hex(decoded.unwrap_or(&expected["content"])));

            let mut reader = reply_reader(case, text(&expected["method"]), Limits::default());
            let reply = joined(case, "response_chunks");
            let (head, clear, finite) = read_reply(&mut reader, &reply, cut).unwrap();
            let expected = &case["response"];
            if let Some(response) = finite {
                assert_eq!(response.status, status(expected));
                assert_eq!(response.headers, fields(expected));
                assert_eq!(response.body, hex(&expected["content"]));
                // The library writes the same bytes: this body is too small for zstd.
                let fields = fields(expected);
                let written = request
                    .right
                    .protect(response.status, &fields, &response.body);
                assert_eq!(written.map_err(Error::from), Ok(reply));
            } else {
                let mut left = &clear[..];
                for digest in list(expected, "events_sha256") {
                    let end = left.windows(2).position(|pair| pair == b"\n\n").unwrap() + 2;
                    assert_eq!(Active::sha256(&[&left[..end]])[..], hex(digest));
                    left = &left[end..];
                }
                assert_eq!(left, b"");
                assert_eq!(head.unwrap().status, 200);
            }
        }
    }
}

fn head(method: Method, fields: &[(&str, &str)]) -> RequestHead {
    RequestHead {
        method,
        authority: b"api.example.test".to_vec(),
        path: b"/items?a=1".to_vec(),
        headers: headers(fields),
    }
}

/// The fields that the app gets: the date of the library is in front.
fn with_date(fields: &[(&str, &str)]) -> Vec<HeaderField> {
    let date = [("date", "Fri, 15 Jan 2027 08:00:00 GMT")];
    headers(&[&date, fields].concat())
}

#[test]
fn whole_calls_round_trip() {
    let (client, server) = pair(Limits::default());
    let bodies = [
        Vec::new(),
        b"hello".to_vec(),
        vec![b'a'; 63],
        vec![b'a'; 64],
        noise(64),
        vec![b'a'; 1 << 20],
        noise((1 << 20) + 1),
    ];
    for body in bodies {
        let size = body.len().to_string();
        let sent = [
            ("x-a", "1"),
            ("content-length", size.as_str()),
            ("x-a", "2"),
        ];
        let request = head(Method::Post, &sent);
        let (wire, mut reader) = client.protect_at(&request, &body, NOW).unwrap();
        let (mut opened, rest) = admit(&server, &wire, 1000);
        let clear = read_request(&mut opened.reader, rest, 1000);
        assert_eq!(clear.as_ref(), Ok(&body));
        // With zstd the content-length would count other bytes than the app gets.
        let coded = body.len() >= 64 && body[0] == b'a';
        let got: &[_] = if coded { &[sent[0], sent[2]] } else { &sent };
        assert_eq!(opened.head.headers, with_date(got));
        assert_eq!(opened.head.path, request.path);

        let fields = headers(&sent);
        let reply = opened.right.protect(201, &fields, &body);
        let reply = reply.map_err(Error::from).unwrap();
        // The head has less than 1000 bytes.
        assert_eq!(reply.len() < body.len(), coded && body.len() > 1000);
        let response = read_finite(&mut reader, &reply, 1000);
        assert_eq!(response.status, 201);
        assert_eq!(response.headers, headers(got));
        assert_eq!(response.body, body);
    }
}

#[test]
fn replies_with_no_content_round_trip() {
    let (client, server) = pair(Limits::default());
    for (method, status, fields, valid) in [
        (Method::Head, 200, &[("content-length", "1234")][..], true),
        (
            Method::Head,
            200,
            &[("content-type", "text/event-stream")],
            true,
        ),
        (Method::Get, 304, &[("content-length", "1234")], true),
        (Method::Get, 204, &[], true),
        (Method::Get, 204, &[("content-length", "0")], false),
        (Method::Get, 205, &[("content-length", "0")], true),
        (Method::Get, 205, &[("content-length", "1")], false),
        (Method::Get, 199, &[], false),
        (Method::Get, 600, &[], false),
        (Method::Get, 200, &[("content-encoding", "zstd")], false),
        (Method::Get, 200, &[("content-encoding", "br")], false),
        (Method::Get, 200, &[("content-length", "00")], false),
        (
            Method::Get,
            200,
            &[("content-type", "a/b"), ("content-type", "a/b")],
            false,
        ),
        (Method::Get, 200, &[("Upper", "")], false),
    ] {
        let (wire, mut reader) = client.protect_at(&head(method, &[]), b"", NOW).unwrap();
        let (opened, _) = admit(&server, &wire, usize::MAX);
        let fields = headers(fields);
        let right = match opened.right.protect(status, &fields, b"") {
            Ok(reply) => {
                assert!(valid, "{status} {fields:?}");
                let response = read_finite(&mut reader, &reply, usize::MAX);
                assert_eq!((response.status, response.headers), (status, fields));
                continue;
            }
            Err((error, right)) => {
                assert!(!valid && error == Error::InvalidConfiguration, "{status}");
                right
            }
        };
        // The host can still send another reply.
        let reply = right.protect(500, &[], b"").map_err(Error::from);
        assert_eq!(read_finite(&mut reader, &reply.unwrap(), 1).status, 500);
    }
    // Content in a reply that has none.
    for (method, status) in [(Method::Head, 200), (Method::Get, 204), (Method::Get, 304)] {
        let (wire, _) = client.protect_at(&head(method, &[]), b"", NOW).unwrap();
        let (opened, _) = admit(&server, &wire, usize::MAX);
        assert!(opened.right.protect(status, &[], b"a").is_err());
    }
}

#[test]
fn an_upload_goes_out_part_by_part() {
    let (client, server) = pair(Limits::default());
    let parts = [
        noise(200_000),
        b"a".to_vec(),
        Vec::new(),
        vec![b'b'; 70_000],
    ];
    let all = parts.concat();
    for length in [None, Some(all.len())] {
        let length = length.map(|length| length.to_string());
        let fields: Vec<_> = length
            .iter()
            .map(|value| ("content-length", value.as_str()))
            .collect();
        let upload = client.begin_at(&head(Method::Put, &fields), NOW).unwrap();
        let (mut writer, mut reply_reader, first) = upload;
        // The first bytes hold the whole head, so the server can refuse the request now.
        let (mut opened, rest) = admit(&server, &first, 1);
        assert_eq!(rest, b"");
        assert_eq!(opened.head.headers, with_date(&[]));
        for part in &parts {
            // The server can read each part at once.
            let (mut wire, mut clear) = (&writer.push(part).unwrap()[..], Vec::new());
            while let Some(part) = opened.reader.feed(&mut wire).unwrap() {
                clear.extend(part);
            }
            assert_eq!(clear, *part);
        }
        // A reply can come before the end of the upload.
        let reply = opened.right.protect(200, &[], b"early");
        let reply = reply.map_err(Error::from).unwrap();
        assert_eq!(read_finite(&mut reply_reader, &reply, 5).body, b"early");
        let mut wire = &writer.finish().unwrap()[..];
        assert_eq!(opened.reader.feed(&mut wire), Ok(None));
        assert_eq!(opened.reader.finish(), Ok(None));
        assert_eq!(opened.reader.finish(), Ok(None));
    }
    // An upload with no content, and the sizes at which zstd starts.
    let text = [b'a'; 64];
    for (fields, body, got) in [
        (&[][..], &b""[..], &[][..]),
        (
            &[("content-length", "63")],
            &text[..63],
            &[("content-length", "63")],
        ),
        (&[("content-length", "64")], &text, &[]),
    ] {
        let upload = client.begin_at(&head(Method::Post, fields), NOW).unwrap();
        let (mut writer, _, mut wire) = upload;
        wire.extend(writer.push(body).unwrap());
        wire.extend(writer.finish().unwrap());
        for cut in CUTS {
            let (mut opened, rest) = admit(&server, &wire, cut);
            assert_eq!(read_request(&mut opened.reader, rest, cut).unwrap(), body);
            assert_eq!(opened.head.headers, with_date(got));
        }
    }
}

#[test]
fn an_upload_has_the_size_that_it_names() {
    let limits = Limits {
        max_request_bytes: 100,
        ..Limits::default()
    };
    let (client, server) = pair(limits);
    let begin = |fields: &[(&str, &str)]| client.begin_at(&head(Method::Post, fields), NOW);
    let too_long = begin(&[("content-length", "101")]).err();
    assert_eq!(too_long, Some(Error::LimitExceeded));
    // A body that the client holds whole has both limits.
    for (max_body_len, max_request_bytes) in [(100, 1000), (1000, 100)] {
        let (client, _) = pair(Limits {
            max_body_len,
            max_request_bytes,
            ..Limits::default()
        });
        for (size, valid) in [(100, true), (101, false)] {
            let result = client.protect_at(&head(Method::Post, &[]), &vec![0; size], NOW);
            let expected = (!valid).then_some(Error::LimitExceeded);
            assert_eq!(result.err(), expected);
        }
    }
    for (length, max) in [(None, 100), (Some("100"), 100), (Some("63"), 63)] {
        let fields: Vec<_> = length
            .map(|value| ("content-length", value))
            .into_iter()
            .collect();
        let (mut writer, _, _) = begin(&fields).unwrap();
        writer.push(&vec![0; max]).unwrap();
        assert_eq!(writer.push(&[0]).err(), Some(Error::LimitExceeded));
        // After an error the writer is closed, so no half upload looks whole.
        assert_eq!(writer.push(&[]).err(), Some(Error::InvalidConfiguration));
        assert_eq!(writer.finish().err(), Some(Error::InvalidConfiguration));
        let (mut writer, _, _) = begin(&fields).unwrap();
        writer.push(&vec![0; max - 1]).unwrap();
        assert_eq!(writer.finish().is_ok(), length.is_none());
    }
    // The limit of the server counts the clear bytes.
    let (client, _) = pair(Limits::default());
    for (size, result) in [(100, Ok(vec![b'a'; 100])), (101, Err(Error::LimitExceeded))] {
        let request = head(Method::Post, &[]);
        let (wire, _) = client.protect_at(&request, &vec![b'a'; size], NOW).unwrap();
        let (mut opened, rest) = admit(&server, &wire, 7);
        let read = read_request(&mut opened.reader, rest, 7);
        assert_eq!(read, result);
        assert_eq!(opened.reader.finish().is_ok(), result.is_ok());
    }
}

#[test]
fn a_server_applies_its_own_target_limit() {
    let (client, _) = pair(Limits::default());
    let request = head(Method::Get, &[]);
    let (wire, _) = client.protect_at(&request, b"", NOW).unwrap();
    let length = request.authority.len() + request.path.len();
    for (max_target_len, expected) in [
        (length, None),
        (length - 1, Some((400, Error::LimitExceeded))),
    ] {
        let (_, server) = pair(Limits {
            max_target_len,
            ..Limits::default()
        });
        let refusal = authenticate(&server, &wire, 7, NOW, [0; 32]).err();
        assert_eq!(refusal.map(|it| (it.status, it.error)), expected);
    }
}

#[test]
fn a_host_can_read_the_whole_body() {
    let limits = |max_body_len| Limits {
        max_body_len,
        ..Limits::default()
    };
    let body = [noise(150_000), vec![b'a'; 150_000]].concat();
    let (client, _) = pair(Limits::default());
    let request = head(Method::Post, &[]);
    let (wire, _) = client.protect_at(&request, &body, NOW).unwrap();
    for (max, result) in [
        (body.len(), Ok(&body)),
        (body.len() - 1, Err(Error::LimitExceeded)),
        (0, Err(Error::LimitExceeded)),
    ] {
        let (_, server) = pair(limits(max));
        let (opened, rest) = admit(&server, &wire, usize::MAX);
        assert_eq!(
            opened
                .reader
                .read_to_end(rest)
                .as_ref()
                .map_err(|error| *error),
            result
        );
        let (opened, rest) = admit(&server, &wire, usize::MAX);
        assert!(opened.reader.read_to_end(&rest[..rest.len() - 1]).is_err());
    }
}

#[test]
fn events_go_out_one_by_one() {
    let (client, server) = pair(Limits::default());
    let long = [
        b"data: ",
        &noise(100_000).escape_ascii().to_string().into_bytes()[..],
        b"\n\n",
    ]
    .concat();
    let events = [
        b"data: a\n\n".to_vec(),
        long,
        b"\n".to_vec(),
        b": b\n\n".to_vec(),
    ];
    let fields = headers(&[
        ("content-type", "text/event-stream; charset=utf-8"),
        ("x-a", "b"),
    ]);
    for count in 0..=events.len() {
        let request = head(Method::Get, &[]);
        for cut in CUTS {
            let (wire, mut reader) = client.protect_at(&request, b"", NOW).unwrap();
            let (opened, _) = admit(&server, &wire, usize::MAX);
            let begun = opened.right.begin(200, &fields).map_err(Error::from);
            let (mut writer, first) = begun.unwrap();
            let head = reader.feed(&mut &first[..]).unwrap();
            let expected = ResponseHead {
                status: 200,
                headers: fields.clone(),
            };
            assert_eq!(head, Some(ResponsePart::Head(expected)));
            for event in &events[..count] {
                // The client can read each event at once.
                let (wire, mut clear) = (writer.seal_event(event).unwrap(), Vec::new());
                for mut input in wire.chunks(cut) {
                    while let Some(part) = reader.feed(&mut input).unwrap() {
                        let ResponsePart::Sse(part) = part else {
                            unreachable!()
                        };
                        clear.extend(part);
                    }
                }
                assert!(clear == *event);
            }
            let end = writer.finish().unwrap();
            // After an event, the last chunk has only its length, the end of the message, and the tag.
            assert_eq!(end.len() == 1 + 2 + 16, count > 0);
            // A stream with no end is an error.
            assert_eq!(reader.feed(&mut &end[..]), Ok(None));
            assert_eq!(reader.finish(), Ok(None));
            assert_eq!(reader.finish(), Ok(None));
            assert_eq!(reader.feed(&mut &b"a"[..]), Err(Error::MalformedEnvelope));
        }
    }
}

/// The limit of the client counts the clear bytes of a finite reply, and not those of an event stream.
#[test]
fn the_client_limits_a_finite_reply() {
    let limits = Limits {
        max_body_len: 100,
        ..Limits::default()
    };
    let (client, _) = pair(limits);
    let (_, server) = pair(Limits::default());
    let call = || {
        let request = head(Method::Get, &[]);
        let (wire, reader) = client.protect_at(&request, b"", NOW).unwrap();
        (admit(&server, &wire, usize::MAX).0.right, reader)
    };
    for (size, valid) in [(100, true), (101, false)] {
        for body in [vec![b'a'; size], noise(size)] {
            let (right, mut reader) = call();
            let reply = right.protect(200, &[], &body).map_err(Error::from).unwrap();
            let result = read_reply(&mut reader, &reply, 7).map(|parts| parts.2.unwrap().body);
            assert_eq!(result, valid.then_some(body).ok_or(Error::LimitExceeded));
        }
    }
    let (right, mut reader) = call();
    let sse = headers(&[("content-type", "text/event-stream")]);
    let (mut writer, mut wire) = right.begin(200, &sse).map_err(Error::from).unwrap();
    for _ in 0..20 {
        wire.extend(writer.seal_event(b"data: a\n\n").unwrap());
    }
    wire.extend(writer.finish().unwrap());
    let (_, clear, _) = read_reply(&mut reader, &wire, 7).unwrap();
    assert_eq!(clear, b"data: a\n\n".repeat(20));
}

#[test]
fn an_event_stream_has_its_own_writer() {
    let limits = Limits {
        max_body_len: 10,
        ..Limits::default()
    };
    let (client, server) = pair(limits);
    let right = || {
        let (wire, reader) = client
            .protect_at(&head(Method::Get, &[]), b"", NOW)
            .unwrap();
        (admit(&server, &wire, usize::MAX).0.right, reader)
    };
    let sse = headers(&[("content-type", "text/event-stream")]);
    let Err((Error::InvalidConfiguration, _)) = right().0.protect(200, &sse, b"\n") else {
        unreachable!()
    };
    for (status, fields) in [
        (201, sse.clone()),
        (200, Vec::new()),
        (
            200,
            headers(&[
                ("content-type", "text/event-stream"),
                ("content-length", "1"),
            ]),
        ),
    ] {
        // This is a finite reply, so the other writer takes it.
        let Err((Error::InvalidConfiguration, right)) = right().0.begin(status, &fields) else {
            unreachable!()
        };
        assert!(right.protect(status, &fields, b"\n").is_ok());
    }
    // A bad event closes the writer, so the client sees a cut stream.
    for (event, error) in [
        (&b"data: aaa\n\n"[..], Error::LimitExceeded),
        (b"data: a", Error::MalformedEnvelope),
    ] {
        let (right, mut reader) = right();
        let begun = right.begin(200, &sse).map_err(Error::from);
        let (mut writer, first) = begun.unwrap();
        let good = writer.seal_event(b"data: a\n\n").unwrap();
        assert_eq!(writer.seal_event(event), Err(error));
        assert_eq!(writer.seal_event(b"\n"), Err(Error::InvalidConfiguration));
        assert_eq!(writer.finish(), Err(Error::InvalidConfiguration));
        let (mut wire, mut parts) = (&[first, good].concat()[..], 0);
        while reader.feed(&mut wire).unwrap().is_some() {
            parts += 1;
        }
        assert_eq!(parts, 2);
        assert_eq!(reader.finish(), Err(Error::MalformedEnvelope));
    }
    let Err((Error::LimitExceeded, right)) = right().0.protect(200, &[], &[0; 11]) else {
        unreachable!()
    };
    assert!(right.protect(200, &[], &[0; 10]).is_ok());
}

#[test]
fn a_client_checks_its_settings_and_its_target() {
    let (_, public) = key_files(&[1; 32], 7);
    for (psk, psk_id, valid) in [
        (&[1; 32][..], &b"a"[..], true),
        (&[1; 31], b"a", false),
        (&[1; 32], b"", false),
        (&[1; 32], &[2; 255], true),
        (&[1; 32], &[2; 256], false),
        (&[1; 32], &[1; 32], false),
    ] {
        let expected = (!valid).then_some(Error::InvalidConfiguration);
        let checked = crate::client::check_client(psk, psk_id, Limits::default());
        assert_eq!(checked.err(), expected);
        let key = ServerKey::pinned(&public).unwrap();
        let client = Client::new(key, psk.to_vec(), psk_id.to_vec(), Limits::default());
        assert_eq!(client.err(), expected);
    }
    let (client, _) = pair(Limits::default());
    let mut request = head(Method::Get, &[]);
    request.path = b"items".to_vec();
    for result in [
        client.protect_at(&request, b"", NOW).err(),
        client.begin_at(&request, NOW).err(),
    ] {
        assert_eq!(result, Some(Error::InvalidConfiguration));
    }
}

#[test]
fn the_fields_of_the_library_count_in_the_limits() {
    let app = [("x-a", "b")];
    // `date` with its 29 bytes, x-a, and content-encoding: zstd.
    for (max_header_count, max_header_bytes, small, large) in [
        (3, 33 + 4 + 20, true, true),
        (3, 33 + 4 + 19, true, false),
        (2, 33 + 4, true, false),
        (2, 33 + 3, false, false),
        (1, 33 + 4, false, false),
    ] {
        let limits = Limits {
            max_header_bytes,
            max_header_count,
            ..Limits::default()
        };
        let (client, _) = pair(limits);
        for (body, valid) in [(&b"a"[..], small), (&[b'a'; 100], large)] {
            let result = client.protect_at(&head(Method::Post, &app), body, NOW);
            let expected = (!valid).then_some(Error::LimitExceeded);
            assert_eq!(result.err(), expected);
        }
        let result = client.begin_at(&head(Method::Post, &app), NOW);
        assert_eq!(result.is_ok(), large);
    }
    // The library writes these fields itself.
    let (client, _) = pair(Limits::default());
    for field in [
        ("date", ""),
        ("content-encoding", "identity"),
        ("content-length", "01"),
    ] {
        for result in [
            client
                .protect_at(&head(Method::Post, &[field]), b"a", NOW)
                .err(),
            client.begin_at(&head(Method::Post, &[field]), NOW).err(),
        ] {
            assert_eq!(result, Some(Error::InvalidConfiguration), "{field:?}");
        }
    }
    let request = head(Method::Post, &[("content-length", "2")]);
    let result = client.protect_at(&request, b"a", NOW).err();
    assert_eq!(result, Some(Error::InvalidConfiguration));
    let end = 253_402_300_800;
    let result = client.protect_at(&head(Method::Get, &[]), b"", end).err();
    assert_eq!(result, Some(Error::ClockUnavailable));
}

/// A fault of the server itself before chunk 0 opens gives a plain 503. After it, the reply is protected.
#[test]
fn a_server_fault_is_not_the_fault_of_the_client() {
    let (client, server) = pair(Limits::default());
    let (wire, mut reader) = client
        .protect_at(&head(Method::Get, &[]), b"", NOW)
        .unwrap();
    let start = |wire: &[u8]| {
        let mut start = StartReader::default();
        assert!(start.feed(&mut &wire[..]).unwrap().is_none());
        start.finish().unwrap()
    };
    let plain = |result: Result<Authenticated, Refusal>| {
        let refusal = result.err().unwrap();
        assert_eq!(refusal.reply, None);
        (refusal.status, refusal.error)
    };
    let (psk, psk_id) = (hex(&VECTORS["psk"]), hex(&VECTORS["psk_id"]));
    for bad in [&psk[..31], &psk_id] {
        let result = server.authenticate(start(&wire), Some(bad));
        assert_eq!(plain(result), (503, Error::InvalidCredential));
    }
    let result =
        server.authenticate_with(start(&wire), Some(&psk), || Err(Error::ClockUnavailable));
    assert_eq!(plain(result), (503, Error::ClockUnavailable));
    let result = without_entropy(|| server.authenticate(start(&wire), Some(&psk)));
    assert_eq!(plain(result), (503, Error::EntropyUnavailable));
    // The platform clock is not in 2027, or the test is late: each answer but 503 is good here.
    let result = server.authenticate(start(&wire), Some(&psk));
    assert!(result.err().is_none_or(|refusal| refusal.status == 400));
    // An ID that the host does not know, and a wrong PSK, give the same status.
    for (psk, error) in [
        (None, Error::AuthenticationFailed),
        // The shortest PSK that is not a fault of the server.
        (Some(&[1; 32][..]), Error::AuthenticationFailed),
    ] {
        let result = server.authenticate(start(&wire), psk);
        assert_eq!(plain(result), (422, error));
    }

    let authenticated = || authenticate(&server, &wire, 1, NOW, [9; 32]).unwrap().0;
    for (accepted, clock, status, error) in [
        (false, Ok(NOW), 409, Error::ReplayRejected),
        (true, Ok(NOW + 330), 409, Error::InvalidRequestTime),
        (
            true,
            Err(Error::ClockUnavailable),
            503,
            Error::ClockUnavailable,
        ),
    ] {
        let refusal = authenticated()
            .admit_with(accepted, || clock)
            .err()
            .unwrap();
        assert_eq!((refusal.status, refusal.error), (status, error));
        // Each refusal has the same nonce here, so one reader per reply: make the call again.
        let (wire, mut reader) = client
            .protect_at(&head(Method::Get, &[]), b"", NOW)
            .unwrap();
        let (again, _) = authenticate(&server, &wire, 1, NOW, [9; 32]).unwrap();
        let refusal = again.admit_with(accepted, || clock).err().unwrap();
        let response = read_finite(&mut reader, &refusal.reply.unwrap(), usize::MAX);
        assert_eq!(response.status, status);
        assert!(response.headers.is_empty() && response.body.is_empty());
    }
    // The clock of the platform: the request is good, or the test runs after its date.
    let result = authenticated().admit(true);
    assert!(result.err().is_none_or(|refusal| refusal.status == 409));
    // The store failed: the host refuses the request itself.
    let refused = authenticated().refuse(299);
    assert_eq!(refused, Err(Error::InvalidConfiguration));
    let reply = authenticated().refuse(503).unwrap();
    assert_eq!(read_finite(&mut reader, &reply, 1).status, 503);
}

#[test]
fn two_server_keys_work_at_the_same_time() {
    let (client, _) = pair(Limits::default());
    let seed = hex(&VECTORS["server_private_seed"]);
    let (wire, _) = client
        .protect_at(&head(Method::Get, &[]), b"", NOW)
        .unwrap();
    let server = |first: (String, String), accepted: &[(String, String)]| {
        Server::with_accepted_keys(&first.0, &first.1, accepted, Limits::default())
    };
    let key = |id, seed: &[u8]| key_files(seed, id);
    for (first, accepted, valid) in [
        (key(8, &[1; 32]), vec![key(7, &seed)], true),
        (key(7, &seed), vec![key(8, &[1; 32])], true),
        (key(8, &seed), vec![], false),
        (key(7, &[1; 32]), vec![], false),
    ] {
        let server = server(first, &accepted).unwrap();
        let result = authenticate(&server, &wire, usize::MAX, NOW, [0; 32]);
        assert_eq!(result.is_ok(), valid);
        assert!(
            result
                .err()
                .is_none_or(|refusal| refusal.status == 422 && refusal.reply.is_none())
        );
    }
    // Each key has its own ID.
    for accepted in [vec![7], vec![8, 8]] {
        let accepted: Vec<_> = accepted.into_iter().map(|id| key(id, &[1; 32])).collect();
        let result = server(key(7, &seed), &accepted).err();
        assert_eq!(result, Some(Error::InvalidConfiguration));
    }
}
