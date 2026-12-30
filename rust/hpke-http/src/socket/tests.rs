//! Sockets against protocol-v6.json, and the client against the server.
#![allow(clippy::unwrap_used)]
use std::collections::HashSet;

use serde_json::Value;
use zeroize::Zeroizing;

use super::{
    AdmittedSocket, MAX_CLIENT_MESSAGE, MAX_SERVER_MESSAGE, SocketAnswer, SocketEvent, SocketFault,
    SocketHead, SocketMessage, SocketOpening, SocketReader, SocketWriter,
};
use crate::{
    Authenticated, Client, Error, HARD_MAX_ID_LEN, HeaderField, Limits, Refusal, RequestStart,
    Server, ServerKey, StartReader,
    bhttp::{self, END},
    chunk::{ChunkSealer, MAX_PLAINTEXT},
    crypto::{Active, Backend},
    envelope::ReplySecret,
    exchange_tests::{NOW, VECTORS, fields, headers, key_files, list, noise, pair, status, text},
    frame::{self, Opcode},
    hpke::Sealer,
    vectors::hex,
};

const PATH: &[u8] = b"/v6/socket";

fn authenticate(
    server: &Server,
    message: &[u8],
    now: u64,
    nonce: [u8; 32],
) -> Result<Authenticated<AdmittedSocket>, Refusal> {
    let start = RequestStart::from_message(message)?;
    let psk = (start.psk_id() == hex(&VECTORS["psk_id"])).then(|| hex(&VECTORS["psk"]));
    server.authenticate_socket_with(start, psk.as_deref(), || Ok((now, Zeroizing::new(nonce))))
}

fn admit(server: &Server, message: &[u8]) -> AdmittedSocket {
    let start = authenticate(server, message, NOW, [7; 32]).unwrap();
    start.admit_at(true, NOW).unwrap()
}

fn head(fields: &[(&str, &str)]) -> SocketHead {
    SocketHead {
        authority: b"api.example.test".to_vec(),
        path: PATH.to_vec(),
        headers: headers(fields),
    }
}

fn open(limits: Limits) -> ((SocketReader, SocketWriter), (SocketReader, SocketWriter)) {
    let (client, server) = pair(limits);
    let (opening, first) = client.connect_at(&head(&[]), NOW).unwrap();
    let accepted = admit(&server, &first).accept(&[]);
    let (server_reader, server_writer, first) = accepted.map_err(Error::from).unwrap();
    let SocketAnswer::Open { reader, writer, .. } = opening.read(&first).unwrap() else {
        unreachable!()
    };
    ((reader, writer), (server_reader, server_writer))
}

fn send(writer: &mut SocketWriter, message: SocketMessage<'_>) -> Vec<Vec<u8>> {
    let (mut out, mut next) = (Vec::new(), Some(0));
    while let Some(at) = next {
        let frame;
        (frame, next) = writer.send(message, at).unwrap();
        out.push(frame);
    }
    out
}

#[test]
fn the_server_gives_each_frozen_socket_request_its_result() {
    let (_, server) = pair(Limits::default());
    let (mut stored, mut count) = (HashSet::new(), 0);
    for entry in list(&VECTORS, "requests") {
        if entry["use"] != "channel" {
            continue;
        }
        count += 1;
        let name = &entry["name"];
        let now = entry["now"].as_u64().unwrap();
        let nonce = entry
            .get("response_nonce")
            .map_or([0; 32], |nonce| hex(nonce).try_into().unwrap());
        let message = hex(&entry["encapsulated_request"]);
        let result = authenticate(&server, &message, now, nonce).and_then(|start| {
            let new = stored.insert(start.replay_id);
            start.admit_at(new, now)
        });
        let refusal = match result {
            Ok(socket) if socket.head.authority == b"api.example.test" => {
                let expected = &entry["request"];
                assert_eq!(entry["result"], "admitted", "{name}");
                assert_eq!(socket.head.path, text(&expected["path"]), "{name}");
                // The app does not get the field `:protocol`.
                assert_eq!(socket.head.headers, fields(expected)[1..], "{name}");
                continue;
            }
            Ok(socket) => Refusal {
                status: 421,
                error: Error::InvalidConfiguration,
                reply: socket.refuse(421, &[], b"").ok(),
            },
            Err(refusal) => refusal,
        };
        if let Some(reply) = &refusal.reply {
            assert_eq!(entry["result"], "encapsulated", "{name}");
            assert_eq!(*reply, hex(&entry["encapsulated_response"]), "{name}");
            assert_eq!(
                (refusal.status, refusal.close_code()),
                (status(entry), 1000)
            );
        } else {
            assert_eq!(entry["result"], "close", "{name}");
            assert_eq!(entry["close_code"], refusal.close_code(), "{name}");
        }
    }
    assert!(count > 20);
}

#[test]
fn the_reader_gives_each_frozen_stream_its_result() {
    for entry in list(&VECTORS, "socket_streams") {
        let name = &entry["name"];
        let messages: Vec<_> = list(entry, "messages").iter().map(hex).collect();
        let (_, server) = pair(Limits::default());
        let accepted = admit(&server, &messages[0]).accept(&[]);
        let (mut reader, _, _) = accepted.map_err(Error::from).unwrap();
        let (mut ended, mut fault) = (false, None);
        for (at, message) in messages.iter().enumerate().skip(1) {
            match reader.read(message) {
                Ok(event) => ended |= matches!(event, Some(SocketEvent::Close { .. })),
                Err(error) => {
                    fault = Some((at, error));
                    break;
                }
            }
        }
        let result = match (&fault, ended) {
            (Some(_), _) => "fault",
            (None, true) => "closed",
            (None, false) => "cut",
        };
        assert_eq!(entry["result"], result, "{name}");
        if let Some((at, fault)) = fault {
            assert_eq!(entry["fault_at"], at, "{name}");
            // The vectors have no code if the server replied to a Close before the fault.
            if !ended {
                assert_eq!(entry["inner_close_code"], fault.close_code, "{name}");
            }
            // The reader stays closed.
            let later = reader.read(&messages[1]).unwrap_err();
            assert_eq!(
                (later.close_code, later.error),
                (1002, Error::MalformedEnvelope)
            );
        }
    }
}

#[test]
fn both_sides_read_the_frozen_socket() {
    let case = list(&VECTORS, "cases")
        .iter()
        .find(|case| case["use"] == "channel")
        .unwrap();
    let all = |name: &str| -> Vec<Vec<u8>> { list(case, name).iter().map(hex).collect() };
    let events = |text: &str| {
        [
            SocketEvent::Text(text.into()),
            SocketEvent::Close {
                code: Some(1000),
                reason: "done".into(),
            },
        ]
    };
    let (_, server) = pair(Limits::default());
    let (client_messages, server_messages) = (all("request_chunks"), all("response_chunks"));
    let nonce = hex(&case["response_nonce"]).try_into().unwrap();
    let start = authenticate(&server, &client_messages[0], NOW, nonce).unwrap();
    assert_eq!(start.replay_id[..], hex(&case["replay_id"]));
    let socket = start.admit_at(true, NOW).unwrap();
    assert_eq!(socket.head.headers, fields(&case["request"])[1..]);
    let accepted = socket.accept(&fields(&case["response"]));
    let (mut reader, mut writer, first) = accepted.map_err(Error::from).unwrap();
    // A server has no mask key, so it writes the same bytes.
    let (hello, next) = writer.send(SocketMessage::Text("hello back"), 0).unwrap();
    assert_eq!(next, None);
    let close = writer.close(Some(1000), "done").unwrap();
    assert_eq!([first, hello, close], server_messages[..]);
    for (message, event) in client_messages[1..].iter().zip(events("hello")) {
        assert_eq!(reader.read(message), Ok(Some(event)));
    }
    // The client writes the same clear text with the mask keys of the vectors.
    let (frames, texts) = (all("request_plaintexts"), [&b"hello"[..], b"\x03\xe8done"]);
    for ((chunk, clear), opcode) in frames[1..]
        .iter()
        .zip(texts)
        .zip([Opcode::Text, Opcode::Close])
    {
        let mask = chunk[3..7].try_into().unwrap();
        assert_eq!(
            frame::write(true, opcode, clear, Some(mask)),
            Ok(chunk.clone())
        );
    }

    let SocketAnswer::Open {
        headers,
        mut reader,
        ..
    } = frozen_opening(case).read(&server_messages[0]).unwrap()
    else {
        unreachable!()
    };
    assert_eq!(headers, fields(&case["response"]));
    for (message, event) in server_messages[1..].iter().zip(events("hello back")) {
        assert_eq!(reader.read(message), Ok(Some(event)));
    }
}

/// The client of the frozen socket after its first message.
fn frozen_opening(case: &Value) -> SocketOpening {
    let key = Zeroizing::new(hex(&case["key"]).try_into().unwrap());
    let nonce = Zeroizing::new(hex(&case["base_nonce"]).try_into().unwrap());
    SocketOpening {
        sealer: ChunkSealer::new(Sealer::new(&key, nonce).unwrap()),
        secret: ReplySecret {
            secret: Zeroizing::new(hex(&case["response_secret"]).try_into().unwrap()),
            enc: hex(&case["enc"]),
        },
        asked: fields(&case["request"]),
        limits: Limits::default(),
    }
}

/// The client reads chunk 0 of a server that does what it wants.
#[test]
fn the_client_checks_the_answer() {
    let case = list(&VECTORS, "cases")
        .iter()
        .find(|case| case["use"] == "channel")
        .unwrap();
    let answer = |text: &[u8], last: bool| {
        let opening = frozen_opening(case);
        let (key, nonce) = opening.secret.keys(&[5; 32]).unwrap();
        let mut message = vec![5; 32];
        ChunkSealer::new(Sealer::new(&key, nonce).unwrap())
            .seal(text, last, &mut message)
            .unwrap();
        opening.read(&message)
    };
    let write = |status, fields: &[(&str, &str)]| {
        bhttp::write_response(status, crate::message::pairs(&headers(fields))).unwrap()
    };
    // The client of the case asks for the subprotocol `chat`.
    let chat = ("sec-websocket-protocol", "chat");
    for (status, fields, valid) in [
        (200, &[][..], true),
        (200, &[chat], true),
        (200, &[("x-a", "b"), chat], true),
        // RFC 9110, section 9.3.6: a client ignores this field here.
        (200, &[("content-length", "0")], true),
        (200, &[("sec-websocket-protocol", "Chat")], false),
        (200, &[("sec-websocket-protocol", "")], false),
        (200, &[chat, chat], false),
        (
            200,
            &[("sec-websocket-extensions", "permessage-deflate")],
            false,
        ),
        (200, &[("content-encoding", "zstd")], false),
        (200, &[("connection", "upgrade")], false),
        (201, &[], false),
        (299, &[], false),
        // A refusal in a chunk that is not final.
        (403, &[], false),
    ] {
        let result = answer(&write(status, fields), false);
        let open = matches!(result, Ok(SocketAnswer::Open { .. }));
        assert_eq!(open, valid, "{status} {fields:?}");
        assert!(valid || result.is_err());
    }
    let good = write(200, &[]);
    // More than the head, or the known-length form.
    for text in [[&good[..], &[0]].concat(), vec![1, 0x40, 200, 0]] {
        let result = answer(&text, false);
        assert_eq!(result.err(), Some(Error::MalformedEnvelope));
    }
    let whole =
        |status, fields: &[(&str, &str)]| [&write(status, fields)[..], b"\x02no", &END].concat();
    for (status, fields, valid) in [
        (403, &[][..], true),
        (300, &[], true),
        (599, &[("content-length", "2")], true),
        (403, &[("content-length", "3")], false),
        (200, &[], false),
        (200, &[("content-type", "text/event-stream")], false),
        (299, &[], false),
    ] {
        match answer(&whole(status, fields), true) {
            Ok(SocketAnswer::Refused(response)) => {
                assert!(valid);
                assert_eq!((response.status, &response.body[..]), (status, &b"no"[..]));
            }
            result => assert!(!valid && result.is_err(), "{status} {fields:?}"),
        }
    }
    // Cut messages, and one with two chunks.
    let first = hex(&list(case, "response_chunks")[0]);
    for message in [
        &first[..0],
        &first[..31],
        &first[..32],
        &first[..first.len() - 1],
        &[&first[..], &first[32..]].concat(),
    ] {
        assert!(frozen_opening(case).read(message).is_err());
    }
}

#[test]
fn a_whole_socket_round_trips() {
    let limits = Limits::default();
    let ((client_reader, client_writer), (server_reader, server_writer)) = open(limits);
    let binary = noise(200_000);
    // A character of 3 bytes, so that the end of a frame cuts one.
    let long_text = "\u{20ac}".repeat(50_000);
    for (mut writer, mut reader, largest) in [
        (client_writer, server_reader, 65_524),
        (server_writer, client_reader, 65_528),
    ] {
        for data in [
            &b""[..],
            b"a",
            &binary[..largest],
            &binary[..=largest],
            &binary,
        ] {
            let messages = send(&mut writer, SocketMessage::Binary(data));
            assert_eq!(messages.len(), data.len().div_ceil(largest).max(1));
            assert!(messages.iter().all(|message| message.len() <= 65_556));
            let mut events: Vec<_> = messages
                .iter()
                .filter_map(|message| reader.read(message).unwrap())
                .collect();
            assert_eq!(events.pop(), Some(SocketEvent::Binary(data.to_vec())));
            assert_eq!(events, []);
        }
        // A ping, a pong and a Close can go out between two frames of a message.
        let message = SocketMessage::Text(&long_text);
        let (first, next) = writer.send(message, 0).unwrap();
        assert_eq!(next, Some(largest));
        let ping = writer.ping(b"1").unwrap();
        let answer = writer.pong(&[2; 125]).unwrap();
        assert_eq!(reader.read(&first), Ok(None));
        assert_eq!(
            reader.read(&ping),
            Ok(Some(SocketEvent::Ping(b"1".to_vec())))
        );
        assert_eq!(
            reader.read(&answer),
            Ok(Some(SocketEvent::Pong(vec![2; 125])))
        );
        let mut next = next;
        let mut got = None;
        while let Some(at) = next {
            let (wire, later) = writer.send(message, at).unwrap();
            next = later;
            assert_eq!(got, None);
            got = reader.read(&wire).unwrap();
        }
        assert_eq!(got, Some(SocketEvent::Text(long_text.clone())));
        let (first, _) = writer.send(message, 0).unwrap();
        assert_eq!(reader.read(&first), Ok(None));
        let close = writer.close(None, "").unwrap();
        let event = SocketEvent::Close {
            code: None,
            reason: String::new(),
        };
        assert_eq!(reader.read(&close), Ok(Some(event)));
        // The writer and the reader are closed.
        assert_eq!(writer.ping(b"").err(), Some(Error::InvalidConfiguration));
        assert_eq!(
            writer.close(None, "").err(),
            Some(Error::InvalidConfiguration)
        );
        assert!(!writer.near_limit() && !reader.near_limit());
        assert!(reader.read(&close).is_err());
    }
}

#[test]
fn a_writer_refuses_a_bad_call_and_goes_on() {
    let ((_, mut writer), (mut reader, _)) = open(Limits::default());
    let message = SocketMessage::Text("abc");
    for at in [1, 3, 4] {
        let error = writer.send(message, at).err();
        assert_eq!(error, Some(Error::InvalidConfiguration));
    }
    let long = noise(70_000);
    let (_, next) = writer.send(SocketMessage::Binary(&long), 0).unwrap();
    for (message, at) in [
        (SocketMessage::Binary(&long), 0),
        (SocketMessage::Binary(&long), next.unwrap() + 1),
        // Another message than the open one.
        (message, next.unwrap()),
    ] {
        let error = writer.send(message, at).err();
        assert_eq!(error, Some(Error::InvalidConfiguration));
    }
    let ((_, mut writer), (mut other_reader, _)) = open(Limits::default());
    assert!(writer.ping(&[0; 126]).is_err());
    let too_long = "a".repeat(124);
    for (code, reason) in [
        (None, "a"),
        (Some(1000), &too_long[..]),
        (Some(999), ""),
        (Some(1004), ""),
        (Some(1005), ""),
        (Some(1006), ""),
        (Some(1015), ""),
        (Some(2999), ""),
        (Some(5000), ""),
    ] {
        let error = writer.close(code, reason).err();
        assert_eq!(error, Some(Error::InvalidConfiguration), "{code:?}");
        // A host can ask first, and gets the same answer.
        assert_eq!(SocketWriter::check_close(code, reason).err(), error);
    }
    assert_eq!(SocketWriter::check_close(None, ""), Ok(()));
    assert_eq!(
        SocketWriter::check_close(Some(4999), &too_long[1..]),
        Ok(())
    );
    let close = writer.close(Some(4999), &too_long[1..]).unwrap();
    let event = SocketEvent::Close {
        code: Some(4999),
        reason: too_long[1..].into(),
    };
    assert_eq!(other_reader.read(&close), Ok(Some(event)));
    // A message of another socket does not open.
    let fault = SocketFault {
        close_code: 1002,
        error: Error::AuthenticationFailed,
    };
    assert_eq!(reader.read(&close), Err(fault));
}

/// The limit holds for a whole message. After it, no part of a message arrives, and the Close still does.
#[test]
fn a_long_message_ends_the_messages() {
    let limits = Limits {
        max_body_len: 100_000,
        ..Limits::default()
    };
    let data = noise(200_000);
    for (size, valid) in [(100_000, true), (100_001, false), (200_000, false)] {
        let ((_, mut writer), (mut reader, _)) = open(limits);
        let mut events = Vec::new();
        let mut read = |messages: Vec<Vec<u8>>| {
            for message in messages {
                events.extend(reader.read(&message).unwrap());
            }
        };
        read(send(&mut writer, SocketMessage::Binary(&data[..size])));
        read(send(&mut writer, SocketMessage::Text("later")));
        read(vec![
            writer.ping(b"").unwrap(),
            writer.close(None, "").unwrap(),
        ]);
        let close = SocketEvent::Close {
            code: None,
            reason: String::new(),
        };
        let mut expected = if valid {
            vec![
                SocketEvent::Binary(data[..size].to_vec()),
                SocketEvent::Text("later".into()),
            ]
        } else {
            vec![SocketEvent::TooLong]
        };
        expected.extend([SocketEvent::Ping(Vec::new()), close]);
        assert!(events == expected, "{size}");
    }
}

#[test]
fn a_host_can_refuse_after_a_bad_answer() {
    let (client, server) = pair(Limits::default());
    let asked = [
        ("sec-websocket-protocol", "a, b"),
        ("sec-websocket-protocol", "c"),
    ];
    for (chosen, valid) in [
        ("a", true),
        ("b", true),
        ("c", true),
        ("a, b", false),
        ("d", false),
    ] {
        let (opening, first) = client.connect_at(&head(&asked), NOW).unwrap();
        let chosen = headers(&[("sec-websocket-protocol", chosen)]);
        let socket = match admit(&server, &first).accept(&chosen) {
            Ok((_, _, first)) => {
                let answer = opening.read(&first).unwrap();
                assert!(
                    valid
                        && matches!(answer, SocketAnswer::Open { headers, .. } if headers == chosen)
                );
                continue;
            }
            Err((error, socket)) => {
                assert!(!valid && error == Error::InvalidConfiguration);
                socket
            }
        };
        let Err((_, socket)) = socket.accept(&headers(&[("content-length", "0")])) else {
            unreachable!()
        };
        let Err((_, socket)) = socket.refuse(299, &[], b"") else {
            unreachable!()
        };
        let reply = socket.refuse(403, &headers(&[("x-a", "b")]), b"no");
        let SocketAnswer::Refused(response) =
            opening.read(&reply.map_err(Error::from).unwrap()).unwrap()
        else {
            unreachable!()
        };
        assert_eq!((response.status, &response.body[..]), (403, &b"no"[..]));
        assert_eq!(response.headers, headers(&[("x-a", "b")]));
    }
}

#[test]
fn a_refusal_of_the_app_fits_one_chunk() {
    let (client, server) = pair(Limits::default());
    let (opening, first) = client.connect_at(&head(&[]), NOW).unwrap();
    // zstd cannot make this body shorter. The head, the length and the end of the content take 10 bytes.
    let body = noise(MAX_PLAINTEXT - 9);
    let Err((error, socket)) = admit(&server, &first).refuse(429, &[], &body) else {
        unreachable!()
    };
    assert_eq!(error, Error::LimitExceeded);
    let reply = socket
        .refuse(429, &[], &body[1..])
        .map_err(Error::from)
        .unwrap();
    assert_eq!(reply.len(), MAX_SERVER_MESSAGE - 3);
    let SocketAnswer::Refused(response) = opening.read(&reply).unwrap() else {
        unreachable!()
    };
    assert_eq!((response.status, &response.body[..]), (429, &body[1..]));
}

#[test]
fn the_client_checks_the_head_of_the_app() {
    let (client, server) = pair(Limits::default());
    for field in [
        ("date", ""),
        ("sec-websocket-version", "13"),
        ("sec-websocket-extensions", "permessage-deflate"),
        ("content-length", "0"),
        ("content-encoding", "zstd"),
        (":protocol", "websocket"),
        ("host", "a"),
    ] {
        let error = client.connect_at(&head(&[field]), NOW).err();
        assert_eq!(error, Some(Error::InvalidConfiguration), "{field:?}");
    }
    let star = SocketHead {
        path: b"*".to_vec(),
        ..head(&[])
    };
    assert!(client.connect_at(&star, NOW).is_err());
    // The server gets the date and the version in front of the fields of the app.
    let (_, first) = client
        .connect_at(&head(&[("origin", "null")]), NOW)
        .unwrap();
    let expected = headers(&[
        ("date", "Fri, 15 Jan 2027 08:00:00 GMT"),
        ("sec-websocket-version", "13"),
        ("origin", "null"),
    ]);
    assert_eq!(admit(&server, &first).head.headers, expected);
    // The server admits each head that a client with the same limits sends.
    let size = |fields: &[HeaderField]| -> usize {
        (fields
            .iter()
            .map(|field| field.name.len() + field.value.len()))
        .sum()
    };
    let (count, bytes) = (expected.len() + 1, size(&expected) + 18);
    for (max_header_count, max_header_bytes, valid) in [
        (count, bytes, true),
        (count - 1, bytes, false),
        (count, bytes - 1, false),
    ] {
        let (client, server) = pair(Limits {
            max_header_bytes,
            max_header_count,
            ..Limits::default()
        });
        match client.connect_at(&head(&[("origin", "null")]), NOW) {
            Ok((_, first)) => {
                assert!(valid);
                admit(&server, &first);
            }
            Err(error) => assert!(!valid && error == Error::LimitExceeded),
        }
    }
}

#[test]
fn the_sizes_and_codes_of_the_outer_socket() {
    assert_eq!((MAX_CLIENT_MESSAGE, MAX_SERVER_MESSAGE), (67_485, 65_588));
    // The largest PSK ID, and a head of 48 KiB, fit.
    let (_, public) = key_files(&[1; 32], 7);
    let key = ServerKey::pinned(&public).unwrap();
    let psk_id = vec![b'p'; HARD_MAX_ID_LEN];
    let client = Client::new(key, vec![1; 48], psk_id, Limits::default()).unwrap();
    let (_, first) = client.connect_at(&head(&[]), NOW).unwrap();
    assert!(first.len() < MAX_CLIENT_MESSAGE);
    // The bytes of an HTTP request do not open as a socket, and the other way round.
    let (client, server) = pair(Limits::default());
    let (_, first) = client.connect_at(&head(&[]), NOW).unwrap();
    let mut reader = StartReader::default();
    let start = reader.feed(&mut &first[..]).unwrap().unwrap();
    let psk = hex(&VECTORS["psk"]);
    let refusal = server
        .authenticate_at(start, Some(&psk), NOW)
        .err()
        .unwrap();
    assert_eq!((refusal.status, refusal.close_code()), (422, 4422));
    // A fault of the server before chunk 0 opens, and after it.
    let start = RequestStart::from_message(&first).unwrap();
    let refusal = server
        .authenticate_socket(start, Some(b"short"))
        .err()
        .unwrap();
    assert_eq!((refusal.status, refusal.close_code()), (503, 1011));
    let start = authenticate(&server, &first, NOW, [0; 32]).unwrap();
    assert_eq!(start.replay_id, Active::sha256(&[&first[17..17 + 1665]]));
    let reply = start.refuse(503).unwrap();
    assert_eq!(reply[..32], [0; 32]);
}
