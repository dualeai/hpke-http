//! The public API: round trips, changed bytes, values at each limit, and bad values.

mod support;

use hpke_http::{
    Client, Error, HARD_MAX_BODY_LEN, HARD_MAX_HEADER_BYTES, HARD_MAX_HEADER_COUNT,
    HARD_MAX_REQUEST_BYTES, HARD_MAX_TARGET_LEN, HeaderField, Limits, Method, RequestHead,
    Response, ResponseReader, Server, ServerKey, generate_key_pair,
};

const KEY_ID: u8 = 26;
const PSK: &[u8] = b"a 32-byte minimum test credential!";
const PSK_ID: &[u8] = b"tenant-42";

fn engines_with_limits(limits: Limits) -> Result<(Client, Server), Error> {
    let (private_key, public_key) = generate_key_pair(KEY_ID)?.into_parts();
    Ok((
        Client::new(
            ServerKey::pinned(&public_key)?,
            PSK.to_vec(),
            PSK_ID.to_vec(),
            limits,
        )?,
        Server::new(&private_key, &public_key, limits)?,
    ))
}

fn head(method: Method) -> RequestHead {
    RequestHead {
        method,
        authority: b"api.example.test".to_vec(),
        path: b"/items?limit=2".to_vec(),
        headers: vec![HeaderField {
            name: b"content-type".to_vec(),
            value: b"application/octet-stream".to_vec(),
        }],
    }
}

fn response(status: u16) -> Response {
    Response {
        status,
        headers: vec![HeaderField {
            name: b"content-type".to_vec(),
            value: b"application/octet-stream".to_vec(),
        }],
        body: b"response".to_vec(),
    }
}

fn protect_response(
    client: &Client,
    server: &Server,
    status: u16,
) -> Result<(ResponseReader, Vec<u8>), Error> {
    let (wire, reader) = client.protect(&head(Method::Post), b"request")?;
    let (_, _, right) = support::open(server, &wire, PSK)?;
    let reply = response(status);
    Ok((
        reader,
        right.protect(reply.status, &reply.headers, &reply.body)?,
    ))
}

/// Run `check` for each case in `0..count` on four threads, because a case can
/// cost a P-384 key agreement. A failed case fails the test.
fn each_case(count: usize, check: impl Fn(usize) + Sync) {
    std::thread::scope(|scope| {
        for first in 0..4 {
            let check = &check;
            scope.spawn(move || (first..count).step_by(4).for_each(check));
        }
    });
}

#[test]
fn every_method_and_status_boundary_round_trips() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let statuses = [200, 299, 300, 399, 400, 599, 500];
    for (index, (method, status)) in Method::ALL.into_iter().zip(statuses).enumerate() {
        let sent = (head(method), vec![u8::try_from(index).unwrap_or_default()]);
        let (wire, reader) = client.protect(&sent.0, &sent.1)?;
        let (mut got, body, right) = support::open(&server, &wire, PSK)?;
        // The library puts its date in front.
        assert_eq!(got.headers.remove(0).name, b"date");
        assert_eq!((got, body), sent);

        let mut reply = response(status);
        if method == Method::Head {
            reply.body.clear();
        }
        let wire = right.protect(reply.status, &reply.headers, &reply.body)?;
        assert_eq!(support::read_finite(reader, &wire)?, reply);
    }
    Ok(())
}

/// Two servers can open the same request, so each one draws its own nonce.
#[test]
fn each_reply_has_a_new_nonce() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let (wire, _) = client.protect(&head(Method::Get), b"")?;
    let reply = || -> Result<Vec<u8>, Error> {
        let (_, _, right) = support::open(&server, &wire, PSK)?;
        Ok(right.protect(204, &[], b"")?)
    };
    let (first, second) = (reply()?, reply()?);
    assert_ne!(first[..32], second[..32]);
    assert_eq!(first.len(), second.len());
    Ok(())
}

#[test]
fn every_cut_and_every_changed_byte_of_a_request_is_refused() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let (wire, _) = client.protect(&head(Method::Post), b"sensitive body")?;
    let opens = |wire: &[u8]| support::open(&server, wire, PSK).is_ok();
    assert!(opens(&wire));
    each_case(wire.len(), |at| {
        assert!(!opens(&wire[..at]), "cut to {at} bytes");
        let mut changed = wire.clone();
        changed[at] ^= 1;
        assert!(!opens(&changed), "change at byte {at}");
    });
    Ok(())
}

/// A bad point and a bad tag give the same answer, so that it does not tell which part failed.
#[test]
fn every_bad_part_of_the_encapsulated_key_gives_one_answer() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let (wire, _) = client.protect(&head(Method::Post), b"request")?;
    // The key ID, the suite, and the PSK ID with its length.
    let enc = 1 + 6 + 1 + PSK_ID.len();
    for (name, at, change) in [
        ("key ID", 0, 1),
        ("KEM ID", 2, 1),
        ("PSK ID", 9, 1),
        ("ML-KEM part", enc + 9, 1),
        ("form of the point", enc + 1568, 6),
        ("point not on the curve", enc + 1664, 1),
        ("tag of chunk 0", wire.len() - 1, 1),
    ] {
        let mut changed = wire.clone();
        changed[at] ^= change;
        let (start, _) = support::start(&changed)?;
        let refusal = server.authenticate(start, Some(PSK)).err();
        assert!(
            refusal.is_some_and(|refusal| refusal.status == 422 && refusal.reply.is_none()),
            "{name}"
        );
    }
    Ok(())
}

#[test]
fn every_cut_and_every_changed_byte_of_a_reply_is_refused() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let (reader, wire) = protect_response(&client, &server, 200)?;
    assert_eq!(support::read_finite(reader, &wire)?, response(200));
    each_case(wire.len(), |at| {
        for change in [false, true] {
            let refused = protect_response(&client, &server, 200).map(|(reader, mut wire)| {
                if change {
                    wire[at] ^= 1;
                } else {
                    wire.truncate(at);
                }
                support::read_finite(reader, &wire).is_err()
            });
            assert_eq!(refused, Ok(true), "byte {at}");
        }
    });
    Ok(())
}

#[test]
fn a_reply_to_another_request_is_refused() -> Result<(), Error> {
    let (client, server) = engines_with_limits(Limits::default())?;
    let (first, for_first) = protect_response(&client, &server, 200)?;
    let (second, for_second) = protect_response(&client, &server, 201)?;
    for (reader, wire) in [(first, for_second), (second, for_first)] {
        assert_eq!(
            support::read_finite(reader, &wire).err(),
            Some(Error::AuthenticationFailed)
        );
    }
    Ok(())
}

#[test]
fn configured_limits_apply_at_exact_boundaries() -> Result<(), Error> {
    let limits = Limits {
        max_body_len: 3,
        // The date field of the library, 33 bytes, and 7 bytes.
        max_header_bytes: 40,
        max_header_count: 2,
        max_target_len: 5,
        max_request_bytes: 3,
    };
    let (client, _) = engines_with_limits(limits)?;
    let accepted = RequestHead {
        method: Method::Options,
        authority: b"a.io".to_vec(),
        path: b"*".to_vec(),
        headers: vec![HeaderField {
            name: b"x".to_vec(),
            value: b"123456".to_vec(),
        }],
    };
    let result = |head: &RequestHead, body: &[u8]| client.protect(head, body).err();
    assert_eq!(result(&accepted, b"123"), None);
    assert_eq!(result(&accepted, b"1234"), Some(Error::LimitExceeded));

    let mut too_large = accepted.clone();
    too_large.headers[0].value.push(b'7');
    assert_eq!(result(&too_large, b"123"), Some(Error::LimitExceeded));
    too_large = accepted.clone();
    too_large.headers.push(HeaderField {
        name: b"y".to_vec(),
        value: Vec::new(),
    });
    assert_eq!(result(&too_large, b"123"), Some(Error::LimitExceeded));
    too_large = accepted;
    too_large.path = b"/x".to_vec();
    assert_eq!(result(&too_large, b"123"), Some(Error::LimitExceeded));
    Ok(())
}

#[test]
fn invalid_configuration_is_rejected_before_protection() -> Result<(), Error> {
    let key = ServerKey::pinned(generate_key_pair(KEY_ID)?.public_key())?;
    let hard = Limits {
        max_body_len: HARD_MAX_BODY_LEN,
        max_header_bytes: HARD_MAX_HEADER_BYTES,
        max_header_count: HARD_MAX_HEADER_COUNT,
        max_target_len: HARD_MAX_TARGET_LEN,
        max_request_bytes: HARD_MAX_REQUEST_BYTES,
    };
    assert_eq!(hard.validate(), Ok(hard));
    let mut invalid = [hard; 6];
    invalid[0].max_body_len += 1;
    invalid[1].max_header_bytes += 1;
    invalid[2].max_header_count += 1;
    invalid[3].max_target_len += 1;
    invalid[4].max_request_bytes += 1;
    invalid[5].max_request_bytes = 0;
    for limits in invalid {
        assert_eq!(limits.validate(), Err(Error::InvalidConfiguration));
    }

    for invalid_psk in [b"short".as_slice(), PSK_ID] {
        assert!(
            Client::new(
                key.clone(),
                invalid_psk.to_vec(),
                PSK_ID.to_vec(),
                Limits::default(),
            )
            .is_err()
        );
    }
    for psk_id in [0, 256] {
        let client = Client::new(key.clone(), PSK.into(), vec![0; psk_id], Limits::default());
        assert_eq!(client.err(), Some(Error::InvalidConfiguration));
    }
    Ok(())
}

#[test]
fn authority_syntax_is_validated_without_normalization() -> Result<(), Error> {
    let (client, _) = engines_with_limits(Limits::default())?;
    let mut invalid = head(Method::Post);
    for authority in [
        b"".as_slice(),
        b"user@example.test",
        b"example.test/path",
        b"::1",
        b"[broken",
        b"[]",
        b"[127.0.0.1]",
        b"host:abc",
        b"host:",
        b"host:65536",
        b"bad%2",
        b"%65xample.test",
        b"999.999.999.999",
    ] {
        invalid.authority = authority.to_vec();
        assert_eq!(
            client.protect(&invalid, b"body").err(),
            Some(Error::InvalidConfiguration)
        );
    }

    for authority in [
        b"example.test".as_slice(),
        b"example.test:443",
        b"127.0.0.1",
        b"127.0.0.1:8443",
        b"[2001:db8::1]",
        b"[2001:db8::1]:443",
        b"[v1.fe80]",
    ] {
        let mut valid = head(Method::Get);
        valid.authority = authority.to_vec();
        let _ = client.protect(&valid, b"")?;
    }

    Ok(())
}

#[test]
fn every_profile_forbidden_field_is_rejected() -> Result<(), Error> {
    let (client, _) = engines_with_limits(Limits::default())?;
    for name in [
        b"connection".as_slice(),
        b"expect",
        b"host",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authentication-info",
        b"proxy-authorization",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
    ] {
        let mut invalid = head(Method::Post);
        invalid.headers = vec![HeaderField {
            name: name.to_vec(),
            value: b"field-value".to_vec(),
        }];
        assert_eq!(
            client.protect(&invalid, b"body").err(),
            Some(Error::InvalidConfiguration),
            "{name:?} must not cross the whole-message boundary"
        );
    }
    Ok(())
}

#[test]
fn invalid_http_values_are_rejected() -> Result<(), Error> {
    let (client, _) = engines_with_limits(Limits::default())?;
    let mut invalid = head(Method::Post);

    for path in [
        b"relative".as_slice(),
        b"/fragment#value",
        b"/line\nbreak",
        b"/back\\slash",
        b"/bad%2",
        b"/bad%xx",
        b"/a/../b",
        b"/a/%2E/b",
        b"/%FF",
        b"/%00",
        b"/%5cadmin",
        b"/safe/%2e%2e%2fadmin",
    ] {
        invalid.path = path.to_vec();
        assert_eq!(
            client.protect(&invalid, b"body").err(),
            Some(Error::InvalidConfiguration)
        );
    }

    invalid = head(Method::Post);
    invalid.path = b"/caf%C3%A9?next=%2Fitems".to_vec();
    let _ = client.protect(&invalid, b"body")?;

    invalid.path = b"/literal/%252e".to_vec();
    let _ = client.protect(&invalid, b"body")?;

    invalid = head(Method::Get);
    invalid.path = b"*".to_vec();
    assert_eq!(
        client.protect(&invalid, b"body").err(),
        Some(Error::InvalidConfiguration)
    );

    invalid = head(Method::Post);
    invalid.headers = vec![HeaderField {
        name: b"x-test".to_vec(),
        value: b"unsafe\r\nvalue".to_vec(),
    }];
    assert_eq!(
        client.protect(&invalid, b"body").err(),
        Some(Error::InvalidConfiguration)
    );

    for headers in [
        vec![HeaderField {
            name: b"x-test".to_vec(),
            value: b" padded".to_vec(),
        }],
        vec![HeaderField {
            name: b"x-test".to_vec(),
            value: "snowman: ☃".as_bytes().to_vec(),
        }],
    ] {
        invalid = head(Method::Post);
        invalid.headers = headers;
        assert_eq!(
            client.protect(&invalid, b"body").err(),
            Some(Error::InvalidConfiguration)
        );
    }

    Ok(())
}

#[test]
fn debug_output_redacts_private_keys_and_credentials() -> Result<(), Error> {
    let key_pair = generate_key_pair(KEY_ID)?;
    let key_debug = format!("{key_pair:?}");
    assert!(key_debug.contains("[REDACTED]"));
    assert!(!key_debug.contains("BEGIN"));

    let (private_key, public_key) = key_pair.into_parts();
    let client = Client::new(
        ServerKey::pinned(&public_key)?,
        PSK.to_vec(),
        PSK_ID.to_vec(),
        Limits::default(),
    )?;
    let server = Server::new(&private_key, &public_key, Limits::default())?;
    assert_eq!(
        format!("{client:?} {server:?}"),
        "Client { .. } Server { .. }"
    );
    Ok(())
}
