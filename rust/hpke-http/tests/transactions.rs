//! End-to-end protocol version 4 transaction and rejection tests.

mod support;

use hpke_http::{
    Client, Error, HeaderField, Limits, Method, Request, Response, Server, ServerKey,
    generate_key_pair,
};

const KEY_ID: &[u8] = b"primary-2026-09";
const PSK: &[u8] = b"a 32-byte minimum test credential!";
const PSK_ID: &[u8] = b"tenant-42";

fn engines() -> Result<(Client, Server), Error> {
    let (private_key, public_key) = generate_key_pair(KEY_ID)?.into_parts();
    let client = Client::new(
        ServerKey::pinned(&public_key)?,
        PSK.to_vec(),
        PSK_ID.to_vec(),
        Limits::default(),
    )?;
    let server = Server::new(&private_key, &public_key, Limits::default())?;
    Ok((client, server))
}

fn request(body: &[u8]) -> Request {
    Request {
        method: Method::Post,
        authority: b"api.example.test".to_vec(),
        path: b"/v4/items?limit=2".to_vec(),
        headers: vec![HeaderField {
            name: b"content-type".to_vec(),
            value: b"application/json".to_vec(),
        }],
        body: body.to_vec(),
    }
}

fn response() -> Response {
    Response {
        status: 201,
        headers: vec![HeaderField {
            name: b"content-type".to_vec(),
            value: b"application/json".to_vec(),
        }],
        body: br#"{"id":"item-1"}"#.to_vec(),
    }
}

#[test]
fn complete_request_and_response_round_trip() -> Result<(), Error> {
    let (client, server) = engines()?;
    let protected = client.protect(&request(br#"{"name":"Ada"}"#))?;
    let (envelope, response_token) = protected.into_parts();

    let preparsed = support::preparse(&server, &envelope)?;
    assert_eq!(preparsed.parsed.credential.psk_id, PSK_ID);
    let authenticated = preparsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(opened.request, request(br#"{"name":"Ada"}"#));

    let protected_response = opened.response.protect_finite(&response())?;
    assert_eq!(response_token.open_finite(&protected_response)?, response());
    Ok(())
}

#[test]
fn a_one_mebibyte_body_round_trips() -> Result<(), Error> {
    let (client, server) = engines()?;
    let expected = request(&vec![0x42; 1024 * 1024]);
    let (envelope, response_token) = client.protect(&expected)?.into_parts();
    let preparsed = support::preparse(&server, &envelope)?;
    assert_eq!(preparsed.parsed.credential.psk_id, PSK_ID);
    let authenticated = preparsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(opened.request, expected);
    let protected_response = opened.response.protect_finite(&response())?;
    assert_eq!(response_token.open_finite(&protected_response)?, response());
    Ok(())
}

#[test]
fn repeated_fields_and_exact_content_lengths_round_trip() -> Result<(), Error> {
    let (client, server) = engines()?;
    let mut expected_request = request(b"body");
    expected_request.headers.extend([
        HeaderField {
            name: b"x-value".to_vec(),
            value: b"one".to_vec(),
        },
        HeaderField {
            name: b"x-value".to_vec(),
            value: b"two".to_vec(),
        },
        HeaderField {
            name: b"content-length".to_vec(),
            value: b"4".to_vec(),
        },
    ]);
    let protected = client.protect(&expected_request)?;
    let (envelope, response_token) = protected.into_parts();
    let preparsed = support::preparse(&server, &envelope)?;
    let authenticated = preparsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(opened.request, expected_request);

    let expected_response = Response {
        status: 200,
        headers: vec![
            HeaderField {
                name: b"set-cookie".to_vec(),
                value: b"first=1".to_vec(),
            },
            HeaderField {
                name: b"set-cookie".to_vec(),
                value: b"second=2".to_vec(),
            },
            HeaderField {
                name: b"content-length".to_vec(),
                value: b"2".to_vec(),
            },
        ],
        body: b"ok".to_vec(),
    };
    let envelope = opened.response.protect_finite(&expected_response)?;
    assert_eq!(response_token.open_finite(&envelope)?, expected_response);
    Ok(())
}

#[test]
fn head_and_not_modified_preserve_content_length_metadata() -> Result<(), Error> {
    let (client, server) = engines()?;
    for (method, status) in [(Method::Head, 200), (Method::Get, 304)] {
        let protected = client.protect(&Request {
            method,
            authority: b"api.example.test".to_vec(),
            path: b"/metadata".to_vec(),
            headers: Vec::new(),
            body: Vec::new(),
        })?;
        let (envelope, response_token) = protected.into_parts();
        let preparsed = support::preparse(&server, &envelope)?;
        let authenticated = preparsed.authenticate(&server, PSK)?;
        let opened = authenticated.admit(true)?;
        let expected = Response {
            status,
            headers: vec![HeaderField {
                name: b"content-length".to_vec(),
                value: b"123".to_vec(),
            }],
            body: Vec::new(),
        };
        let response = opened.response.protect_finite(&expected)?;
        assert_eq!(response_token.open_finite(&response)?, expected);
    }
    Ok(())
}

#[test]
fn empty_request_and_no_content_response_are_authenticated() -> Result<(), Error> {
    let (client, server) = engines()?;
    let protected = client.protect(&Request {
        method: Method::Get,
        authority: b"health.example.test".to_vec(),
        path: b"/health".to_vec(),
        headers: Vec::new(),
        body: Vec::new(),
    })?;
    let (envelope, response_token) = protected.into_parts();
    let preparsed = support::preparse(&server, &envelope)?;
    let authenticated = preparsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(opened.request.body, b"");

    let protected_response = opened.response.protect_finite(&Response {
        status: 204,
        headers: Vec::new(),
        body: Vec::new(),
    })?;
    let response = response_token.open_finite(&protected_response)?;
    assert_eq!(response.status, 204);
    assert_eq!(response.body, b"");
    Ok(())
}

#[test]
fn replay_identity_is_stable_for_a_duplicate_envelope() -> Result<(), Error> {
    let (client, server) = engines()?;
    let protected = client.protect(&request(b"body"))?;
    let (envelope, _) = protected.into_parts();

    let first = support::preparse(&server, &envelope)?;
    let first = first.authenticate(&server, PSK)?;
    let duplicate = support::preparse(&server, &envelope)?;
    let duplicate = duplicate.authenticate(&server, PSK)?;
    assert_eq!(first.checked.replay, duplicate.checked.replay);
    assert_eq!(duplicate.admit(false).err(), Some(Error::ReplayRejected));
    Ok(())
}

#[test]
fn authenticated_request_time_bounds_replay_retention() -> Result<(), Error> {
    let (client, server) = engines()?;
    let issued_at = 1_900_000_000;
    let envelope = client
        .protect_at(&request(b"body"), issued_at)?
        .envelope()
        .to_vec();

    let accepted = support::preparse(&server, &envelope)?;
    let accepted = accepted.authenticate_at(&server, PSK, issued_at + 329)?;
    assert_eq!(
        accepted.checked.replay.retain_until_exclusive,
        issued_at + 330
    );

    let future_at_limit = support::preparse(&server, &envelope)?;
    assert!(
        future_at_limit
            .authenticate_at(&server, PSK, issued_at - 30)
            .is_ok()
    );

    let expired = support::preparse(&server, &envelope)?;
    assert_eq!(
        expired.authenticate_at(&server, PSK, issued_at + 330).err(),
        Some(Error::InvalidRequestTime)
    );

    let future = support::preparse(&server, &envelope)?;
    assert_eq!(
        future.authenticate_at(&server, PSK, issued_at - 31).err(),
        Some(Error::InvalidRequestTime)
    );
    Ok(())
}

#[test]
fn replay_admission_cannot_release_plaintext_at_or_after_expiry() -> Result<(), Error> {
    let (client, server) = engines()?;
    let issued_at = 1_900_000_000;
    let envelope = client
        .protect_at(&request(b"body"), issued_at)?
        .envelope()
        .to_vec();

    let before = support::preparse(&server, &envelope)?;
    let before = before.authenticate_at(&server, PSK, issued_at)?;
    let deadline = before.checked.replay.retain_until_exclusive;
    let _ = before.admit_at(true, deadline - 1)?;

    let expired = support::preparse(&server, &envelope)?;
    let expired = expired.authenticate_at(&server, PSK, issued_at)?;
    assert_eq!(
        expired.admit_at(true, deadline).err(),
        Some(Error::InvalidRequestTime)
    );
    Ok(())
}

#[test]
fn replay_decision_is_bound_to_its_authenticated_request() -> Result<(), Error> {
    let (client, server) = engines()?;
    let first = client.protect(&request(b"first"))?;
    let first = support::preparse(&server, first.envelope())?;
    let first = first.authenticate(&server, PSK)?;

    let second = client.protect(&request(b"second"))?;
    let second = support::preparse(&server, second.envelope())?;
    let second = second.authenticate(&server, PSK)?;

    assert_eq!(
        second
            .checked
            .token
            .admit(first.checked.replay.decision(true))
            .err(),
        Some(Error::ReplayDecisionMismatch)
    );
    let mut other_deadline = first.checked.replay;
    other_deadline.retain_until_exclusive += 1;
    assert_eq!(
        first
            .checked
            .token
            .admit(other_deadline.decision(true))
            .err(),
        Some(Error::ReplayDecisionMismatch)
    );
    Ok(())
}

#[test]
fn wrong_psk_fails_before_plaintext_release() -> Result<(), Error> {
    let (client, server) = engines()?;
    let protected = client.protect(&request(b"secret body"))?;
    let preparsed = support::preparse(&server, protected.envelope())?;
    assert_eq!(
        preparsed
            .authenticate(&server, b"wrong credential with enough bytes!!")
            .err(),
        Some(Error::AuthenticationFailed)
    );
    Ok(())
}

#[test]
fn malformed_and_tampered_envelopes_are_rejected() -> Result<(), Error> {
    let (client, server) = engines()?;
    let protected = client.protect(&request(b"secret body"))?;
    let (envelope, _) = protected.into_parts();

    assert_eq!(
        support::preparse(&server, &envelope[..20]).err(),
        Some(Error::MalformedEnvelope)
    );

    // START opens; the server finds the fault when it reads the rest, after admission.
    let mut trailing = envelope.clone();
    trailing.push(0);
    let checked = support::preparse(&server, &trailing)?.authenticate(&server, PSK)?;
    assert_eq!(checked.admit(true).err(), Some(Error::MalformedEnvelope));

    let mut tampered = envelope.clone();
    if let Some(last) = tampered.last_mut() {
        *last ^= 1;
    }
    let checked = support::preparse(&server, &tampered)?.authenticate(&server, PSK)?;
    assert_eq!(checked.admit(true).err(), Some(Error::AuthenticationFailed));
    Ok(())
}

#[test]
fn each_response_has_a_new_nonce() -> Result<(), Error> {
    let (client, server) = engines()?;
    let mut nonces = std::collections::HashSet::new();
    for _ in 0..16 {
        let (envelope, _) = client.protect(&request(b"one"))?.into_parts();
        let preparsed = support::preparse(&server, &envelope)?;
        let authenticated = preparsed.authenticate(&server, PSK)?;
        let opened = authenticated.admit(true)?;
        let envelope = opened.response.protect_finite(&response())?;
        assert_eq!(&envelope[..5], b"HHRP\x04");
        assert!(nonces.insert(envelope[5..53].to_vec()));
    }
    Ok(())
}

#[test]
fn invalid_headers_and_content_lengths_are_rejected_before_protection() -> Result<(), Error> {
    let (client, server) = engines()?;
    let mut invalid = request(b"body");
    invalid.headers[0].name = b"Content-Type".to_vec();
    assert_eq!(
        client.protect(&invalid).err(),
        Some(Error::InvalidConfiguration)
    );

    let mut framing = request(b"body");
    framing.headers[0] = HeaderField {
        name: b"content-length".to_vec(),
        value: b"3".to_vec(),
    };
    assert_eq!(
        client.protect(&framing).err(),
        Some(Error::InvalidConfiguration)
    );

    framing.headers = vec![
        HeaderField {
            name: b"content-length".to_vec(),
            value: b"4".to_vec(),
        },
        HeaderField {
            name: b"content-length".to_vec(),
            value: b"4".to_vec(),
        },
    ];
    assert_eq!(
        client.protect(&framing).err(),
        Some(Error::InvalidConfiguration)
    );

    let protected = client.protect(&request(b"body"))?;
    let preparsed = support::preparse(&server, protected.envelope())?;
    let authenticated = preparsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(
        opened
            .response
            .protect_finite(&Response {
                status: 204,
                headers: vec![HeaderField {
                    name: b"content-length".to_vec(),
                    value: b"0".to_vec(),
                }],
                body: Vec::new(),
            })
            .err(),
        Some(Error::InvalidConfiguration)
    );
    Ok(())
}

#[test]
fn secret_cannot_be_its_public_identifier() -> Result<(), Error> {
    let key_pair = generate_key_pair(KEY_ID)?;
    assert_eq!(
        Client::new(
            ServerKey::pinned(key_pair.public_key())?,
            PSK.to_vec(),
            PSK.to_vec(),
            Limits::default(),
        )
        .err(),
        Some(Error::InvalidConfiguration)
    );
    Ok(())
}
