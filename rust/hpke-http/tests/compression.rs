//! Native zstd coding applies to clear DATA before encryption.

mod support;

use hpke_http::{
    Client, Error, Limits, Method, Request, Response, Server, ServerKey, generate_key_pair,
};

const PSK: &[u8] = b"a 32-byte minimum upload credential";

fn pair(limits: Limits) -> Result<(Client, Server), Error> {
    let (private_key, public_key) = generate_key_pair(b"key")?.into_parts();
    Ok((
        Client::new(
            ServerKey::pinned(&public_key)?,
            PSK.to_vec(),
            b"psk".to_vec(),
            limits,
        )?,
        Server::new(&private_key, &public_key, limits)?,
    ))
}

fn request(body: Vec<u8>) -> Request {
    Request {
        method: Method::Post,
        authority: b"api.example.test".to_vec(),
        path: b"/coded".to_vec(),
        headers: Vec::new(),
        body,
    }
}

#[test]
fn request_and_reply_auto_compress_before_encryption() -> Result<(), Error> {
    let (client, server) = pair(Limits::default())?;
    let clear = request(vec![b'a'; 16 * 1024]);
    let protected = client.protect(&clear)?;
    assert!(protected.envelope().len() < clear.body.len());
    let parsed = support::preparse(&server, protected.envelope())?;
    let authenticated = parsed.authenticate(&server, PSK)?;
    let opened = authenticated.admit(true)?;
    assert_eq!(opened.request, clear);
    let reply = Response {
        status: 200,
        headers: Vec::new(),
        body: vec![b'b'; 16 * 1024],
    };
    let wire = opened.response.protect_finite(&reply)?;
    assert!(wire.len() < reply.body.len());
    assert_eq!(protected.into_parts().1.open_finite(&wire)?, reply);
    Ok(())
}

#[test]
fn complete_server_helper_bounds_decoded_body_before_append() -> Result<(), Error> {
    let (private_key, public_key) = generate_key_pair(b"key")?.into_parts();
    let client_limits = Limits {
        max_body_len: 128 * 1024,
        ..Limits::default()
    };
    let server_limits = Limits {
        max_body_len: 32,
        ..Limits::default()
    };
    let client = Client::new(
        ServerKey::pinned(&public_key)?,
        PSK.to_vec(),
        b"psk".to_vec(),
        client_limits,
    )?;
    let server = Server::new(&private_key, &public_key, server_limits)?;
    let protected = client.protect(&request(vec![b'a'; 128 * 1024]))?;
    assert!(protected.envelope().len() < 4096);
    // The limit applies when the body is read, after replay admission.
    let checked = support::preparse(&server, protected.envelope())?.authenticate(&server, PSK)?;
    assert_eq!(checked.admit(true).err(), Some(Error::LimitExceeded));
    Ok(())
}
