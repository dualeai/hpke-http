//! The one server path for a whole request in memory, shared by the integration tests.
//!
//! Each step is a public engine call: `stream_start_length`, `preparse_stream`,
//! `authenticate_stream(_at)`, `admit(_at)`, and `read_to_end`.
#![allow(dead_code)]

use hpke_http::{
    AuthenticatedStreamRequest, Error, OpenedStreamRequest, PreparsedStreamRequest, Request,
    ResponseCapability, Server,
};

/// START, read before the PSK lookup, and the bytes after it.
pub struct Preparsed<'a> {
    pub parsed: PreparsedStreamRequest,
    pub rest: &'a [u8],
}

/// Authenticated START, before replay admission, and the bytes after it.
pub struct Authenticated<'a> {
    pub checked: AuthenticatedStreamRequest,
    pub rest: &'a [u8],
}

/// The whole request and its one-use response right.
pub struct Opened {
    pub request: Request,
    pub response: ResponseCapability,
}

/// Read START of a whole request.
pub fn preparse<'a>(server: &Server, wire: &'a [u8]) -> Result<Preparsed<'a>, Error> {
    let first = server
        .stream_start_length(wire)?
        .and_then(|length| wire.get(..length))
        .ok_or(Error::MalformedEnvelope)?;
    Ok(Preparsed {
        parsed: server.preparse_stream(first)?,
        rest: &wire[first.len()..],
    })
}

impl<'a> Preparsed<'a> {
    pub fn authenticate(self, server: &Server, psk: &[u8]) -> Result<Authenticated<'a>, Error> {
        Ok(Authenticated {
            checked: server.authenticate_stream(self.parsed.token, psk)?,
            rest: self.rest,
        })
    }

    pub fn authenticate_at(
        self,
        server: &Server,
        psk: &[u8],
        now_unix_s: u64,
    ) -> Result<Authenticated<'a>, Error> {
        Ok(Authenticated {
            checked: server.authenticate_stream_at(self.parsed.token, psk, now_unix_s)?,
            rest: self.rest,
        })
    }
}

impl Authenticated<'_> {
    /// Admit with the replay result `admitted` for this request, then read the body.
    pub fn admit(self, admitted: bool) -> Result<Opened, Error> {
        let decision = self.checked.replay.decision(admitted);
        read(self.checked.token.admit(decision)?, self.rest)
    }

    /// Admit at a fixed time, with the replay result `admitted` for this request.
    pub fn admit_at(self, admitted: bool, now_unix_s: u64) -> Result<Opened, Error> {
        let decision = self.checked.replay.decision(admitted);
        read(
            self.checked.token.admit_at(decision, now_unix_s)?,
            self.rest,
        )
    }
}

fn read(opened: OpenedStreamRequest, rest: &[u8]) -> Result<Opened, Error> {
    let OpenedStreamRequest { head, reader } = opened;
    let (body, response) = reader.read_to_end(rest)?;
    Ok(Opened {
        request: Request {
            method: head.method,
            authority: head.authority,
            path: head.path,
            headers: head.headers,
            body,
        },
        response,
    })
}

/// All steps, with an admitted replay result.
pub fn open(server: &Server, wire: &[u8], psk: &[u8]) -> Result<Opened, Error> {
    preparse(server, wire)?
        .authenticate(server, psk)?
        .admit(true)
}
