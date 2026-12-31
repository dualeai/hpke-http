//! Whole messages in memory, for the integration tests and the benchmarks.
#![allow(dead_code)]

use hpke_http::{
    Error, RequestHead, RequestStart, Response, ResponsePart, ResponseReader, ResponseRight,
    Server, StartReader,
};

/// Read the start. Gives the bytes after it too.
pub fn start(mut wire: &[u8]) -> Result<(RequestStart, &[u8]), Error> {
    let mut reader = StartReader::default();
    let start = match reader.feed(&mut wire)? {
        Some(start) => start,
        None => reader.finish()?,
    };
    Ok((start, wire))
}

/// All steps of the server, with a replay store that has no entry.
pub fn open(
    server: &Server,
    wire: &[u8],
    psk: &[u8],
) -> Result<(RequestHead, Vec<u8>, ResponseRight), Error> {
    let (start, rest) = start(wire)?;
    let admitted = server.authenticate(start, Some(psk))?.admit(true)?;
    let body = admitted.reader.read_to_end(rest)?;
    Ok((admitted.head, body, admitted.right))
}

/// Read a whole finite reply.
pub fn read_finite(mut reader: ResponseReader, mut wire: &[u8]) -> Result<Response, Error> {
    if reader.feed(&mut wire)?.is_some() {
        return Err(Error::MalformedEnvelope);
    }
    let part = reader.finish()?;
    match (part, reader.finish()?) {
        (Some(ResponsePart::Finite(response)), None) => Ok(response),
        _ => Err(Error::MalformedEnvelope),
    }
}
