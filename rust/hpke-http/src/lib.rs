//! Encrypt HTTP requests and check protected replies with HPKE.
//!
//! This crate is the engine and does no network I/O. You supply the HTTPS
//! transport, the lookup of the pre-shared key (PSK), and a store for replay IDs.
//! The [protocol specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
//! gives the exact bytes, the checks, and the
//! [HTTP fields](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding).
//! A server must also follow the
//! [server duties](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties).
//!
//! A protected message has three kinds of records: START holds the method or the
//! status, and the headers; DATA holds the body; END is the last one. The writer
//! compresses DATA with zstd when that makes it shorter, so the encrypted size depends
//! on the content: see the
//! [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits).
//! The PSK ID is public and untrusted until START passes its checks. An admitted request gives one
//! **response right**: an object that can encrypt one reply.
//!
//! # Keys
//!
//! Requests use HPKE with MLKEM1024-P384, HKDF-SHA384 and AES-256-GCM. A server
//! key comes to the client in a key record that a root key signed with
//! `id-MLDSA87-ECDSA-P384-SHA512` (RFC 10073). [`ServerKey::from_record`] checks
//! it against the [`TrustedRoots`] in the client. With no key GET, use
//! [`ServerKey::pinned`]. All key files are PEM text. An operator makes them with
//! [`generate_key_pair`] and the [`signing`] module, or with the command
//! `python -m hpke_http.keys`.
//! [`public_key_from_private`] makes the public key file from a server private
//! key file and the ID of this key.
//!
//! # Body source
//!
//! Choose the API for your body source:
//!
//! - `Client::protect` seals a complete request in memory; `Client::begin_stream`
//!   seals an upload in parts.
//! - The server has one path for both: `Server::stream_start_length` and
//!   `preparse_stream`, then `authenticate_stream` and `admit`. Then feed the rest to
//!   the reader, or call `StreamRequestOpener::read_to_end` for a body in memory.
//!
//! The server checks replay after START and keeps clear request data from the app
//! until the host admits replay. The host reports actual HTTP body EOF to `ResponseOpener`
//! after END. For server-sent events (SSE), the opener returns each checked block
//! as it arrives. For a finite reply (any other response), it returns the complete
//! reply only after EOF.
//!
//! In a browser build the standard clock does not work. Use the calls that end
//! with `_at` and give the time.
//!
//! # Complete transaction
//!
//! This example passes the bytes directly, in place of HTTP bodies. The fixed PSK
//! and `decision(true)` are example data: use a PSK with at least 32 bytes of
//! entropy, and the answer of your replay store. After a lost reply, follow the
//! [retry rules](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).
//!
//! ```
//! use hpke_http::{
//!     Client, Error, Limits, Method, Request, Response, Server, ServerKey, generate_key_pair,
//! };
//!
//! fn main() -> Result<(), hpke_http::Error> {
//!     let (private_key, public_key) = generate_key_pair(b"key-1")?.into_parts();
//!     let psk = b"example pre-shared key with 32 bytes!!";
//!     let client = Client::new(
//!         ServerKey::pinned(&public_key)?, psk.to_vec(), b"tenant-1".to_vec(), Limits::default(),
//!     )?;
//!     let server = Server::new(&private_key, &public_key, Limits::default())?;
//!     let request = Request {
//!         method: Method::Post,
//!         authority: b"api.example.test".to_vec(),
//!         path: b"/items".to_vec(),
//!         headers: Vec::new(),
//!         body: b"hello".to_vec(),
//!     };
//!     let (request_bytes, response_right) = client.protect(&request)?.into_parts();
//!     // The server reads START, finds the PSK by its ID, and reserves the replay ID.
//!     let start = server.stream_start_length(&request_bytes)?.ok_or(Error::MalformedEnvelope)?;
//!     let (start, rest) = request_bytes.split_at_checked(start).ok_or(Error::MalformedEnvelope)?;
//!     let parsed = server.preparse_stream(start)?;
//!     let authenticated = server.authenticate_stream(parsed.token, psk)?;
//!     let opened = authenticated.token.admit(authenticated.replay.decision(true))?;
//!     let (body, response) = opened.reader.read_to_end(rest)?;
//!     assert_eq!((opened.head.path, body), (request.path, request.body));
//!     let reply = Response { status: 200, headers: Vec::new(), body: b"ok".to_vec() };
//!     let reply_bytes = response.protect_finite(&reply)?;
//!     assert_eq!(response_right.open_finite(&reply_bytes)?, reply);
//!     Ok(())
//! }
//! ```
//!
//! # Streamed upload
//!
//! Send the request in this order:
//!
//! 1. Send the bytes from `begin_stream`.
//! 2. Send each record from `push`.
//! 3. Send the bytes from `finish`, then end the outer HTTP body.
//!
//! On the server, hold checked DATA until the HTTP body ends and `finish_eof`
//! checks END. This example passes bytes directly between client and server
//! in place of an HTTP transport. It accepts one replay decision.
//! The fixed PSK is example data. A host must provision a secret PSK and use
//! a shared atomic replay store:
//!
//! ```
//! use hpke_http::{
//!     Client, Error, Limits, Method, RequestHead, Server, ServerKey,
//!     StreamRequestOpener, StreamRequestRecord, generate_key_pair,
//! };
//!
//! fn feed(reader: &mut StreamRequestOpener, bytes: &[u8], body: &mut Vec<u8>) -> Result<(), Error> {
//!     let mut remaining = bytes;
//!     while !remaining.is_empty() {
//!         let (used, record) = reader.feed(remaining)?;
//!         remaining = &remaining[used..];
//!         if let Some(StreamRequestRecord::Data(part)) = record {
//!             body.extend_from_slice(&part);
//!         }
//!     }
//!     Ok(())
//! }
//!
//! fn main() -> Result<(), Error> {
//!     let (private_key, public_key) = generate_key_pair(b"key-1")?.into_parts();
//!     let psk = b"example pre-shared key with 32 bytes!!";
//!     let key = ServerKey::pinned(&public_key)?;
//!     let client = Client::new(key, psk.to_vec(), b"tenant-1".to_vec(), Limits::default())?;
//!     let server = Server::new(&private_key, &public_key, Limits::default())?;
//!     let head = RequestHead {
//!         method: Method::Post,
//!         authority: b"api.example.test".to_vec(),
//!         path: b"/upload".to_vec(),
//!         headers: Vec::new(),
//!     };
//!     let (mut writer, first) = client.begin_stream(&head)?;
//!     let parsed = server.preparse_stream(&first)?;
//!     let authenticated = server.authenticate_stream(parsed.token, psk)?;
//!     let opened = authenticated.token.admit(authenticated.replay.decision(true))?;
//!     let mut reader = opened.reader;
//!     let mut body = Vec::new();
//!     for part in [b"hello".as_slice(), b" world".as_slice()] {
//!         let mut remaining = part;
//!         while !remaining.is_empty() {
//!             let (used, record) = writer.push(remaining)?;
//!             remaining = &remaining[used..];
//!             if let Some(record) = record {
//!                 feed(&mut reader, &record, &mut body)?;
//!             }
//!         }
//!     }
//!     let (end, _response_right) = writer.finish()?;
//!     feed(&mut reader, &end, &mut body)?;
//!     let _server_response_right = reader.finish_eof()?;
//!     assert_eq!(body.as_slice(), b"hello world");
//!     Ok(())
//! }
//! ```
//!
//! # C code and AWS-LC
//!
//! The build needs a C compiler: for AWS-LC, except in browsers, and for zstd. On
//! `wasm32`, zstd needs a clang with the `wasm32` target and an `llvm-ar`: the one next
//! to that clang, or the one that `AR_wasm32_unknown_unknown` names.
//!
//! Do not build a client with the `fips` feature of `aws-lc-rs`. Cargo joins
//! the features of all crates, so another crate can set it. The FIPS module of
//! `aws-lc-fips-sys` refuses ML-DSA with a context, so [`ServerKey::from_record`]
//! refuses each key record, and `signing` cannot sign one. [`ServerKey::pinned`]
//! is not affected.
#![forbid(unsafe_code)]

#[cfg_attr(not(test), allow(dead_code))]
mod bhttp;
#[cfg_attr(not(test), allow(dead_code))]
mod chunk;
#[cfg_attr(not(test), allow(dead_code))]
mod client;
mod codec;
#[cfg_attr(not(test), allow(dead_code))]
mod coding;
mod compression;
#[cfg_attr(not(test), allow(dead_code))]
mod content;
#[cfg(test)]
mod corpus_tests;
mod crypto;
#[cfg_attr(not(test), allow(dead_code))]
mod date;
mod engine;
#[cfg_attr(not(test), allow(dead_code))]
mod envelope;
mod error;
#[cfg(test)]
mod exchange_tests;
mod hpke;
mod keys;
mod limits;
mod message;
mod method;
mod pem;
mod record;
mod response;
#[cfg_attr(not(test), allow(dead_code))]
mod server;
mod signature;
#[cfg(not(target_arch = "wasm32"))]
pub mod signing;
mod sse;
mod varint;

pub use engine::{
    AuthenticatedStreamRequest, Client, CredentialRequest, OpenedStreamRequest,
    PreparsedStreamRequest, ProtectedRequest, ReplayDecision, ReplayRequest, ResponseCapability,
    ResponseToken, STREAM_DATA_LEN, Server, StreamReplayToken, StreamRequestOpener,
    StreamRequestRecord, StreamRequestSealer, StreamStartToken, check_client,
};
pub use error::Error;
pub use keys::{
    KeyPair, MAX_KEY_RECORD_LEN, ServerKey, TrustedRoots, generate_key_pair,
    public_key_from_private,
};
pub use limits::{
    HARD_MAX_BODY_LEN, HARD_MAX_HEADER_BYTES, HARD_MAX_HEADER_COUNT, HARD_MAX_ID_LEN,
    HARD_MAX_REQUEST_BYTES, HARD_MAX_TARGET_LEN, Limits,
};
pub use message::{CONNECTION_FIELDS, HeaderField, Request, RequestHead, Response};
pub use method::Method;
pub use response::{ResponseHead, ResponseMode, ResponseOpener, ResponseRecord, ResponseSealer};
pub use sse::SseSplitter;

/// Language-neutral protocol identifier.
pub const PROTOCOL_ID: &str = "hpke-http/4";
/// Version of this crate. Each binding refuses an engine of another version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// `Content-Type` of the outer POST.
pub const REQUEST_MEDIA_TYPE: &str = "message/hpke-http-request";
/// `Content-Type` of the outer reply.
pub const RESPONSE_MEDIA_TYPE: &str = "message/hpke-http-response";
/// `Content-Type` of a key record.
pub const KEY_RECORD_MEDIA_TYPE: &str = "application/octet-stream";
/// Life of a request in seconds (five minutes). The server adds [`CLOCK_SKEW_SECS`] to it.
pub const REQUEST_LIFETIME_SECS: u64 = 300;
/// Maximum accepted client/server clock difference (30 seconds).
pub const CLOCK_SKEW_SECS: u64 = 30;
