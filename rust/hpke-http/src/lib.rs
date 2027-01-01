//! Encrypt and check HTTP requests, replies and WebSocket messages with HPKE.
//!
//! This crate is the engine and does no network I/O. You supply the HTTPS
//! transport, the lookup of the pre-shared key (PSK), and a store for replay IDs.
//! The [protocol specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md)
//! gives the exact bytes, the checks, and the
//! [HTTP fields](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#https-binding).
//! A server must also follow the
//! [server duties](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties).
//!
//! A protected message is Oblivious HTTP (RFC 9458) in the chunked form, with HPKE in PSK mode. The
//! writer compresses the content with zstd, so the encrypted size depends on the content: see the
//! [protection limits](https://github.com/dualeai/hpke-http/blob/main/README.md#protection-limits).
//! The PSK ID is public, and nothing proves it until [`Server::authenticate`] returns.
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
//! # Steps
//!
//! The client:
//!
//! 1. [`Client::protect`] protects a whole request. [`Client::begin`] starts an upload in parts. Both
//!    give a [`ResponseReader`] for the one reply.
//! 2. Give the bytes of the reply to [`ResponseReader::feed`], and call [`ResponseReader::finish`] at the
//!    end of the outer body. For server-sent events (SSE), the reader gives the head and then the clear
//!    bytes of each chunk as it arrives. For a finite reply (any other reply), it gives the whole reply
//!    only at the end.
//!
//! The server:
//!
//! 1. [`StartReader`] reads the start of the request from body parts of any size. If the body ends before
//!    [`StartReader::feed`] gives the start, call [`StartReader::finish`]: a short request gives it only there.
//! 2. [`Server::authenticate`] checks it with the PSK that you find with [`RequestStart::psk_id`].
//! 3. Reserve [`Authenticated::replay_id`] in your replay store, and give the answer to
//!    [`Authenticated::admit`]. If the store fails, call [`Authenticated::refuse`] with 503. No clear
//!    byte leaves the engine before that.
//! 4. Compare [`RequestHead::authority`] and [`RequestHead::path`] with your policy.
//! 5. [`RequestReader`] reads the body. Give the request to the app only after its end. If the head has no
//!    `content-length` and the clear body is not empty, add its size.
//! 6. [`ResponseRight`] protects one reply: a whole one, or SSE event by event.
//!
//! Steps 1 to 3 can end with a [`Refusal`]. It has what you send: a plain status, or a protected reply.
//! To refuse the request in a later step, protect a reply with a status and nothing more. A proxy sees
//! status 200 for each protected refusal, so write its status and [`Refusal::error`] to your log.
//! If you reply before the end of the outer body, your HTTP server must then read the rest and drop it
//! for a limited time, or close the connection: see "Resources" in the
//! [server duties](https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties).
//!
//! In a browser build the standard clock does not work. Use the methods whose names end in `_at`, such
//! as [`Client::protect_at`], and give the time.
//!
//! # Complete transaction
//!
//! This example passes the bytes directly, in place of HTTP bodies. The fixed PSK
//! and `admit(true)` are example data: use a PSK of 48 random bytes, and the
//! answer of your replay store. After a lost reply, follow the
//! [retry rules](https://github.com/dualeai/hpke-http/blob/main/README.md#retry-safety).
//!
//! ```
//! use hpke_http::{
//!     Client, Limits, Method, RequestHead, ResponsePart, Server, ServerKey, StartReader,
//!     generate_key_pair,
//! };
//!
//! fn main() -> Result<(), hpke_http::Error> {
//!     let (private_key, public_key) = generate_key_pair(26)?.into_parts();
//!     let psk = b"example pre-shared key with 48 bytes, not random!";
//!     let key = ServerKey::pinned(&public_key)?;
//!     let client = Client::new(key, psk.to_vec(), b"tenant-1".to_vec(), Limits::default())?;
//!     let server = Server::new(&private_key, &public_key, Limits::default())?;
//!
//!     let head = RequestHead {
//!         method: Method::Post,
//!         authority: b"api.example.test".to_vec(),
//!         path: b"/items".to_vec(),
//!         headers: Vec::new(),
//!     };
//!     let (request_body, mut reply) = client.protect(&head, b"hello")?;
//!
//!     // The server gives each part of the body to `feed`. This small request ends in its first chunk.
//!     let (mut start, mut rest) = (StartReader::default(), &request_body[..]);
//!     let start = match start.feed(&mut rest)? {
//!         Some(start) => start,
//!         None => start.finish()?,
//!     };
//!     assert_eq!(start.psk_id(), b"tenant-1");
//!     let admitted = server.authenticate(start, Some(psk))?.admit(true)?;
//!     assert_eq!(admitted.head.path, head.path);
//!     assert_eq!(admitted.reader.read_to_end(rest)?, b"hello");
//!     let reply_body = admitted.right.protect(200, &[], b"ok")?;
//!
//!     assert_eq!(reply.feed(&mut &reply_body[..])?, None);
//!     let Some(ResponsePart::Finite(response)) = reply.finish()? else {
//!         return Err(hpke_http::Error::MalformedEnvelope);
//!     };
//!     assert_eq!((response.status, response.body), (200, b"ok".to_vec()));
//!     Ok(())
//! }
//! ```
//!
//! # Upload and server-sent events
//!
//! The first bytes of an upload hold the whole head, so the server can answer before the upload ends.
//! `clear` holds the checked parts until `finish` says that the request is whole:
//!
//! ```
//! use hpke_http::{
//!     Client, Error, HeaderField, Limits, Method, RequestHead, ResponsePart, Server, ServerKey,
//!     StartReader, generate_key_pair,
//! };
//!
//! fn main() -> Result<(), Error> {
//!     let (private_key, public_key) = generate_key_pair(26)?.into_parts();
//!     let psk = b"example pre-shared key with 48 bytes, not random!";
//!     let key = ServerKey::pinned(&public_key)?;
//!     let client = Client::new(key, psk.to_vec(), b"tenant-1".to_vec(), Limits::default())?;
//!     let server = Server::new(&private_key, &public_key, Limits::default())?;
//!     let head = RequestHead {
//!         method: Method::Post,
//!         authority: b"api.example.test".to_vec(),
//!         path: b"/upload".to_vec(),
//!         headers: Vec::new(),
//!     };
//!     let (mut writer, mut reply, first) = client.begin(&head)?;
//!
//!     let start = StartReader::default().feed(&mut &first[..])?;
//!     let start = start.ok_or(Error::MalformedEnvelope)?;
//!     let mut admitted = server.authenticate(start, Some(psk))?.admit(true)?;
//!     let mut clear = Vec::new();
//!     for part in [writer.push(b"hello")?, writer.push(b" world")?, writer.finish()?] {
//!         let mut part = &part[..];
//!         while let Some(checked) = admitted.reader.feed(&mut part)? {
//!             clear.extend(checked);
//!         }
//!     }
//!     while let Some(checked) = admitted.reader.finish()? {
//!         clear.extend(checked);
//!     }
//!     assert_eq!(clear, b"hello world");
//!
//!     let headers = [HeaderField {
//!         name: b"content-type".to_vec(),
//!         value: b"text/event-stream".to_vec(),
//!     }];
//!     let (mut events, first) = admitted.right.begin(200, &headers)?;
//!     assert!(matches!(reply.feed(&mut &first[..])?, Some(ResponsePart::Head(_))));
//!     let event = events.seal_event(b"data: one\n\n")?;
//!     let part = reply.feed(&mut &event[..])?;
//!     assert_eq!(part, Some(ResponsePart::Sse(b"data: one\n\n".to_vec())));
//!     assert_eq!(reply.feed(&mut &events.finish()?[..])?, None);
//!     assert_eq!(reply.finish()?, None);
//!     Ok(())
//! }
//! ```
//!
//! # WebSocket
//!
//! A **socket** is a protected WebSocket. It runs inside an outer WebSocket with the subprotocol
//! [`SOCKET_PROTOCOL`], and each outer message is binary. [`Client::connect`] gives the first one, and
//! [`Server::authenticate_socket`] checks it. After the answer, each side has a [`SocketWriter`] and a
//! [`SocketReader`]. The timers and the close codes are the work of your code: see the
//! [protocol specification](https://github.com/dualeai/hpke-http/blob/main/PROTOCOL.md#socket).
//!
//! ```
//! use hpke_http::{
//!     Client, Error, Limits, RequestStart, Server, ServerKey, SocketAnswer, SocketEvent, SocketHead,
//!     SocketMessage, generate_key_pair,
//! };
//!
//! fn main() -> Result<(), Error> {
//!     let (private_key, public_key) = generate_key_pair(26)?.into_parts();
//!     let psk = b"example pre-shared key with 48 bytes, not random!";
//!     let key = ServerKey::pinned(&public_key)?;
//!     let client = Client::new(key, psk.to_vec(), b"tenant-1".to_vec(), Limits::default())?;
//!     let server = Server::new(&private_key, &public_key, Limits::default())?;
//!     let head = SocketHead {
//!         authority: b"api.example.test".to_vec(),
//!         path: b"/chat".to_vec(),
//!         headers: Vec::new(),
//!     };
//!     let (opening, first) = client.connect(&head)?;
//!
//!     let start = RequestStart::from_message(&first)?;
//!     let socket = server.authenticate_socket(start, Some(psk))?.admit(true)?;
//!     assert_eq!(socket.head.path, head.path);
//!     let (mut from_client, _, first) = socket.accept(&[])?;
//!
//!     let SocketAnswer::Open { mut writer, .. } = opening.read(&first)? else {
//!         return Err(Error::MalformedEnvelope);
//!     };
//!     // A long message has more than one frame: call `send` again with the number that it gives.
//!     let (message, next) = writer.send(SocketMessage::Text("hello"), 0)?;
//!     assert_eq!(next, None);
//!     let event = from_client.read(&message)?;
//!     assert_eq!(event, Some(SocketEvent::Text("hello".into())));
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

/// `Debug` with the name alone, because the content can be secret.
macro_rules! opaque_debug {
    ($($name:ident),+) => {$(
        impl std::fmt::Debug for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.debug_struct(stringify!($name)).finish_non_exhaustive()
            }
        }
    )+};
}

mod bhttp;
mod chunk;
mod client;
mod coding;
mod content;
mod crypto;
mod date;
mod envelope;
mod error;
#[cfg(test)]
mod exchange_tests;
mod frame;
mod hpke;
mod keys;
mod limits;
mod message;
mod method;
mod pem;
mod server;
mod signature;
#[cfg(not(target_arch = "wasm32"))]
pub mod signing;
mod socket;
mod sse;
mod varint;
#[cfg(test)]
mod vectors;

pub use client::{Client, RequestWriter, ResponseHead, ResponsePart, ResponseReader, check_client};
pub use error::Error;
pub use keys::{
    KeyPair, MAX_KEY_RECORD_LEN, ServerKey, TrustedRoots, generate_key_pair,
    public_key_from_private,
};
pub use limits::{
    HARD_MAX_BODY_LEN, HARD_MAX_HEADER_BYTES, HARD_MAX_HEADER_COUNT, HARD_MAX_ID_LEN,
    HARD_MAX_REQUEST_BYTES, HARD_MAX_TARGET_LEN, Limits,
};
pub use message::{CONNECTION_FIELDS, HeaderField, RequestHead, Response};
pub use method::Method;
pub use server::{
    Admitted, Authenticated, Refusal, RequestReader, RequestStart, ResponseRight, ResponseWriter,
    Server, StartReader,
};
pub use socket::{
    AdmittedSocket, MAX_CLIENT_MESSAGE, MAX_SERVER_MESSAGE, SOCKET_CLOSE_SECS,
    SOCKET_LIFETIME_SECS, SOCKET_OPEN_SECS, SOCKET_PING_SECS, SOCKET_PINGS, SOCKET_PROTOCOL,
    SocketAnswer, SocketEvent, SocketFault, SocketHead, SocketMessage, SocketOpening, SocketReader,
    SocketWriter,
};
pub use sse::SseSplitter;

/// Language-neutral protocol identifier.
pub const PROTOCOL_ID: &str = "hpke-http/6";
/// Version of this crate. Each binding refuses an engine of another version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// `Content-Type` of the outer POST.
pub const REQUEST_MEDIA_TYPE: &str = "message/vnd.dualeai.hpke-http-req";
/// `Content-Type` of the outer reply.
pub const RESPONSE_MEDIA_TYPE: &str = "message/vnd.dualeai.hpke-http-res";
/// `Content-Type` of a key record.
pub const KEY_RECORD_MEDIA_TYPE: &str = "application/octet-stream";
/// Life of a request in seconds (five minutes). The server adds [`CLOCK_SKEW_SECS`] to it.
pub const REQUEST_LIFETIME_SECS: u64 = 300;
/// Largest clock difference between the client and the server, in seconds.
pub const CLOCK_SKEW_SECS: u64 = 30;
