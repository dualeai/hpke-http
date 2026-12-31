//! A socket: both directions of one exchange (PROTOCOL.md, "Socket"). The host opens the outer WebSocket,
//! moves its messages, and owns the timers.

use std::fmt;

use crate::{
    Authenticated, Client, Error, HARD_MAX_ID_LEN, HeaderField, Limits, Method, Refusal,
    RequestStart, Response, ResponsePart, ResponseReader, ResponseRight, Server, StartReader,
    bhttp::{self, Field, Form},
    chunk::{ChunkOpener, ChunkSealer, Length, MAX_CIPHERTEXT, MAX_PLAINTEXT},
    client::read_head,
    crypto::{Secret, random},
    date::unix_time_seconds,
    envelope::{IDS_LEN, RESPONSE_NONCE_LEN, ReplySecret, SOCKET},
    frame::{self, Frame, MASK_LEN, MAX_CONTROL, Opcode, max_payload},
    hpke::{ENC_LEN, Opener},
    message::{self, decode_error, values},
    server::read_date,
};

/// Subprotocol of the outer WebSocket (`Sec-WebSocket-Protocol`).
pub const SOCKET_PROTOCOL: &str = "hpke-http-6";
/// Largest outer message of a client, which is its first one. The PSK ID has its length in front.
pub const MAX_CLIENT_MESSAGE: usize = IDS_LEN + 2 + HARD_MAX_ID_LEN + ENC_LEN + MAX_LATER_MESSAGE;
/// Largest outer message of a server, which is its first one.
pub const MAX_SERVER_MESSAGE: usize = RESPONSE_NONCE_LEN + MAX_LATER_MESSAGE;
/// The length of a chunk, and the chunk.
const MAX_LATER_MESSAGE: usize = 4 + MAX_CIPHERTEXT;
/// A server closes a socket with no first message after this time.
pub const SOCKET_OPEN_SECS: u64 = 10;
/// A side waits this time for the final chunk of its peer, after it sent its own. A side that must end the
/// socket at once also has this time to send its own.
pub const SOCKET_CLOSE_SECS: u64 = 10;
/// A side sends a ping after this time with no outer message from its peer.
pub const SOCKET_PING_SECS: u64 = 20;
/// This many pings with no outer message after them end the socket. The complete time is also the limit for each
/// message that waits in front of the Close of an app.
pub const SOCKET_PINGS: u32 = 3;
/// Longest life of a socket. The server sends Close 1001 before, so that the socket ends in this time.
pub const SOCKET_LIFETIME_SECS: u64 = 3600;

const PROTOCOL: Field<'static> = (b":protocol", b"websocket");
const VERSION: Field<'static> = (b"sec-websocket-version", b"13");
const SUBPROTOCOL: &str = "sec-websocket-protocol";
const EXTENSIONS: &str = "sec-websocket-extensions";

/// The head of a socket request: from the app on the client, and checked on the server.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SocketHead {
    /// URI authority, such as `api.example.com`.
    pub authority: Vec<u8>,
    /// Path and optional query, beginning with `/`.
    pub path: Vec<u8>,
    /// Ordered fields, such as `sec-websocket-protocol` and `origin`.
    pub headers: Vec<HeaderField>,
}

opaque_debug!(SocketOpening, AdmittedSocket, SocketReader, SocketWriter);

fn has(headers: &[HeaderField], name: &str) -> bool {
    values(headers, name).next().is_some()
}

/// What the 200 can say (RFC 6455, section 4.1): one subprotocol that the client asked for, or none, and no
/// extension. A socket has no content coding.
fn good_answer(asked: &[HeaderField], answer: &[HeaderField]) -> bool {
    let mut chosen = values(answer, SUBPROTOCOL);
    let good = match (chosen.next(), chosen.next()) {
        (None, _) => true,
        (Some(chosen), None) => values(asked, SUBPROTOCOL)
            .flat_map(|names| names.split(|byte| *byte == b','))
            .any(|name| !chosen.is_empty() && name.trim_ascii() == chosen),
        _ => false,
    };
    good && !has(answer, EXTENSIONS) && !has(answer, "content-encoding")
}

/// Read the one chunk of an outer message. Gives its ciphertext, and whether it is the final chunk.
fn one_chunk(message: &[u8]) -> Result<(Vec<u8>, bool), Error> {
    let (length, width) = Length::read(message)?.ok_or(Error::MalformedEnvelope)?;
    let chunk = &message[width..];
    match length {
        Length::Exact(size) if chunk.len() == size => Ok((chunk.to_vec(), false)),
        Length::ToEnd if chunk.len() <= MAX_CIPHERTEXT => Ok((chunk.to_vec(), true)),
        _ => Err(Error::MalformedEnvelope),
    }
}

impl Client {
    /// Start a socket at the time of the platform clock. Gives the state that waits for the answer, and the
    /// first outer message.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] or [`Error::LimitExceeded`] for a bad head: the library
    /// writes the date, the version and no extension itself. The other errors are those of
    /// [`Client::begin`].
    pub fn connect(&self, head: &SocketHead) -> Result<(SocketOpening, Vec<u8>), Error> {
        self.connect_at(head, unix_time_seconds()?)
    }

    /// [`Self::connect`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::connect`].
    pub fn connect_at(
        &self,
        head: &SocketHead,
        now_unix_s: u64,
    ) -> Result<(SocketOpening, Vec<u8>), Error> {
        let own = ["content-length", "sec-websocket-version", EXTENSIONS];
        if own.iter().any(|name| has(&head.headers, name)) {
            return Err(Error::InvalidConfiguration);
        }
        let mut app = vec![HeaderField {
            name: VERSION.0.to_vec(),
            value: VERSION.1.to_vec(),
        }];
        app.extend_from_slice(&head.headers);
        // The server counts the field in front too.
        let limits = Limits {
            max_header_count: self.limits.max_header_count.saturating_sub(1),
            max_header_bytes: (self.limits.max_header_bytes)
                .saturating_sub(PROTOCOL.0.len() + PROTOCOL.1.len()),
            ..self.limits
        };
        let date = self.start(Method::Get, &head.authority, &head.path, now_unix_s)?;
        let fields = message::sent_fields(&app, Some(date), false, limits)?;
        let text = bhttp::write_request(
            b"CONNECT",
            &head.authority,
            &head.path,
            std::iter::once(PROTOCOL).chain(message::pairs(&fields)),
        )?;
        let (sealer, secret, first) = self.seal(&SOCKET, &text, false)?;
        let opening = SocketOpening {
            sealer,
            secret,
            asked: head.headers.clone(),
            limits: self.limits,
        };
        Ok((opening, first))
    }
}

/// A client socket that waits for the first message of the server. Send nothing until then.
pub struct SocketOpening {
    sealer: ChunkSealer,
    secret: ReplySecret,
    /// The fields of the app in the request.
    asked: Vec<HeaderField>,
    limits: Limits,
}

/// The answer of the server.
#[derive(Debug)]
pub enum SocketAnswer {
    /// The socket is open.
    Open {
        /// Fields of the 200, such as `sec-websocket-protocol`.
        headers: Vec<HeaderField>,
        /// Reads the later messages of the server.
        reader: SocketReader,
        /// Writes the later messages of the client.
        writer: SocketWriter,
    },
    /// The app or the server refused the socket. The server closes the outer WebSocket.
    Refused(Response),
}

impl SocketOpening {
    /// Read the first message of the server.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AuthenticationFailed`], [`Error::MalformedEnvelope`] or [`Error::LimitExceeded`] for
    /// an answer that is not good. Then send nothing, and close the outer WebSocket with 4400.
    pub fn read(self, message: &[u8]) -> Result<SocketAnswer, Error> {
        let (nonce, chunk) = message
            .split_first_chunk::<RESPONSE_NONCE_LEN>()
            .ok_or(Error::MalformedEnvelope)?;
        let (chunk, last) = one_chunk(chunk)?;
        if last {
            let mut reader = ResponseReader::new(self.secret, Method::Get, self.limits);
            // The final chunk ends with the message, so this only stores it.
            reader.feed(&mut &message[..])?;
            return match reader.finish()? {
                Some(ResponsePart::Finite(response)) if response.status >= 300 => {
                    Ok(SocketAnswer::Refused(response))
                }
                _ => Err(Error::MalformedEnvelope),
            };
        }
        let (key, nonce) = self.secret.keys(nonce)?;
        let mut opener = ChunkOpener::new(Opener::new(&key, nonce)?);
        let text = opener.open(chunk, false)?;
        let (head, rest) = read_head(&text, false, self.limits)?;
        let good = head.status == 200
            && rest.form == Form::Indeterminate
            && rest.at == text.len()
            && good_answer(&self.asked, &head.headers);
        if !good {
            return Err(Error::MalformedEnvelope);
        }
        Ok(SocketAnswer::Open {
            headers: head.headers,
            reader: SocketReader::new(Box::new(opener), false, self.limits),
            writer: SocketWriter::new(Box::new(self.sealer), true),
        })
    }
}

impl RequestStart {
    /// Read the first message of a client socket. It holds the whole start.
    ///
    /// # Errors
    ///
    /// Returns a plain refusal, status 400, for a message that is no start or has more after it.
    pub fn from_message(message: &[u8]) -> Result<Self, Refusal> {
        let (mut reader, mut input) = (StartReader::default(), message);
        let start = match reader.feed(&mut input)? {
            Some(start) => start,
            None => reader.finish()?,
        };
        if input.is_empty() {
            Ok(start)
        } else {
            Err(Refusal::plain(400, Error::MalformedEnvelope))
        }
    }
}

impl Refusal {
    /// The code with which a server closes the outer WebSocket after this refusal of a socket. It
    /// sends [`Self::reply`] first, if there is one.
    #[must_use]
    pub const fn close_code(&self) -> u16 {
        match (&self.reply, self.status) {
            (Some(_), _) => 1000,
            (None, 400) => 4400,
            (None, 422) => 4422,
            // A fault of the server itself.
            _ => 1011,
        }
    }
}

impl Server {
    /// [`Self::authenticate`] for a socket. Give it a start of [`RequestStart::from_message`].
    ///
    /// # Errors
    ///
    /// The errors of [`Self::authenticate`]. Close the outer WebSocket with
    /// [`Refusal::close_code`].
    pub fn authenticate_socket(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
    ) -> Result<Authenticated<AdmittedSocket>, Refusal> {
        self.authenticate_socket_with(start, psk, || Ok((unix_time_seconds()?, random()?)))
    }

    /// [`Self::authenticate_socket`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::authenticate_socket`].
    pub fn authenticate_socket_at(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
        now_unix_s: u64,
    ) -> Result<Authenticated<AdmittedSocket>, Refusal> {
        self.authenticate_socket_with(start, psk, || Ok((now_unix_s, random()?)))
    }

    pub(crate) fn authenticate_socket_with(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
        source: impl FnOnce() -> Result<(u64, Secret<RESPONSE_NONCE_LEN>), Error>,
    ) -> Result<Authenticated<AdmittedSocket>, Refusal> {
        self.open(&SOCKET, start, psk, source, |chunk0, opener, right| {
            let read = opener
                // A socket goes on after chunk 0.
                .ok_or(Error::MalformedEnvelope)
                .and_then(|opener| Ok((opener, read_socket_head(&chunk0, self.limits)?)));
            let (opener, (head, issued)) = match read {
                Ok(read) => read,
                Err(error) => return Err(Refusal::protected(right, 400, error)),
            };
            if values(&head.headers, "sec-websocket-version").ne([VERSION.1]) {
                // RFC 6455, section 4.4: name the version that the server supports.
                let error = Error::MalformedEnvelope;
                return Err(Refusal::with_content(right, 400, error, &[VERSION], &[]));
            }
            let opener = Box::new(opener);
            Ok((
                AdmittedSocket {
                    head,
                    opener,
                    right,
                },
                issued,
            ))
        })
    }
}

/// Step 3 for a socket. Gives the time of the `date` field too, if it is a date.
fn read_socket_head(chunk0: &[u8], limits: Limits) -> Result<(SocketHead, Option<u64>), Error> {
    let (raw, rest) = bhttp::read_request(chunk0, false, limits)?;
    let (first, fields) = raw.fields.split_first().ok_or(Error::MalformedEnvelope)?;
    let good = *first == PROTOCOL
        && raw.method == b"CONNECT"
        && raw.scheme == b"https"
        && rest.form == Form::Indeterminate
        && rest.at == chunk0.len();
    message::validate_target(Method::Get, raw.authority, raw.path, limits).map_err(decode_error)?;
    let headers = message::received_fields(fields)?;
    let issued = read_date(&headers)?;
    if !good
        || values(&headers, "sec-websocket-version").count() != 1
        || has(&headers, "content-length")
        || has(&headers, "content-encoding")
    {
        return Err(Error::MalformedEnvelope);
    }
    let head = SocketHead {
        authority: raw.authority.to_vec(),
        path: raw.path.to_vec(),
        headers,
    };
    Ok((head, issued))
}

/// A socket request that the replay store accepted. Compare the authority and the path with your policy, and
/// ask the app.
pub struct AdmittedSocket {
    /// The head, with the `date` and the version in front of the fields of the app.
    pub head: SocketHead,
    opener: Box<ChunkOpener>,
    right: ResponseRight,
}

impl From<AdmittedSocket> for ResponseRight {
    fn from(socket: AdmittedSocket) -> Self {
        socket.right
    }
}

/// For a host that does not send another answer.
impl From<(Self, AdmittedSocket)> for Error {
    fn from((error, _): (Self, AdmittedSocket)) -> Self {
        error
    }
}

impl AdmittedSocket {
    /// Open the socket. `headers` has the fields of the answer, such as the `sec-websocket-protocol` that
    /// the app chose. Gives the first message of the server too.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] or [`Error::LimitExceeded`] for bad fields, with the socket, so
    /// that you can send another answer.
    pub fn accept(
        mut self,
        headers: &[HeaderField],
    ) -> Result<(SocketReader, SocketWriter, Vec<u8>), (Error, Self)> {
        // RFC 9110, section 9.3.6: no content-length in a good answer to CONNECT.
        if !good_answer(&self.head.headers, headers) || has(headers, "content-length") {
            return Err((Error::InvalidConfiguration, self));
        }
        match self.right.0.start(200, headers, false) {
            Ok(first) => {
                let reader = SocketReader::new(self.opener, true, self.right.0.limits);
                let writer = SocketWriter::new(Box::new(self.right.0.sealer), false);
                Ok((reader, writer, first))
            }
            Err(error) => Err((error, self)),
        }
    }

    /// Refuse the socket with a status from 300 to 599. Send the bytes in one message, and close the outer
    /// WebSocket with 1000.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for another status or a bad field, and
    /// [`Error::LimitExceeded`] for a reply over 64 KiB after zstd, with the socket, as [`Self::accept`] does.
    pub fn refuse(
        mut self,
        status: u16,
        headers: &[HeaderField],
        body: &[u8],
    ) -> Result<Vec<u8>, (Error, Self)> {
        if status < 300 {
            return Err((Error::InvalidConfiguration, self));
        }
        let right = &mut self.right.0;
        let reply = right.text(status, headers, body).and_then(|text| {
            // A refusal is one chunk: PROTOCOL.md, "Opening".
            if text.len() > MAX_PLAINTEXT {
                return Err(Error::LimitExceeded);
            }
            right.seal(&text)
        });
        reply.map_err(|error| (error, self))
    }
}

/// A message of the app.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SocketMessage<'a> {
    /// A text message.
    Text(&'a str),
    /// A binary message.
    Binary(&'a [u8]),
}

/// Writes the messages of one side. Each call gives one outer message: send them in this order.
pub struct SocketWriter {
    /// `None` after the Close and after an error.
    sealer: Option<Box<ChunkSealer>>,
    /// This side is the client.
    masked: bool,
    /// Where the open message goes on, or 0.
    at: usize,
}

impl SocketWriter {
    const fn new(sealer: Box<ChunkSealer>, masked: bool) -> Self {
        Self {
            sealer: Some(sealer),
            masked,
            at: 0,
        }
    }

    /// Write one frame of `message`, from the byte `at` on. Start with 0. Gives the outer message, and the
    /// next `at` if the message goes on. A ping, a pong or the Close can go out between two frames.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a closed writer, and for another `at` than the last call
    /// gave. A wrong `at` does not close the writer. Each other error does.
    pub fn send(
        &mut self,
        message: SocketMessage<'_>,
        at: usize,
    ) -> Result<(Vec<u8>, Option<usize>), Error> {
        let (opcode, data) = match message {
            SocketMessage::Text(text) => (Opcode::Text, text.as_bytes()),
            SocketMessage::Binary(data) => (Opcode::Binary, data),
        };
        // Only an empty message has an empty frame.
        if at != self.at || (at != 0 && at >= data.len()) {
            return Err(Error::InvalidConfiguration);
        }
        let opcode = if at == 0 {
            opcode
        } else {
            Opcode::Continuation
        };
        let end = data.len().min(at + max_payload(self.masked));
        let fin = end == data.len();
        let out = self.seal(fin, opcode, &data[at..end])?;
        self.at = if fin { 0 } else { end };
        Ok((out, (!fin).then_some(end)))
    }

    /// Write a ping with at most 125 bytes. The peer replies with a pong.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a long ping and for a closed writer.
    pub fn ping(&mut self, data: &[u8]) -> Result<Vec<u8>, Error> {
        self.control(Opcode::Ping, data)
    }

    /// Reply to a ping with its data.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::ping`].
    pub fn pong(&mut self, data: &[u8]) -> Result<Vec<u8>, Error> {
        self.control(Opcode::Pong, data)
    }

    /// End this direction with a Close frame. `reason` has at most 123 bytes, and none without a code. After
    /// it, the writer is closed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a code that no side can send, a long reason, and a closed
    /// writer.
    pub fn close(&mut self, code: Option<u16>, reason: &str) -> Result<Vec<u8>, Error> {
        Self::check_close(code, reason)?;
        let mut data: Vec<u8> = code.map(u16::to_be_bytes).into_iter().flatten().collect();
        data.extend_from_slice(reason.as_bytes());
        self.control(Opcode::Close, &data)
    }

    /// Check the arguments of [`Self::close`], if other messages must go out before the Close.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a code that no side can send, and for a long reason.
    pub fn check_close(code: Option<u16>, reason: &str) -> Result<(), Error> {
        let good = code.map_or(reason.is_empty(), valid_close_code);
        // The code has two bytes.
        if good && reason.len() <= MAX_CONTROL - 2 {
            Ok(())
        } else {
            Err(Error::InvalidConfiguration)
        }
    }

    /// The key of this direction is near its limit of chunks or bytes. The server then ends the socket with
    /// Close 1001, and the client opens a new one.
    #[must_use]
    pub fn near_limit(&self) -> bool {
        self.sealer.as_deref().is_some_and(ChunkSealer::near_limit)
    }

    fn control(&mut self, opcode: Opcode, data: &[u8]) -> Result<Vec<u8>, Error> {
        if data.len() > MAX_CONTROL {
            return Err(Error::InvalidConfiguration);
        }
        self.seal(true, opcode, data)
    }

    fn seal(&mut self, fin: bool, opcode: Opcode, data: &[u8]) -> Result<Vec<u8>, Error> {
        let mut sealer = self.sealer.take().ok_or(Error::InvalidConfiguration)?;
        // RFC 6455, section 5.3: a new mask key for each frame.
        let mask = self.masked.then(random::<MASK_LEN>).transpose()?;
        let text = frame::write(fin, opcode, data, mask.map(|mask| *mask))?;
        let (last, mut out) = (opcode == Opcode::Close, Vec::new());
        sealer.seal(&text, last, &mut out)?;
        self.sealer = (!last).then_some(sealer);
        Ok(out)
    }
}

/// The codes that a Close frame can hold (RFC 6455, section 7.4, and its IANA registry).
const fn valid_close_code(code: u16) -> bool {
    matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999)
}

/// What a reader gives.
#[derive(Debug, Eq, PartialEq)]
pub enum SocketEvent {
    /// A whole text message.
    Text(String),
    /// A whole binary message.
    Binary(Vec<u8>),
    /// A ping of the peer. Reply with a pong that has the same data.
    Ping(Vec<u8>),
    /// The answer to a ping.
    Pong(Vec<u8>),
    /// A message is longer than [`Limits::max_body_len`]. End the socket with Close 1009. The reader gives no
    /// message after it, but still gives the Close of the peer.
    TooLong,
    /// The peer ended its direction. Reply with a Close, if you did not send one.
    Close {
        /// `None`: the Close frame has no code.
        code: Option<u16>,
        /// The reason that the peer gave. For the log.
        reason: String,
    },
}

/// Why a reader reads no more.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SocketFault {
    /// Send this code in a Close frame, if you did not send one. Then close the outer WebSocket with
    /// 4400.
    pub close_code: u16,
    /// What was wrong. For the log.
    pub error: Error,
}

impl fmt::Display for SocketFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} (close code {})", self.error, self.close_code)
    }
}

impl std::error::Error for SocketFault {}

impl From<Error> for SocketFault {
    fn from(error: Error) -> Self {
        Self {
            close_code: 1002,
            error,
        }
    }
}

impl From<SocketFault> for Error {
    fn from(fault: SocketFault) -> Self {
        fault.error
    }
}

/// Reads the messages of the peer. After a fault or a Close it reads no more.
pub struct SocketReader {
    /// `None` after a fault and after the final chunk.
    opener: Option<Box<ChunkOpener>>,
    /// The peer is the client.
    masked: bool,
    max_len: usize,
    /// The kind of the message whose frames are not all here.
    open: Option<Opcode>,
    /// Its bytes until now.
    data: Vec<u8>,
    /// Size of the part of `data` that is whole UTF-8 characters.
    checked: usize,
    /// A message was too long: drop all later ones.
    too_long: bool,
}

impl SocketReader {
    const fn new(opener: Box<ChunkOpener>, masked: bool, limits: Limits) -> Self {
        Self {
            opener: Some(opener),
            masked,
            max_len: limits.max_body_len,
            open: None,
            data: Vec::new(),
            checked: 0,
            too_long: false,
        }
    }

    /// Read one outer message, which must be binary. `None` means that a message goes on.
    ///
    /// # Errors
    ///
    /// Returns a fault for bytes that are not good, and for a message after the Close.
    pub fn read(&mut self, message: &[u8]) -> Result<Option<SocketEvent>, SocketFault> {
        let mut opener = self.opener.take().ok_or(Error::MalformedEnvelope)?;
        let (chunk, last) = one_chunk(message)?;
        let text = opener.open(chunk, last)?;
        let frame = frame::read(&text, last, self.masked)?;
        let event = match frame.opcode {
            Opcode::Ping => Some(SocketEvent::Ping(frame.payload)),
            Opcode::Pong => Some(SocketEvent::Pong(frame.payload)),
            Opcode::Close => Some(read_close(&frame.payload)?),
            _ => self.join(frame)?,
        };
        self.opener = (!last).then_some(opener);
        Ok(event)
    }

    /// The key of the peer is near its limit: see [`SocketWriter::near_limit`].
    #[must_use]
    pub fn near_limit(&self) -> bool {
        self.opener.as_deref().is_some_and(ChunkOpener::near_limit)
    }

    /// Add a frame of a message. Gives the message after its last frame.
    fn join(&mut self, frame: Frame) -> Result<Option<SocketEvent>, SocketFault> {
        // RFC 6455, section 5.4: a continuation comes after a frame that is not the last one, and nothing
        // else does.
        let kind = match (self.open, frame.opcode) {
            (Some(kind), Opcode::Continuation) => kind,
            (None, kind) if kind != Opcode::Continuation => kind,
            _ => return Err(Error::MalformedEnvelope.into()),
        };
        self.open = (!frame.fin).then_some(kind);
        if self.too_long {
            return Ok(None);
        }
        if frame.payload.len() > self.max_len - self.data.len() {
            self.data = Vec::new();
            self.too_long = true;
            return Ok(Some(SocketEvent::TooLong));
        }
        if self.data.is_empty() {
            self.data = frame.payload;
        } else {
            self.data.extend_from_slice(&frame.payload);
        }
        let not_utf8 = SocketFault {
            close_code: 1007,
            error: Error::MalformedEnvelope,
        };
        if !frame.fin {
            if kind == Opcode::Text {
                self.checked += match std::str::from_utf8(&self.data[self.checked..]) {
                    Ok(text) => text.len(),
                    // The next frame can complete the last character.
                    Err(error) if error.error_len().is_none() => error.valid_up_to(),
                    Err(_) => return Err(not_utf8),
                };
            }
            return Ok(None);
        }
        self.checked = 0;
        let data = std::mem::take(&mut self.data);
        Ok(Some(if kind == Opcode::Text {
            SocketEvent::Text(String::from_utf8(data).map_err(|_| not_utf8)?)
        } else {
            SocketEvent::Binary(data)
        }))
    }
}

/// RFC 6455, section 5.5.1: no body, or a code and a UTF-8 reason.
fn read_close(payload: &[u8]) -> Result<SocketEvent, Error> {
    let (code, reason) = match payload.split_first_chunk() {
        Some((code, reason)) => (Some(u16::from_be_bytes(*code)), reason),
        None if payload.is_empty() => (None, payload),
        None => return Err(Error::MalformedEnvelope),
    };
    let reason = std::str::from_utf8(reason).map_err(|_| Error::MalformedEnvelope)?;
    if code.is_some_and(|code| !valid_close_code(code)) {
        return Err(Error::MalformedEnvelope);
    }
    Ok(SocketEvent::Close {
        code,
        reason: reason.into(),
    })
}

#[cfg(test)]
mod tests;
