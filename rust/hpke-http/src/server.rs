//! The server side of one exchange, in the steps of PROTOCOL.md, "Server steps, replay and time".

use std::fmt;

use crate::{
    CLOCK_SKEW_SECS, Error, HARD_MAX_ID_LEN, HeaderField, Limits, Method, REQUEST_LIFETIME_SECS,
    RequestHead,
    bhttp::{self, END, Field},
    chunk::{ChunkOpener, ChunkSealer, Splitter, fill},
    coding::{compress_body, compress_event},
    content::{Content, MessageReader},
    crypto::{Active, Backend, Secret, random},
    date::{self, unix_time_seconds},
    envelope::{HTTP, IDS_LEN, Labels, RESPONSE_NONCE_LEN, ReplySecret, SUITE, info},
    hpke::{self, ENC_LEN, MIN_PSK_LEN, Sealer},
    keys::ServerPrivate,
    message::{self, ReplyContent, decode_error},
    sse::validate_block,
    varint,
};

/// The content of the date refusal, byte for byte: the two members of the example in RFC 9458, section 6.5.2.
const DATE_PROBLEM: &[u8] = br#"{"type":"https://iana.org/assignments/http-problem-types#date","title":"date field in request outside of acceptable range"}"#;

/// Why the server does not go on, and what it sends to the client.
///
/// It can come before the end of the outer body: the steps in [`crate`] say what to do with the rest.
#[derive(Debug)]
pub struct Refusal {
    /// The status of the plain reply, or of the reply inside `reply`.
    pub status: u16,
    /// For the log of the server. Do not send it.
    pub error: Error,
    /// The body of an outer reply with status 200 and [`crate::RESPONSE_MEDIA_TYPE`]. `None`: send a plain
    /// reply with `status` and no body.
    ///
    /// For a socket, this is one message: send it, if there is one, and close the outer WebSocket
    /// with [`Self::close_code`].
    pub reply: Option<Vec<u8>>,
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} (status {})", self.error, self.status)
    }
}

impl std::error::Error for Refusal {}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Self {
        refusal.error
    }
}

impl Refusal {
    pub(crate) const fn plain(status: u16, error: Error) -> Self {
        Self {
            status,
            error,
            reply: None,
        }
    }

    pub(crate) fn protected(right: ResponseRight, status: u16, error: Error) -> Self {
        Self::with_content(right, status, error, &[], &[])
    }

    pub(crate) fn with_content(
        right: ResponseRight,
        status: u16,
        error: Error,
        fields: &[Field<'_>],
        content: &[u8],
    ) -> Self {
        let mut right = right.0;
        let reply = bhttp::write_response(status, fields.iter().copied())
            .and_then(|head| right.seal(&whole(head, content)));
        match reply {
            Ok(reply) => Self {
                status,
                error,
                reply: Some(reply),
            },
            // The crypto library failed, so no protected reply is possible.
            Err(error) => Self::plain(503, error),
        }
    }
}

opaque_debug!(
    StartReader,
    RequestStart,
    Server,
    RequestReader,
    ResponseRight,
    ResponseWriter
);

/// Reads the start of a request, from body parts of any size.
#[derive(Default)]
pub struct StartReader {
    /// hdr and enc.
    held: Vec<u8>,
    header_len: Option<usize>,
    chunk0: Splitter,
}

/// The complete start of a request. No check used a key yet.
pub struct RequestStart {
    header: Vec<u8>,
    /// Size of the PSK ID, at the end of `header`.
    psk_id_len: usize,
    enc: Vec<u8>,
    chunk0: Vec<u8>,
    /// Chunk 0 is the final chunk.
    last: bool,
}

impl StartReader {
    /// Use bytes of `input`. Gives the start when it is complete: then give the bytes that are left to
    /// [`RequestReader::feed`]. `None`: it needs more bytes.
    ///
    /// # Errors
    ///
    /// Returns a plain refusal, status 400, for bytes that are no start.
    pub fn feed(&mut self, input: &mut &[u8]) -> Result<Option<RequestStart>, Refusal> {
        self.read(input).map_err(|error| Refusal::plain(400, error))
    }

    /// The end of the outer body, before [`Self::feed`] gave the start.
    ///
    /// # Errors
    ///
    /// Returns a plain refusal, status 400, for a start that is cut.
    pub fn finish(mut self) -> Result<RequestStart, Refusal> {
        std::mem::take(&mut self.chunk0)
            .finish()
            .and_then(|chunk0| self.start(chunk0, true))
            .map_err(|error| Refusal::plain(400, error))
    }

    fn read(&mut self, input: &mut &[u8]) -> Result<Option<RequestStart>, Error> {
        while self.header_len.is_none() {
            let Some((&byte, later)) = input.split_first() else {
                return Ok(None);
            };
            self.held.push(byte);
            *input = later;
            if let Some((length, width)) = self.held.get(IDS_LEN..).and_then(varint::read) {
                let length = usize::try_from(length)
                    .ok()
                    .filter(|length| (1..=HARD_MAX_ID_LEN).contains(length))
                    .ok_or(Error::MalformedEnvelope)?;
                self.header_len = Some(IDS_LEN + width + length);
            }
        }
        let size = self.header_len.unwrap_or_default() + ENC_LEN;
        fill(&mut self.held, input, size);
        if self.held.len() < size {
            return Ok(None);
        }
        self.chunk0
            .feed(input)?
            .map(|chunk0| self.start(chunk0, false))
            .transpose()
    }

    fn start(&mut self, chunk0: Vec<u8>, last: bool) -> Result<RequestStart, Error> {
        let mut header = std::mem::take(&mut self.held);
        let header_len = self.header_len.ok_or(Error::MalformedEnvelope)?;
        let (_, width) = varint::read(&header[IDS_LEN..]).ok_or(Error::MalformedEnvelope)?;
        let enc = header.split_off(header_len);
        Ok(RequestStart {
            psk_id_len: header_len - IDS_LEN - width,
            header,
            enc,
            chunk0,
            last,
        })
    }
}

impl RequestStart {
    /// The PSK ID, for the lookup of the PSK. Nothing proved it yet.
    #[must_use]
    pub fn psk_id(&self) -> &[u8] {
        &self.header[self.header.len() - self.psk_id_len..]
    }
}

/// A server with its private keys.
pub struct Server {
    /// The first one is the key that the server gives to clients.
    keys: Vec<ServerPrivate>,
    pub(crate) limits: Limits,
}

impl Server {
    /// Make a server with one key.
    ///
    /// Both keys are PEM text. `public_key` is the server public key file, or the signed key record of
    /// this key. It gives the key ID.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a bad key file, for a public key of another private
    /// key, or for a bad limit.
    pub fn new(private_key: &str, public_key: &str, limits: Limits) -> Result<Self, Error> {
        Self::with_accepted_keys::<&str>(private_key, public_key, &[], limits)
    }

    /// Make a server that gives one key to clients and also accepts other keys.
    ///
    /// Each accepted pair holds a private key and then its public key or key record.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Server::new`] for each pair, and [`Error::InvalidConfiguration`] if two
    /// keys have the same ID.
    pub fn with_accepted_keys<T: AsRef<str>>(
        private_key: &str,
        public_key: &str,
        accepted: &[(T, T)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let limits = limits.validate()?;
        let mut keys = vec![ServerPrivate::load(private_key, public_key)?];
        for (private_key, public_key) in accepted {
            let key = ServerPrivate::load(private_key.as_ref(), public_key.as_ref())?;
            if keys.iter().any(|other| other.key_id == key.key_id) {
                return Err(Error::InvalidConfiguration);
            }
            keys.push(key);
        }
        Ok(Self { keys, limits })
    }

    /// The raw key record, which is the body of a key GET.
    ///
    /// `None` if the server has only a public key file. Clients then need a pinned key. The server does
    /// not check the signature, because it has no root, and it does not check the date. Check the live
    /// record with `python -m hpke_http.keys show`.
    #[must_use]
    pub fn key_record(&self) -> Option<&[u8]> {
        self.keys.first()?.record.as_deref()
    }

    /// Check the start of a request. `psk` is the PSK of [`RequestStart::psk_id`], or `None` if you
    /// have no such ID.
    ///
    /// # Errors
    ///
    /// Returns a plain refusal, status 422, if the start does not open, and 503 for a fault of the server
    /// itself. Returns a protected refusal for a request that opens and is not good.
    pub fn authenticate(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
    ) -> Result<Authenticated, Refusal> {
        self.authenticate_with(start, psk, || Ok((unix_time_seconds()?, random()?)))
    }

    /// [`Self::authenticate`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::authenticate`].
    pub fn authenticate_at(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
        now_unix_s: u64,
    ) -> Result<Authenticated, Refusal> {
        self.authenticate_with(start, psk, || Ok((now_unix_s, random()?)))
    }

    /// `source` gives the Unix time and the response nonce. Only tests choose them.
    pub(crate) fn authenticate_with(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
        source: impl FnOnce() -> Result<(u64, Secret<RESPONSE_NONCE_LEN>), Error>,
    ) -> Result<Authenticated, Refusal> {
        self.open(
            &HTTP,
            start,
            psk,
            source,
            |chunk0, opener, mut right| match read_head(chunk0, opener, self.limits) {
                Ok((head, reader, issued)) => {
                    right.0.method = head.method;
                    let admitted = Admitted {
                        head,
                        reader,
                        right,
                    };
                    Ok((admitted, issued))
                }
                Err(error) => Err(Refusal::protected(right, 400, error)),
            },
        )
    }

    /// Steps 2 to 4. `read` is step 3: it reads the head in chunk 0, and gives the time of its date too, or a
    /// refusal. Its opener opens the later chunks: `None` if chunk 0 is the final chunk.
    pub(crate) fn open<A: Into<ResponseRight>>(
        &self,
        labels: &Labels,
        start: RequestStart,
        psk: Option<&[u8]>,
        source: impl FnOnce() -> Result<(u64, Secret<RESPONSE_NONCE_LEN>), Error>,
        read: impl FnOnce(
            Vec<u8>,
            Option<ChunkOpener>,
            ResponseRight,
        ) -> Result<(A, Option<u64>), Refusal>,
    ) -> Result<Authenticated<A>, Refusal> {
        let failed = |error| Refusal::plain(503, error);
        let closed = |error| Refusal::plain(422, error);
        let key = self.keys.iter().find(|key| key.key_id == start.header[0]);
        if start.header[1..IDS_LEN] != *SUITE {
            return Err(closed(Error::UnsupportedSuite));
        }
        let key = &key.ok_or(closed(Error::UnknownRecipientKey))?.key;
        let psk = psk.ok_or(closed(Error::AuthenticationFailed))?;
        let psk_id = start.psk_id();
        if psk.len() < MIN_PSK_LEN || psk == psk_id {
            return Err(failed(Error::InvalidCredential));
        }
        let (now, nonce) = source().map_err(failed)?;
        let (opener, exporter) =
            hpke::receiver(key, &start.enc, &info(labels, &start.header), (psk, psk_id))
                .map_err(|_| closed(Error::AuthenticationFailed))?;
        let replay_id = Active::sha256(&[&start.enc]);
        let right = ReplySecret::new(labels, &exporter, start.enc)
            .and_then(|secret| ResponseRight::new(&secret, &nonce, self.limits))
            .map_err(failed)?;
        let mut opener = ChunkOpener::new(opener);
        let chunk0 = opener.open(start.chunk0, start.last).map_err(closed)?;

        // From here, each error goes in a protected reply.
        let (admitted, issued) = read(chunk0, (!start.last).then_some(opener), right)?;
        let Some(retain_until) = issued.and_then(|issued| retain_until(issued, now)) else {
            return Err(date_refusal(admitted.into(), now));
        };
        Ok(Authenticated {
            replay_id,
            retain_until,
            admitted,
        })
    }
}

/// Step 3: all that chunk 0 shows alone. Gives the time of the `date` field too, if it is a date.
fn read_head(
    chunk0: Vec<u8>,
    opener: Option<ChunkOpener>,
    limits: Limits,
) -> Result<(RequestHead, RequestReader, Option<u64>), Error> {
    let (raw, rest) = bhttp::read_request(&chunk0, opener.is_none(), limits)?;
    if raw.scheme != b"https" {
        return Err(Error::MalformedEnvelope);
    }
    let method = Method::from_bytes(raw.method)?;
    message::validate_target(method, raw.authority, raw.path, limits).map_err(decode_error)?;
    let mut headers = message::received_fields(&raw.fields)?;
    let issued = read_date(&headers)?;
    let length = message::content_length(&headers).map_err(decode_error)?;
    let zstd = message::is_zstd(&headers).map_err(decode_error)?;
    if zstd {
        message::drop_coded_fields(&mut headers);
    }
    let head = RequestHead {
        method,
        authority: raw.authority.to_vec(),
        path: raw.path.to_vec(),
        headers,
    };
    let limit = Some(limits.max_request_bytes);
    let reader = RequestReader {
        body: MessageReader::new(opener, Content::new(chunk0, rest, zstd, length, limit)?),
        max_body_len: limits.max_body_len,
    };
    Ok((head, reader, issued))
}

/// The time of the one `date` field, if it is a date.
pub(crate) fn read_date(headers: &[HeaderField]) -> Result<Option<u64>, Error> {
    let mut dates = message::values(headers, "date");
    match (dates.next(), dates.next()) {
        (Some(date), None) => Ok(date::read(date)),
        _ => Err(Error::MalformedEnvelope),
    }
}

/// Step 4. Gives the first second at which the server refuses the date, or `None` if it does so now.
fn retain_until(issued: u64, now: u64) -> Option<u64> {
    let end = issued + REQUEST_LIFETIME_SECS + CLOCK_SKEW_SECS;
    (issued <= now.saturating_add(CLOCK_SKEW_SECS) && now < end).then_some(end)
}

fn date_refusal(right: ResponseRight, now: u64) -> Refusal {
    match date::write(now) {
        Ok(date) => {
            let fields: [Field<'_>; 2] = [
                (b"date", date.as_bytes()),
                (b"content-type", b"application/problem+json"),
            ];
            let error = Error::InvalidRequestTime;
            let content = match right.0.method {
                Method::Head => &[][..],
                _ => DATE_PROBLEM,
            };
            Refusal::with_content(right, 400, error, &fields, content)
        }
        Err(error) => Refusal::protected(right, 503, error),
    }
}

/// A request or a socket with a good start. It gives no clear byte before the replay store accepts it.
pub struct Authenticated<A = Admitted> {
    /// Reserve this ID in the one replay store of all workers, until [`Self::retain_until`].
    pub replay_id: [u8; 32],
    /// Keep the replay ID until this Unix second, plus the largest clock difference between the workers and
    /// the store.
    pub retain_until: u64,
    admitted: A,
}

impl<A> fmt::Debug for Authenticated<A> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Authenticated")
            .finish_non_exhaustive()
    }
}

/// A request that the replay store accepted. Compare the authority and the path with your policy now.
#[derive(Debug)]
pub struct Admitted {
    /// The head, with the `date` of the client in front of the fields of the app. It often has no
    /// `content-length`, for example when the client compressed the body: count the clear bytes.
    pub head: RequestHead,
    /// Reads the body.
    pub reader: RequestReader,
    /// Protects the reply. It does not need the body, so a refusal can come before the end of an upload: the
    /// steps in [`crate`] say what to do with the rest.
    pub right: ResponseRight,
}

impl From<Admitted> for ResponseRight {
    fn from(admitted: Admitted) -> Self {
        admitted.right
    }
}

impl<A: Into<ResponseRight>> Authenticated<A> {
    /// Refuse the request before the answer of the store, such as with 503 if the store fails. The status is
    /// from 300 to 599. Gives the body of the outer reply, or the message of a socket.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for another status, and [`Error::CryptoFailure`].
    pub fn refuse(self, status: u16) -> Result<Vec<u8>, Error> {
        if status < 300 {
            return Err(Error::InvalidConfiguration);
        }
        let right: ResponseRight = self.admitted.into();
        right.protect(status, &[], &[]).map_err(Error::from)
    }

    /// Give the answer of the replay store. `accepted`: the store had no entry for [`Self::replay_id`], and
    /// holds it now.
    ///
    /// # Errors
    ///
    /// Returns a protected refusal, status 409, for a request that is not accepted or whose time ended,
    /// and 503 if the clock fails.
    pub fn admit(self, accepted: bool) -> Result<A, Refusal> {
        self.admit_with(accepted, unix_time_seconds)
    }

    /// [`Self::admit`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::admit`].
    pub fn admit_at(self, accepted: bool, now_unix_s: u64) -> Result<A, Refusal> {
        self.admit_with(accepted, || Ok(now_unix_s))
    }

    pub(crate) fn admit_with(
        self,
        accepted: bool,
        clock: impl FnOnce() -> Result<u64, Error>,
    ) -> Result<A, Refusal> {
        let (status, error) = if accepted {
            match clock() {
                Ok(now) if now < self.retain_until => return Ok(self.admitted),
                Ok(_) => (409, Error::InvalidRequestTime),
                Err(error) => (503, error),
            }
        } else {
            (409, Error::ReplayRejected)
        };
        Err(Refusal::protected(self.admitted.into(), status, error))
    }
}

/// Reads the body of a request, from body parts of any size. After an error it reads no more.
pub struct RequestReader {
    body: MessageReader,
    max_body_len: usize,
}

impl RequestReader {
    /// Use bytes of `input`. Gives the next clear part, or `None` when it needs more bytes. Call it until
    /// `None`, also if `input` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AuthenticationFailed`], [`Error::MalformedEnvelope`] or [`Error::LimitExceeded`] for
    /// a body that is not good. Then send status 400 with the [`ResponseRight`].
    pub fn feed(&mut self, input: &mut &[u8]) -> Result<Option<Vec<u8>>, Error> {
        self.body.feed(input)
    }

    /// The end of the outer body. Gives the next clear part, or `None` when the whole request is good. Call
    /// it until `None`. Only then give the request to the app.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::feed`], also for a body without its end.
    pub fn finish(&mut self) -> Result<Option<Vec<u8>>, Error> {
        self.body.finish()
    }

    /// Read the rest of the body, at most [`Limits::max_body_len`] clear bytes. `input` has all bytes that
    /// are left.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::finish`].
    pub fn read_to_end(mut self, mut input: &[u8]) -> Result<Vec<u8>, Error> {
        let mut clear = Vec::new();
        loop {
            let part = self.feed(&mut input)?;
            let Some(part) = part.map_or_else(|| self.finish(), |part| Ok(Some(part)))? else {
                return Ok(clear);
            };
            if part.len() > self.max_body_len - clear.len() {
                return Err(Error::LimitExceeded);
            }
            clear.extend_from_slice(&part);
        }
    }
}

/// The right to protect one reply to one request.
pub struct ResponseRight(pub(crate) Box<Right>);

pub(crate) struct Right {
    nonce: Secret<RESPONSE_NONCE_LEN>,
    pub(crate) sealer: ChunkSealer,
    method: Method,
    pub(crate) limits: Limits,
}

/// For a host that does not send another reply.
impl From<(Self, ResponseRight)> for Error {
    fn from((error, _): (Self, ResponseRight)) -> Self {
        error
    }
}

impl ResponseRight {
    fn new(
        secret: &ReplySecret,
        nonce: &Secret<RESPONSE_NONCE_LEN>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let (key, base_nonce) = secret.keys(nonce)?;
        Ok(Self(Box::new(Right {
            nonce: nonce.clone(),
            sealer: ChunkSealer::new(Sealer::new(&key, base_nonce)?),
            // Until the head is read. A refusal of a bad head has no content with any method.
            method: Method::Get,
            limits,
        })))
    }

    /// Protect one whole reply. To refuse a request, give a status and nothing more.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] or [`Error::LimitExceeded`] for a reply that is not valid, with
    /// the right, so that you can send another one.
    pub fn protect(
        mut self,
        status: u16,
        headers: &[HeaderField],
        body: &[u8],
    ) -> Result<Vec<u8>, (Error, Self)> {
        self.0
            .protect(status, headers, body)
            .map_err(|error| (error, self))
    }

    /// Start an SSE reply: status 200, `content-type: text/event-stream`, no `content-length`, and a method other
    /// than HEAD. For HEAD, use [`Self::protect`]. Gives the first bytes of the outer body too.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::protect`].
    pub fn begin(
        mut self,
        status: u16,
        headers: &[HeaderField],
    ) -> Result<(ResponseWriter, Vec<u8>), (Error, Self)> {
        match self.0.begin(status, headers) {
            Ok(first) => {
                let writer = ResponseWriter {
                    sealer: Some(self.0.sealer),
                    max_event_len: self.0.limits.max_body_len,
                    any: false,
                };
                Ok((writer, first))
            }
            Err(error) => Err((error, self)),
        }
    }
}

impl Right {
    pub(crate) fn protect(
        &mut self,
        status: u16,
        headers: &[HeaderField],
        body: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let text = self.text(status, headers, body)?;
        self.seal(&text)
    }

    /// The Binary HTTP message of one whole reply, before the encryption.
    pub(crate) fn text(
        &self,
        status: u16,
        headers: &[HeaderField],
        body: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let content = self.content(status, headers)?;
        if body.len() > self.limits.max_body_len {
            return Err(Error::LimitExceeded);
        }
        if content.sse
            || content
                .length
                .is_some_and(|length| length != body.len() as u64)
        {
            return Err(Error::InvalidConfiguration);
        }
        let coded = compress_body(body);
        let fields = message::sent_fields(headers, None, coded.is_some(), self.limits)?;
        let head = bhttp::write_response(status, message::pairs(&fields))?;
        Ok(whole(head, coded.as_deref().unwrap_or(body)))
    }

    pub(crate) fn seal(&mut self, text: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = self.nonce.to_vec();
        self.sealer.seal(text, true, &mut out)?;
        Ok(out)
    }

    fn begin(&mut self, status: u16, headers: &[HeaderField]) -> Result<Vec<u8>, Error> {
        if !self.content(status, headers)?.sse {
            return Err(Error::InvalidConfiguration);
        }
        self.start(status, headers, true)
    }

    /// The head alone, in a chunk that is not final.
    pub(crate) fn start(
        &mut self,
        status: u16,
        headers: &[HeaderField],
        zstd: bool,
    ) -> Result<Vec<u8>, Error> {
        let fields = message::sent_fields(headers, None, zstd, self.limits)?;
        let head = bhttp::write_response(status, message::pairs(&fields))?;
        let mut out = self.nonce.to_vec();
        self.sealer.seal(&head, false, &mut out)?;
        Ok(out)
    }

    fn content(&self, status: u16, headers: &[HeaderField]) -> Result<ReplyContent, Error> {
        if !(200..=599).contains(&status) {
            return Err(Error::InvalidConfiguration);
        }
        ReplyContent::of(self.method, status, headers)
    }
}

fn whole(mut text: Vec<u8>, content: &[u8]) -> Vec<u8> {
    bhttp::write_content(&mut text, content);
    text.extend_from_slice(&END);
    text
}

/// Writes the events of an SSE reply. After an error it writes no more.
pub struct ResponseWriter {
    /// `None` after an error.
    sealer: Option<ChunkSealer>,
    max_event_len: usize,
    /// There was an event.
    any: bool,
}

impl ResponseWriter {
    /// Protect one event of [`crate::SseSplitter`]. Send the bytes at once.
    ///
    /// # Errors
    ///
    /// Returns [`Error::MalformedEnvelope`] for bytes that are not one event, [`Error::LimitExceeded`] for a
    /// long event, and [`Error::InvalidConfiguration`] for a closed writer.
    pub fn seal_event(&mut self, event: &[u8]) -> Result<Vec<u8>, Error> {
        let mut sealer = self.sealer.take().ok_or(Error::InvalidConfiguration)?;
        validate_block(event, self.max_event_len)?;
        let out = seal_frame(&mut sealer, event, false)?;
        self.any = true;
        self.sealer = Some(sealer);
        Ok(out)
    }

    /// Gives the last bytes. Without them the client reports a cut stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a closed writer.
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        let mut sealer = self.sealer.ok_or(Error::InvalidConfiguration)?;
        if self.any {
            let mut out = Vec::new();
            sealer.seal(&END, true, &mut out)?;
            return Ok(out);
        }
        // zstd content has at least one frame.
        seal_frame(&mut sealer, &[], true)
    }
}

/// One zstd frame, which starts a new chunk.
fn seal_frame(sealer: &mut ChunkSealer, clear: &[u8], last: bool) -> Result<Vec<u8>, Error> {
    let (mut text, mut out) = (Vec::new(), Vec::new());
    bhttp::write_content(&mut text, &compress_event(clear)?);
    if last {
        text.extend_from_slice(&END);
    }
    sealer.seal(&text, last, &mut out)?;
    Ok(out)
}
