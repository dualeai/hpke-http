//! The server side of one exchange, in the steps of PROTOCOL.md, "Server steps, replay and time".

use crate::{
    CLOCK_SKEW_SECS, Error, HARD_MAX_ID_LEN, HeaderField, Limits, Method, REQUEST_LIFETIME_SECS,
    RequestHead,
    bhttp::{self, END, Field},
    chunk::{ChunkOpener, ChunkSealer, Splitter},
    coding::{compress_body, compress_event},
    content::{Content, MessageReader},
    crypto::{Active, Backend, Secret, random},
    date,
    engine::unix_time_seconds,
    envelope::{IDS_LEN, RESPONSE_NONCE_LEN, ReplySecret, SUITE, info},
    hpke::{self, ENC_LEN, MIN_PSK_LEN, Sealer},
    message::{self, ReplyContent, decode_error},
    record::fill,
    sse::validate_block,
    varint,
};

/// The content of the date refusal (RFC 9458, section 6.5.2), byte for byte.
const DATE_PROBLEM: &[u8] = br#"{"type":"https://iana.org/assignments/http-problem-types#date","title":"date field in request outside of acceptable range"}"#;

/// Why the server does not go on, and what it sends.
#[derive(Debug)]
pub(crate) struct Refusal {
    /// The status of the plain reply, or of the reply inside.
    pub status: u16,
    pub error: Error,
    /// The body of an outer reply with status 200. `None`: send a plain `status` with no body.
    pub reply: Option<Vec<u8>>,
}

impl Refusal {
    const fn plain(status: u16, error: Error) -> Self {
        Self {
            status,
            error,
            reply: None,
        }
    }

    fn protected(right: ResponseRight, status: u16, error: Error) -> Self {
        Self::with_content(right, status, error, &[], &[])
    }

    fn with_content(
        right: ResponseRight,
        status: u16,
        error: Error,
        fields: &[Field<'_>],
        content: &[u8],
    ) -> Self {
        let mut right = right.0;
        let reply = bhttp::write_response(status, fields.iter().copied())
            .and_then(|head| right.whole(head, content));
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

/// Reads the start of a request, from body parts of any size.
#[derive(Default)]
pub(crate) struct StartReader {
    /// hdr and enc.
    held: Vec<u8>,
    header_len: Option<usize>,
    chunk0: Splitter,
}

/// hdr, enc and chunk 0. No check used a key yet.
pub(crate) struct RequestStart {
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
    pub(crate) fn feed(&mut self, input: &mut &[u8]) -> Result<Option<RequestStart>, Refusal> {
        self.read(input).map_err(|error| Refusal::plain(400, error))
    }

    /// The end of the body, before [`Self::feed`] gave the start.
    pub(crate) fn finish(mut self) -> Result<RequestStart, Refusal> {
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
    pub(crate) fn psk_id(&self) -> &[u8] {
        &self.header[self.header.len() - self.psk_id_len..]
    }
}

pub(crate) struct Server {
    keys: Vec<(u8, hpke::PrivateKey<Active>)>,
    limits: Limits,
}

impl Server {
    pub(crate) fn new(
        keys: Vec<(u8, hpke::PrivateKey<Active>)>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let limits = limits.validate()?;
        Ok(Self { keys, limits })
    }

    /// Steps 2 to 4. `psk` is the PSK of [`RequestStart::psk_id`], or `None` if the host has no such ID.
    pub(crate) fn authenticate(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
    ) -> Result<Authenticated, Refusal> {
        self.authenticate_with(start, psk, || Ok((unix_time_seconds()?, random()?)))
    }

    /// `source` gives the Unix time and the response nonce. Only tests choose them.
    pub(crate) fn authenticate_with(
        &self,
        start: RequestStart,
        psk: Option<&[u8]>,
        source: impl FnOnce() -> Result<(u64, Secret<RESPONSE_NONCE_LEN>), Error>,
    ) -> Result<Authenticated, Refusal> {
        let failed = |error| Refusal::plain(503, error);
        let closed = |error| Refusal::plain(422, error);
        let key = self.keys.iter().find(|(id, _)| *id == start.header[0]);
        if start.header[1..IDS_LEN] != *SUITE {
            return Err(closed(Error::UnsupportedSuite));
        }
        let (_, key) = key.ok_or(closed(Error::UnknownRecipientKey))?;
        let psk = psk.ok_or(closed(Error::AuthenticationFailed))?;
        let psk_id = start.psk_id();
        if psk.len() < MIN_PSK_LEN || psk == psk_id {
            return Err(failed(Error::InvalidCredential));
        }
        let (now, nonce) = source().map_err(failed)?;
        let (opener, exporter) =
            hpke::receiver(key, &start.enc, &info(&start.header), (psk, psk_id))
                .map_err(|_| closed(Error::AuthenticationFailed))?;
        let replay_id = Active::sha256(&[&start.enc]);
        let mut right = ReplySecret::new(&exporter, start.enc)
            .and_then(|secret| ResponseRight::new(&secret, &nonce, self.limits))
            .map_err(failed)?;
        let mut opener = ChunkOpener::new(opener);
        let chunk0 = opener.open(start.chunk0, start.last).map_err(closed)?;

        // From here, each error goes in a protected reply.
        let opener = (!start.last).then_some(opener);
        match read_head(chunk0, opener, self.limits) {
            Err(error) => Err(Refusal::protected(right, 400, error)),
            Ok((head, reader, issued)) => {
                right.0.method = head.method;
                let retain_until = issued.and_then(|issued| retain_until(issued, now));
                let Some(retain_until) = retain_until else {
                    return Err(date_refusal(right, now));
                };
                Ok(Authenticated {
                    replay_id,
                    retain_until,
                    right,
                    head,
                    reader,
                })
            }
        }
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
    let mut dates = headers.iter().filter(|field| field.name == b"date");
    let (Some(date), None) = (dates.next(), dates.next()) else {
        return Err(Error::MalformedEnvelope);
    };
    let issued = date::read(&date.value);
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
        body: MessageReader::new(opener, Content::new(chunk0, rest, zstd, length, limit)),
        max_body_len: limits.max_body_len,
    };
    Ok((head, reader, issued))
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
            Refusal::with_content(right, 400, error, &fields, DATE_PROBLEM)
        }
        Err(error) => Refusal::protected(right, 503, error),
    }
}

/// A request with a good start. It gives no clear byte before the replay store accepts it.
pub(crate) struct Authenticated {
    /// Reserve this ID in the one replay store of all workers, until [`Self::retain_until`].
    pub replay_id: [u8; 32],
    /// Unix second. Add the largest clock difference between the workers and the store.
    pub retain_until: u64,
    /// Use it to refuse the request if the store fails.
    pub right: ResponseRight,
    head: RequestHead,
    reader: RequestReader,
}

/// A request that the app can get.
pub(crate) struct Admitted {
    pub head: RequestHead,
    pub reader: RequestReader,
    pub right: ResponseRight,
}

impl Authenticated {
    /// Step 5. `accepted`: the replay store had no entry for this ID, and holds it now.
    pub(crate) fn admit(self, accepted: bool) -> Result<Admitted, Refusal> {
        self.admit_with(accepted, unix_time_seconds)
    }

    pub(crate) fn admit_with(
        self,
        accepted: bool,
        clock: impl FnOnce() -> Result<u64, Error>,
    ) -> Result<Admitted, Refusal> {
        let (status, error) = if accepted {
            match clock() {
                Ok(now) if now < self.retain_until => {
                    return Ok(Admitted {
                        head: self.head,
                        reader: self.reader,
                        right: self.right,
                    });
                }
                Ok(_) => (409, Error::InvalidRequestTime),
                Err(error) => (503, error),
            }
        } else {
            (409, Error::ReplayRejected)
        };
        Err(Refusal::protected(self.right, status, error))
    }
}

/// Reads the body of a request, from body parts of any size. After an error it reads no more.
pub(crate) struct RequestReader {
    body: MessageReader,
    max_body_len: usize,
}

impl RequestReader {
    /// Use bytes of `input`. Gives the next clear part, or `None` when it needs more bytes. Call it until
    /// `None`, also if `input` is empty.
    pub(crate) fn feed(&mut self, input: &mut &[u8]) -> Result<Option<Vec<u8>>, Error> {
        self.body.feed(input)
    }

    /// The end of the body. Gives the next clear part, or `None` when the whole request is good. Call it
    /// until `None`. Only then give the request to the app.
    pub(crate) fn finish(&mut self) -> Result<Option<Vec<u8>>, Error> {
        self.body.finish()
    }

    /// Read the rest of the body, at most [`Limits::max_body_len`] clear bytes. `input` has all bytes that
    /// are left.
    pub(crate) fn read_to_end(mut self, mut input: &[u8]) -> Result<Vec<u8>, Error> {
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
pub(crate) struct ResponseRight(Box<Right>);

struct Right {
    nonce: Secret<RESPONSE_NONCE_LEN>,
    sealer: ChunkSealer,
    method: Method,
    limits: Limits,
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

    /// Protect one whole reply. A reply that is not valid gives the right back, so that the host can send
    /// another one. To refuse a request, give a status and nothing more.
    pub(crate) fn protect(
        mut self,
        status: u16,
        headers: &[HeaderField],
        body: &[u8],
    ) -> Result<Vec<u8>, (Error, Self)> {
        self.0
            .protect(status, headers, body)
            .map_err(|error| (error, self))
    }

    /// Start an SSE reply: status 200, `content-type: text/event-stream` and no content-length. Gives the
    /// first bytes of the body too.
    pub(crate) fn begin(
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
    fn protect(
        &mut self,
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
        self.whole(head, coded.as_deref().unwrap_or(body))
    }

    fn begin(&mut self, status: u16, headers: &[HeaderField]) -> Result<Vec<u8>, Error> {
        if !self.content(status, headers)?.sse {
            return Err(Error::InvalidConfiguration);
        }
        let fields = message::sent_fields(headers, None, true, self.limits)?;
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

    fn whole(&mut self, mut text: Vec<u8>, content: &[u8]) -> Result<Vec<u8>, Error> {
        bhttp::write_content(&mut text, content);
        text.extend_from_slice(&END);
        let mut out = self.nonce.to_vec();
        self.sealer.seal(&text, true, &mut out)?;
        Ok(out)
    }
}

/// Writes the events of an SSE reply. After an error it writes no more.
pub(crate) struct ResponseWriter {
    /// `None` after an error.
    sealer: Option<ChunkSealer>,
    max_event_len: usize,
    /// There was an event.
    any: bool,
}

impl ResponseWriter {
    /// Protect one event of [`crate::SseSplitter`]. Send the bytes at once.
    pub(crate) fn seal_event(&mut self, event: &[u8]) -> Result<Vec<u8>, Error> {
        let mut sealer = self.sealer.take().ok_or(Error::InvalidConfiguration)?;
        validate_block(event, self.max_event_len)?;
        let out = seal_frame(&mut sealer, event, false)?;
        self.any = true;
        self.sealer = Some(sealer);
        Ok(out)
    }

    /// Gives the last bytes. Without them the client reports a cut stream.
    pub(crate) fn finish(self) -> Result<Vec<u8>, Error> {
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
