//! The client side of one exchange (PROTOCOL.md, "Protected request" and "Protected response").

use zeroize::Zeroizing;

use crate::{
    Error, HARD_MAX_ID_LEN, HeaderField, Limits, Method, RequestHead, Response, ServerKey,
    bhttp::{self, END, Rest},
    chunk::{ChunkOpener, ChunkSealer, Splitter, fill},
    coding::{MIN_BODY, UploadWriter, compress_body},
    content::{Content, MessageReader},
    date::{self, unix_time_seconds},
    envelope::{HTTP, Labels, RESPONSE_NONCE_LEN, ReplySecret, info, write_header},
    hpke::{self, MIN_PSK_LEN, Opener},
    message::{self, ReplyContent, decode_error},
};

/// A client with one server key and one PSK.
pub struct Client {
    key: ServerKey,
    psk: Zeroizing<Vec<u8>>,
    psk_id: Vec<u8>,
    pub(crate) limits: Limits,
}

opaque_debug!(Client, RequestWriter, ResponseReader);

/// Check the settings of a client before it has a server key.
///
/// # Errors
///
/// Returns [`Error::InvalidConfiguration`] if [`Client::new`] refuses these values.
pub fn check_client(psk: &[u8], psk_id: &[u8], limits: Limits) -> Result<(), Error> {
    if psk_id.is_empty()
        || psk_id.len() > HARD_MAX_ID_LEN
        || psk.len() < MIN_PSK_LEN
        || psk == psk_id
    {
        return Err(Error::InvalidConfiguration);
    }
    limits.validate().map(|_| ())
}

impl Client {
    /// Make a client.
    ///
    /// `psk` has at least 32 secret random bytes: use 48, the hash size of the suite. The client clears
    /// it from memory when you drop the client. `psk_id` has 1 to 255 bytes, is public, and cannot be
    /// the PSK.
    ///
    /// Each call that starts a request gives [`Error::ExpiredKey`] after the lease or the end date of
    /// a key from a key record. Get a new record then.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for a bad PSK, PSK ID or limit.
    pub fn new(
        key: ServerKey,
        psk: Vec<u8>,
        psk_id: Vec<u8>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let psk = Zeroizing::new(psk);
        check_client(&psk, &psk_id, limits)?;
        Ok(Self {
            key,
            psk,
            psk_id,
            limits,
        })
    }

    /// Start an upload at the time of the platform clock. Gives the writer of the body, the reader of
    /// the reply, and the first bytes of the outer body.
    ///
    /// The first bytes hold the whole head, so the server can refuse the request before the upload. Read
    /// the reply also while you send. If a refusal comes first, stop the upload.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] or [`Error::LimitExceeded`] for a bad head,
    /// [`Error::ExpiredKey`] for an old key, and an error of the clock, the random source or the crypto
    /// library.
    pub fn begin(
        &self,
        head: &RequestHead,
    ) -> Result<(RequestWriter, ResponseReader, Vec<u8>), Error> {
        self.begin_at(head, unix_time_seconds()?)
    }

    /// [`Self::begin`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::begin`].
    pub fn begin_at(
        &self,
        head: &RequestHead,
        now_unix_s: u64,
    ) -> Result<(RequestWriter, ResponseReader, Vec<u8>), Error> {
        let length = message::content_length(&head.headers)?;
        let left = length.unwrap_or(self.limits.max_request_bytes);
        if left > self.limits.max_request_bytes {
            return Err(Error::LimitExceeded);
        }
        let coded = length.is_none_or(|length| length >= MIN_BODY as u64);
        let text = self.head(head, coded, now_unix_s)?;
        let coding = coded.then(|| UploadWriter::new(length)).transpose()?;
        let (sealer, secret, first) = self.seal(&HTTP, &text, false)?;
        let reader = ResponseReader::new(secret, head.method, self.limits);
        let upload = Upload {
            sealer,
            coding,
            left,
            exact: length.is_some(),
        };
        Ok((RequestWriter(Some(upload)), reader, first))
    }

    /// Protect one whole request at the time of the platform clock. Gives the outer body and the reader of
    /// the reply.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::begin`], also for a body that is too long or that does not have the size in
    /// `content-length`.
    pub fn protect(
        &self,
        head: &RequestHead,
        body: &[u8],
    ) -> Result<(Vec<u8>, ResponseReader), Error> {
        self.protect_at(head, body, unix_time_seconds()?)
    }

    /// [`Self::protect`] at a Unix time that you give.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::protect`].
    pub fn protect_at(
        &self,
        head: &RequestHead,
        body: &[u8],
        now_unix_s: u64,
    ) -> Result<(Vec<u8>, ResponseReader), Error> {
        if body.len() > self.limits.max_body_len
            || body.len() as u64 > self.limits.max_request_bytes
        {
            return Err(Error::LimitExceeded);
        }
        if message::content_length(&head.headers)?.is_some_and(|length| length != body.len() as u64)
        {
            return Err(Error::InvalidConfiguration);
        }
        let coded = compress_body(body);
        let mut text = self.head(head, coded.is_some(), now_unix_s)?;
        bhttp::write_content(&mut text, coded.as_deref().unwrap_or(body));
        text.extend_from_slice(&END);
        let (_, secret, body) = self.seal(&HTTP, &text, true)?;
        Ok((body, ResponseReader::new(secret, head.method, self.limits)))
    }

    fn head(&self, head: &RequestHead, zstd: bool, now_unix_s: u64) -> Result<Vec<u8>, Error> {
        let date = self.start(head.method, &head.authority, &head.path, now_unix_s)?;
        let fields = message::sent_fields(&head.headers, Some(date), zstd, self.limits)?;
        bhttp::write_request(
            head.method.as_bytes(),
            &head.authority,
            &head.path,
            message::pairs(&fields),
        )
    }

    /// Check the key and the target of a new request. Gives its `date`.
    pub(crate) fn start(
        &self,
        method: Method,
        authority: &[u8],
        path: &[u8],
        now_unix_s: u64,
    ) -> Result<String, Error> {
        self.key.check_time(now_unix_s)?;
        message::validate_target(method, authority, path, self.limits)?;
        date::write(now_unix_s)
    }

    /// Make a new encapsulation, and seal the first text of the message.
    pub(crate) fn seal(
        &self,
        labels: &Labels,
        text: &[u8],
        last: bool,
    ) -> Result<(ChunkSealer, ReplySecret, Vec<u8>), Error> {
        let header = write_header(self.key.key_id(), &self.psk_id);
        let psk = (self.psk.as_slice(), self.psk_id.as_slice());
        let (enc, sealer, exporter) = hpke::sender(&self.key.key, &info(labels, &header), psk)?;
        let mut out = [&header[..], &enc].concat();
        let mut sealer = ChunkSealer::new(sealer);
        sealer.seal(text, last, &mut out)?;
        Ok((sealer, ReplySecret::new(labels, &exporter, enc)?, out))
    }
}

/// Writes the body of an upload. After an error it writes no more.
pub struct RequestWriter(Option<Upload>);

struct Upload {
    sealer: ChunkSealer,
    coding: Option<UploadWriter>,
    /// The clear bytes that the content-length or the limit still permits.
    left: u64,
    /// The app gave a content-length.
    exact: bool,
}

impl RequestWriter {
    /// Gives the protected bytes of the whole part, or none for an empty part. Send them at once: the
    /// server can read all of them.
    ///
    /// Each call has a cost of its own, so join parts of a few bytes before.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitExceeded`] for more bytes than the `content-length` or the limit permits,
    /// [`Error::InvalidConfiguration`] for a closed writer, and [`Error::CryptoFailure`].
    pub fn push(&mut self, part: &[u8]) -> Result<Vec<u8>, Error> {
        let mut upload = self.0.take().ok_or(Error::InvalidConfiguration)?;
        let out = upload.write(part, false)?;
        self.0 = Some(upload);
        Ok(out)
    }

    /// Gives the last bytes. Without them the server refuses the request.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for fewer bytes than the `content-length`, and for a closed
    /// writer.
    pub fn finish(self) -> Result<Vec<u8>, Error> {
        let mut upload = self.0.ok_or(Error::InvalidConfiguration)?;
        if upload.exact && upload.left != 0 {
            return Err(Error::InvalidConfiguration);
        }
        upload.write(&[], true)
    }
}

impl Upload {
    fn write(&mut self, part: &[u8], last: bool) -> Result<Vec<u8>, Error> {
        self.left = self
            .left
            .checked_sub(part.len() as u64)
            .ok_or(Error::LimitExceeded)?;
        let mut coded = Vec::new();
        let content = if let Some(coding) = &mut self.coding {
            coding.write(part, last, &mut coded)?;
            &coded
        } else {
            part
        };
        let mut text = Vec::new();
        bhttp::write_content(&mut text, content);
        if last {
            text.extend_from_slice(&END);
        }
        let mut out = Vec::new();
        self.sealer.seal(&text, last, &mut out)?;
        Ok(out)
    }
}

/// The head of an SSE reply.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResponseHead {
    /// HTTP status, 200.
    pub status: u16,
    /// Fields in their order.
    pub headers: Vec<HeaderField>,
}

/// Read the head of a reply, and check its fields.
pub(crate) fn read_head(
    chunk: &[u8],
    last: bool,
    limits: Limits,
) -> Result<(ResponseHead, Rest), Error> {
    let (raw, rest) = bhttp::read_response(chunk, last, limits)?;
    let informational = message::received_fields(&raw.informational)?;
    if message::content_length(&informational) != Ok(None) {
        return Err(Error::MalformedEnvelope);
    }
    let head = ResponseHead {
        status: raw.status,
        headers: message::received_fields(&raw.fields)?,
    };
    Ok((head, rest))
}

/// What a reader gives of a reply.
#[derive(Debug, Eq, PartialEq)]
pub enum ResponsePart {
    /// The head of an SSE reply.
    Head(ResponseHead),
    /// Clear bytes of an event stream. An event can come in many parts.
    Sse(Vec<u8>),
    /// A whole reply. It comes only after the end of the body.
    Finite(Response),
}

/// Reads the reply to one request, from body parts of any size. After an error it reads no more.
pub struct ResponseReader {
    state: State,
    method: Method,
    limits: Limits,
}

enum State {
    /// The first bytes of the response nonce.
    Nonce(ReplySecret, Vec<u8>),
    Chunk0(Splitter, Box<ChunkOpener>),
    /// An SSE reply if there is no clear content to hold.
    Body(Box<MessageReader>, ResponseHead, Option<Vec<u8>>),
    /// The whole reply is read.
    Done,
    Failed,
}

impl ResponseReader {
    pub(crate) const fn new(secret: ReplySecret, method: Method, limits: Limits) -> Self {
        Self {
            state: State::Nonce(secret, Vec::new()),
            method,
            limits,
        }
    }

    /// Use bytes of `input`. Gives the next part, or `None` when it needs more bytes. Call it until `None`,
    /// also if `input` is empty.
    ///
    /// # Errors
    ///
    /// Returns [`Error::AuthenticationFailed`], [`Error::MalformedEnvelope`] or [`Error::LimitExceeded`] for
    /// a reply that is not good.
    pub fn feed(&mut self, input: &mut &[u8]) -> Result<Option<ResponsePart>, Error> {
        self.step(|reader, state| reader.next(state, input))
    }

    /// The end of the outer body. Gives the next part, or `None` when the whole reply is good. Call it until
    /// `None`. Do not call it for a body that a lost connection cut.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::feed`], also for a reply without its end.
    pub fn finish(&mut self) -> Result<Option<ResponsePart>, Error> {
        self.step(|reader, state| match state {
            State::Nonce(..) => Err(Error::MalformedEnvelope),
            State::Chunk0(splitter, mut opener) => {
                let chunk = opener.open(splitter.finish()?, true)?;
                let (state, head) = reader.open_head(chunk, None)?;
                if head.is_some() {
                    return Ok((state, head));
                }
                state.end()
            }
            state => state.end(),
        })
    }

    fn step(
        &mut self,
        call: impl FnOnce(&Self, State) -> Result<(State, Option<ResponsePart>), Error>,
    ) -> Result<Option<ResponsePart>, Error> {
        let state = std::mem::replace(&mut self.state, State::Failed);
        let (state, part) = call(self, state)?;
        self.state = state;
        Ok(part)
    }

    fn next(
        &self,
        mut state: State,
        input: &mut &[u8],
    ) -> Result<(State, Option<ResponsePart>), Error> {
        loop {
            state = match state {
                State::Nonce(secret, mut held) => {
                    fill(&mut held, input, RESPONSE_NONCE_LEN);
                    let Some(nonce) = held.first_chunk() else {
                        return Ok((State::Nonce(secret, held), None));
                    };
                    let (key, nonce) = secret.keys(nonce)?;
                    let opener = ChunkOpener::new(Opener::new(&key, nonce)?);
                    State::Chunk0(Splitter::default(), Box::new(opener))
                }
                State::Chunk0(mut splitter, mut opener) => {
                    let Some(chunk) = splitter.feed(input)? else {
                        return Ok((State::Chunk0(splitter, opener), None));
                    };
                    let chunk = opener.open(chunk, false)?;
                    let (state, head) = self.open_head(chunk, Some(*opener))?;
                    if head.is_some() {
                        return Ok((state, head));
                    }
                    state
                }
                State::Body(mut body, head, None) => {
                    let part = body.feed(input)?.map(ResponsePart::Sse);
                    return Ok((State::Body(body, head, None), part));
                }
                State::Body(mut body, head, Some(mut clear)) => {
                    while let Some(part) = body.feed(input)? {
                        clear.extend_from_slice(&part);
                    }
                    return Ok((State::Body(body, head, Some(clear)), None));
                }
                // The body already ended.
                State::Done | State::Failed => return Err(Error::MalformedEnvelope),
            }
        }
    }

    /// Read the head in chunk 0. `opener` opens the later chunks: `None` if chunk 0 is the final chunk.
    fn open_head(
        &self,
        chunk: Vec<u8>,
        opener: Option<ChunkOpener>,
    ) -> Result<(State, Option<ResponsePart>), Error> {
        let (mut head, rest) = read_head(&chunk, opener.is_none(), self.limits)?;
        let ReplyContent { length, zstd, sse } =
            ReplyContent::of(self.method, head.status, &head.headers).map_err(decode_error)?;
        if zstd {
            message::drop_coded_fields(&mut head.headers);
        }
        let limit = (!sse).then_some(self.limits.max_body_len as u64);
        let content = Content::new(chunk, rest, zstd, length, limit)?;
        let body = Box::new(MessageReader::new(opener, content));
        let part = sse.then(|| ResponsePart::Head(head.clone()));
        let clear = (!sse).then(Vec::new);
        Ok((State::Body(body, head, clear), part))
    }
}

impl State {
    /// The body has no more bytes.
    fn end(self) -> Result<(Self, Option<ResponsePart>), Error> {
        match self {
            Self::Body(mut body, head, None) => Ok(match body.finish()? {
                Some(part) => (Self::Body(body, head, None), Some(ResponsePart::Sse(part))),
                None => (Self::Done, None),
            }),
            Self::Body(mut body, head, Some(mut clear)) => {
                while let Some(part) = body.finish()? {
                    clear.extend_from_slice(&part);
                }
                let response = Response {
                    status: head.status,
                    headers: head.headers,
                    body: clear,
                };
                Ok((Self::Done, Some(ResponsePart::Finite(response))))
            }
            Self::Done => Ok((Self::Done, None)),
            _ => Err(Error::MalformedEnvelope),
        }
    }
}
