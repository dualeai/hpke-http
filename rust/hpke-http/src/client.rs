//! The client side of one exchange (PROTOCOL.md, "Protected request" and "Protected response").

use zeroize::Zeroizing;

use crate::{
    Error, HeaderField, Limits, Method, Request, RequestHead, Response,
    bhttp::{self, END},
    chunk::{ChunkOpener, ChunkSealer, Splitter},
    coding::{MIN_BODY, UploadWriter, compress_body},
    content::{Content, MessageReader},
    crypto::Active,
    date,
    engine::validate_credential,
    envelope::{RESPONSE_NONCE_LEN, ReplySecret, info, write_header},
    hpke::{self, Opener},
    message::{self, ReplyContent, decode_error},
    record::fill,
};

pub(crate) struct Client {
    key: hpke::PublicKey<Active>,
    key_id: u8,
    psk: Zeroizing<Vec<u8>>,
    psk_id: Vec<u8>,
    limits: Limits,
}

impl Client {
    pub(crate) fn new(
        key: hpke::PublicKey<Active>,
        key_id: u8,
        psk: Vec<u8>,
        psk_id: Vec<u8>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let psk = Zeroizing::new(psk);
        validate_credential(&psk, &psk_id)?;
        let limits = limits.validate()?;
        Ok(Self {
            key,
            key_id,
            psk,
            psk_id,
            limits,
        })
    }

    /// Start an upload. Gives the first bytes of the body too. They hold the whole head, so the server
    /// can refuse the request before the upload.
    pub(crate) fn begin_at(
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
        let text = self.head(
            (head.method, &head.authority, &head.path, &head.headers),
            coded,
            now_unix_s,
        )?;
        let coding = coded.then(UploadWriter::new).transpose()?;
        let (sealer, reader, first) = self.seal(head.method, &text, false)?;
        let upload = Upload {
            sealer,
            coding,
            left,
            exact: length.is_some(),
        };
        Ok((RequestWriter(Some(upload)), reader, first))
    }

    /// Protect one whole request.
    pub(crate) fn protect_at(
        &self,
        request: &Request,
        now_unix_s: u64,
    ) -> Result<(Vec<u8>, ResponseReader), Error> {
        let body_len = request.body.len();
        if body_len > self.limits.max_body_len || body_len as u64 > self.limits.max_request_bytes {
            return Err(Error::LimitExceeded);
        }
        if message::content_length(&request.headers)?
            .is_some_and(|length| length != body_len as u64)
        {
            return Err(Error::InvalidConfiguration);
        }
        let coded = compress_body(&request.body);
        let mut text = self.head(
            (
                request.method,
                &request.authority,
                &request.path,
                &request.headers,
            ),
            coded.is_some(),
            now_unix_s,
        )?;
        bhttp::write_content(&mut text, coded.as_ref().unwrap_or(&request.body));
        text.extend_from_slice(&END);
        let (_, reader, body) = self.seal(request.method, &text, true)?;
        Ok((body, reader))
    }

    fn head(
        &self,
        (method, authority, path, headers): (Method, &[u8], &[u8], &[HeaderField]),
        zstd: bool,
        now_unix_s: u64,
    ) -> Result<Vec<u8>, Error> {
        message::validate_target(method, authority, path, self.limits)?;
        let date = Some(date::write(now_unix_s)?);
        let fields = message::sent_fields(headers, date, zstd, self.limits)?;
        bhttp::write_request(method.as_bytes(), authority, path, message::pairs(&fields))
    }

    /// Make a new encapsulation, and seal the first text of the message.
    fn seal(
        &self,
        method: Method,
        text: &[u8],
        last: bool,
    ) -> Result<(ChunkSealer, ResponseReader, Vec<u8>), Error> {
        let header = write_header(self.key_id, &self.psk_id);
        let psk = (self.psk.as_slice(), self.psk_id.as_slice());
        let (enc, sealer, exporter) = hpke::sender(&self.key, &info(&header), psk)?;
        let mut out = [&header[..], &enc].concat();
        let mut sealer = ChunkSealer::new(sealer);
        sealer.seal(text, last, &mut out)?;
        let secret = ReplySecret::new(&exporter, enc)?;
        let reader = ResponseReader::new(secret, method, self.limits);
        Ok((sealer, reader, out))
    }
}

/// Writes the body of an upload. After an error it writes no more.
pub(crate) struct RequestWriter(Option<Upload>);

struct Upload {
    sealer: ChunkSealer,
    coding: Option<UploadWriter>,
    /// The clear bytes that the content-length or the limit still permits.
    left: u64,
    /// The app gave a content-length.
    exact: bool,
}

impl RequestWriter {
    /// Gives the protected bytes of the whole part. Send them at once: the server can read all of them.
    pub(crate) fn push(&mut self, part: &[u8]) -> Result<Vec<u8>, Error> {
        let mut upload = self.0.take().ok_or(Error::InvalidConfiguration)?;
        let out = upload.write(part, false)?;
        self.0 = Some(upload);
        Ok(out)
    }

    /// Gives the last bytes. Without them the server refuses the request.
    pub(crate) fn finish(self) -> Result<Vec<u8>, Error> {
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ResponseHead {
    pub status: u16,
    pub headers: Vec<HeaderField>,
}

/// What a reader gives of a reply.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum ResponsePart {
    /// The head of an SSE reply.
    Head(ResponseHead),
    /// Clear bytes of an event stream, cut at any place.
    Sse(Vec<u8>),
    /// A whole reply. It comes only after the end of the body.
    Finite(Response),
}

/// Reads the reply to one request, from body parts of any size. After an error it reads no more.
pub(crate) struct ResponseReader {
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
    pub(crate) fn feed(&mut self, input: &mut &[u8]) -> Result<Option<ResponsePart>, Error> {
        self.step(|reader, state| reader.next(state, input))
    }

    /// The end of the body. Gives the next part, or `None` when the whole reply is good. Call it until
    /// `None`.
    pub(crate) fn finish(&mut self) -> Result<Option<ResponsePart>, Error> {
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
        let (raw, rest) = bhttp::read_response(&chunk, opener.is_none(), self.limits)?;
        let informational = message::received_fields(&raw.informational)?;
        if message::content_length(&informational) != Ok(None) {
            return Err(Error::MalformedEnvelope);
        }
        let mut head = ResponseHead {
            status: raw.status,
            headers: message::received_fields(&raw.fields)?,
        };
        let ReplyContent { length, zstd, sse } =
            ReplyContent::of(self.method, head.status, &head.headers).map_err(decode_error)?;
        if zstd {
            message::drop_coded_fields(&mut head.headers);
        }
        let limit = (!sse).then_some(self.limits.max_body_len as u64);
        let content = Content::new(chunk, rest, zstd, length, limit);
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
