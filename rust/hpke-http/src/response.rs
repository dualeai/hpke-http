//! Checked v4 response records. A caller supplies true transport EOF separately.

use crate::{
    Error, HeaderField, Method, Response,
    codec::{RESPONSE_NONCE_LEN, TAG_LEN, VERSION},
    compression,
    engine::{ResponseMaterial, derive_response_key_nonce},
    hpke,
    message::{self, decode_error},
    record::{RecordOpener, RecordSealer, fill},
    sse::validate_block,
};

const MAGIC: &[u8] = b"HHRP";
const PREFIX_LEN: usize = 4 + 1 + RESPONSE_NONCE_LEN;
const AAD_DOMAIN: &[u8] = b"hpke-http/4 response record\0";
const START: u8 = 1;
const DATA: u8 = 2;
const END: u8 = 3;
/// The opener keeps its buffer between records up to this size, and frees a larger one.
const RETAIN_FRAME_CAPACITY: usize = 64 * 1024;

/// The checked response kind, based on its single Content-Type field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResponseMode {
    /// A bounded complete body follows, in zero or one DATA record.
    Finite,
    /// Each DATA record contains one complete SSE block.
    Sse,
}

/// Fields released after a valid START tag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResponseHead {
    /// Inner HTTP status.
    pub status: u16,
    /// Ordered checked fields.
    pub headers: Vec<HeaderField>,
    /// Response body kind.
    pub mode: ResponseMode,
}

/// One checked record. The opener keeps a finite body until [`ResponseOpener::finish_eof`].
#[derive(Debug, Eq, PartialEq)]
pub enum ResponseRecord {
    /// The first checked record.
    Start(ResponseHead),
    /// One checked complete SSE block.
    SseData(Vec<u8>),
    /// The checked terminal record. Transport EOF must still follow.
    End,
}

fn classify_head(
    status: u16,
    headers: &[HeaderField],
    material: &ResponseMaterial,
) -> Result<ResponseMode, Error> {
    message::validate_response_head(status, headers, material.limits)?;
    let mut content_type = None;
    for field in headers {
        if field.name == b"content-type" && content_type.replace(field.value.as_slice()).is_some() {
            return Err(Error::InvalidConfiguration);
        }
    }
    let is_sse = content_type.is_some_and(|value| {
        value
            .split(|byte| *byte == b';')
            .next()
            .unwrap_or_default()
            .trim_ascii()
            .eq_ignore_ascii_case(b"text/event-stream")
    });
    if is_sse {
        if status != 200
            || material.method == Method::Head
            || headers
                .iter()
                .any(|field| field.name == b"content-length" || field.name == b"content-encoding")
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(ResponseMode::Sse)
    } else {
        Ok(ResponseMode::Finite)
    }
}

/// Check the size of a finite body against the method, the status and the Content-Length.
fn validate_body_len(head: &ResponseHead, method: Method, body_len: usize) -> Result<(), Error> {
    let no_body = method == Method::Head || matches!(head.status, 204 | 205 | 304);
    let valid_length = match message::content_length(&head.headers)? {
        None => true,
        Some(_) if head.status == 204 => false,
        // The size that a GET reply has.
        Some(_) if method == Method::Head || head.status == 304 => true,
        Some(length) => length == body_len as u64,
    };
    if !valid_length || (no_body && body_len > 0) {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

/// One response writer. Its key and sequence cannot be reused after failure.
pub struct ResponseSealer {
    records: Option<RecordSealer>,
    head: ResponseHead,
    method: Method,
    limits: crate::Limits,
    finite_body_given: bool,
}

impl ResponseSealer {
    /// Return the checked response mode.
    #[must_use]
    pub const fn head_mode(&self) -> ResponseMode {
        self.head.mode
    }

    pub(crate) fn new(
        material: &ResponseMaterial,
        status: u16,
        headers: Vec<HeaderField>,
        nonce: &[u8; RESPONSE_NONCE_LEN],
    ) -> Result<(Self, Vec<u8>), Error> {
        let mode = classify_head(status, &headers, material)?;
        let prefix = [MAGIC, &[VERSION][..], nonce].concat();
        let (key, base_nonce) = derive_response_key_nonce(material, nonce)?;
        let sealer = hpke::Sealer::new(&key, base_nonce)?;
        let mut records = RecordSealer::new(sealer, AAD_DOMAIN, &prefix);
        let start = [&status.to_be_bytes()[..], &message::encode_fields(&headers)].concat();
        let output = [prefix, records.seal(START, None, &start)?].concat();
        Ok((
            Self {
                records: Some(records),
                head: ResponseHead {
                    status,
                    headers,
                    mode,
                },
                method: material.method,
                limits: material.limits,
                finite_body_given: false,
            },
            output,
        ))
    }

    /// Protect one complete SSE block, including its final blank line. Lines end with
    /// LF only. [`crate::SseSplitter`] makes such blocks.
    ///
    /// # Errors
    /// Returns [`Error::MalformedEnvelope`] for a bad block, [`Error::InvalidConfiguration`]
    /// if the reply is not SSE or the writer is closed, or a limit or cryptographic
    /// error. Each error closes the writer.
    pub fn seal_sse_block(&mut self, block: &[u8]) -> Result<Vec<u8>, Error> {
        let result = self.seal_sse_block_inner(block);
        if result.is_err() {
            self.close();
        }
        result
    }

    fn seal_sse_block_inner(&mut self, block: &[u8]) -> Result<Vec<u8>, Error> {
        if self.head.mode != ResponseMode::Sse {
            return Err(Error::InvalidConfiguration);
        }
        let records = self.records.as_mut().ok_or(Error::InvalidConfiguration)?;
        validate_block(block, self.limits.max_body_len)?;
        let (coding, coded) = compression::encode(block);
        records.seal(DATA, Some(coding), &coded)
    }

    /// Protect the complete finite body. Call this one time. An empty body gives no DATA.
    ///
    /// # Errors
    /// Returns a validation, limit, or cryptographic error and closes the writer.
    pub fn seal_finite_body(&mut self, body: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        let result = self.seal_finite_body_inner(body);
        if result.is_err() {
            self.close();
        }
        result
    }

    fn seal_finite_body_inner(&mut self, body: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        if self.head.mode != ResponseMode::Finite || self.finite_body_given {
            return Err(Error::InvalidConfiguration);
        }
        let records = self.records.as_mut().ok_or(Error::InvalidConfiguration)?;
        if body.len() > self.limits.max_body_len {
            return Err(Error::LimitExceeded);
        }
        validate_body_len(&self.head, self.method, body.len())?;
        self.finite_body_given = true;
        if body.is_empty() {
            return Ok(None);
        }
        let (coding, coded) = compression::encode(body);
        records.seal(DATA, Some(coding), &coded).map(Some)
    }

    /// Protect END. In finite mode, call `seal_finite_body` once first, even
    /// for an empty body. The caller then ends the outer HTTP body.
    ///
    /// # Errors
    /// Returns an order or cryptographic error and closes the writer.
    pub fn finish(&mut self) -> Result<Vec<u8>, Error> {
        let records = self.records.take();
        if self.head.mode == ResponseMode::Finite && !self.finite_body_given {
            return Err(Error::InvalidConfiguration);
        }
        records
            .ok_or(Error::InvalidConfiguration)?
            .seal(END, None, &[])
    }

    /// Close this writer without a terminal record.
    pub fn close(&mut self) {
        self.records = None;
    }
}

/// A checked record reader that accepts any byte cuts.
pub struct ResponseOpener {
    /// `None` after an error, after `close`, and after the end.
    material: Option<ResponseMaterial>,
    prefix: Vec<u8>,
    records: Option<RecordOpener>,
    frame: Vec<u8>,
    head: Option<ResponseHead>,
    finite_body: Option<Vec<u8>>,
    ended: bool,
}

impl ResponseOpener {
    pub(crate) fn new(material: ResponseMaterial) -> Self {
        Self {
            material: Some(material),
            prefix: Vec::with_capacity(PREFIX_LEN),
            records: None,
            frame: Vec::new(),
            head: None,
            finite_body: None,
            ended: false,
        }
    }

    /// Read at most one checked record and return how many input bytes were used.
    /// Pass the unread suffix to the next call. Finite DATA stays inside the
    /// reader and returns no public record.
    ///
    /// # Errors
    /// Any parse, limit, order, or tag error closes this reader.
    pub fn feed(&mut self, input: &[u8]) -> Result<(usize, Option<ResponseRecord>), Error> {
        let result = self.feed_inner(input);
        if result.is_err() {
            self.close();
        }
        result
    }

    fn feed_inner(&mut self, input: &[u8]) -> Result<(usize, Option<ResponseRecord>), Error> {
        let material = self.material.as_ref().ok_or(Error::MalformedEnvelope)?;
        if input.is_empty() {
            return Ok((0, None));
        }
        if self.ended {
            return Err(Error::MalformedEnvelope);
        }
        let mut rest = input;
        if self.records.is_none() {
            fill(&mut self.prefix, &mut rest, PREFIX_LEN);
            if self.prefix.len() < PREFIX_LEN {
                return Ok((input.len(), None));
            }
            let nonce = self
                .prefix
                .strip_prefix(MAGIC)
                .and_then(|prefix| prefix.strip_prefix(&[VERSION]))
                .and_then(|nonce| nonce.try_into().ok())
                .ok_or(Error::MalformedEnvelope)?;
            let (key, base_nonce) = derive_response_key_nonce(material, nonce)?;
            let opener = hpke::Opener::new(&key, base_nonce)?;
            self.records = Some(RecordOpener::new(opener, AAD_DOMAIN, &self.prefix));
        }
        let record = self.read_record(&mut rest)?;
        if self.ended && !rest.is_empty() {
            return Err(Error::MalformedEnvelope);
        }
        Ok((input.len() - rest.len(), record))
    }

    fn read_record(&mut self, input: &mut &[u8]) -> Result<Option<ResponseRecord>, Error> {
        let material = self.material.as_ref().ok_or(Error::MalformedEnvelope)?;
        let records = self.records.as_mut().ok_or(Error::MalformedEnvelope)?;
        let limits = material.limits;
        let max_clear = if self.head.is_none() {
            4 + limits.max_header_bytes + limits.max_header_count * 16
        } else {
            2 + limits.max_body_len
        };
        let Some(clear) = records.feed(&mut self.frame, input, max_clear + TAG_LEN)? else {
            return Ok(None);
        };
        let record = match (&self.head, clear) {
            (None, [START, high, low, fields @ ..]) => {
                let status = u16::from_be_bytes([*high, *low]);
                let headers = message::decode_fields(fields, limits)?;
                let mode = classify_head(status, &headers, material).map_err(decode_error)?;
                let head = ResponseHead {
                    status,
                    headers,
                    mode,
                };
                self.head = Some(head.clone());
                Some(ResponseRecord::Start(head))
            }
            // A raw finite body keeps the frame, so that a large reply is not in memory twice.
            (Some(head), [DATA, compression::RAW, coded @ ..])
                if head.mode == ResponseMode::Finite
                    && self.finite_body.is_none()
                    && !coded.is_empty()
                    && coded.len() <= limits.max_body_len =>
            {
                let length = coded.len();
                let mut body = std::mem::take(&mut self.frame);
                body.truncate(body.len() - TAG_LEN);
                body.drain(..body.len() - length);
                // The frame grew by doubling. The caller can keep the body for a long time.
                body.shrink_to_fit();
                self.finite_body = Some(body);
                None
            }
            (Some(head), [DATA, coding, coded @ ..]) if self.finite_body.is_none() => {
                let body = compression::decode(*coding, coded, limits.max_body_len)?;
                if head.mode == ResponseMode::Finite {
                    self.finite_body = Some(body);
                    None
                } else {
                    validate_block(&body, limits.max_body_len)?;
                    Some(ResponseRecord::SseData(body))
                }
            }
            (Some(head), [END]) => {
                if head.mode == ResponseMode::Finite {
                    let body_len = self.finite_body.as_ref().map_or(0, Vec::len);
                    validate_body_len(head, material.method, body_len).map_err(decode_error)?;
                }
                self.ended = true;
                self.records = None;
                Some(ResponseRecord::End)
            }
            _ => return Err(Error::MalformedEnvelope),
        };
        if self.frame.capacity() > RETAIN_FRAME_CAPACITY {
            self.frame = Vec::new();
        } else {
            self.frame.clear();
        }
        Ok(record)
    }

    /// Call after the host observes real outer body EOF. Check END and release
    /// a finite reply, if any. This method cannot observe transport EOF itself.
    ///
    /// # Errors
    /// Returns an error if END is absent, the reader failed, or EOF was checked twice.
    pub fn finish_eof(&mut self) -> Result<Option<Response>, Error> {
        let complete = self.ended && self.material.is_some();
        let head = self.head.take().filter(|_| complete);
        let body = self.finite_body.take().unwrap_or_default();
        self.close();
        let head = head.ok_or(Error::MalformedEnvelope)?;
        Ok((head.mode == ResponseMode::Finite).then_some(Response {
            status: head.status,
            headers: head.headers,
            body,
        }))
    }

    /// Close this reader without claiming a complete response.
    pub fn close(&mut self) {
        self.material = None;
        self.records = None;
        self.frame = Vec::new();
        self.finite_body = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;

    fn field(name: &[u8], value: &[u8]) -> HeaderField {
        HeaderField {
            name: name.to_vec(),
            value: value.to_vec(),
        }
    }

    fn clear_start(status: u16, headers: &[HeaderField]) -> Vec<u8> {
        let mut clear = status.to_be_bytes().to_vec();
        clear.extend(message::encode_fields(headers));
        clear
    }

    type Record = (u8, Option<u8>, Vec<u8>);

    /// Use the record crypto directly, so that invalid clear bytes still have valid tags.
    fn sealed(
        method: Method,
        limits: Limits,
        records: &[Record],
    ) -> Result<(ResponseOpener, Vec<u8>), Error> {
        let material = ResponseMaterial {
            secret: zeroize::Zeroizing::new([7; 48]),
            enc: [8; crate::codec::ENC_LEN],
            method,
            limits,
        };
        let nonce = [9; RESPONSE_NONCE_LEN];
        let mut wire = [MAGIC, &[VERSION][..], &nonce].concat();
        let (key, base_nonce) = derive_response_key_nonce(&material, &nonce)?;
        let mut writer = RecordSealer::new(hpke::Sealer::new(&key, base_nonce)?, AAD_DOMAIN, &wire);
        for (kind, coding, body) in records {
            wire.extend(writer.seal(*kind, *coding, body)?);
        }
        Ok((ResponseOpener::new(material), wire))
    }

    fn feed_all(reader: &mut ResponseOpener, mut wire: &[u8]) -> Result<(), Error> {
        while !wire.is_empty() {
            wire = &wire[reader.feed(wire)?.0..];
        }
        Ok(())
    }

    fn read(method: Method, limits: Limits, records: &[Record]) -> Result<(), Error> {
        let (mut reader, wire) = sealed(method, limits, records)?;
        feed_all(&mut reader, &wire)?;
        reader.finish_eof().map(drop)
    }

    #[test]
    fn opener_rejects_authenticated_invalid_clear_records() {
        let duplicate_type = clear_start(
            200,
            &[
                field(b"content-type", b"text/plain"),
                field(b"content-type", b"text/event-stream"),
            ],
        );
        let sse_type = field(b"content-type", b"text/event-stream");
        let sse_start = clear_start(200, std::slice::from_ref(&sse_type));
        let mismatched_length = clear_start(200, &[field(b"content-length", b"4")]);
        let nonzero_205_length = clear_start(205, &[field(b"content-length", b"1")]);
        let sse_bad_status = clear_start(201, std::slice::from_ref(&sse_type));
        let sse_bad_coding = clear_start(200, &[sse_type, field(b"content-encoding", b"identity")]);
        let with_body = |status| {
            vec![
                (START, None, clear_start(status, &[])),
                (DATA, Some(compression::RAW), b"x".to_vec()),
                (END, None, vec![]),
            ]
        };
        let cases = [
            ("body on HEAD", Method::Head, with_body(200)),
            ("body with 204", Method::Get, with_body(204)),
            ("body with 205", Method::Get, with_body(205)),
            ("body with 304", Method::Get, with_body(304)),
            (
                "DATA in place of START",
                Method::Get,
                vec![(DATA, None, vec![0, 200]), (END, None, vec![])],
            ),
            (
                "END with a byte",
                Method::Get,
                vec![(START, None, vec![0, 200]), (END, None, vec![0])],
            ),
            (
                "duplicate Content-Type",
                Method::Get,
                vec![(START, None, duplicate_type), (END, None, vec![])],
            ),
            (
                "second finite DATA",
                Method::Get,
                vec![
                    (START, None, vec![0, 200]),
                    (DATA, Some(compression::RAW), b"first".to_vec()),
                    (DATA, Some(compression::RAW), b"second".to_vec()),
                    (END, None, vec![]),
                ],
            ),
            (
                "incomplete SSE block",
                Method::Get,
                vec![
                    (START, None, sse_start.clone()),
                    (DATA, Some(compression::RAW), b"data: incomplete\n".to_vec()),
                    (END, None, vec![]),
                ],
            ),
            (
                "finite Content-Length mismatch",
                Method::Get,
                vec![
                    (START, None, mismatched_length),
                    (DATA, Some(compression::RAW), b"abc".to_vec()),
                    (END, None, vec![]),
                ],
            ),
            (
                "nonzero 205 Content-Length",
                Method::Get,
                vec![(START, None, nonzero_205_length), (END, None, vec![])],
            ),
            (
                "SSE with wrong status",
                Method::Get,
                vec![(START, None, sse_bad_status), (END, None, vec![])],
            ),
            (
                "SSE with Content-Encoding",
                Method::Get,
                vec![(START, None, sse_bad_coding), (END, None, vec![])],
            ),
            (
                "SSE on HEAD",
                Method::Head,
                vec![(START, None, sse_start), (END, None, vec![])],
            ),
        ];

        for (name, method, records) in cases {
            assert_eq!(
                read(method, Limits::default(), &records),
                Err(Error::MalformedEnvelope),
                "{name}"
            );
        }
    }

    #[test]
    fn a_raw_finite_body_read_in_parts_has_no_spare_capacity() -> Result<(), Error> {
        let body = vec![5; 3000];
        let records = [
            (START, None, vec![0, 200]),
            (DATA, Some(compression::RAW), body.clone()),
            (END, None, vec![]),
        ];
        let (mut reader, wire) = sealed(Method::Get, Limits::default(), &records)?;
        for part in wire.chunks(7) {
            feed_all(&mut reader, part)?;
        }
        let read = reader.finish_eof()?.map(|response| response.body);
        assert_eq!(read.as_ref(), Some(&body));
        assert_eq!(read.map(|read| read.capacity()), Some(body.len()));
        Ok(())
    }

    #[test]
    fn opener_limits_the_length_and_the_clear_size_of_a_record() -> Result<(), Error> {
        let limits = Limits {
            max_body_len: 100,
            max_header_bytes: 10,
            max_header_count: 1,
            ..Limits::default()
        };
        let start = || (START, None, vec![0, 200]);
        // The reader refuses a long START or DATA from its length, before it keeps a byte of it.
        for (records, maximum) in [
            (vec![], 4 + 10 + 16 + TAG_LEN),
            (vec![start()], 2 + 100 + TAG_LEN),
        ] {
            for (length, result) in [(maximum, Ok(())), (maximum + 1, Err(Error::LimitExceeded))] {
                let (mut reader, mut wire) = sealed(Method::Get, limits, &records)?;
                let length = u32::try_from(length).map_err(|_| Error::LimitExceeded)?;
                wire.extend(length.to_be_bytes());
                assert_eq!(feed_all(&mut reader, &wire), result, "{length}");
            }
        }
        // A short zstd record can hold a long body.
        for (size, result) in [(100, Ok(())), (101, Err(Error::LimitExceeded))] {
            let clear = vec![0; size];
            let (coding, coded) = compression::encode(&clear);
            assert_eq!(coding, compression::ZSTD);
            let data = (DATA, Some(coding), coded.into_owned());
            let records = [start(), data, (END, None, vec![])];
            assert_eq!(read(Method::Get, limits, &records), result, "{size}");
        }
        Ok(())
    }
}
