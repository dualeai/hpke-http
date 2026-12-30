//! The content of one message: content chunks of Binary HTTP, then zstd, then the limits. Requests and
//! replies use this code.

use crate::{
    Error,
    bhttp::{Body, Rest},
    chunk::{ChunkOpener, Splitter},
    coding::Decoder,
};

/// Largest part that one read gives. A chunk of 64 KiB can decode to 2 GiB, so its size is no limit.
const MAX_PART: usize = 128 * 1024;
/// The content before zstd decoding and the padding have together at most two times the body limit plus
/// this. Without a limit, empty zstd blocks and padding would cost work up to the limit of the key. A
/// constant alone would refuse a long upload in small parts: zstd adds 3 bytes to a part that it cannot
/// make shorter.
const MAX_OVERHEAD: u64 = 1024 * 1024;

pub(crate) struct Content {
    body: Body,
    decoder: Option<Decoder>,
    /// The content-length: the content before zstd decoding must have this size.
    length: Option<u64>,
    /// Size of the content until now, before zstd decoding.
    coded: u64,
    /// Largest size of the content before zstd decoding, together with the padding.
    max_coded: u64,
    /// Largest content-length: `max_coded`, or without zstd the limit.
    max_length: u64,
    /// What the limit still permits after zstd decoding.
    clear_left: u64,
    /// The open chunk, and how many of its bytes are used.
    chunk: Vec<u8>,
    at: usize,
}

impl Content {
    /// `chunk` is chunk 0, with the head in front of `rest.at`. `limit` is the largest clear body, or
    /// `None` for SSE, which has no end that a limit can use.
    pub(crate) fn new(
        chunk: Vec<u8>,
        rest: Rest,
        zstd: bool,
        length: Option<u64>,
        limit: Option<u64>,
    ) -> Result<Self, Error> {
        let limit = limit.unwrap_or(u64::MAX);
        let max_coded = limit.saturating_mul(2).saturating_add(MAX_OVERHEAD);
        Ok(Self {
            body: Body::new(rest.form),
            decoder: zstd.then(Decoder::new).transpose()?,
            length,
            coded: 0,
            max_coded,
            max_length: if zstd { max_coded } else { limit },
            clear_left: limit,
            chunk,
            at: rest.at,
        })
    }

    /// Give the next chunk. First call [`Self::read`] until it gives `None`.
    pub(crate) fn next_chunk(&mut self, chunk: Vec<u8>) -> Result<(), Error> {
        self.all_read()?;
        (self.chunk, self.at) = (chunk, 0);
        Ok(())
    }

    /// Decode the next part of the open chunk. Gives `None` when the chunk has no more.
    pub(crate) fn read(&mut self) -> Result<Option<Vec<u8>>, Error> {
        // A content-length that is too large fails before its content comes.
        if self.length.is_some_and(|length| length > self.max_length) {
            return Err(Error::LimitExceeded);
        }
        let mut part = Vec::new();
        loop {
            let mut left = &self.chunk[self.at..];
            let content = self.body.content(&mut left)?;
            let mut input = content;
            if let Some(decoder) = &mut self.decoder {
                decoder.read(&mut input, &mut part, MAX_PART)?;
            } else {
                let (now, later) = input.split_at(input.len().min(MAX_PART - part.len()));
                part.extend_from_slice(now);
                input = later;
            }
            let used = content.len() - input.len();
            self.body.used(used);
            self.coded += used as u64;
            self.at = self.chunk.len() - left.len() + used;
            if self.coded + self.body.padding > self.max_coded {
                return Err(Error::LimitExceeded);
            }
            // No content is left in the chunk, or the part is full.
            if used == 0 || part.len() >= MAX_PART {
                break;
            }
        }
        if part.is_empty() {
            return Ok(None);
        }
        self.clear_left = self
            .clear_left
            .checked_sub(part.len() as u64)
            .ok_or(Error::LimitExceeded)?;
        Ok(Some(part))
    }

    /// No byte of the message gets lost, also if a caller stops to read too early.
    fn all_read(&self) -> Result<(), Error> {
        if self.at == self.chunk.len() {
            Ok(())
        } else {
            Err(Error::MalformedEnvelope)
        }
    }

    /// The end of the message. First call [`Self::read`] until it gives `None`.
    pub(crate) fn finish(&self) -> Result<(), Error> {
        self.all_read()?;
        self.body.finish()?;
        if let Some(decoder) = &self.decoder {
            decoder.finish()?;
        }
        if self.length.is_some_and(|length| length != self.coded) {
            return Err(Error::MalformedEnvelope);
        }
        Ok(())
    }
}

/// Reads a message after its head, from body parts of any size. After an error it reads no more.
pub(crate) struct MessageReader {
    /// `None` after an error.
    live: Option<Live>,
}

struct Live {
    /// Opens the later chunks. `None` after the final chunk.
    chunks: Option<(Splitter, ChunkOpener)>,
    content: Content,
}

impl MessageReader {
    /// `opener` opens the chunks after chunk 0. It is `None` if chunk 0 is the final chunk.
    pub(crate) fn new(opener: Option<ChunkOpener>, content: Content) -> Self {
        let chunks = opener.map(|opener| (Splitter::default(), opener));
        Self {
            live: Some(Live { chunks, content }),
        }
    }

    /// Use bytes of `input`. Gives the next clear part, or `None` when it needs more bytes. Call it
    /// until `None`, also if `input` is empty.
    pub(crate) fn feed(&mut self, input: &mut &[u8]) -> Result<Option<Vec<u8>>, Error> {
        self.step(|live| live.next(input))
    }

    /// The end of the body. Gives the next clear part, or `None` when the whole message is good. Call it
    /// until `None`.
    pub(crate) fn finish(&mut self) -> Result<Option<Vec<u8>>, Error> {
        self.step(|live| {
            if let Some(part) = live.next(&mut &[][..])? {
                return Ok(Some(part));
            }
            if let Some((splitter, mut opener)) = live.chunks.take() {
                live.content
                    .next_chunk(opener.open(splitter.finish()?, true)?)?;
                if let Some(part) = live.content.read()? {
                    return Ok(Some(part));
                }
            }
            live.content.finish().map(|()| None)
        })
    }

    fn step<T>(&mut self, call: impl FnOnce(&mut Live) -> Result<T, Error>) -> Result<T, Error> {
        let mut live = self.live.take().ok_or(Error::MalformedEnvelope)?;
        let result = call(&mut live)?;
        self.live = Some(live);
        Ok(result)
    }
}

impl Live {
    fn next(&mut self, input: &mut &[u8]) -> Result<Option<Vec<u8>>, Error> {
        loop {
            if let Some(part) = self.content.read()? {
                return Ok(Some(part));
            }
            let Some((splitter, opener)) = &mut self.chunks else {
                // No byte can come after the final chunk.
                return if input.is_empty() {
                    Ok(None)
                } else {
                    Err(Error::MalformedEnvelope)
                };
            };
            let Some(chunk) = splitter.feed(input)? else {
                return Ok(None);
            };
            self.content.next_chunk(opener.open(chunk, false)?)?;
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use serde_json::Value;

    use super::{Content, MAX_OVERHEAD, MAX_PART};
    use crate::{
        Error, Limits,
        bhttp::{Form, Rest, read_request, read_response},
        coding::compress_event,
        varint,
        vectors::hex,
    };

    const REST: Rest = Rest {
        at: 0,
        form: Form::Indeterminate,
    };

    /// Read all parts of all chunks. The first chunk starts with the head.
    fn read(
        mut chunks: Vec<Vec<u8>>,
        rest: Rest,
        zstd: bool,
        length: Option<u64>,
        limit: Option<u64>,
    ) -> Result<Vec<u8>, Error> {
        let later = chunks.split_off(1);
        let mut content = Content::new(chunks.remove(0), rest, zstd, length, limit)?;
        let mut clear = Vec::new();
        let mut later = later.into_iter();
        loop {
            while let Some(part) = content.read()? {
                assert!(!part.is_empty() && part.len() <= MAX_PART);
                clear.extend(part);
            }
            let Some(chunk) = later.next() else { break };
            content.next_chunk(chunk)?;
        }
        content.finish()?;
        Ok(clear)
    }

    /// One content chunk and the end of the message.
    fn message(content: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        varint::write_vec(&mut out, content);
        out.extend_from_slice(&[0, 0]);
        out
    }

    #[test]
    fn reads_the_protocol_vectors() {
        let vectors: Value =
            serde_json::from_str(include_str!("../tests/vectors/protocol-v6.json")).unwrap();
        for case in vectors["cases"].as_array().unwrap() {
            // The chunks of a socket after its head hold frames.
            if case["use"] == "channel" {
                continue;
            }
            for name in ["request", "response"] {
                let expected = &case[name];
                let plaintexts = case[format!("{name}_plaintexts")].as_array().unwrap();
                let chunks: Vec<_> = plaintexts.iter().map(hex).collect();
                let (last, limits) = (chunks.len() == 1, Limits::default());
                let (fields, rest) = if name == "request" {
                    let (head, rest) = read_request(&chunks[0], last, limits).unwrap();
                    (head.fields, rest)
                } else {
                    let (head, rest) = read_response(&chunks[0], last, limits).unwrap();
                    (head.fields, rest)
                };
                let zstd = fields.contains(&(&b"content-encoding"[..], &b"zstd"[..]));
                let clear = read(chunks.clone(), rest, zstd, None, None).unwrap();
                if let Some(events) = expected["events_sha256"].as_array() {
                    assert_eq!(clear.is_empty(), events.is_empty());
                } else {
                    let decoded = expected.get("decoded_content");
                    assert_eq!(clear, hex(decoded.unwrap_or(&expected["content"])));
                }
            }
        }
    }

    #[test]
    fn a_cut_changes_nothing() {
        let clear: Vec<u8> = (0..100).cycle().take(5000).collect();
        let coded = compress_event(&clear).unwrap();
        for (content, zstd) in [(&clear, false), (&coded, true)] {
            // Two content chunks, the end, no trailers, and padding.
            let (first, second) = content.split_at(content.len() / 3);
            let mut all = Vec::new();
            varint::write_vec(&mut all, first);
            varint::write_vec(&mut all, second);
            all.extend_from_slice(&[0; 40]);
            for size in [1, 2, 3, 7, 1000, all.len()] {
                let chunks = all.chunks(size).map(<[u8]>::to_vec).collect();
                let length = Some(content.len() as u64);
                let result = read(chunks, REST, zstd, length, Some(5000));
                assert_eq!(result.as_ref(), Ok(&clear), "{zstd} {size}");
            }
        }
    }

    #[test]
    fn checks_the_content_length_before_decoding() {
        let coded = compress_event(&[b'a'; 1000]).unwrap();
        let size = coded.len() as u64;
        for (length, valid) in [
            (None, true),
            (Some(size), true),
            (Some(size - 1), false),
            (Some(size + 1), false),
            (Some(1000), false),
        ] {
            let result = read(vec![message(&coded)], REST, true, length, None);
            assert_eq!(result.is_ok(), valid, "{length:?}");
        }
        assert!(read(vec![vec![]], REST, false, Some(0), None).is_ok());
        assert!(read(vec![vec![]], REST, false, Some(1), None).is_err());
    }

    #[test]
    fn limits_the_clear_content() {
        let clear = vec![b'a'; 300_000];
        let coded = compress_event(&clear).unwrap();
        for (content, zstd) in [(&clear, false), (&coded, true)] {
            for (limit, result) in [
                (300_000, Ok(clear.clone())),
                (299_999, Err(Error::LimitExceeded)),
            ] {
                let read = read(vec![message(content)], REST, zstd, None, Some(limit));
                assert_eq!(read, result);
            }
        }
    }

    #[test]
    fn limits_the_coded_content_and_the_padding() {
        let size = usize::try_from(MAX_OVERHEAD).unwrap();
        for (more, valid) in [(0, true), (1, false)] {
            // Only padding, after a head of 5 bytes, the end of the content and no trailers.
            let chunk = vec![0; 5 + 2 + size + more];
            let result = read(vec![chunk], Rest { at: 5, ..REST }, false, None, Some(0));
            assert_eq!(result.is_ok(), valid);
            // Empty zstd frames, and padding after them. The lengths of content chunks do not count.
            let frame = compress_event(b"").unwrap();
            let mut all = Vec::new();
            for _ in 0..1000 {
                varint::write_vec(&mut all, &frame);
            }
            all.resize(1000 + 2 + size + more, 0);
            let chunks = all.chunks(65_536).map(<[u8]>::to_vec).collect();
            assert_eq!(read(chunks, REST, true, None, Some(0)).is_ok(), valid);
        }
        // Two times the limit, and 1 MiB. The first 10 bytes are clear content.
        for (more, valid) in [(0, true), (1, false)] {
            let mut chunk = message(&[b'a'; 10]);
            chunk.resize(chunk.len() + 10 + size + more, 0);
            let result = read(vec![chunk], REST, false, None, Some(10));
            assert_eq!(result.is_ok(), valid);
        }
        // The content-length alone is too large: no content is necessary to see it.
        for (limit, zstd) in [(10, false), (2 * 10 + MAX_OVERHEAD, true)] {
            for (length, valid) in [(limit, true), (limit + 1, false), (u64::MAX, false)] {
                let mut content = Content::new(vec![], REST, zstd, Some(length), Some(10)).unwrap();
                assert_eq!(content.read().is_ok(), valid);
            }
        }
        // More than 1 MiB of lengths: an upload of single bytes, at its limit.
        let mut all = [1, b'a'].repeat(size + 1);
        all.extend_from_slice(&[0, 0]);
        let chunks = all.chunks(65_536).map(<[u8]>::to_vec).collect();
        let clear = read(chunks, REST, false, None, Some(MAX_OVERHEAD + 1)).unwrap();
        assert_eq!(clear.len(), size + 1);
    }

    #[test]
    fn a_chunk_that_is_not_read_is_an_error() {
        let mut content = Content::new(message(b"abc"), REST, false, None, None).unwrap();
        assert!(content.next_chunk(Vec::new()).is_err());
        assert!(content.finish().is_err());
        assert_eq!(content.read(), Ok(Some(b"abc".to_vec())));
        assert_eq!(content.read(), Ok(None));
        assert_eq!(content.finish(), Ok(()));
    }
}
