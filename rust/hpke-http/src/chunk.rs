//! The chunks of a protected message (PROTOCOL.md, "Chunks"; chunked-08, sections 4 and 6). Both
//! directions use this code.

use crate::{
    Error,
    crypto::{Active, TAG_LEN},
    hpke::{Opener, Sealer},
    varint,
};

/// Largest plaintext of one chunk.
pub(crate) const MAX_PLAINTEXT: usize = 64 * 1024;
/// Largest ciphertext of one chunk, with its tag.
pub(crate) const MAX_CIPHERTEXT: usize = MAX_PLAINTEXT + TAG_LEN;

/// The associated data. It keeps an attacker from cutting a message after one of its chunks.
const fn aad(last: bool) -> &'static [u8] {
    if last { b"final" } else { b"" }
}

/// The number in front of a chunk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Length {
    /// Size of the ciphertext of a chunk that is not final.
    Exact(usize),
    /// The final chunk: it runs to the end of the body.
    ToEnd,
}

impl Length {
    /// Read the number and its width. Gives `None` if bytes are missing.
    pub(crate) fn read(input: &[u8]) -> Result<Option<(Self, usize)>, Error> {
        let Some((length, width)) = varint::read(input) else {
            return Ok(None);
        };
        match usize::try_from(length) {
            Ok(0) => Ok(Some((Self::ToEnd, width))),
            Ok(length) if length <= MAX_CIPHERTEXT => Ok(Some((Self::Exact(length), width))),
            // The format sets this bound, and no setting changes it.
            _ => Err(Error::MalformedEnvelope),
        }
    }
}

/// Move bytes from `input` to `buffer`, until `buffer` has `size` bytes.
pub(crate) fn fill(buffer: &mut Vec<u8>, input: &mut &[u8], size: usize) {
    let missing = size.saturating_sub(buffer.len());
    let (now, rest) = input.split_at(missing.min(input.len()));
    buffer.extend_from_slice(now);
    *input = rest;
}

/// Cuts a body into the ciphertexts of its chunks. It holds at most one chunk.
#[derive(Default)]
pub(crate) struct Splitter {
    /// The open chunk, after its number is read.
    open: Option<Length>,
    /// The first bytes of the number, or of the open chunk.
    held: Vec<u8>,
}

impl Splitter {
    /// Use bytes of `input`, until a chunk that is not final is complete. Gives its ciphertext.
    pub(crate) fn feed(&mut self, input: &mut &[u8]) -> Result<Option<Vec<u8>>, Error> {
        while let Some(&byte) = input.first() {
            match self.open {
                None => {
                    self.held.push(byte);
                    *input = &input[1..];
                    if let Some((length, _)) = Length::read(&self.held)? {
                        self.held.clear();
                        self.open = Some(length);
                    }
                }
                Some(Length::Exact(length)) => {
                    fill(&mut self.held, input, length);
                    if self.held.len() == length {
                        self.open = None;
                        return Ok(Some(std::mem::take(&mut self.held)));
                    }
                }
                Some(Length::ToEnd) => {
                    if input.len() > MAX_CIPHERTEXT - self.held.len() {
                        return Err(Error::MalformedEnvelope);
                    }
                    self.held.extend_from_slice(input);
                    *input = &[];
                }
            }
        }
        Ok(None)
    }

    /// The end of the body. Gives the ciphertext of the final chunk.
    pub(crate) fn finish(self) -> Result<Vec<u8>, Error> {
        match self.open {
            Some(Length::ToEnd) => Ok(self.held),
            _ => Err(Error::MalformedEnvelope),
        }
    }
}

/// Opens the chunks of one direction in order. After an error it opens no other.
pub(crate) struct ChunkOpener(Option<Opener<Active>>);

impl ChunkOpener {
    pub(crate) const fn new(opener: Opener<Active>) -> Self {
        Self(Some(opener))
    }

    pub(crate) fn near_limit(&self) -> bool {
        self.0.as_ref().is_some_and(Opener::near_limit)
    }

    /// Check one ciphertext. Gives its plaintext in the same buffer.
    pub(crate) fn open(&mut self, mut chunk: Vec<u8>, last: bool) -> Result<Vec<u8>, Error> {
        let mut opener = self.0.take().ok_or(Error::AuthenticationFailed)?;
        let (text, tag) = chunk
            .split_last_chunk_mut::<TAG_LEN>()
            .ok_or(Error::AuthenticationFailed)?;
        // chunked-08, section 6: a chunk with no plaintext that is not final is an error too.
        if text.is_empty() && !last {
            return Err(Error::AuthenticationFailed);
        }
        opener
            .open(aad(last), text, tag)
            .map_err(|error| match error {
                Error::LimitExceeded => error,
                _ => Error::AuthenticationFailed,
            })?;
        chunk.truncate(chunk.len() - TAG_LEN);
        self.0 = Some(opener);
        Ok(chunk)
    }
}

/// Seals the chunks of one direction in order. After an error it seals no other.
pub(crate) struct ChunkSealer(Sealer<Active>);

impl ChunkSealer {
    pub(crate) const fn new(sealer: Sealer<Active>) -> Self {
        Self(sealer)
    }

    pub(crate) const fn near_limit(&self) -> bool {
        self.0.near_limit()
    }

    /// Append `text` to `out` in chunks of at most 64 KiB. `last`: the final chunk ends them, also if
    /// `text` is empty.
    pub(crate) fn seal(
        &mut self,
        mut text: &[u8],
        last: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let start = out.len();
        // One allocation for all chunks. The number in front of a chunk has at most 4 bytes.
        out.reserve(text.len() + (text.len() / MAX_PLAINTEXT + 1) * (4 + TAG_LEN));
        loop {
            let (now, later) = text.split_at(text.len().min(MAX_PLAINTEXT));
            let last = last && later.is_empty();
            if now.is_empty() && !last {
                return Ok(());
            }
            varint::write(
                out,
                if last {
                    0
                } else {
                    (now.len() + TAG_LEN) as u64
                },
            );
            let chunk = out.len();
            out.extend_from_slice(now);
            match self.0.seal(aad(last), &mut out[chunk..]) {
                Ok(tag) => out.extend_from_slice(&tag),
                Err(error) => {
                    // `out` must not keep clear bytes.
                    out.truncate(start);
                    return Err(error);
                }
            }
            if last {
                return Ok(());
            }
            text = later;
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use serde_json::Value;
    use zeroize::Zeroizing;

    use super::{
        ChunkOpener, ChunkSealer, Length, MAX_CIPHERTEXT, MAX_PLAINTEXT, Splitter, varint,
    };
    use crate::{
        Error,
        crypto::TAG_LEN,
        hpke::{ENC_LEN, Opener, Sealer},
        vectors::hex,
    };

    const NONCE_LEN: usize = 32;

    fn pair(key: &[u8], nonce: &[u8]) -> (ChunkSealer, ChunkOpener) {
        let (key, nonce) = (key.try_into().unwrap(), nonce.try_into().unwrap());
        (
            ChunkSealer::new(Sealer::new(&key, Zeroizing::new(nonce)).unwrap()),
            ChunkOpener::new(Opener::new(&key, Zeroizing::new(nonce)).unwrap()),
        )
    }

    /// Cut a body that comes in parts of `size` bytes.
    fn split(body: &[u8], size: usize) -> Result<Vec<Vec<u8>>, Error> {
        let (mut splitter, mut chunks) = (Splitter::default(), Vec::new());
        for mut part in body.chunks(size) {
            while let Some(chunk) = splitter.feed(&mut part)? {
                chunks.push(chunk);
            }
            assert_eq!(part, b"");
        }
        chunks.push(splitter.finish()?);
        Ok(chunks)
    }

    #[test]
    fn has_the_framing_of_the_chunked_ohttp_examples() {
        let vectors: Value =
            serde_json::from_str(include_str!("../tests/vectors/ohttp-rfc.json")).unwrap();
        let example = &vectors["chunked_ohttp"];
        // The request starts with the header (7 bytes) and an X25519 key. The response starts with a
        // nonce of 16 bytes.
        for (name, start) in [("request", 7 + 32), ("response", 16)] {
            let body = hex(&example[format!("encapsulated_{name}")]);
            let sizes: Vec<_> = example[format!("{name}_split")]
                .as_array()
                .unwrap()
                .iter()
                .map(|size| usize::try_from(size.as_u64().unwrap()).unwrap() + TAG_LEN)
                .collect();
            for size in 1..=body.len() {
                let chunks = split(&body[start..], size).unwrap();
                assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), sizes);
            }
        }
    }

    /// Each case of protocol-v6.json, in both directions.
    #[test]
    fn seals_and_opens_the_protocol_vectors() {
        let vectors: Value =
            serde_json::from_str(include_str!("../tests/vectors/protocol-v6.json")).unwrap();
        for case in vectors["cases"].as_array().unwrap() {
            let header = hex(&case["header"]).len() + ENC_LEN;
            for (key, nonce, name, start) in [
                ("key", "base_nonce", "request", header),
                ("response_key", "response_base_nonce", "response", NONCE_LEN),
            ] {
                let all = |suffix: &str| -> Vec<Vec<u8>> {
                    let list = case[format!("{name}_{suffix}")].as_array().unwrap();
                    list.iter().map(hex).collect()
                };
                let (texts, chunks) = (all("plaintexts"), all("chunks"));
                let (mut sealer, mut opener) = pair(&hex(&case[key]), &hex(&case[nonce]));
                for (at, (text, chunk)) in texts.iter().zip(&chunks).enumerate() {
                    let last = at + 1 == texts.len();
                    let chunk = if at == 0 { &chunk[start..] } else { chunk };
                    let mut body = Vec::new();
                    sealer.seal(text, last, &mut body).unwrap();
                    assert_eq!(body, chunk, "{} {name} {at}", case["name"]);
                    let (length, width) = Length::read(chunk).unwrap().unwrap();
                    assert_eq!(length == Length::ToEnd, last);
                    let clear = opener.open(chunk[width..].to_vec(), last);
                    assert_eq!(clear.as_ref(), Ok(text));
                }
                assert_eq!(texts.len(), chunks.len());
            }
        }
    }

    #[test]
    fn cuts_long_text_into_chunks() {
        for (size, chunks) in [
            (0, &[0][..]),
            (1, &[1]),
            (MAX_PLAINTEXT, &[MAX_PLAINTEXT]),
            (MAX_PLAINTEXT + 1, &[MAX_PLAINTEXT, 1]),
            (2 * MAX_PLAINTEXT, &[MAX_PLAINTEXT, MAX_PLAINTEXT]),
        ] {
            let text = vec![7; size];
            let (mut sealer, mut opener) = pair(&[1; 32], &[2; 12]);
            let mut body = Vec::new();
            sealer.seal(&text, true, &mut body).unwrap();
            let parts = split(&body, 1000).unwrap();
            let sizes: Vec<_> = parts.iter().map(|part| part.len() - TAG_LEN).collect();
            assert_eq!(sizes, chunks);
            let count = parts.len();
            let mut clear = Vec::new();
            for (at, part) in parts.into_iter().enumerate() {
                clear.extend(opener.open(part, at + 1 == count).unwrap());
            }
            assert_eq!(clear, text);
        }
        // No text and not the end: no chunk.
        let mut body = Vec::new();
        pair(&[1; 32], &[2; 12])
            .0
            .seal(b"", false, &mut body)
            .unwrap();
        assert_eq!(body, b"");
    }

    #[test]
    fn finds_each_change_of_the_chunks() {
        let seal = |last| {
            let (mut sealer, opener) = pair(&[1; 32], &[2; 12]);
            let mut chunks = Vec::new();
            for (text, last) in [(&b"one"[..], false), (b"two", last)] {
                let mut chunk = Vec::new();
                sealer.seal(text, last, &mut chunk).unwrap();
                chunks.push(chunk.split_off(1));
            }
            (chunks, opener)
        };
        // A chunk that is not final is sent as final, and the other way round.
        for last in [false, true] {
            let (chunks, mut opener) = seal(last);
            opener.open(chunks[0].clone(), false).unwrap();
            assert_eq!(
                opener.open(chunks[1].clone(), !last),
                Err(Error::AuthenticationFailed)
            );
        }
        // Another order, a changed byte, a short chunk. After the error the opener stays closed.
        let (chunks, _) = seal(true);
        let mut changed = chunks[0].clone();
        changed[0] ^= 1;
        for bad in [chunks[1].clone(), changed, vec![0; TAG_LEN - 1], Vec::new()] {
            let (_, mut opener) = seal(true);
            for chunk in [bad, chunks[0].clone()] {
                assert_eq!(opener.open(chunk, false), Err(Error::AuthenticationFailed));
            }
        }
        // chunked-08, section 6: no plaintext in a chunk that is not final.
        let (mut sealer, mut opener) = pair(&[1; 32], &[2; 12]);
        let tag = sealer.0.seal(b"", &mut []).unwrap();
        assert_eq!(
            opener.open(tag.to_vec(), false),
            Err(Error::AuthenticationFailed)
        );
    }

    #[test]
    fn limits_a_chunk_before_it_is_complete() {
        for (size, valid) in [(MAX_CIPHERTEXT, true), (MAX_CIPHERTEXT + 1, false)] {
            let mut length = Vec::new();
            varint::write(&mut length, size as u64);
            assert_eq!(Length::read(&length).is_ok(), valid);
            assert_eq!(
                Splitter::default().feed(&mut &length[..]).is_ok(),
                valid,
                "{size}"
            );
            // The final chunk has no length.
            let mut splitter = Splitter::default();
            splitter.feed(&mut &[0][..]).unwrap();
            splitter.feed(&mut &vec![0; size - 1][..]).unwrap();
            assert_eq!(splitter.feed(&mut &[0][..]).is_ok(), valid);
        }
        assert_eq!(Length::read(&[0xff; 8]), Err(Error::MalformedEnvelope));
        // Wider forms of the same numbers.
        assert_eq!(Length::read(&[0x40, 0]), Ok(Some((Length::ToEnd, 2))));
        assert_eq!(Length::read(&[0x40, 20]), Ok(Some((Length::Exact(20), 2))));
        assert_eq!(Length::read(&[0x40]), Ok(None));
    }

    #[test]
    fn a_body_must_have_a_final_chunk() {
        for body in [&b""[..], b"\x40", b"\x03ab", b"\x03abc"] {
            for size in 1..=body.len().max(1) {
                assert_eq!(split(body, size), Err(Error::MalformedEnvelope));
            }
        }
        assert_eq!(split(b"\x03abc\x00", 1), Ok(vec![b"abc".into(), vec![]]));
    }
}
