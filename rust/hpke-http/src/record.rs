//! One protected record: a four-byte length, then the sealed kind, coding and body.
//!
//! Requests and replies use the same two types. They differ only in the fixed
//! text at the start of the AAD, and in the key.
use crate::{Error, codec::TAG_LEN, crypto::Active, hpke};

/// `fixed || record number || ciphertext length`, with the fixed part kept between records.
struct RecordAad {
    bytes: Vec<u8>,
    fixed: usize,
}

impl RecordAad {
    fn new(label: &[u8], context: &[u8]) -> Self {
        let mut bytes = Vec::with_capacity(label.len() + context.len() + 12);
        bytes.extend_from_slice(label);
        bytes.extend_from_slice(context);
        Self {
            fixed: bytes.len(),
            bytes,
        }
    }

    fn of(&mut self, number: u64, ciphertext_len: u32) -> &[u8] {
        self.bytes.truncate(self.fixed);
        self.bytes.extend_from_slice(&number.to_be_bytes());
        self.bytes.extend_from_slice(&ciphertext_len.to_be_bytes());
        &self.bytes
    }
}

/// Writes records in order. After a failed record it writes no other.
pub(crate) struct RecordSealer {
    sealer: hpke::Sealer<Active>,
    aad: RecordAad,
}

impl RecordSealer {
    pub(crate) fn new(sealer: hpke::Sealer<Active>, label: &[u8], context: &[u8]) -> Self {
        Self {
            sealer,
            aad: RecordAad::new(label, context),
        }
    }

    /// Return the complete frame of the next record.
    pub(crate) fn seal(
        &mut self,
        kind: u8,
        coding: Option<u8>,
        body: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let length = body
            .len()
            .checked_add(1 + usize::from(coding.is_some()) + TAG_LEN)
            .ok_or(Error::LimitExceeded)?;
        let frame_len = length.checked_add(4).ok_or(Error::LimitExceeded)?;
        let length = u32::try_from(length).map_err(|_| Error::LimitExceeded)?;
        let mut frame = Vec::with_capacity(frame_len);
        frame.extend_from_slice(&length.to_be_bytes());
        frame.push(kind);
        frame.extend(coding);
        frame.extend_from_slice(body);
        let aad = self.aad.of(self.sealer.next(), length);
        let tag = self.sealer.seal(aad, &mut frame[4..])?;
        frame.extend_from_slice(&tag);
        Ok(frame)
    }
}

/// Reads records in order. After a wrong tag it reads no other.
pub(crate) struct RecordOpener {
    opener: hpke::Opener<Active>,
    aad: RecordAad,
}

impl RecordOpener {
    pub(crate) fn new(opener: hpke::Opener<Active>, label: &[u8], context: &[u8]) -> Self {
        Self {
            opener,
            aad: RecordAad::new(label, context),
        }
    }

    /// Move the bytes of one record from `input` to `frame`: the length, then the ciphertext. Gives
    /// the clear bytes when the record is complete. The caller then clears `frame`.
    pub(crate) fn feed<'a>(
        &mut self,
        frame: &'a mut Vec<u8>,
        input: &mut &[u8],
        max_ciphertext: usize,
    ) -> Result<Option<&'a [u8]>, Error> {
        fill(frame, input, 4);
        let Some(length) = frame.first_chunk() else {
            return Ok(None);
        };
        let length = u32::from_be_bytes(*length) as usize;
        if length < 1 + TAG_LEN {
            return Err(Error::MalformedEnvelope);
        }
        if length > max_ciphertext {
            return Err(Error::LimitExceeded);
        }
        fill(frame, input, 4 + length);
        if frame.len() < 4 + length {
            return Ok(None);
        }
        self.open(&mut frame[4..]).map(Some)
    }

    /// Check one ciphertext with its tag, and return its clear bytes in the same place.
    pub(crate) fn open<'a>(&mut self, record: &'a mut [u8]) -> Result<&'a [u8], Error> {
        let length = u32::try_from(record.len()).map_err(|_| Error::LimitExceeded)?;
        let (body, tag) = record
            .split_last_chunk_mut::<TAG_LEN>()
            .ok_or(Error::AuthenticationFailed)?;
        let aad = self.aad.of(self.opener.next(), length);
        self.opener
            .open(aad, body, tag)
            .map_err(|error| match error {
                Error::LimitExceeded => error,
                _ => Error::AuthenticationFailed,
            })?;
        Ok(body)
    }
}

/// Move bytes from `input` until `buffer` has `size` bytes or the input ends.
pub(crate) fn fill(buffer: &mut Vec<u8>, input: &mut &[u8], size: usize) {
    let missing = size.saturating_sub(buffer.len());
    let (now, rest) = input.split_at(missing.min(input.len()));
    buffer.extend_from_slice(now);
    *input = rest;
}
