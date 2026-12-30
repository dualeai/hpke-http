//! The RFC 6455 frames of a socket (PROTOCOL.md, "Socket"): one frame in one chunk, with no extension.

use crate::{
    Error,
    bhttp::{self, END},
    chunk::MAX_PLAINTEXT,
};

/// Size of a mask key (RFC 6455, section 5.3).
pub(crate) const MASK_LEN: usize = 4;
/// Largest payload of a control frame (RFC 6455, section 5.5).
pub(crate) const MAX_CONTROL: usize = 125;

/// Largest payload of a frame that fits one chunk. In front of it are the length of the content chunk (4
/// bytes), the first two bytes of the frame, its long length (2 bytes), and the mask key of a client.
pub(crate) const fn max_payload(masked: bool) -> usize {
    MAX_PLAINTEXT - 8 - if masked { MASK_LEN } else { 0 }
}

/// RFC 6455, section 5.2.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Opcode {
    Continuation = 0,
    Text = 1,
    Binary = 2,
    Close = 8,
    Ping = 9,
    Pong = 10,
}

impl Opcode {
    fn read(value: u8) -> Result<Self, Error> {
        Ok(match value {
            0 => Self::Continuation,
            1 => Self::Text,
            2 => Self::Binary,
            8 => Self::Close,
            9 => Self::Ping,
            10 => Self::Pong,
            _ => return Err(Error::MalformedEnvelope),
        })
    }

    const fn is_control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct Frame {
    /// The last frame of a message (the FIN bit).
    pub fin: bool,
    pub opcode: Opcode,
    /// Without its mask.
    pub payload: Vec<u8>,
}

fn apply_mask(payload: &mut [u8], mask: [u8; MASK_LEN]) {
    // NOTE: In words, because the compiler makes fast code of this loop. For 1 MiB on an Apple Silicon Mac it takes
    // 8 us. A loop over single bytes took 306 us, three times as long as AES-GCM.
    let (words, rest) = payload.as_chunks_mut::<MASK_LEN>();
    for word in words {
        *word = (u32::from_ne_bytes(*word) ^ u32::from_ne_bytes(mask)).to_ne_bytes();
    }
    for (byte, key) in rest.iter_mut().zip(mask) {
        *byte ^= key;
    }
}

/// The plaintext of the chunk that holds this frame. A Close frame is in the final chunk, with the end of
/// the content and no trailers.
pub(crate) fn write(
    fin: bool,
    opcode: Opcode,
    payload: &[u8],
    mask: Option<[u8; MASK_LEN]>,
) -> Result<Vec<u8>, Error> {
    let mut frame = Vec::with_capacity(payload.len() + 8);
    frame.push((u8::from(fin) << 7) | opcode as u8);
    let masked = u8::from(mask.is_some()) << 7;
    match u8::try_from(payload.len()) {
        Ok(size) if size < 126 => frame.push(masked | size),
        _ => {
            let size = u16::try_from(payload.len()).map_err(|_| Error::LimitExceeded)?;
            frame.push(masked | 0x7e);
            frame.extend(size.to_be_bytes());
        }
    }
    frame.extend(mask.iter().flatten());
    let start = frame.len();
    frame.extend_from_slice(payload);
    apply_mask(&mut frame[start..], mask.unwrap_or_default());
    let mut text = Vec::with_capacity(frame.len() + 6);
    bhttp::write_content(&mut text, &frame);
    if opcode == Opcode::Close {
        text.extend_from_slice(&END);
    }
    Ok(text)
}

/// Read the one frame of a chunk. `last`: the chunk is final. `masked`: the peer is a client.
pub(crate) fn read(chunk: &[u8], last: bool, masked: bool) -> Result<Frame, Error> {
    let mut input = chunk;
    let frame = bhttp::vector(&mut input)?;
    if last {
        for _ in 0..END.len() {
            if bhttp::integer(&mut input)? != 0 {
                return Err(Error::MalformedEnvelope);
            }
        }
    }
    let (&[first, second], rest) = frame.split_first_chunk().ok_or(Error::MalformedEnvelope)?;
    let opcode = Opcode::read(first & 0x0f)?;
    let fin = first & 0x80 != 0;
    let (size, rest) = match second & 0x7f {
        // Such a frame has more than 65,535 bytes, so it does not fit a chunk.
        127 => return Err(Error::MalformedEnvelope),
        126 => {
            let (size, rest) = rest.split_first_chunk().ok_or(Error::MalformedEnvelope)?;
            let size = usize::from(u16::from_be_bytes(*size));
            // The shortest form of a length is the only one.
            if size < 126 {
                return Err(Error::MalformedEnvelope);
            }
            (size, rest)
        }
        size => (usize::from(size), rest),
    };
    let (mask, payload) = if masked {
        let (mask, payload) = rest.split_first_chunk().ok_or(Error::MalformedEnvelope)?;
        (*mask, payload)
    } else {
        ([0; MASK_LEN], rest)
    };
    let valid = input.is_empty()
        && first & 0x70 == 0
        && (second & 0x80 != 0) == masked
        && payload.len() == size
        && (!opcode.is_control() || (fin && size <= MAX_CONTROL))
        && (opcode == Opcode::Close) == last;
    if !valid {
        return Err(Error::MalformedEnvelope);
    }
    let mut payload = payload.to_vec();
    apply_mask(&mut payload, mask);
    Ok(Frame {
        fin,
        opcode,
        payload,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::{Error, Frame, MAX_PLAINTEXT, Opcode, max_payload, read, write};

    /// The frames of RFC 6455, section 5.7, in a content chunk.
    #[test]
    fn has_the_bytes_of_the_rfc_examples() {
        let mask = [0x37, 0xfa, 0x21, 0x3d];
        for (fin, opcode, payload, mask, frame) in [
            (
                true,
                Opcode::Text,
                &b"Hello"[..],
                None,
                &b"\x81\x05Hello"[..],
            ),
            (
                true,
                Opcode::Text,
                b"Hello",
                Some(mask),
                b"\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58",
            ),
            (false, Opcode::Text, b"Hel", None, b"\x01\x03Hel"),
            (true, Opcode::Continuation, b"lo", None, b"\x80\x02lo"),
            (true, Opcode::Ping, b"Hello", None, b"\x89\x05Hello"),
            (
                true,
                Opcode::Pong,
                b"Hello",
                Some(mask),
                b"\x8a\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58",
            ),
        ] {
            let chunk = write(fin, opcode, payload, mask).unwrap();
            assert_eq!(chunk[1..], *frame);
            assert_eq!(usize::from(chunk[0]), frame.len());
            let expected = Frame {
                fin,
                opcode,
                payload: payload.to_vec(),
            };
            assert_eq!(read(&chunk, false, mask.is_some()), Ok(expected));
            // Only the other side can send it, and only in a chunk that is not final.
            assert!(read(&chunk, false, mask.is_none()).is_err());
            assert!(read(&[&chunk[..], &[0, 0]].concat(), true, mask.is_some()).is_err());
        }
        let long = write(true, Opcode::Binary, &[7; 256], None).unwrap();
        assert_eq!(long[2..6], [0x82, 0x7e, 0x01, 0x00]);
    }

    #[test]
    fn the_largest_frame_fills_one_chunk() {
        for (masked, size) in [(true, 65_524), (false, 65_528)] {
            assert_eq!(max_payload(masked), size);
            let mask = masked.then_some([1, 2, 3, 4]);
            for size in [0, 1, 125, 126, 127, size] {
                let payload = vec![9; size];
                let chunk = write(true, Opcode::Binary, &payload, mask).unwrap();
                assert!(chunk.len() <= MAX_PLAINTEXT);
                assert_eq!(size == max_payload(masked), chunk.len() == MAX_PLAINTEXT);
                assert_eq!(read(&chunk, false, masked).unwrap().payload, payload);
            }
        }
    }

    #[test]
    fn refuses_what_the_layout_does_not_permit() {
        for (chunk, last) in [
            // No frame, a cut frame, two frames, and a content chunk of two parts.
            (&b""[..], false),
            (b"\x00", false),
            (b"\x01\x81", false),
            (b"\x03\x81\x02a", false),
            (b"\x04\x81\x01ab", false),
            (b"\x03\x81\x01a\x03\x81\x01a", false),
            // Padding.
            (b"\x03\x81\x01a\x00", false),
            // A reserved bit, a reserved opcode, and a mask bit from a server.
            (b"\x03\xc1\x01a", false),
            (b"\x03\x83\x01a", false),
            (b"\x07\x81\x81\x00\x00\x00\x00a", false),
            // Lengths that are not in the shortest form.
            (b"\x05\x81\x7e\x00\x01a", false),
            (b"\x0b\x81\x7f\x00\x00\x00\x00\x00\x00\x00\x01a", false),
            // A control frame in parts.
            (b"\x02\x09\x00", false),
            // A Close frame in a chunk that is not final, and a final chunk with another frame.
            (b"\x02\x88\x00", false),
            (b"\x03\x81\x01a\x00\x00", true),
            // A final chunk with no end, with half an end, with trailers, and with padding.
            (b"\x02\x88\x00", true),
            (b"\x02\x88\x00\x00", true),
            (b"\x02\x88\x00\x00\x01", true),
            (b"\x02\x88\x00\x00\x00\x00", true),
        ] {
            assert_eq!(
                read(chunk, last, false),
                Err(Error::MalformedEnvelope),
                "{chunk:?}"
            );
        }
        let close = read(b"\x02\x88\x00\x00\x00", true, false).unwrap();
        assert_eq!((close.opcode, close.payload), (Opcode::Close, Vec::new()));
        // A ping has at most 125 bytes. This writer is internal, so the reader must check it.
        let long = write(true, Opcode::Ping, &[0; 126], None).unwrap();
        assert_eq!(read(&long, false, false), Err(Error::MalformedEnvelope));
        assert_eq!(
            write(true, Opcode::Binary, &vec![0; 65_536], None),
            Err(Error::LimitExceeded)
        );
    }
}
