//! Per-record coding of clear DATA bytes (PROTOCOL.md, "DATA coding").
//!
//! Each DATA record holds a coding byte, `RAW` or `ZSTD`, and then the coded bytes.

use std::borrow::Cow;

use zstd_safe::{CompressionLevel, DCtx, InBuffer, OutBuffer};

use crate::Error;

/// Raw DATA bytes.
pub(crate) const RAW: u8 = 0;
/// Zstd DATA bytes.
pub(crate) const ZSTD: u8 = 1;

/// The default level of zstd. On text and code, frames are 3-12 % smaller than at level 1, for 1.3-1.8x
/// the encode time and the same decode time. A body of up to 2 MiB gets a single-segment frame; a larger
/// one gets a 2 MiB window. Both are within the window limit of a reader that takes the body.
const LEVEL: CompressionLevel = 3;
/// `Single_Segment_Flag` of the frame header descriptor: no window descriptor, because the window
/// is the content size.
const SINGLE_SEGMENT: u8 = 0x20;
/// The window limit is the larger of this and the clear part limit (PROTOCOL.md, "DATA coding").
const MIN_WINDOW_LIMIT: u64 = 1024 * 1024;
/// Smallest output growth for a frame that does not declare its size: one zstd block.
const BLOCK_LEN: usize = 128 * 1024;

// By default, zstd refuses a stream window over 2^27 + 1 bytes (`ZSTD_WINDOWLOG_LIMIT_DEFAULT`).
// The window limit is the larger of 1 MiB and the part limit, so no part limit can go over 2^27.
const _: () = assert!(crate::HARD_MAX_BODY_LEN <= 1 << 27);

/// Code one clear part. Return `ZSTD` and one zstd frame if the part has at least 64 bytes and the
/// frame is shorter. Otherwise return `RAW` and the part itself.
/// The frame gives its content size. It has no checksum, because the AEAD tag protects it.
pub(crate) fn encode(body: &[u8]) -> (u8, Cow<'_, [u8]>) {
    if body.len() < 64 {
        return (RAW, Cow::Borrowed(body));
    }
    // A frame that is not shorter is of no use, so zstd stops with an error if it gets that long.
    let mut coded = Vec::with_capacity(body.len() - 1);
    // Vec can give more capacity than asked for, so check the length too.
    match zstd_safe::compress(&mut coded, body, LEVEL) {
        Ok(_) if coded.len() < body.len() => (ZSTD, Cow::Owned(coded)),
        _ => (RAW, Cow::Borrowed(body)),
    }
}

/// Decode the coded bytes of one record. `max_clear` is the largest clear size the record can give.
/// Return `LimitExceeded` for a declared or decoded size over `max_clear`. Return `MalformedEnvelope`
/// for empty coded bytes, an unknown coding, or a frame that breaks PROTOCOL.md, "DATA coding".
/// The caller checks the limit of the whole body.
pub(crate) fn decode(kind: u8, body: &[u8], max_clear: usize) -> Result<Vec<u8>, Error> {
    match kind {
        _ if body.is_empty() => Err(Error::MalformedEnvelope),
        RAW if body.len() > max_clear => Err(Error::LimitExceeded),
        RAW => Ok(body.to_vec()),
        ZSTD => decode_frame(body, max_clear),
        _ => Err(Error::MalformedEnvelope),
    }
}

/// Decode exactly one zstd frame under the rules of PROTOCOL.md, "DATA coding".
fn decode_frame(frame: &[u8], max_clear: usize) -> Result<Vec<u8>, Error> {
    // The magic number (RFC 8878, section 3.1.1), the frame header descriptor, and the next byte:
    // the window descriptor, if the frame is not single-segment.
    let [0x28, 0xb5, 0x2f, 0xfd, descriptor, window, ..] = *frame else {
        return Err(Error::MalformedEnvelope);
    };
    // One frame and no other bytes. Here zstd also refuses reserved bits and a reserved block type;
    // `decompress` refuses the other bad blocks.
    if zstd_safe::find_frame_compressed_size(frame) != Ok(frame.len()) {
        return Err(Error::MalformedEnvelope);
    }
    let single_segment = descriptor & SINGLE_SEGMENT != 0;
    let declared = match zstd_safe::get_frame_content_size(frame) {
        Ok(Some(size)) => Some(
            usize::try_from(size)
                .ok()
                .filter(|&size| size <= max_clear)
                .ok_or(Error::LimitExceeded)?,
        ),
        // No size field: the frame does not declare its size.
        Ok(None) if !single_segment && descriptor >> 6 == 0 => None,
        // zstd gives the 8-byte sizes 2^64 - 1 and 2^64 - 2 as "unknown" and "error". Both are over
        // any limit.
        _ => return Err(Error::LimitExceeded),
    };
    // A single-segment frame has no window descriptor: its window is its size, within the limit.
    if !single_segment && window_size(window) > (max_clear as u64).max(MIN_WINDOW_LIMIT) {
        return Err(Error::MalformedEnvelope);
    }
    let output = match declared {
        // One pass into a buffer of the declared size. zstd refuses a frame of another size.
        Some(size) => {
            let mut output = Vec::with_capacity(size);
            zstd_safe::decompress(&mut output, frame).map_err(|_| Error::MalformedEnvelope)?;
            output
        }
        None => decode_stream(frame, max_clear)?,
    };
    if output.is_empty() {
        return Err(Error::MalformedEnvelope);
    }
    Ok(output)
}

/// Window size from a window descriptor (RFC 8878, section 3.1.1.1.2).
fn window_size(descriptor: u8) -> u64 {
    let base = 1_u64 << (10 + (descriptor >> 3));
    base + base / 8 * u64::from(descriptor & 7)
}

/// Decode a frame that does not declare its size. Stop one byte past the limit.
fn decode_stream(frame: &[u8], max_clear: usize) -> Result<Vec<u8>, Error> {
    let mut context = DCtx::create();
    let mut input = InBuffer::around(frame);
    let mut output = Vec::new();
    loop {
        if output.len() == output.capacity() {
            // Grow by doubling, but never past one byte over the limit.
            let room = output
                .len()
                .max(BLOCK_LEN)
                .min(max_clear.saturating_add(1) - output.len());
            output.reserve_exact(room);
        }
        let position = output.len();
        // zstd returns an error after 16 calls that make no progress, so this loop ends.
        let remaining = context
            .decompress_stream(
                &mut OutBuffer::around_pos(&mut output, position),
                &mut input,
            )
            .map_err(|_| Error::MalformedEnvelope)?;
        if output.len() > max_clear {
            return Err(Error::LimitExceeded);
        }
        if remaining == 0 {
            output.shrink_to_fit();
            return Ok(output);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::{RAW, ZSTD, decode, encode};
    use crate::Error;

    #[test]
    fn chooses_raw_or_zstd_and_bounds_expansion() {
        assert_eq!(encode(&[b'a'; 63]).0, RAW);
        assert_eq!(encode(&[b'a'; 64]).0, ZSTD);
        assert_eq!(decode(RAW, b"abcd", 3), Err(Error::LimitExceeded));
        // 4 KiB that zstd cannot make shorter: the writer sends the part as it is.
        let mut state = 1_u32;
        let noise: Vec<u8> = (0..4096)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state.to_le_bytes()[0]
            })
            .collect();
        assert_eq!(encode(&noise), (RAW, Cow::Borrowed(noise.as_slice())));
        let large = vec![b'a'; 4096];
        let (kind, coded) = encode(&large);
        assert_eq!(kind, ZSTD);
        // RFC 8878, section 3.1.1.1: magic, then the frame header descriptor 0x60 (a 2-byte size
        // field, single segment, no checksum), then the size 4096 - 256 in little endian. So the
        // frame declares its size, and a reader can size its buffer.
        assert_eq!(coded[..7], [0x28, 0xb5, 0x2f, 0xfd, 0x60, 0x00, 0x0f]);
        assert_eq!(decode(kind, &coded, large.len()), Ok(large.clone()));
        assert_eq!(decode(kind, &coded, 128), Err(Error::LimitExceeded));
        assert_eq!(decode(9, &coded, 4096), Err(Error::MalformedEnvelope));
        assert_eq!(
            decode(ZSTD, &coded[..coded.len() - 1], 4096),
            Err(Error::MalformedEnvelope)
        );
        let mut with_extra = coded.clone().into_owned();
        with_extra.push(0);
        assert_eq!(
            decode(ZSTD, &with_extra, 4096),
            Err(Error::MalformedEnvelope)
        );
        let mut corrupt = coded.into_owned();
        corrupt[0] ^= 1;
        assert_eq!(decode(ZSTD, &corrupt, 4096), Err(Error::MalformedEnvelope));
    }

    #[test]
    fn writes_a_window_the_reader_takes_at_the_body_size() {
        let pattern = |len: u32| -> Vec<u8> {
            (0..len)
                .map(|index| ((index % 251) ^ (index >> 12)).to_le_bytes()[0])
                .collect()
        };
        // A request part and a body of up to 2 MiB: single segment (bit 5 of the frame header
        // descriptor), so the window is the body size.
        for len in [64 * 1024, 2 * 1024 * 1024] {
            let body = pattern(len);
            let (kind, coded) = encode(&body);
            assert_eq!(kind, ZSTD);
            assert_ne!(coded[4] & 0x20, 0, "{len}: single segment");
            assert_eq!(decode(ZSTD, &coded, body.len()), Ok(body));
        }
        // Over 2 MiB: a 2 MiB window, below a limit that takes the body. RFC 8878, section 3.1.1.1.2:
        // the window descriptor 0x58 is exponent 11 and mantissa 0, so 2^(10 + 11) bytes.
        let body = pattern(3 * 1024 * 1024);
        let (kind, coded) = encode(&body);
        assert_eq!(kind, ZSTD);
        assert_eq!(coded[4] & 0x20, 0);
        assert_eq!(coded[5], 0x58);
        assert_eq!(decode(ZSTD, &coded, body.len()), Ok(body));
    }

    /// Python zstandard made this frame: single segment, a declared size of 4096, 4096 'a' bytes and a
    /// checksum.
    const CHECKSUM_FRAME: [u8; 23] = [
        0x28, 0xb5, 0x2f, 0xfd, 0x64, 0x00, 0x0f, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01, 0x00,
        0xfb, 0xf7, 0x01, 0x16, 0x03, 0x16, 0x2c, 0x89,
    ];

    /// A valid frame with no declared size and a 2 MiB window (byte 5) that expands to 4096 'a' bytes.
    const LARGE_WINDOW_FRAME: [u8; 18] = [
        0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01, 0x00, 0xfb,
        0xf7, 0x01, 0x16,
    ];

    #[test]
    fn rejects_a_bad_checksum() {
        assert_eq!(decode(ZSTD, &CHECKSUM_FRAME, 4096), Ok(vec![b'a'; 4096]));
        let mut checksum_frame = CHECKSUM_FRAME;
        checksum_frame[22] ^= 1;
        assert_eq!(
            decode(ZSTD, &checksum_frame, 4096),
            Err(Error::MalformedEnvelope)
        );
    }

    #[test]
    fn window_bound_is_the_larger_of_1_mib_and_the_limit() {
        let with_window = |descriptor: u8| {
            let mut frame = LARGE_WINDOW_FRAME;
            frame[5] = descriptor;
            frame
        };
        // RFC 8878, section 3.1.1.1.2: 0x50 is 1 MiB, and each step of the low 3 bits adds 1/8.
        assert_eq!(decode(ZSTD, &with_window(0x50), 4096), Ok(vec![b'a'; 4096]));
        assert_eq!(
            decode(ZSTD, &with_window(0x51), 4096),
            Err(Error::MalformedEnvelope)
        );
        let limit = 1536 * 1024;
        assert_eq!(
            decode(ZSTD, &with_window(0x54), limit),
            Ok(vec![b'a'; 4096])
        );
        assert_eq!(
            decode(ZSTD, &with_window(0x55), limit),
            Err(Error::MalformedEnvelope)
        );
    }

    #[test]
    fn checks_the_declared_size() {
        assert_eq!(
            decode(ZSTD, &CHECKSUM_FRAME, 4095),
            Err(Error::LimitExceeded)
        );
        // Not single segment, 1 KiB window, a 4-byte declared size, and one raw block "abc".
        let declaring = |size: u8| {
            [
                0x28, 0xb5, 0x2f, 0xfd, 0x80, 0x00, size, 0x00, 0x00, 0x00, 0x19, 0x00, 0x00, b'a',
                b'b', b'c',
            ]
        };
        // A frame longer than its content is valid (PROTOCOL.md): here 16 bytes for 3.
        assert_eq!(decode(ZSTD, &declaring(3), 4096), Ok(b"abc".to_vec()));
        for size in [2, 4] {
            assert_eq!(
                decode(ZSTD, &declaring(size), 4096),
                Err(Error::MalformedEnvelope),
                "{size}"
            );
        }
        // The same frame with an 8-byte size field. zstd reads 2^64 - 1 as "unknown" and
        // 2^64 - 2 as "error": the reader must still see a size over the limit.
        let declaring_8_bytes = |size: u64| {
            let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0x00];
            frame.extend_from_slice(&size.to_le_bytes());
            frame.extend_from_slice(&[0x19, 0x00, 0x00, b'a', b'b', b'c']);
            frame
        };
        assert_eq!(
            decode(ZSTD, &declaring_8_bytes(3), 4096),
            Ok(b"abc".to_vec())
        );
        for size in [4097, u64::MAX - 2, u64::MAX - 1, u64::MAX] {
            assert_eq!(
                decode(ZSTD, &declaring_8_bytes(size), 4096),
                Err(Error::LimitExceeded),
                "{size}"
            );
        }
    }

    #[test]
    fn checks_the_checksum_of_a_frame_without_size() {
        // `compressed_request.zstd_frame` of tests/vectors/protocol-v4.json, from another writer:
        // no declared size, a 512 KiB window, 4096 'a' bytes and a checksum.
        let mut frame = [
            0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x48, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01, 0x00,
            0xfb, 0xf7, 0x01, 0x16, 0x03, 0x16, 0x2c, 0x89,
        ];
        assert_eq!(decode(ZSTD, &frame, 4096), Ok(vec![b'a'; 4096]));
        frame[21] ^= 1;
        assert_eq!(decode(ZSTD, &frame, 4096), Err(Error::MalformedEnvelope));
    }

    #[test]
    fn stops_a_frame_without_size_at_the_limit() {
        // No declared size, a 1 MiB window, and 2 MiB of 'A' in 16 RLE blocks: 70 bytes in all.
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x50];
        for block in 0..16_u32 {
            let header = u32::from(block == 15) | (1 << 1) | ((128 * 1024) << 3);
            frame.extend_from_slice(&header.to_le_bytes()[..3]);
            frame.push(b'A');
        }
        let size = 2 * 1024 * 1024;
        assert_eq!(decode(ZSTD, &frame, 64 * 1024), Err(Error::LimitExceeded));
        assert_eq!(decode(ZSTD, &frame, size - 1), Err(Error::LimitExceeded));
        assert_eq!(decode(ZSTD, &frame, size), Ok(vec![b'A'; size]));
    }

    #[test]
    fn refuses_what_rfc_8878_or_the_protocol_forbids() {
        let skippable = [0x50, 0x2a, 0x4d, 0x18, 0x01, 0x00, 0x00, 0x00, 0x00];
        let frames: [(&str, Vec<u8>); 7] = [
            // Single segment, declared size 0, one empty raw block.
            (
                "empty",
                vec![0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x00, 0x01, 0x00, 0x00],
            ),
            ("skippable", skippable.to_vec()),
            // The magic number of the old format v0.7.
            ("legacy", {
                let mut frame = CHECKSUM_FRAME;
                frame[0] = 0x27;
                frame.to_vec()
            }),
            (
                "frame and skippable",
                [&CHECKSUM_FRAME[..], &skippable].concat(),
            ),
            ("two frames", [CHECKSUM_FRAME, CHECKSUM_FRAME].concat()),
            // Dictionary ID 1, single segment, one raw byte.
            (
                "dictionary",
                vec![
                    0x28, 0xb5, 0x2f, 0xfd, 0x21, 0x01, 0x01, 0x09, 0x00, 0x00, b'a',
                ],
            ),
            // RFC 8878, section 3.1.1.1.1.4: a decoder refuses the reserved bit.
            ("reserved bit", {
                let mut frame = CHECKSUM_FRAME;
                frame[4] |= 0x08;
                frame.to_vec()
            }),
        ];
        for (name, frame) in frames {
            assert_eq!(
                decode(ZSTD, &frame, 8192),
                Err(Error::MalformedEnvelope),
                "{name}"
            );
        }
    }
}
