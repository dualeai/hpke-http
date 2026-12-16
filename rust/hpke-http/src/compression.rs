//! Per-record zstd coding for clear payload bytes.

use std::{borrow::Cow, io::Read};

use ruzstd::{
    decoding::StreamingDecoder,
    encoding::{CompressionLevel, compress_to_vec},
};

use crate::Error;

/// Raw DATA bytes.
pub(crate) const RAW: u8 = 0;
/// Zstd DATA bytes.
pub(crate) const ZSTD: u8 = 1;

// TODO: ruzstd 0.9.1 spends about 85 % of a small record (15 microseconds for 180 B) on setup. It
// builds the predefined FSE tables for each frame but does not use them, and it zeroes a 128 KiB
// window. On random data it compresses at about 100 MB/s, because its match search never skips
// ahead. Both need a fix in ruzstd. Sources: https://github.com/KillingSpark/zstd-rs/issues/143
// and https://github.com/KillingSpark/zstd-rs/issues/144
// NOTE: The `zstd` crate (bindings to the C library) is the main alternative. With a reused
// context, its level 1 has no such setup cost and passes random data at several GB/s. Native
// builds already need a C compiler for AWS-LC; the browser build would need clang with the wasm32
// target. The compressed bytes would change, but not the format, because any zstd frame is valid.
// Source: https://github.com/gyscos/zstd-rs
/// Compress a body of at least 64 bytes, and use the result only if it is shorter.
pub(crate) fn encode(body: &[u8]) -> (u8, Cow<'_, [u8]>) {
    if body.len() < 64 {
        return (RAW, Cow::Borrowed(body));
    }
    let coded = compress_to_vec(body, CompressionLevel::Fastest);
    if coded.len() < body.len() {
        (ZSTD, Cow::Owned(coded))
    } else {
        (RAW, Cow::Borrowed(body))
    }
}

/// Decode one bounded record. The caller checks the total clear-body limit.
pub(crate) fn decode(kind: u8, body: &[u8], max_clear: usize) -> Result<Vec<u8>, Error> {
    match kind {
        _ if body.is_empty() => Err(Error::MalformedEnvelope),
        RAW if body.len() > max_clear => Err(Error::LimitExceeded),
        RAW => Ok(body.to_vec()),
        ZSTD => {
            let mut decoder =
                StreamingDecoder::new_with_max_window_size(body, max_clear.max(1024 * 1024) as u64)
                    .map_err(|_| Error::MalformedEnvelope)?;
            // Zero can also mean that the frame gives no size.
            let declared_size = decoder.decoder.content_size();
            if declared_size > max_clear as u64 {
                return Err(Error::LimitExceeded);
            }
            let mut output = Vec::new();
            let mut buffer = [0_u8; 8192];
            loop {
                let count = decoder
                    .read(&mut buffer)
                    .map_err(|_| Error::MalformedEnvelope)?;
                if count == 0 {
                    break;
                }
                if count > max_clear.saturating_sub(output.len()) {
                    return Err(Error::LimitExceeded);
                }
                output.extend_from_slice(&buffer[..count]);
            }
            // `ruzstd` reads the checksum but does not compare it.
            let checksum = decoder.decoder.get_checksum_from_data();
            if output.is_empty()
                || (declared_size != 0 && declared_size != output.len() as u64)
                || (checksum.is_some() && checksum != decoder.decoder.get_calculated_checksum())
                || !decoder.into_inner().is_empty()
            {
                return Err(Error::MalformedEnvelope);
            }
            Ok(output)
        }
        _ => Err(Error::MalformedEnvelope),
    }
}

#[cfg(test)]
mod tests {
    use super::{RAW, ZSTD, decode, encode};
    use crate::Error;
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};

    #[test]
    fn chooses_raw_or_zstd_and_bounds_expansion() {
        let small = b"abc";
        assert_eq!(encode(small).0, RAW);
        let large = vec![b'a'; 4096];
        let (kind, coded) = encode(&large);
        assert_eq!(kind, ZSTD);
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
    fn accepts_valid_zstd_even_when_it_does_not_save_bytes() {
        let clear = b"abc";
        let coded = compress_to_vec(clear.as_slice(), CompressionLevel::Fastest);
        assert!(coded.len() >= clear.len());
        assert_eq!(decode(ZSTD, &coded, clear.len()), Ok(clear.to_vec()));
    }

    #[test]
    fn rejects_bad_checksum_and_oversized_window() {
        // Python zstandard made this single frame with a checksum and 4096 'a' bytes.
        let mut checksum_frame = [
            0x28, 0xb5, 0x2f, 0xfd, 0x64, 0x00, 0x0f, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01,
            0x00, 0xfb, 0xf7, 0x01, 0x16, 0x03, 0x16, 0x2c, 0x89,
        ];
        assert_eq!(decode(ZSTD, &checksum_frame, 4096), Ok(vec![b'a'; 4096]));
        checksum_frame[22] ^= 1;
        assert_eq!(
            decode(ZSTD, &checksum_frame, 4096),
            Err(Error::MalformedEnvelope)
        );

        // This valid frame declares a 2 MiB window but expands to only 4096 bytes.
        let large_window_frame = [
            0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01, 0x00,
            0xfb, 0xf7, 0x01, 0x16,
        ];
        assert_eq!(
            decode(ZSTD, &large_window_frame, 4096),
            Err(Error::MalformedEnvelope)
        );
        assert_eq!(
            decode(ZSTD, &large_window_frame, 2 * 1024 * 1024),
            Ok(vec![b'a'; 4096])
        );
    }
}
