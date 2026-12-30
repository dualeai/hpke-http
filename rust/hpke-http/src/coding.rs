//! The content coding zstd (RFC 8878), as PROTOCOL.md, "The HTTP message inside", uses it.

use zstd_safe::{
    CCtx, CParameter, CompressionLevel, DCtx, DParameter, InBuffer, OutBuffer,
    zstd_sys::ZSTD_EndDirective,
};

use crate::Error;

/// The default level of zstd.
const LEVEL: CompressionLevel = 3;
/// A smaller finite body is not compressed, and neither is an upload with a smaller `content-length`.
pub(crate) const MIN_BODY: usize = 64;
/// Largest window of a frame that a reader accepts: 8 MiB (RFC 9659, section 3).
const MAX_WINDOW_LOG: u32 = 23;
/// Window of an upload, 128 KiB: a reader keeps this much memory for each open upload.
const UPLOAD_WINDOW_LOG: u32 = 17;
/// Smallest output of the reader. It doubles until the caller's limit.
const MIN_OUTPUT: usize = 4 * 1024;
/// First byte of a frame. zstd also reads skippable frames, which start with another byte.
const FIRST_BYTE: u8 = 0x28;

/// One frame of `clear`, which has at most `max` bytes. The frame gives its content size. It has no
/// checksum, because the AEAD tag protects it.
fn frame(clear: &[u8], max: usize) -> Option<Vec<u8>> {
    let mut frame = Vec::with_capacity(max);
    zstd_safe::compress(&mut frame, clear, LEVEL).ok()?;
    // Vec can give more capacity than asked for.
    (frame.len() <= max).then_some(frame)
}

/// One frame of a finite body, or `None` if the body is better as it is.
pub(crate) fn compress_body(clear: &[u8]) -> Option<Vec<u8>> {
    if clear.len() < MIN_BODY {
        return None;
    }
    // A frame that is not shorter is of no use, so zstd stops if it gets that long.
    frame(clear, clear.len() - 1)
}

/// One frame of one SSE event, of any size. An empty `clear` gives an empty frame.
pub(crate) fn compress_event(clear: &[u8]) -> Result<Vec<u8>, Error> {
    frame(clear, zstd_safe::compress_bound(clear.len())).ok_or(Error::CryptoFailure)
}

/// Writes an upload as one frame.
pub(crate) struct UploadWriter(CCtx<'static>);

impl UploadWriter {
    /// `length`: the size of all clear bytes, if it is known. Then zstd takes no more memory than they need,
    /// and the reader neither. The caller must write exactly this many bytes.
    pub(crate) fn new(length: Option<u64>) -> Result<Self, Error> {
        let mut context = CCtx::create();
        for parameter in [
            CParameter::CompressionLevel(LEVEL),
            CParameter::WindowLog(UPLOAD_WINDOW_LOG),
        ] {
            context
                .set_parameter(parameter)
                .map_err(|_| Error::CryptoFailure)?;
        }
        context
            .set_pledged_src_size(length)
            .map_err(|_| Error::CryptoFailure)?;
        Ok(Self(context))
    }

    /// Append the coded bytes of `clear` to `out`, all of them: a reader can decode what it has.
    /// `last` ends the frame.
    pub(crate) fn write(
        &mut self,
        clear: &[u8],
        last: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let mode = if last {
            ZSTD_EndDirective::ZSTD_e_end
        } else {
            ZSTD_EndDirective::ZSTD_e_flush
        };
        let mut input = InBuffer::around(clear);
        loop {
            out.reserve(zstd_safe::compress_bound(clear.len() - input.pos));
            let at = out.len();
            let left = self
                .0
                .compress_stream2(&mut OutBuffer::around_pos(out, at), &mut input, mode)
                .map_err(|_| Error::CryptoFailure)?;
            if left == 0 {
                return Ok(());
            }
        }
    }
}

/// Decodes one or more frames as one stream, cut at any place.
///
/// zstd gets the first byte of each frame alone. If it gets a whole frame with a content size in one call,
/// it does not check the window, so the result would depend on the cut.
pub(crate) struct Decoder {
    context: DCtx<'static>,
    in_frame: bool,
    /// zstd filled the last output, so it can hold more.
    more: bool,
    /// Whether one frame is complete.
    any: bool,
}

impl Decoder {
    pub(crate) fn new() -> Result<Self, Error> {
        let mut context = DCtx::create();
        context
            .set_parameter(DParameter::WindowLogMax(MAX_WINDOW_LOG))
            .map_err(|_| Error::CryptoFailure)?;
        Ok(Self {
            context,
            in_frame: false,
            more: false,
            any: false,
        })
    }

    /// Append clear bytes to `out`, until all bytes of `input` are used and decoded, or `out` has `max`
    /// bytes. Then call it again with an `out` that has room, also if `input` is empty.
    pub(crate) fn read(
        &mut self,
        input: &mut &[u8],
        out: &mut Vec<u8>,
        max: usize,
    ) -> Result<(), Error> {
        while out.len() < max && (self.more || !input.is_empty()) {
            if !self.in_frame && input[0] != FIRST_BYTE {
                return Err(Error::MalformedEnvelope);
            }
            let size = if self.in_frame { input.len() } else { 1 };
            if out.len() == out.capacity() {
                out.reserve_exact(out.len().max(MIN_OUTPUT).min(max - out.len()));
            }
            let mut source = InBuffer::around(&input[..size]);
            let at = out.len();
            let left = self
                .context
                .decompress_stream(&mut OutBuffer::around_pos(out, at), &mut source)
                .map_err(|_| Error::MalformedEnvelope)?;
            *input = &input[source.pos..];
            self.in_frame = left != 0;
            self.any |= left == 0;
            self.more = self.in_frame && out.len() == out.capacity();
        }
        Ok(())
    }

    /// The end of the content: one or more frames, and all of them complete (RFC 8878, section 3.1).
    pub(crate) fn finish(&self) -> Result<(), Error> {
        if self.any && !self.in_frame {
            Ok(())
        } else {
            Err(Error::MalformedEnvelope)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::{Decoder, MIN_BODY, UploadWriter, compress_body, compress_event};
    use crate::Error;

    const MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

    /// Decode `coded`, which comes in parts of `size` bytes. Each output has at most `max` bytes.
    fn decode(coded: &[u8], size: usize, max: usize) -> Result<Vec<u8>, Error> {
        let (mut decoder, mut clear) = (Decoder::new()?, Vec::new());
        for mut part in coded.chunks(size) {
            loop {
                let mut out = Vec::new();
                decoder.read(&mut part, &mut out, max)?;
                assert!(out.len() <= max);
                if out.is_empty() {
                    break;
                }
                clear.append(&mut out);
            }
            assert_eq!(part, b"");
        }
        decoder.finish()?;
        Ok(clear)
    }

    /// Text that zstd makes shorter, but not to nothing.
    fn text(size: usize) -> Vec<u8> {
        (0_u32..)
            .flat_map(|number| number.wrapping_mul(2_654_435_761).to_string().into_bytes())
            .take(size)
            .collect()
    }

    /// A frame with this descriptor and these bytes after it, then one empty last block.
    fn empty_frame(descriptor: u8, fields: &[u8]) -> Vec<u8> {
        [&MAGIC[..], &[descriptor], fields, &[1, 0, 0]].concat()
    }

    #[test]
    fn round_trips_bodies_events_and_uploads() {
        for size in [0, 1, MIN_BODY, 1000, 200_000] {
            let clear = text(size);
            let mut frames = vec![compress_event(&clear).unwrap()];
            frames.extend(compress_body(&clear));
            for (part, length) in [(1, None), (7, Some(size as u64)), (100_000, None)] {
                let (mut writer, mut upload) = (UploadWriter::new(length).unwrap(), Vec::new());
                for clear in clear.chunks(part.max(500)) {
                    writer.write(clear, false, &mut upload).unwrap();
                }
                writer.write(b"", true, &mut upload).unwrap();
                frames.push(upload);
            }
            for frame in frames {
                for (part, max) in [(1, 1000), (1000, 1000), (usize::MAX, 100_000)] {
                    assert_eq!(decode(&frame, part, max).as_ref(), Ok(&clear));
                }
            }
        }
    }

    #[test]
    fn compresses_a_body_only_if_it_gets_shorter() {
        assert_eq!(compress_body(&[b'a'; MIN_BODY - 1]), None);
        let frame = compress_body(&[b'a'; MIN_BODY]).unwrap();
        assert!(frame.len() < MIN_BODY);
        // Each byte value one time: zstd finds nothing.
        let mixed: Vec<u8> = (0..=255).collect();
        assert_eq!(compress_body(&mixed), None);
        // An event always is a frame, also if it gets longer.
        assert!(compress_event(&mixed).unwrap().len() > mixed.len());
    }

    #[test]
    fn a_reader_can_decode_each_flushed_part_of_an_upload() {
        for length in [None, Some(16)] {
            let mut writer = UploadWriter::new(length).unwrap();
            let mut decoder = Decoder::new().unwrap();
            for clear in [&b"first"[..], b"second", b"third"] {
                let (mut coded, mut out) = (Vec::new(), Vec::new());
                writer.write(clear, false, &mut coded).unwrap();
                decoder.read(&mut &coded[..], &mut out, 1000).unwrap();
                assert_eq!(out, clear);
            }
            assert!(decoder.finish().is_err());
            let mut end = Vec::new();
            writer.write(b"", true, &mut end).unwrap();
            decoder.read(&mut &end[..], &mut Vec::new(), 1000).unwrap();
            assert_eq!(decoder.finish(), Ok(()));
        }
    }

    #[test]
    fn a_small_input_gives_its_output_in_parts() {
        // 64 MiB of one byte in some KiB.
        let coded = compress_event(&vec![0; 64 << 20]).unwrap();
        assert!(coded.len() < 10_000);
        let mut decoder = Decoder::new().unwrap();
        let (mut input, mut total) = (&coded[..], 0);
        loop {
            let mut out = Vec::new();
            decoder.read(&mut input, &mut out, 128 * 1024).unwrap();
            assert!(out.capacity() <= 128 * 1024);
            if out.is_empty() {
                break;
            }
            total += out.len();
        }
        assert_eq!((total, decoder.finish()), (64 << 20, Ok(())));
    }

    #[test]
    fn reads_frames_as_one_stream() {
        let frames = [
            compress_event(b"one ").unwrap(),
            compress_event(b"").unwrap(),
            compress_event(b"two").unwrap(),
        ]
        .concat();
        for part in 1..=frames.len() {
            assert_eq!(decode(&frames, part, 1000).as_deref(), Ok(&b"one two"[..]));
        }
    }

    /// The result must not depend on the cut: see [`Decoder`].
    #[test]
    fn checks_each_frame_header() {
        let mib = |count: u32| (count << 20).to_le_bytes();
        for (name, frame, valid) in [
            // Window_Descriptor: 0x68 is 8 MiB, 0x69 is 9 MiB, 0x70 is 16 MiB.
            ("window of 8 MiB", empty_frame(0, &[0x68]), true),
            ("window of 9 MiB", empty_frame(0, &[0x69]), false),
            ("window of 16 MiB", empty_frame(0, &[0x70]), false),
            // With a content size of 0 in 4 bytes. Only these two can go through the one-call path of zstd.
            (
                "8 MiB and a content size",
                empty_frame(0x80, &[0x68, 0, 0, 0, 0]),
                true,
            ),
            (
                "9 MiB and a content size",
                empty_frame(0x80, &[0x69, 0, 0, 0, 0]),
                false,
            ),
            ("one segment", empty_frame(0x20, &[0]), true),
            ("dictionary 0", empty_frame(1, &[0x68, 0]), true),
            ("dictionary 1", empty_frame(1, &[0x68, 1]), false),
            (
                "4-byte dictionary",
                empty_frame(3, &[0x68, 0, 0, 0, 1]),
                false,
            ),
            ("segment of 9 MiB", empty_frame(0xa0, &mib(9)), false),
            ("reserved bit", empty_frame(8, &[0x68]), false),
            ("skippable", vec![0x50, 0x2a, 0x4d, 0x18, 0, 0, 0, 0], false),
            ("no zstd", b"not a frame of zstd".to_vec(), false),
        ] {
            for part in 1..=frame.len() {
                let result = decode(&frame, part, 1000);
                assert_eq!(result.is_ok(), valid, "{name} in parts of {part}");
            }
        }
        // A segment of 8 MiB needs 8 MiB of content, so this is only the header.
        let header = [&MAGIC[..], &[0xa0], &mib(8)].concat();
        let mut decoder = Decoder::new().unwrap();
        assert_eq!(
            decoder.read(&mut &header[..], &mut Vec::new(), 1000),
            Ok(())
        );
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn content_must_have_whole_frames() {
        assert_eq!(decode(b"", 1, 1000), Err(Error::MalformedEnvelope));
        let frame = compress_event(&text(1000)).unwrap();
        for cut in 1..frame.len() {
            assert!(decode(&frame[..cut], 1000, 1000).is_err(), "{cut}");
            let both = [&frame[..], &frame[..cut]].concat();
            assert!(decode(&both, 1000, 1000).is_err(), "{cut}");
        }
    }
}
