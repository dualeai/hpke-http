//! Byte-level SSE block splitting. Field parsing belongs to the caller.

use crate::Error;

/// Splits an event stream into events for [`crate::ResponseWriter::seal_event`].
/// It changes CR and CRLF to LF.
#[derive(Debug)]
pub struct SseSplitter {
    pending: Vec<u8>,
    line_has_data: bool,
    skip_lf: bool,
    max_block_len: usize,
    closed: bool,
}

impl SseSplitter {
    /// Start a splitter. `max_block_len` is in bytes. Use [`crate::Limits::max_body_len`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfiguration`] if `max_block_len` is above [`crate::HARD_MAX_BODY_LEN`]. The splitter
    /// holds an event until its blank line, so a larger limit would let one event fill memory.
    pub fn new(max_block_len: usize) -> Result<Self, Error> {
        if max_block_len > crate::HARD_MAX_BODY_LEN {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            pending: Vec::new(),
            line_has_data: false,
            skip_lf: false,
            max_block_len,
            closed: false,
        })
    }

    /// Read at most one whole event. Gives the number of input bytes used too.
    /// Pass the bytes that are left to the next call.
    ///
    /// # Errors
    /// Returns [`Error::LimitExceeded`] if one event is too large, which closes the splitter, or
    /// [`Error::InvalidConfiguration`] if the splitter is closed.
    pub fn feed(&mut self, input: &[u8]) -> Result<(usize, Option<Vec<u8>>), Error> {
        if self.closed {
            return Err(Error::InvalidConfiguration);
        }
        let mut index = 0;
        while let Some(&byte) = input.get(index) {
            if std::mem::take(&mut self.skip_lf) && byte == b'\n' {
                index += 1;
                continue;
            }
            if byte == b'\r' || byte == b'\n' {
                index += 1;
                self.skip_lf = byte == b'\r';
                self.push(b"\n")?;
                if !self.line_has_data {
                    return Ok((index, Some(std::mem::take(&mut self.pending))));
                }
                self.line_has_data = false;
            } else {
                // The rest of the line, in one copy.
                let line = input[index..]
                    .split(|byte| matches!(byte, b'\r' | b'\n'))
                    .next()
                    .unwrap_or_default();
                self.push(line)?;
                self.line_has_data = true;
                index += line.len();
            }
        }
        Ok((input.len(), None))
    }

    /// Drop an event that is not complete, and close the splitter.
    pub fn finish(&mut self) {
        self.pending.clear();
        self.closed = true;
    }

    fn push(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() > self.max_block_len - self.pending.len() {
            self.closed = true;
            self.pending.clear();
            return Err(Error::LimitExceeded);
        }
        self.pending.extend_from_slice(bytes);
        Ok(())
    }
}

pub(crate) fn validate_block(block: &[u8], max_block_len: usize) -> Result<(), Error> {
    if block.len() > max_block_len {
        return Err(Error::LimitExceeded);
    }
    // One blank line, at the end: the block is one LF, or it ends with its only LF LF. The count
    // has no early exit, so that the compiler can use vector instructions.
    let pairs = block
        .iter()
        .zip(block.iter().skip(1))
        .fold(0_u32, |count, (first, second)| {
            count + u32::from(*first == b'\n' && *second == b'\n')
        });
    let one_blank_line =
        block == b"\n" || (pairs == 1 && block.ends_with(b"\n\n") && !block.starts_with(b"\n"));
    if block.contains(&b'\r') || !one_blank_line {
        return Err(Error::MalformedEnvelope);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_each_line_ending_without_losing_bytes() -> Result<(), Error> {
        let mut splitter = SseSplitter::new(64)?;
        let mut output = Vec::new();
        for byte in b"data:\r\n\rid: 1\n\n" {
            let (used, block) = splitter.feed(&[*byte])?;
            assert_eq!(used, 1);
            if let Some(block) = block {
                output.push(block);
            }
        }
        assert_eq!(output, vec![b"data:\n\n".to_vec(), b"id: 1\n\n".to_vec()]);
        Ok(())
    }

    #[test]
    fn keeps_raw_non_line_bytes_and_drops_tail() -> Result<(), Error> {
        let mut splitter = SseSplitter::new(64)?;
        let input = b"\xef\xbb\xbfdata:\xff\n\npartial";
        let (used, block) = splitter.feed(input)?;
        assert_eq!(used, 11);
        assert_eq!(
            block.ok_or(Error::MalformedEnvelope)?,
            b"\xef\xbb\xbfdata:\xff\n\n"
        );
        splitter.feed(&input[used..])?;
        splitter.finish();
        assert!(splitter.feed(b"\n").is_err());
        Ok(())
    }

    #[test]
    fn rejects_non_single_blocks() {
        assert!(validate_block(b"\n", 1).is_ok());
        assert!(validate_block(b"data:x\ndata:y\n\n", 100).is_ok());
        for value in [
            b"".as_slice(),
            b"\n\n",
            b"\ndata:x\n\n",
            b"data:x\n",
            b"data:x\n\n\n",
            b"data:x\r\n\r\n",
        ] {
            assert_eq!(validate_block(value, 100), Err(Error::MalformedEnvelope));
        }
    }

    #[test]
    fn exact_block_limit_passes_and_one_more_byte_fails() -> Result<(), Error> {
        let mut exact = SseSplitter::new(3)?;
        assert_eq!(exact.feed(b"x\n\n")?, (3, Some(b"x\n\n".to_vec())));
        let mut short = SseSplitter::new(2)?;
        assert_eq!(short.feed(b"x\n\n"), Err(Error::LimitExceeded));
        assert!(short.feed(b"\n").is_err());
        assert_eq!(SseSplitter::new(2)?.feed(b"xyz"), Err(Error::LimitExceeded));
        Ok(())
    }

    #[test]
    fn a_block_limit_over_the_hard_body_limit_is_refused() {
        assert!(SseSplitter::new(crate::HARD_MAX_BODY_LEN).is_ok());
        assert_eq!(
            SseSplitter::new(crate::HARD_MAX_BODY_LEN + 1).err(),
            Some(Error::InvalidConfiguration)
        );
    }
}
