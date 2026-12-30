//! Variable-length integers (RFC 9000, section 16), and bytes with their length in front.

/// Append the shortest form. The first two bits give the size.
pub(crate) fn write(out: &mut Vec<u8>, value: u64) {
    let size = length(value);
    let coded = value | (u64::from(size.trailing_zeros()) << (8 * size - 2));
    out.extend_from_slice(&coded.to_be_bytes()[8 - size..]);
}

/// Append the length of `bytes`, then `bytes`.
pub(crate) fn write_vec(out: &mut Vec<u8>, bytes: &[u8]) {
    write(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// Read one integer of any width at the start of `input`. Gives the value and its width, or
/// `None` if bytes are missing.
pub(crate) fn read(input: &[u8]) -> Option<(u64, usize)> {
    let first = *input.first()?;
    let coded = input.get(..1 << (first >> 6))?;
    let value = coded[1..]
        .iter()
        .fold(u64::from(first & 0x3f), |value, byte| {
            (value << 8) | u64::from(*byte)
        });
    Some((value, coded.len()))
}

/// Size of the shortest form.
pub(crate) const fn length(value: u64) -> usize {
    match value {
        0..=0x3f => 1,
        0x40..=0x3fff => 2,
        0x4000..=0x3fff_ffff => 4,
        _ => 8,
    }
}

#[cfg(test)]
mod tests {
    use super::{read, write};

    #[test]
    fn matches_rfc_9000() {
        // Appendix A.1, then each boundary of the table in section 16.
        for (coded, value) in [
            (
                &[0xc2, 0x19, 0x7c, 0x5e, 0xff, 0x14, 0xe8, 0x8c][..],
                151_288_809_941_952_652,
            ),
            (&[0x9d, 0x7f, 0x3e, 0x7d], 494_878_333),
            (&[0x7b, 0xbd], 15_293),
            (&[0x25], 37),
            (&[0x00], 0),
            (&[0x3f], 63),
            (&[0x40, 0x40], 64),
            (&[0x7f, 0xff], 16_383),
            (&[0x80, 0x00, 0x40, 0x00], 16_384),
            (&[0xbf, 0xff, 0xff, 0xff], (1 << 30) - 1),
            (&[0xc0, 0, 0, 0, 0x40, 0, 0, 0], 1 << 30),
            (&[0xff; 8], (1 << 62) - 1),
        ] {
            let mut written = Vec::new();
            write(&mut written, value);
            assert_eq!(written, coded, "{value}");
            assert_eq!(read(coded), Some((value, coded.len())), "{value}");
            assert_eq!(read(&coded[..coded.len() - 1]), None, "{value}");
        }
        // Appendix A.1: a longer form of 37. The bytes after it do not count.
        assert_eq!(read(&[0x40, 0x25, 0xff]), Some((37, 2)));
    }
}
