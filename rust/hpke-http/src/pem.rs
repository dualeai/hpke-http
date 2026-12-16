//! The text form of all key files (RFC 7468).
//!
//! White space inside a block is free, so a key on one line in an environment
//! file also works.
use base64ct::{Base64, Encoding};
use zeroize::Zeroizing;

const BEGIN: &str = "-----BEGIN ";
const END: &str = "-----END ";
const DASHES: &str = "-----";
const LINE: usize = 64;

/// What a key file is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KeyFileKind {
    /// Root private key: secret, offline.
    RootPrivate,
    /// Root public key: in each client.
    RootPublic,
    /// Server private key: secret, on the server.
    ServerPrivate,
    /// Server public key with its ID.
    ServerPublic,
    /// Signed server public key.
    KeyRecord,
}

impl KeyFileKind {
    const ALL: [Self; 5] = [
        Self::RootPrivate,
        Self::RootPublic,
        Self::ServerPrivate,
        Self::ServerPublic,
        Self::KeyRecord,
    ];

    /// The two root labels are the standard ones for PKCS#8 and SPKI.
    const fn text(self) -> &'static str {
        match self {
            Self::RootPrivate => "PRIVATE KEY",
            Self::RootPublic => "PUBLIC KEY",
            Self::ServerPrivate => "HPKE-HTTP SERVER PRIVATE KEY",
            Self::ServerPublic => "HPKE-HTTP SERVER PUBLIC KEY",
            Self::KeyRecord => "HPKE-HTTP KEY RECORD",
        }
    }
}

pub(crate) struct Block {
    pub(crate) label: KeyFileKind,
    pub(crate) bytes: Zeroizing<Vec<u8>>,
}

pub(crate) fn encode(label: KeyFileKind, bytes: &[u8]) -> Zeroizing<String> {
    let body = Zeroizing::new(Base64::encode_string(bytes));
    let label = label.text();
    let lines = body.len() / LINE + 1;
    // Enough room from the start, so that a private key is never moved to a larger buffer.
    let mut text = Zeroizing::new(String::with_capacity(
        body.len() + lines + 2 * label.len() + 2 * (BEGIN.len() + DASHES.len() + 1),
    ));
    for part in [BEGIN, label, DASHES, "\n"] {
        text.push_str(part);
    }
    let mut rest = body.as_str();
    while !rest.is_empty() {
        let (line, after) = rest.split_at(rest.len().min(LINE));
        text.push_str(line);
        text.push('\n');
        rest = after;
    }
    for part in [END, label, DASHES, "\n"] {
        text.push_str(part);
    }
    text
}

/// Read every block of a text. Returns `None` if one block is cut, unknown or not valid Base64.
pub(crate) fn decode(text: &str) -> Option<Vec<Block>> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some((_, after)) = rest.split_once(BEGIN) {
        let (name, after) = after.split_once(DASHES)?;
        let label = KeyFileKind::ALL
            .into_iter()
            .find(|label| label.text() == name)?;
        let (body, after) = after.split_once(END)?;
        rest = after.strip_prefix(name)?.strip_prefix(DASHES)?;
        let mut clean = Zeroizing::new(String::with_capacity(body.len()));
        clean.extend(body.chars().filter(|char| !char.is_ascii_whitespace()));
        let bytes = Zeroizing::new(Base64::decode_vec(&clean).ok()?);
        blocks.push(Block { label, bytes });
    }
    Some(blocks)
}

/// Read a text with exactly one block.
pub(crate) fn decode_one(text: &str) -> Option<Block> {
    let mut blocks = decode(text)?;
    let block = blocks.pop()?;
    blocks.is_empty().then_some(block)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_round_trip_and_white_space() {
        for length in [0, 1, 34, 47, 48, 49, 2000] {
            let bytes = vec![0xa5; length];
            let text = encode(KeyFileKind::KeyRecord, &bytes);
            assert!(text.lines().all(|line| line.len() <= LINE));
            for form in [
                text.to_string(),
                text.replace('\n', "\r\n"),
                text.replace('\n', " "),
                format!("a comment\n{}after", text.as_str()),
            ] {
                let block = decode_one(&form);
                assert!(block.is_some_and(|block| {
                    block.label == KeyFileKind::KeyRecord && block.bytes.as_slice() == bytes
                }));
            }
        }
    }

    #[test]
    fn bad_text_is_refused() {
        let good = encode(KeyFileKind::ServerPrivate, &[7; 34]);
        let two = format!("{}{}", good.as_str(), good.as_str());
        assert_eq!(decode(&two).map(|blocks| blocks.len()), Some(2));
        assert!(decode_one(&two).is_none());
        assert!(decode_one("").is_none());
        assert!(decode_one("no block here").is_none());
        for bad in [
            good[..good.len() - 8].to_string(),
            good.replace("END HPKE-HTTP SERVER", "END HPKE-HTTP OTHER"),
            good.replace("HPKE-HTTP SERVER PRIVATE KEY", "OPENSSH PRIVATE KEY"),
            good.replace("Bwc", "B*c"),
            good.replacen("Bwc", "Bw", 1),
        ] {
            assert!(decode(&bad).is_none(), "{bad}");
        }
    }
}
