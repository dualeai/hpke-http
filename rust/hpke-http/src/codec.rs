//! The public request header of hpke-http/4, and the shared IDs and sizes.

use crate::Error;

const REQUEST_MAGIC: &[u8] = b"HHRQ";
pub(crate) const VERSION: u8 = 4;
pub(crate) const KEM_ID: u16 = 0x0051;
/// The KEM, KDF and AEAD IDs, without the text `HPKE` in front.
const SUITE: &[u8] = crate::hpke::SUITE.split_at(4).1;
pub(crate) const ENC_LEN: usize = crate::hpke::ENC_LEN;
pub(crate) use crate::crypto::TAG_LEN;
pub(crate) const RESPONSE_NONCE_LEN: usize = 48;

/// Magic, version, two ID lengths, three suite IDs, and the issue time.
pub(crate) const REQUEST_FIXED_LEN: usize = 21;
const SUITE_OFFSET: usize = 7;
const ISSUED_AT_OFFSET: usize = 13;

pub(crate) fn encode_request_header(
    key_id: &[u8],
    psk_id: &[u8],
    issued_at_unix_s: u64,
) -> Result<Vec<u8>, Error> {
    let size = |id: &[u8]| u8::try_from(id.len()).map_err(|_| Error::LimitExceeded);
    Ok([
        REQUEST_MAGIC,
        &[VERSION, size(key_id)?, size(psk_id)?],
        SUITE,
        &issued_at_unix_s.to_be_bytes(),
        key_id,
        psk_id,
    ]
    .concat())
}

#[derive(Debug)]
pub(crate) struct ParsedStreamStart<'a> {
    pub header: &'a [u8],
    pub key_id: &'a [u8],
    pub psk_id: &'a [u8],
    pub issued_at_unix_s: u64,
    pub enc: &'a [u8],
    pub ciphertext: &'a [u8],
}

/// Return the exact prefix plus START length once its four-byte frame size is present.
pub(crate) fn stream_start_length(
    input: &[u8],
    max_start_ciphertext: usize,
) -> Result<Option<usize>, Error> {
    if input.len() >= 4 && !input.starts_with(REQUEST_MAGIC) {
        return Err(Error::MalformedEnvelope);
    }
    if input.len() >= 5 && input[4] != VERSION {
        return Err(Error::UnsupportedVersion);
    }
    if input.len() < REQUEST_FIXED_LEN {
        return Ok(None);
    }
    if input[SUITE_OFFSET..ISSUED_AT_OFFSET] != *SUITE {
        return Err(Error::UnsupportedSuite);
    }
    let key_id_len = usize::from(input[5]);
    let psk_id_len = usize::from(input[6]);
    if key_id_len == 0 || psk_id_len == 0 {
        return Err(Error::MalformedEnvelope);
    }
    let frame_offset = REQUEST_FIXED_LEN + key_id_len + psk_id_len + ENC_LEN;
    let Some(frame_len) = input.get(frame_offset..).and_then(<[u8]>::first_chunk) else {
        return Ok(None);
    };
    let frame_len = u32::from_be_bytes(*frame_len) as usize;
    if frame_len < TAG_LEN + 1 {
        return Err(Error::MalformedEnvelope);
    }
    if frame_len > max_start_ciphertext {
        return Err(Error::LimitExceeded);
    }
    Ok(Some(frame_offset + 4 + frame_len))
}

pub(crate) fn parse_stream_start(
    input: &[u8],
    max_start_ciphertext: usize,
) -> Result<ParsedStreamStart<'_>, Error> {
    if stream_start_length(input, max_start_ciphertext)? != Some(input.len()) {
        return Err(Error::MalformedEnvelope);
    }
    let key_id_end = REQUEST_FIXED_LEN + usize::from(input[5]);
    let header_len = key_id_end + usize::from(input[6]);
    let enc_end = header_len + ENC_LEN;
    let ciphertext_start = enc_end + 4;
    Ok(ParsedStreamStart {
        header: &input[..header_len],
        key_id: &input[REQUEST_FIXED_LEN..key_id_end],
        psk_id: &input[key_id_end..header_len],
        issued_at_unix_s: u64::from_be_bytes(
            input[ISSUED_AT_OFFSET..REQUEST_FIXED_LEN]
                .try_into()
                .map_err(|_| Error::MalformedEnvelope)?,
        ),
        enc: &input[header_len..enc_end],
        ciphertext: &input[ciphertext_start..],
    })
}
