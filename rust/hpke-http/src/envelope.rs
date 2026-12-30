//! The public start of a protected request, and the keys of its reply (PROTOCOL.md, "Protected request"
//! and "Protected response"). Both sides use this code.

use zeroize::Zeroizing;

use crate::{
    Error,
    crypto::{Active, Backend, Secret},
    hpke::{self, Exporter},
    varint,
};

/// The labels of one use of the format. A message of one use does not open in the other.
pub(crate) struct Labels {
    request: &'static [u8],
    response: &'static [u8],
}

pub(crate) const HTTP: Labels = Labels {
    request: b"hpke-http/6 request",
    response: b"hpke-http/6 response",
};
pub(crate) const SOCKET: Labels = Labels {
    request: b"hpke-http/6 channel request",
    response: b"hpke-http/6 channel response",
};
/// The KEM, KDF and AEAD IDs, without the text `HPKE` in front.
pub(crate) const SUITE: &[u8] = hpke::SUITE.split_at(4).1;
/// Size of the key ID and the suite, which stand in front of the PSK ID.
pub(crate) const IDS_LEN: usize = 1 + SUITE.len();
/// The larger of the key size and the nonce size (RFC 9458, section 4.4).
pub(crate) const RESPONSE_NONCE_LEN: usize = 32;

/// hdr: the key ID, the suite and the PSK ID.
pub(crate) fn write_header(key_id: u8, psk_id: &[u8]) -> Vec<u8> {
    let mut header = vec![key_id];
    header.extend_from_slice(SUITE);
    varint::write_vec(&mut header, psk_id);
    header
}

/// `header` has the bytes as sent.
pub(crate) fn info(labels: &Labels, header: &[u8]) -> Vec<u8> {
    [labels.request, &[0], header].concat()
}

/// What both sides keep of a request to protect its reply.
pub(crate) struct ReplySecret {
    pub secret: Secret<32>,
    pub enc: Vec<u8>,
}

impl ReplySecret {
    pub(crate) fn new(
        labels: &Labels,
        exporter: &Exporter<Active>,
        enc: Vec<u8>,
    ) -> Result<Self, Error> {
        let mut secret = Zeroizing::new([0; 32]);
        exporter.export(labels.response, secret.as_mut())?;
        Ok(Self { secret, enc })
    }

    /// The key and the base nonce of the reply with this response nonce.
    pub(crate) fn keys(
        &self,
        response_nonce: &[u8; RESPONSE_NONCE_LEN],
    ) -> Result<(Secret<32>, Secret<12>), Error> {
        let salt = [&self.enc[..], response_nonce].concat();
        let prk = Active::hkdf_extract(&salt, &[self.secret.as_ref()])?;
        let (mut key, mut nonce) = (Zeroizing::new([0; 32]), Zeroizing::new([0; 12]));
        Active::hkdf_expand(&prk, &[b"key"], key.as_mut())?;
        Active::hkdf_expand(&prk, &[b"nonce"], nonce.as_mut())?;
        Ok((key, nonce))
    }
}
