//! The root signature: `id-MLDSA87-ECDSA-P384-SHA512` of RFC 10073.
//!
//! Both parts must be valid. The order and the fixed sizes follow RFC 10073.
use crate::{
    Error,
    crypto::{Backend, POINT_LEN, PQ_SIGNATURE_LEN, PQ_VERIFY_KEY_LEN},
};

/// A DER ECDSA signature with P-384 has 8 to 104 bytes.
pub(crate) const MIN_SIGNATURE_LEN: usize = PQ_SIGNATURE_LEN + 8;
pub(crate) const MAX_SIGNATURE_LEN: usize = PQ_SIGNATURE_LEN + 104;

const PREFIX: &[u8] = b"CompositeAlgorithmSignatures2025";
pub(crate) const LABEL: &[u8] = b"COMPSIG-MLDSA87-ECDSA-P384-SHA512";

/// Whether the size agrees with the DER length of the ECDSA part, so that a cut or longer
/// signature is found before any cryptography.
pub(crate) fn has_exact_size(signature: &[u8]) -> bool {
    (MIN_SIGNATURE_LEN..=MAX_SIGNATURE_LEN).contains(&signature.len())
        && signature[PQ_SIGNATURE_LEN] == 0x30
        && usize::from(signature[PQ_SIGNATURE_LEN + 1]) == signature.len() - PQ_SIGNATURE_LEN - 2
}

/// The bytes that both algorithms sign.
pub(crate) fn representative<B: Backend>(message: &[u8], context: &[u8]) -> Option<Vec<u8>> {
    let length = u8::try_from(context.len()).ok()?;
    Some([PREFIX, LABEL, &[length], context, &B::sha512(message)].concat())
}

/// A root public key whose parts have the right length and form.
#[derive(Clone)]
pub(crate) struct RootPublic {
    pq: Box<[u8; PQ_VERIFY_KEY_LEN]>,
    ec: [u8; POINT_LEN],
}

impl RootPublic {
    pub(crate) fn from_bytes<B: Backend>(bytes: &[u8]) -> Result<Self, Error> {
        let (pq, ec) = bytes
            .split_first_chunk::<PQ_VERIFY_KEY_LEN>()
            .ok_or(Error::CryptoFailure)?;
        let ec: &[u8; POINT_LEN] = ec.try_into().map_err(|_| Error::CryptoFailure)?;
        B::ec_public(ec)?;
        Ok(Self {
            pq: Box::new(*pq),
            ec: *ec,
        })
    }

    pub(crate) fn verify<B: Backend>(
        &self,
        message: &[u8],
        context: &[u8],
        signature: &[u8],
    ) -> bool {
        let Some((pq, ec)) = signature.split_first_chunk::<PQ_SIGNATURE_LEN>() else {
            return false;
        };
        let Some(message) = representative::<B>(message, context) else {
            return false;
        };
        // Only public data, so it is safe to stop at the first part that fails.
        B::verify_ecdsa(&self.ec, &message, ec) && B::verify_ml_dsa(&self.pq, &message, LABEL, pq)
    }
}
