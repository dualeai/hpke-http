//! The operations that the HPKE layer and the root signature check take from a
//! crypto library. All other code is the same for each library.
#[cfg(not(test))]
use getrandom::fill;
use zeroize::Zeroizing;

use crate::Error;

#[cfg(test)]
use tests::fill;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod aws_lc;
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) mod rust_crypto;

/// The library for requests, replies, and key checks. `signing` always uses AWS-LC.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type Active = aws_lc::AwsLc;
#[cfg(target_arch = "wasm32")]
pub(crate) type Active = rust_crypto::RustCrypto;

pub(crate) const PQ_LEN: usize = 1568;
pub(crate) const POINT_LEN: usize = 97;
pub(crate) const HASH_LEN: usize = 48;
pub(crate) const TAG_LEN: usize = 16;
pub(crate) const PQ_VERIFY_KEY_LEN: usize = 2592;
pub(crate) const PQ_SIGNATURE_LEN: usize = 4627;
pub(crate) type Secret<const N: usize> = Zeroizing<[u8; N]>;

fn fixed<const N: usize>(bytes: &[u8]) -> Result<[u8; N], Error> {
    bytes.try_into().map_err(|_| Error::CryptoFailure)
}

/// Copy into a buffer that is cleared later. `fixed` gives an array that nothing clears.
fn secret<const N: usize>(bytes: &[u8]) -> Result<Secret<N>, Error> {
    let mut output = Zeroizing::new([0; N]);
    if bytes.len() != N {
        return Err(Error::CryptoFailure);
    }
    output.copy_from_slice(bytes);
    Ok(output)
}

/// Random bytes from the operating system, or from Web Crypto in a browser.
pub(crate) fn random<const N: usize>() -> Result<Secret<N>, Error> {
    let mut output = Zeroizing::new([0; N]);
    fill(output.as_mut()).map_err(|_| Error::EntropyUnavailable)?;
    Ok(output)
}

/// The single operations that a library supplies.
pub(crate) trait Backend: 'static {
    type PqPrivate: Send + Sync;
    type PqPublic: Send + Sync;
    type EcPrivate: Send + Sync;
    type EcPublic: Send + Sync;
    type AeadKey: Send + Sync;

    fn pq_private(seed: &[u8; 64]) -> Result<(Self::PqPrivate, [u8; PQ_LEN]), Error>;
    /// Must refuse an encoding with a value that is not reduced.
    fn pq_public(bytes: &[u8; PQ_LEN]) -> Result<Self::PqPublic, Error>;
    /// This function makes its own random value. No caller can choose it.
    fn pq_encapsulate(key: &Self::PqPublic) -> Result<([u8; PQ_LEN], Secret<32>), Error>;
    fn pq_decapsulate(
        key: &Self::PqPrivate,
        ciphertext: &[u8; PQ_LEN],
    ) -> Result<Secret<32>, Error>;

    fn ec_private(scalar: &[u8; 48]) -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error>;
    /// Must refuse a point that is not on the curve, and each form but the uncompressed one.
    fn ec_public(point: &[u8; POINT_LEN]) -> Result<Self::EcPublic, Error>;
    fn ec_generate() -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error>;
    fn ec_agree(key: &Self::EcPrivate, peer: &Self::EcPublic) -> Result<Secret<48>, Error>;

    fn sha256(parts: &[&[u8]]) -> [u8; 32];
    fn sha512(message: &[u8]) -> [u8; 64];
    fn hkdf_extract(salt: &[u8], parts: &[&[u8]]) -> Result<Secret<HASH_LEN>, Error>;
    fn hkdf_expand(prk: &[u8; HASH_LEN], info: &[&[u8]], output: &mut [u8]) -> Result<(), Error>;

    fn aead_key(key: &[u8; 32]) -> Result<Self::AeadKey, Error>;
    fn seal(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; TAG_LEN], Error>;
    fn open(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), Error>;

    /// ML-DSA-87 of FIPS 204, with a context.
    fn verify_ml_dsa(
        key: &[u8; PQ_VERIFY_KEY_LEN],
        message: &[u8],
        context: &[u8],
        signature: &[u8; PQ_SIGNATURE_LEN],
    ) -> bool;
    /// ECDSA with P-384 and SHA-384. The signature is DER. The caller checked the key with `ec_public`.
    fn verify_ecdsa(key: &[u8; POINT_LEN], message: &[u8], signature: &[u8]) -> bool;
}

#[cfg(test)]
pub(crate) mod tests;
