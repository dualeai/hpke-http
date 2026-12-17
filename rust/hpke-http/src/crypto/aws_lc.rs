//! AWS-LC through the safe functions of `aws-lc-rs`.
use aws_lc_rs::{
    aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey},
    agreement::{self, ECDH_P384, ParsedPublicKey, UnparsedPublicKey},
    digest::{self, SHA256, SHA512},
    hkdf::{HKDF_SHA384, KeyType, Prk},
    hmac,
    kem::{Ciphertext, DecapsulationKey, EncapsulationKey, ML_KEM_1024},
    signature::{self, ECDSA_P384_SHA384_ASN1, ML_DSA_87, PqdsaVerifier},
};
// `ml-kem` marks the expanded form as deprecated, but `aws-lc-rs` 1.20 reads only that form.
#[allow(deprecated)]
use ml_kem::{ExpandedKeyEncoding, FromSeed, KeyExport, MlKem1024};
use zeroize::Zeroizing;

use super::{
    Backend, Error, HASH_LEN, POINT_LEN, PQ_LEN, PQ_SIGNATURE_LEN, PQ_VERIFY_KEY_LEN, Secret,
    TAG_LEN, fixed, secret,
};

pub(crate) struct AwsLc;

struct Length(usize);
impl KeyType for Length {
    fn len(&self) -> usize {
        self.0
    }
}

fn with_public(
    key: agreement::PrivateKey,
) -> Result<(agreement::PrivateKey, [u8; POINT_LEN]), Error> {
    let public = key.compute_public_key().map_err(|_| Error::CryptoFailure)?;
    Ok((key, fixed(public.as_ref())?))
}

impl Backend for AwsLc {
    type PqPrivate = DecapsulationKey;
    type PqPublic = EncapsulationKey;
    type EcPrivate = agreement::PrivateKey;
    type EcPublic = ParsedPublicKey;
    type AeadKey = LessSafeKey;

    /// `aws-lc-rs` 1.20 cannot read a seed, so `ml-kem` expands it one time for each key.
    #[allow(deprecated)]
    fn pq_private(seed: &[u8; 64]) -> Result<(Self::PqPrivate, [u8; PQ_LEN]), Error> {
        let (private, public) = MlKem1024::from_seed(seed.into());
        let expanded = Zeroizing::new(private.to_expanded_bytes());
        let key = DecapsulationKey::new(&ML_KEM_1024, expanded.as_slice())
            .map_err(|_| Error::CryptoFailure)?;
        Ok((key, fixed(&public.to_bytes())?))
    }

    /// `EncapsulationKey::new` checks only the length. AWS-LC does the check of FIPS 203, section
    /// 7.2, at the first encapsulation, which is too late to refuse a key.
    fn pq_public(bytes: &[u8; PQ_LEN]) -> Result<Self::PqPublic, Error> {
        // 1024 values of 12 bits, then the 32-byte seed of the matrix.
        let reduced = bytes[..PQ_LEN - 32]
            .as_chunks::<3>()
            .0
            .iter()
            .all(|&[a, b, c]| {
                let low = u16::from(a) | (u16::from(b & 0x0f) << 8);
                let high = u16::from(b >> 4) | (u16::from(c) << 4);
                low < 3329 && high < 3329
            });
        if !reduced {
            return Err(Error::CryptoFailure);
        }
        EncapsulationKey::new(&ML_KEM_1024, bytes).map_err(|_| Error::CryptoFailure)
    }

    fn pq_encapsulate(key: &Self::PqPublic) -> Result<([u8; PQ_LEN], Secret<32>), Error> {
        let (ciphertext, shared) = key.encapsulate().map_err(|_| Error::CryptoFailure)?;
        Ok((fixed(ciphertext.as_ref())?, secret(shared.as_ref())?))
    }

    fn pq_decapsulate(
        key: &Self::PqPrivate,
        ciphertext: &[u8; PQ_LEN],
    ) -> Result<Secret<32>, Error> {
        let shared = key
            .decapsulate(Ciphertext::from(&ciphertext[..]))
            .map_err(|_| Error::CryptoFailure)?;
        secret(shared.as_ref())
    }

    fn ec_private(scalar: &[u8; 48]) -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error> {
        agreement::PrivateKey::from_private_key(&ECDH_P384, scalar)
            .map_err(|_| Error::CryptoFailure)
            .and_then(with_public)
    }

    fn ec_public(point: &[u8; POINT_LEN]) -> Result<Self::EcPublic, Error> {
        // AWS-LC also reads the hybrid form, which has the same length.
        if point[0] != 4 {
            return Err(Error::CryptoFailure);
        }
        ParsedPublicKey::try_from(UnparsedPublicKey::new(&ECDH_P384, point))
            .map_err(|_| Error::CryptoFailure)
    }

    fn ec_generate() -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error> {
        agreement::PrivateKey::generate(&ECDH_P384)
            .map_err(|_| Error::EntropyUnavailable)
            .and_then(with_public)
    }

    fn ec_agree(key: &Self::EcPrivate, peer: &Self::EcPublic) -> Result<Secret<48>, Error> {
        agreement::agree(key, peer.clone(), Error::CryptoFailure, secret)
    }

    fn sha256(parts: &[&[u8]]) -> [u8; 32] {
        let mut context = digest::Context::new(&SHA256);
        for part in parts {
            context.update(part);
        }
        let mut output = [0; 32];
        output.copy_from_slice(context.finish().as_ref());
        output
    }

    fn sha512(message: &[u8]) -> [u8; 64] {
        let mut output = [0; 64];
        output.copy_from_slice(digest::digest(&SHA512, message).as_ref());
        output
    }

    /// HPKE needs the extracted bytes, and the `hkdf` module does not show them. So this uses HMAC.
    /// `sign_to_buffer` is the only HMAC function that leaves no second copy of the result.
    fn hkdf_extract(salt: &[u8], parts: &[&[u8]]) -> Result<Secret<HASH_LEN>, Error> {
        let length = parts.iter().map(|part| part.len()).sum();
        let mut data = Zeroizing::new(Vec::with_capacity(length));
        for part in parts {
            data.extend_from_slice(part);
        }
        let mut output = Zeroizing::new([0; HASH_LEN]);
        let key = hmac::Key::new(hmac::HMAC_SHA384, salt);
        hmac::sign_to_buffer(&key, &data, output.as_mut()).map_err(|_| Error::CryptoFailure)?;
        Ok(output)
    }

    fn hkdf_expand(prk: &[u8; HASH_LEN], info: &[&[u8]], output: &mut [u8]) -> Result<(), Error> {
        Prk::new_less_safe(HKDF_SHA384, prk)
            .expand(info, Length(output.len()))
            .and_then(|okm| okm.fill(output))
            .map_err(|_| Error::CryptoFailure)
    }

    fn aead_key(key: &[u8; 32]) -> Result<Self::AeadKey, Error> {
        UnboundKey::new(&AES_256_GCM, key)
            .map(LessSafeKey::new)
            .map_err(|_| Error::CryptoFailure)
    }

    fn seal(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; TAG_LEN], Error> {
        let tag = key
            .seal_in_place_separate_tag(Nonce::assume_unique_for_key(nonce), Aad::from(aad), buffer)
            .map_err(|_| Error::CryptoFailure)?;
        fixed(tag.as_ref())
    }

    fn open(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), Error> {
        key.open_in_place_separate_tag(
            Nonce::assume_unique_for_key(nonce),
            Aad::from(aad),
            tag,
            buffer,
        )
        .map(|_| ())
        .map_err(|_| Error::CryptoFailure)
    }

    fn verify_ml_dsa(
        key: &[u8; PQ_VERIFY_KEY_LEN],
        message: &[u8],
        context: &[u8],
        signature: &[u8; PQ_SIGNATURE_LEN],
    ) -> bool {
        signature::ParsedPublicKey::new(&ML_DSA_87, key)
            .and_then(|key| PqdsaVerifier::new(&key))
            .is_ok_and(|key| key.verify_with_context(message, context, signature).is_ok())
    }

    fn verify_ecdsa(key: &[u8; POINT_LEN], message: &[u8], signature: &[u8]) -> bool {
        signature::UnparsedPublicKey::new(&ECDSA_P384_SHA384_ASN1, key)
            .verify(message, signature)
            .is_ok()
    }
}
