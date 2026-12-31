//! The `RustCrypto` crates. The browser build uses them.
use aes_gcm::{Aes256Gcm, KeyInit, aead::AeadInOut};
use hkdf::{
    Hkdf,
    hmac::{HmacReset, Mac, digest::FixedOutputReset},
};
use ml_dsa::{MlDsa87, Signature, VerifyingKey};
use ml_kem::{
    FromSeed, KeyExport, MlKem1024,
    kem::{Decapsulate, Kem},
};
use p384::{
    ecdsa::{self, DerSignature, signature::Verifier},
    elliptic_curve::sec1::{FromSec1Point, ToSec1Point},
};
use sha2::{Digest, Sha256, Sha384, Sha512};
use zeroize::Zeroizing;

use super::{
    Backend, Error, HASH_LEN, POINT_LEN, PQ_LEN, PQ_SIGNATURE_LEN, PQ_VERIFY_KEY_LEN, Secret,
    TAG_LEN, fixed, random, secret,
};

pub(crate) struct RustCrypto;

/// Tests give the random bytes of the published vectors. Other callers use `pq_encapsulate`.
pub(crate) fn pq_encapsulate_with(
    key: &<MlKem1024 as Kem>::EncapsulationKey,
    random: &[u8; 32],
) -> Result<([u8; PQ_LEN], Secret<32>), Error> {
    let (ciphertext, shared) = key.encapsulate_deterministic(random.into());
    Ok((fixed(&ciphertext)?, secret(&Zeroizing::new(shared))?))
}

impl Backend for RustCrypto {
    type PqPrivate = <MlKem1024 as Kem>::DecapsulationKey;
    type PqPublic = <MlKem1024 as Kem>::EncapsulationKey;
    type EcPrivate = p384::SecretKey;
    type EcPublic = p384::PublicKey;
    type AeadKey = Aes256Gcm;

    fn pq_private(seed: &[u8; 64]) -> Result<(Self::PqPrivate, [u8; PQ_LEN]), Error> {
        let (private, public) = MlKem1024::from_seed(seed.into());
        Ok((private, fixed(&public.to_bytes())?))
    }

    fn pq_public(bytes: &[u8; PQ_LEN]) -> Result<Self::PqPublic, Error> {
        Self::PqPublic::new(bytes.into()).map_err(|_| Error::CryptoFailure)
    }

    fn pq_encapsulate(key: &Self::PqPublic) -> Result<([u8; PQ_LEN], Secret<32>), Error> {
        pq_encapsulate_with(key, &*random::<32>()?)
    }

    fn pq_decapsulate(
        key: &Self::PqPrivate,
        ciphertext: &[u8; PQ_LEN],
    ) -> Result<Secret<32>, Error> {
        secret(&Zeroizing::new(key.decapsulate(ciphertext.into())))
    }

    fn ec_private(scalar: &[u8; 48]) -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error> {
        let key = p384::SecretKey::from_slice(scalar).map_err(|_| Error::CryptoFailure)?;
        let public = fixed(key.public_key().to_sec1_point(false).as_bytes())?;
        Ok((key, public))
    }

    fn ec_public(point: &[u8; POINT_LEN]) -> Result<Self::EcPublic, Error> {
        let point = p384::Sec1Point::from_bytes(point).map_err(|_| Error::CryptoFailure)?;
        p384::PublicKey::from_sec1_point(&point)
            .into_option()
            .ok_or(Error::CryptoFailure)
    }

    fn ec_generate() -> Result<(Self::EcPrivate, [u8; POINT_LEN]), Error> {
        // A random value of 0, or not below the group order, gives an error. The chance is
        // about 2^-194.
        Self::ec_private(&*random::<48>()?)
    }

    fn ec_agree(key: &Self::EcPrivate, peer: &Self::EcPublic) -> Result<Secret<48>, Error> {
        let scalar = Zeroizing::new(key.to_nonzero_scalar());
        let shared = p384::ecdh::diffie_hellman(&*scalar, peer.as_affine());
        secret(shared.raw_secret_bytes())
    }

    fn sha256(parts: &[&[u8]]) -> [u8; 32] {
        let mut hash = Sha256::new();
        for part in parts {
            hash.update(part);
        }
        hash.finalize().into()
    }

    fn sha512(message: &[u8]) -> [u8; 64] {
        Sha512::digest(message).into()
    }

    fn hkdf_extract(salt: &[u8], parts: &[&[u8]]) -> Result<Secret<HASH_LEN>, Error> {
        // HKDF-Extract is HMAC(salt, ikm): RFC 5869, section 2.2. HkdfExtract::finalize takes the HMAC state by value,
        // and Rust does not clear the place that a value moved from. That state holds key bytes, such as the PSK.
        // finalize_into_reset works in place, so no copy of the state stays after the PSK goes in, and the drop clears
        // it. The hmac crate still leaves the inner hash on the stack, and the move of the result can leave the PRK.
        let mut mac = <HmacReset<Sha384> as aes_gcm::KeyInit>::new_from_slice(salt)
            .map_err(|_| Error::CryptoFailure)?;
        for part in parts {
            Mac::update(&mut mac, part);
        }
        let mut prk = Zeroizing::new([0_u8; HASH_LEN]);
        FixedOutputReset::finalize_into_reset(&mut mac, (&mut *prk).into());
        Ok(prk)
    }

    fn hkdf_expand(prk: &[u8; HASH_LEN], info: &[&[u8]], output: &mut [u8]) -> Result<(), Error> {
        Hkdf::<Sha384>::from_prk(prk)
            .map_err(|_| Error::CryptoFailure)?
            .expand_multi_info(info, output)
            .map_err(|_| Error::CryptoFailure)
    }

    fn aead_key(key: &[u8; 32]) -> Result<Self::AeadKey, Error> {
        Aes256Gcm::new_from_slice(key).map_err(|_| Error::CryptoFailure)
    }

    fn seal(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<[u8; TAG_LEN], Error> {
        key.encrypt_inout_detached(&nonce.into(), aad, buffer.into())
            .map(Into::into)
            .map_err(|_| Error::CryptoFailure)
    }

    fn open(
        key: &Self::AeadKey,
        nonce: [u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), Error> {
        key.decrypt_inout_detached(&nonce.into(), aad, buffer.into(), tag.into())
            .map_err(|_| Error::CryptoFailure)
    }

    fn verify_ml_dsa(
        key: &[u8; PQ_VERIFY_KEY_LEN],
        message: &[u8],
        context: &[u8],
        signature: &[u8; PQ_SIGNATURE_LEN],
    ) -> bool {
        Signature::<MlDsa87>::decode(signature.into()).is_some_and(|signature| {
            VerifyingKey::<MlDsa87>::decode(key.into())
                .verify_with_context(message, context, &signature)
        })
    }

    fn verify_ecdsa(key: &[u8; POINT_LEN], message: &[u8], signature: &[u8]) -> bool {
        match (
            ecdsa::VerifyingKey::from_sec1_bytes(key),
            DerSignature::from_bytes(signature),
        ) {
            (Ok(key), Ok(signature)) => key.verify(message, &signature).is_ok(),
            _ => false,
        }
    }
}
