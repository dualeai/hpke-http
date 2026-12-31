//! HPKE in PSK mode with MLKEM1024-P384, HKDF-SHA384 and AES-256-GCM.
//!
//! Sources: `draft-ietf-hpke-hpke-06`, `draft-ietf-hpke-pq-05`,
//! `draft-irtf-cfrg-hybrid-kems-12` and
//! `draft-irtf-cfrg-concrete-hybrid-kems-04`. `PROTOCOL.md` fixes the bytes.
//! The code is written once, for all crypto libraries.
use sha3::{Digest, Sha3_256};
use shake::{
    Shake256,
    digest::{ExtendableOutput, Update, XofReader},
};
use zeroize::{Zeroize, Zeroizing};

use crate::{
    Error,
    crypto::{Backend, HASH_LEN, POINT_LEN, PQ_LEN, Secret, TAG_LEN},
};

/// An encapsulated key and a public key have the same sizes: the ML-KEM part, then the point.
pub(crate) const ENC_LEN: usize = PQ_LEN + POINT_LEN;
pub(crate) const PUBLIC_KEY_LEN: usize = ENC_LEN;
pub(crate) const SEED_LEN: usize = 32;
pub(crate) const MIN_PSK_LEN: usize = 32;
/// Largest number of chunks that one key protects.
pub(crate) const MAX_RECORDS: u64 = 1 << 32;
/// Largest number of bytes that one key protects (64 GiB). AES-GCM needs such a limit.
pub(crate) const MAX_BYTES: u64 = 1 << 36;

const KEM_LABEL: &[u8] = b"MLKEM1024-P384";
/// "HPKE", then the KEM, KDF and AEAD IDs.
pub(crate) const SUITE: &[u8] = b"HPKE\x00\x51\x00\x02\x00\x02";

pub(crate) struct PrivateKey<B: Backend> {
    pq: B::PqPrivate,
    ec: B::EcPrivate,
    /// Kept here, so that no request calculates it again.
    ec_public: [u8; POINT_LEN],
}

pub(crate) struct PublicKey<B: Backend> {
    pq: B::PqPublic,
    ec: B::EcPublic,
    ec_bytes: [u8; POINT_LEN],
}

/// Expand a 32-byte seed. Gives the encoded public key too.
pub(crate) fn key_pair<B: Backend>(
    seed: &[u8; SEED_LEN],
) -> Result<(PrivateKey<B>, Vec<u8>), Error> {
    let mut reader = Shake256::default().chain(seed).finalize_xof();
    let (mut pq_seed, mut scalar) = (Zeroizing::new([0; 64]), Zeroizing::new([0; 48]));
    reader.read(pq_seed.as_mut());
    reader.read(scalar.as_mut());
    let (pq, pq_public) = B::pq_private(&pq_seed)?;
    let (ec, ec_public) = B::ec_private(&scalar)?;
    Ok((
        PrivateKey { pq, ec, ec_public },
        [&pq_public[..], &ec_public].concat(),
    ))
}

/// Cut a public key or an encapsulated key into its two parts.
fn split(bytes: &[u8]) -> Result<(&[u8; PQ_LEN], &[u8; POINT_LEN]), Error> {
    let (pq, ec) = bytes
        .split_first_chunk::<PQ_LEN>()
        .ok_or(Error::CryptoFailure)?;
    Ok((pq, ec.try_into().map_err(|_| Error::CryptoFailure)?))
}

impl<B: Backend> PublicKey<B> {
    /// Check both parts now, so that a bad key never reaches a request.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let (pq, ec) = split(bytes)?;
        Ok(Self {
            pq: B::pq_public(pq)?,
            ec: B::ec_public(ec)?,
            ec_bytes: *ec,
        })
    }
}

fn combine(
    pq: &[u8; 32],
    ec: &[u8; 48],
    enc: &[u8; POINT_LEN],
    key: &[u8; POINT_LEN],
) -> Secret<32> {
    let mut hash = Sha3_256::new();
    for part in [&pq[..], ec, enc, key, KEM_LABEL] {
        Digest::update(&mut hash, part);
    }
    let mut output = Zeroizing::new([0; 32]);
    hash.finalize_into((&mut *output).into());
    output
}

fn finish<B: Backend>(
    key: &PublicKey<B>,
    pq: &([u8; PQ_LEN], Secret<32>),
    ec: &(B::EcPrivate, [u8; POINT_LEN]),
) -> Result<(Vec<u8>, Secret<32>), Error> {
    let shared = combine(&pq.1, &*B::ec_agree(&ec.0, &key.ec)?, &ec.1, &key.ec_bytes);
    Ok(([&pq.0[..], &ec.1].concat(), shared))
}

fn encapsulate<B: Backend>(key: &PublicKey<B>) -> Result<(Vec<u8>, Secret<32>), Error> {
    finish(key, &B::pq_encapsulate(&key.pq)?, &B::ec_generate()?)
}

fn decapsulate<B: Backend>(key: &PrivateKey<B>, enc: &[u8]) -> Result<Secret<32>, Error> {
    let (pq, ec) = split(enc)?;
    let ec_secret = B::ec_agree(&key.ec, &B::ec_public(ec)?)?;
    Ok(combine(
        &*B::pq_decapsulate(&key.pq, pq)?,
        &ec_secret,
        ec,
        &key.ec_public,
    ))
}

fn extract<B: Backend>(salt: &[u8], name: &[u8], ikm: &[u8]) -> Result<Secret<HASH_LEN>, Error> {
    B::hkdf_extract(salt, &[b"HPKE-v1", SUITE, name, ikm])
}

fn expand<B: Backend>(
    prk: &[u8; HASH_LEN],
    name: &[u8],
    info: &[u8],
    output: &mut [u8],
) -> Result<(), Error> {
    let length = u16::try_from(output.len())
        .map_err(|_| Error::CryptoFailure)?
        .to_be_bytes();
    B::hkdf_expand(prk, &[&length, b"HPKE-v1", SUITE, name, info], output)
}

struct Schedule<B: Backend> {
    records: Records<B>,
    exporter: Exporter<B>,
}

/// The product always gives a PSK. Official vectors also have the mode without one.
fn key_schedule<B: Backend>(
    shared: &[u8; 32],
    info: &[u8],
    psk: Option<(&[u8], &[u8])>,
) -> Result<Schedule<B>, Error> {
    let (psk_bytes, psk_id) = psk.unwrap_or_default();
    if psk.is_some() && (psk_bytes.len() < MIN_PSK_LEN || psk_id.is_empty()) {
        return Err(Error::CryptoFailure);
    }
    let mut context = vec![u8::from(psk.is_some())];
    context.extend_from_slice(extract::<B>(b"", b"psk_id_hash", psk_id)?.as_ref());
    context.extend_from_slice(extract::<B>(b"", b"info_hash", info)?.as_ref());
    let secret = extract::<B>(shared, b"secret", psk_bytes)?;
    let (mut key, mut base_nonce, mut exporter) = (
        Zeroizing::new([0; 32]),
        Zeroizing::new([0; 12]),
        Zeroizing::new([0; HASH_LEN]),
    );
    expand::<B>(&secret, b"key", &context, key.as_mut())?;
    expand::<B>(&secret, b"base_nonce", &context, base_nonce.as_mut())?;
    expand::<B>(&secret, b"exp", &context, exporter.as_mut())?;
    Ok(Schedule {
        records: Records::new(&key, base_nonce)?,
        exporter: Exporter {
            secret: exporter,
            library: std::marker::PhantomData,
        },
    })
}

/// Start one request. Gives the encapsulated key, the writer and the exporter.
#[allow(clippy::type_complexity)]
pub(crate) fn sender<B: Backend>(
    key: &PublicKey<B>,
    info: &[u8],
    psk: (&[u8], &[u8]),
) -> Result<(Vec<u8>, Sealer<B>, Exporter<B>), Error> {
    let (enc, shared) = encapsulate(key)?;
    let schedule = key_schedule(&shared, info, Some(psk))?;
    Ok((enc, Sealer(schedule.records), schedule.exporter))
}

/// Accept one request. Gives the reader and the exporter.
pub(crate) fn receiver<B: Backend>(
    key: &PrivateKey<B>,
    enc: &[u8],
    info: &[u8],
    psk: (&[u8], &[u8]),
) -> Result<(Opener<B>, Exporter<B>), Error> {
    let schedule = key_schedule(&*decapsulate(key, enc)?, info, Some(psk))?;
    Ok((Opener(schedule.records), schedule.exporter))
}

/// The HPKE exporter secret of one request.
pub(crate) struct Exporter<B: Backend> {
    secret: Secret<HASH_LEN>,
    library: std::marker::PhantomData<B>,
}

impl<B: Backend> Exporter<B> {
    pub(crate) fn export(&self, context: &[u8], output: &mut [u8]) -> Result<(), Error> {
        expand::<B>(&self.secret, b"sec", context, output)
    }
}

/// One AES-256-GCM key in one direction, in strict order. No caller sees a nonce.
struct Records<B: Backend> {
    /// `None` after the first error, so a failed object cannot work again.
    key: Option<B::AeadKey>,
    base_nonce: Secret<12>,
    next: u64,
    bytes: u64,
}

impl<B: Backend> Records<B> {
    fn new(key: &[u8; 32], base_nonce: Secret<12>) -> Result<Self, Error> {
        Ok(Self {
            key: Some(B::aead_key(key)?),
            base_nonce,
            next: 0,
            bytes: 0,
        })
    }

    /// One eighth of a limit is left, or less.
    const fn near_limit(&self) -> bool {
        self.next >= MAX_RECORDS / 8 * 7 || self.bytes >= MAX_BYTES / 8 * 7
    }

    /// Run one library call with the next nonce. The number moves before the call, so no error can
    /// lead to a second use of a nonce.
    fn step<T>(
        &mut self,
        length: usize,
        call: impl FnOnce(&B::AeadKey, [u8; 12]) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let key = self.key.take().ok_or(Error::CryptoFailure)?;
        let length = u64::try_from(length).map_err(|_| Error::LimitExceeded)?;
        if self.next >= MAX_RECORDS || length > MAX_BYTES - self.bytes {
            return Err(Error::LimitExceeded);
        }
        let mut nonce = *self.base_nonce;
        for (byte, number) in nonce[4..].iter_mut().zip(self.next.to_be_bytes()) {
            *byte ^= number;
        }
        self.next += 1;
        self.bytes += length;
        let output = call(&key, nonce)?;
        self.key = Some(key);
        Ok(output)
    }
}

/// Encrypts records in order. It cannot decrypt.
pub(crate) struct Sealer<B: Backend>(Records<B>);

impl<B: Backend> Sealer<B> {
    pub(crate) fn new(key: &[u8; 32], base_nonce: Secret<12>) -> Result<Self, Error> {
        Records::new(key, base_nonce).map(Self)
    }

    pub(crate) const fn near_limit(&self) -> bool {
        self.0.near_limit()
    }

    pub(crate) fn seal(&mut self, aad: &[u8], buffer: &mut [u8]) -> Result<[u8; TAG_LEN], Error> {
        self.0
            .step(buffer.len(), |key, nonce| B::seal(key, nonce, aad, buffer))
    }
}

/// Decrypts records in order. It cannot encrypt.
pub(crate) struct Opener<B: Backend>(Records<B>);

impl<B: Backend> Opener<B> {
    pub(crate) fn new(key: &[u8; 32], base_nonce: Secret<12>) -> Result<Self, Error> {
        Records::new(key, base_nonce).map(Self)
    }

    pub(crate) const fn near_limit(&self) -> bool {
        self.0.near_limit()
    }

    /// Decrypt in place. After an error the buffer holds only zeros.
    pub(crate) fn open(
        &mut self,
        aad: &[u8],
        buffer: &mut [u8],
        tag: &[u8; TAG_LEN],
    ) -> Result<(), Error> {
        let result = self.0.step(buffer.len(), |key, nonce| {
            B::open(key, nonce, aad, buffer, tag)
        });
        if result.is_err() {
            buffer.zeroize();
        }
        result
    }
}

#[cfg(test)]
mod tests;
