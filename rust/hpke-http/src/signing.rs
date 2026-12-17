//! Make root keys and sign server keys. **Never call this on a server.**
//!
//! A root private key stays with the operator, offline. A server gets only its
//! own private key and the signed key record. The command
//! `python -m hpke_http.keys` uses these functions. Browser builds do not have
//! this module.
//!
//! Make one root for each service and each environment. A client accepts every
//! key that its root signed, so a production root must never sign a test key.
//!
//! ```
//! use hpke_http::{Limits, Server, ServerKey, TrustedRoots, generate_key_pair, signing};
//!
//! fn main() -> Result<(), hpke_http::Error> {
//!     let (root_private, root_public) = signing::generate_root_key_pair()?.into_parts();
//!     let (private_key, public_key) = generate_key_pair(b"api-2026")?.into_parts();
//!     // 2050-01-01. `record` is the PEM text that the server gets.
//!     let record = signing::sign_key_record(&root_private, &public_key, 2_524_608_000, 3600)?;
//!     let server = Server::new(&private_key, &record, Limits::default())?;
//!     // The server returns `body` for a key GET. The client checks it.
//!     let body = server.key_record().unwrap_or_default();
//!     let key = ServerKey::from_record(body, &TrustedRoots::new(&[root_public])?)?;
//!     assert_eq!(key.key_id(), b"api-2026");
//!     Ok(())
//! }
//! ```
use aws_lc_rs::{
    encoding::AsBigEndian,
    rand::SystemRandom,
    signature::{
        ECDSA_P384_SHA384_ASN1_SIGNING, EcdsaKeyPair, KeyPair as _, ML_DSA_87_SIGNING, PqdsaKeyPair,
    },
};
use zeroize::Zeroizing;

pub use crate::pem::KeyFileKind;
use crate::{
    Error, KeyPair,
    crypto::{Backend, PQ_SIGNATURE_LEN, aws_lc::AwsLc, random},
    keys::{self, PublicFields, RECORD_CONTEXT, RecordFields, SPKI_PREFIX},
    pem,
    signature::{self, LABEL},
};

/// The ML-DSA seed, then the EC private key.
const ROOT_PRIVATE_LEN: usize = 32 + 64;
/// PKCS#8 bytes in front of a root private key (OID 1.3.6.1.5.5.7.6.49).
const PKCS8_PREFIX: &[u8] =
    b"\x30\x71\x02\x01\x00\x30\x0a\x06\x08\x2b\x06\x01\x05\x05\x07\x06\x31\x04\x60";
/// `ECPrivateKey` for P-384 with the curve name and no public key. RFC 10073 permits no other form.
const EC_HEAD: &[u8; 7] = b"\x30\x3e\x02\x01\x01\x04\x30";
const EC_TAIL: &[u8; 9] = b"\xa0\x07\x06\x05\x2b\x81\x04\x00\x22";

struct RootPrivate {
    pq: PqdsaKeyPair,
    ec: EcdsaKeyPair,
}

impl RootPrivate {
    /// Read the PKCS#8 form.
    fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let (seed, ec) = bytes
            .strip_prefix(PKCS8_PREFIX)
            .filter(|key| key.len() == ROOT_PRIVATE_LEN)
            .and_then(|key| key.split_first_chunk::<32>())
            .filter(|(_, ec)| ec.starts_with(EC_HEAD) && ec.ends_with(EC_TAIL))
            .ok_or(Error::InvalidConfiguration)?;
        Ok(Self {
            pq: PqdsaKeyPair::from_seed(&ML_DSA_87_SIGNING, seed)
                .map_err(|_| Error::InvalidConfiguration)?,
            ec: EcdsaKeyPair::from_private_key_der(&ECDSA_P384_SHA384_ASN1_SIGNING, ec)
                .map_err(|_| Error::InvalidConfiguration)?,
        })
    }

    /// SPKI form of the public key.
    fn public(&self) -> Vec<u8> {
        [
            SPKI_PREFIX,
            self.pq.public_key().as_ref(),
            self.ec.public_key().as_ref(),
        ]
        .concat()
    }

    fn sign(&self, message: &[u8], context: &[u8]) -> Result<Vec<u8>, Error> {
        let message = signature::representative::<AwsLc>(message, context)
            .ok_or(Error::InvalidConfiguration)?;
        let mut output = vec![0; PQ_SIGNATURE_LEN];
        self.pq
            .sign_with_context(&message, LABEL, &mut output)
            .map_err(|_| Error::CryptoFailure)?;
        let ec = self
            .ec
            .sign(&SystemRandom::new(), &message)
            .map_err(|_| Error::CryptoFailure)?;
        output.extend_from_slice(ec.as_ref());
        Ok(output)
    }
}

/// Make a new root key pair as standard PKCS#8 and SPKI text.
///
/// # Errors
///
/// Returns [`Error::EntropyUnavailable`] if the random source fails, and
/// [`Error::CryptoFailure`] if the library fails.
pub fn generate_root_key_pair() -> Result<KeyPair, Error> {
    let seed = random::<32>()?;
    let ec = EcdsaKeyPair::generate(&ECDSA_P384_SHA384_ASN1_SIGNING)
        .map_err(|_| Error::EntropyUnavailable)?;
    let scalar = ec
        .private_key()
        .as_be_bytes()
        .map_err(|_| Error::CryptoFailure)?;
    let private = Zeroizing::new(
        [
            PKCS8_PREFIX,
            seed.as_slice(),
            EC_HEAD,
            scalar.as_ref(),
            EC_TAIL,
        ]
        .concat(),
    );
    let public = RootPrivate::from_bytes(&private)?.public();
    Ok(KeyPair::new(
        pem::encode(KeyFileKind::RootPrivate, &private),
        pem::encode(KeyFileKind::RootPublic, &public).to_string(),
    ))
}

/// Sign a server public key file and return the key record as PEM text.
///
/// Clients refuse the key from the Unix second `expires_at`. They keep it for
/// `use_for_s` seconds before the next key GET. This function does not compare
/// the date with the clock, because an offline computer can have a wrong clock.
///
/// # Errors
///
/// Returns [`Error::InvalidConfiguration`] for a wrong or damaged key file or
/// zero `use_for_s`, and [`Error::CryptoFailure`] if the library cannot sign.
pub fn sign_key_record(
    root_private_key: &str,
    server_public_key: &str,
    expires_at: u64,
    use_for_s: u32,
) -> Result<String, Error> {
    let root = pem::decode_one(root_private_key)
        .filter(|block| block.label == KeyFileKind::RootPrivate)
        .ok_or(Error::InvalidConfiguration)?;
    if use_for_s == 0 {
        return Err(Error::InvalidConfiguration);
    }
    let mut record = keys::server_public_bytes(server_public_key)?;
    record.extend_from_slice(&expires_at.to_be_bytes());
    record.extend_from_slice(&use_for_s.to_be_bytes());
    let signature = RootPrivate::from_bytes(&root.bytes)?.sign(&record, RECORD_CONTEXT)?;
    record.extend_from_slice(&signature);
    Ok(pem::encode(KeyFileKind::KeyRecord, &record).to_string())
}

/// Public facts about one key file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KeyFile {
    /// What the file is.
    pub kind: KeyFileKind,
    /// SHA-256 of the SPKI bytes of a root, or of the 1665-byte server key.
    /// All files of one key have the same value.
    pub fingerprint: [u8; 32],
    /// Server key ID, for a server public key or a key record.
    pub key_id: Option<Vec<u8>>,
    /// Unix second from which clients refuse the key, for a key record.
    pub expires_at: Option<u64>,
    /// Seconds between two key GETs of a client, for a key record.
    pub use_for_s: Option<u32>,
    /// Raw record bytes, as the server returns them for a key GET.
    pub record: Option<Vec<u8>>,
}

/// Say what a file is. Takes PEM text or the raw body of a key GET.
///
/// This does not check the signature, the date, or the server key of a key record.
///
/// # Errors
///
/// Returns [`Error::UnsupportedKeyRecord`] for a record of another version or key type, and
/// [`Error::InvalidConfiguration`] or [`Error::MalformedEnvelope`] for all other
/// content that is not one valid key file.
pub fn describe(file: &[u8]) -> Result<KeyFile, Error> {
    if file.starts_with(b"HHKD") {
        return describe_record(file);
    }
    let text = std::str::from_utf8(file).map_err(|_| Error::InvalidConfiguration)?;
    let block = pem::decode_one(text).ok_or(Error::InvalidConfiguration)?;
    let (public, key_id) = match block.label {
        KeyFileKind::RootPrivate => (RootPrivate::from_bytes(&block.bytes)?.public(), None),
        KeyFileKind::RootPublic => {
            crate::TrustedRoots::new(&[text])?;
            (block.bytes.to_vec(), None)
        }
        KeyFileKind::ServerPrivate => (keys::load_private(text)?.1, None),
        KeyFileKind::ServerPublic => {
            keys::server_public_bytes(text)?;
            let fields = PublicFields::parse(&block.bytes)?;
            (fields.key.to_vec(), Some(fields.key_id.to_vec()))
        }
        KeyFileKind::KeyRecord => return describe_record(&block.bytes),
    };
    Ok(KeyFile {
        kind: block.label,
        fingerprint: AwsLc::sha256(&[&public]),
        key_id,
        expires_at: None,
        use_for_s: None,
        record: None,
    })
}

fn describe_record(record: &[u8]) -> Result<KeyFile, Error> {
    let fields = RecordFields::parse(record)?;
    Ok(KeyFile {
        kind: KeyFileKind::KeyRecord,
        fingerprint: AwsLc::sha256(&[fields.public.key]),
        key_id: Some(fields.public.key_id.to_vec()),
        expires_at: Some(fields.expires_at),
        use_for_s: Some(fields.use_for_s),
        record: Some(record.to_vec()),
    })
}

/// Sign any bytes. Tests make wrong records with it.
#[cfg(test)]
pub(crate) fn sign_bytes(
    root_private_key: &str,
    message: &[u8],
    context: &[u8],
) -> Result<Vec<u8>, Error> {
    let block = pem::decode_one(root_private_key).ok_or(Error::InvalidConfiguration)?;
    RootPrivate::from_bytes(&block.bytes)?.sign(message, context)
}
