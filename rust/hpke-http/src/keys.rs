//! Server keys, trusted roots and HHKD v3 key records.
use std::{fmt, sync::Arc};

use zeroize::Zeroizing;

use crate::{
    Error, HARD_MAX_ID_LEN,
    codec::KEM_ID,
    crypto::{Active, random},
    engine::unix_time_seconds,
    hpke::{self, PUBLIC_KEY_LEN, SEED_LEN},
    pem::{self, KeyFileKind},
    signature::{MAX_SIGNATURE_LEN, RootPublic, has_exact_size},
};

const MAGIC: &[u8; 4] = b"HHKD";
const VERSION: u8 = 3;
/// Magic, version, KEM ID and key ID length.
const FIXED_LEN: usize = 8;
/// `expires_at` and `use_for_s`.
const LIFE_LEN: usize = 8 + 4;
/// The application context of the signature (RFC 10073, section 2.2). It keeps
/// other uses of the same root key apart.
pub(crate) const RECORD_CONTEXT: &[u8] = b"hpke-http/4 key record";
/// Largest key record in bytes. A client stops a key GET body at this size.
pub const MAX_KEY_RECORD_LEN: usize =
    FIXED_LEN + HARD_MAX_ID_LEN + PUBLIC_KEY_LEN + LIFE_LEN + MAX_SIGNATURE_LEN;

/// SPKI bytes in front of a root public key (OID 1.3.6.1.5.5.7.6.49).
pub(crate) const SPKI_PREFIX: &[u8] =
    b"\x30\x82\x0a\x92\x30\x0a\x06\x08\x2b\x06\x01\x05\x05\x07\x06\x31\x03\x82\x0a\x82\x00";

/// A key pair as PEM text.
pub struct KeyPair {
    private_key: Zeroizing<String>,
    public_key: String,
}

impl fmt::Debug for KeyPair {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KeyPair")
            .field("private_key", &"[REDACTED]")
            .field("public_key_len", &self.public_key.len())
            .finish()
    }
}

impl KeyPair {
    pub(crate) fn new(private_key: Zeroizing<String>, public_key: String) -> Self {
        Self {
            private_key,
            public_key,
        }
    }

    /// Return the private and public keys as PEM text. The private text is cleared
    /// from memory when you drop it.
    #[must_use]
    pub fn into_parts(self) -> (Zeroizing<String>, String) {
        (self.private_key, self.public_key)
    }

    /// Borrow the public key as PEM text.
    #[must_use]
    pub fn public_key(&self) -> &str {
        &self.public_key
    }
}

/// Generate a server key pair. The public key file also holds `key_id`.
///
/// Use a new key ID for each key. The ID is public, and each request shows it.
///
/// # Errors
///
/// - [`Error::InvalidConfiguration`]: the ID does not have 1 to 255 bytes.
/// - [`Error::EntropyUnavailable`]: the random source fails.
/// - [`Error::CryptoFailure`]: the crypto library fails.
pub fn generate_key_pair(key_id: &[u8]) -> Result<KeyPair, Error> {
    let mut public = public_prefix(key_id)?;
    let seed = random::<SEED_LEN>()?;
    let (_, key) = hpke::key_pair::<Active>(&seed)?;
    public.extend_from_slice(&key);
    let private = Zeroizing::new([&KEM_ID.to_be_bytes(), seed.as_slice()].concat());
    Ok(KeyPair::new(
        pem::encode(KeyFileKind::ServerPrivate, &private),
        pem::encode(KeyFileKind::ServerPublic, &public).to_string(),
    ))
}

/// Return the public key file of a server private key file, as PEM text.
///
/// A server private key file holds no key ID. So give the ID of this key: the
/// ID in its public key file or key record. With that ID, the result is the
/// public key file that [`generate_key_pair`] gave for this key. Another ID
/// gives a file for the same key, not a new key. Use a new key ID for each key.
///
/// The call needs no root key. It uses no random source, so the same key and
/// ID always give the same text.
///
/// ```
/// let (private_key, public_key) = hpke_http::generate_key_pair(b"api-2026")?.into_parts();
/// assert_eq!(hpke_http::public_key_from_private(&private_key, b"api-2026")?, public_key);
/// # Ok::<(), hpke_http::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidConfiguration`] if the text is not one valid server
/// private key file, or if the ID does not have 1 to 255 bytes.
pub fn public_key_from_private(private_key: &str, key_id: &[u8]) -> Result<String, Error> {
    let mut public = public_prefix(key_id)?;
    public.extend_from_slice(&load_private(private_key)?.1);
    Ok(pem::encode(KeyFileKind::ServerPublic, &public).to_string())
}

/// Fields 1 to 5 of a key record.
fn public_prefix(key_id: &[u8]) -> Result<Vec<u8>, Error> {
    let length = u8::try_from(key_id.len())
        .ok()
        .filter(|length| *length > 0)
        .ok_or(Error::InvalidConfiguration)?;
    Ok([
        &MAGIC[..],
        &[VERSION],
        &KEM_ID.to_be_bytes(),
        &[length],
        key_id,
    ]
    .concat())
}

/// Fields 1 to 6: the content of a server public key file and the start of a key record.
pub(crate) struct PublicFields<'a> {
    pub(crate) key_id: &'a [u8],
    pub(crate) key: &'a [u8],
    pub(crate) rest: &'a [u8],
}

impl<'a> PublicFields<'a> {
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, Error> {
        let rest = bytes.strip_prefix(MAGIC).ok_or(Error::MalformedEnvelope)?;
        let (&version, rest) = rest.split_first().ok_or(Error::MalformedEnvelope)?;
        if version != VERSION {
            return Err(Error::UnsupportedKeyRecord);
        }
        let (key_type, rest) = rest
            .split_first_chunk::<2>()
            .ok_or(Error::MalformedEnvelope)?;
        if u16::from_be_bytes(*key_type) != KEM_ID {
            return Err(Error::UnsupportedKeyRecord);
        }
        let (&length, rest) = rest.split_first().ok_or(Error::MalformedEnvelope)?;
        if length == 0 {
            return Err(Error::MalformedEnvelope);
        }
        let (key_id, rest) = rest
            .split_at_checked(usize::from(length))
            .ok_or(Error::MalformedEnvelope)?;
        let (key, rest) = rest
            .split_at_checked(PUBLIC_KEY_LEN)
            .ok_or(Error::MalformedEnvelope)?;
        Ok(Self { key_id, key, rest })
    }
}

/// All fields of a key record. The signature is **not** checked here.
pub(crate) struct RecordFields<'a> {
    pub(crate) public: PublicFields<'a>,
    pub(crate) expires_at: u64,
    pub(crate) use_for_s: u32,
    signed: &'a [u8],
    signature: &'a [u8],
}

impl<'a> RecordFields<'a> {
    pub(crate) fn parse(record: &'a [u8]) -> Result<Self, Error> {
        let public = PublicFields::parse(record)?;
        let (expires_at, rest) = public
            .rest
            .split_first_chunk::<8>()
            .ok_or(Error::MalformedEnvelope)?;
        let (use_for_s, signature) = rest
            .split_first_chunk::<4>()
            .ok_or(Error::MalformedEnvelope)?;
        let use_for_s = u32::from_be_bytes(*use_for_s);
        if use_for_s == 0 || !has_exact_size(signature) {
            return Err(Error::MalformedEnvelope);
        }
        Ok(Self {
            expires_at: u64::from_be_bytes(*expires_at),
            use_for_s,
            signed: &record[..record.len() - signature.len()],
            signature,
            public,
        })
    }
}

/// The root public keys that a client trusts. The list is never empty.
///
/// Write the roots in the code of the client, as an operating system ships its
/// root certificates. This crate contains no root.
///
/// A key record does not name its service. A client accepts each key that a root
/// in this list signed, so use one root for each service and each environment.
#[derive(Clone)]
pub struct TrustedRoots(Vec<RootPublic>);

impl fmt::Debug for TrustedRoots {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TrustedRoots")
            .field("count", &self.0.len())
            .finish()
    }
}

impl TrustedRoots {
    /// Read root public keys from PEM text. One text can hold several keys.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for an empty list, a text with no
    /// key, or a key that is not an `id-MLDSA87-ECDSA-P384-SHA512` public key.
    pub fn new<T: AsRef<str>>(roots: &[T]) -> Result<Self, Error> {
        let mut keys = Vec::new();
        for text in roots {
            let blocks = pem::decode(text.as_ref()).ok_or(Error::InvalidConfiguration)?;
            if blocks.is_empty() {
                return Err(Error::InvalidConfiguration);
            }
            for block in &blocks {
                keys.push(root_public(block)?);
            }
        }
        if keys.is_empty() {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self(keys))
    }
}

fn root_public(block: &pem::Block) -> Result<RootPublic, Error> {
    if block.label != KeyFileKind::RootPublic {
        return Err(Error::InvalidConfiguration);
    }
    block
        .bytes
        .strip_prefix(SPKI_PREFIX)
        .and_then(|key| RootPublic::from_bytes::<Active>(key).ok())
        .ok_or(Error::InvalidConfiguration)
}

/// The server public key that a client encrypts to.
///
/// [`ServerKey::from_record`] and [`ServerKey::from_record_at`] check a root
/// signature. [`ServerKey::pinned`] takes a key that you already trust. Raw key
/// bytes from a network do not compile:
///
/// ```compile_fail
/// use hpke_http::{Client, Limits};
///
/// let from_network: Vec<u8> = Vec::new();
/// let client = Client::new(from_network, vec![1; 32], b"tenant-1".to_vec(), Limits::default());
/// ```
#[derive(Clone)]
pub struct ServerKey {
    pub(crate) key: Arc<hpke::PublicKey<Active>>,
    pub(crate) key_id: Vec<u8>,
    life: Option<Life>,
}

#[derive(Clone, Copy)]
struct Life {
    use_for_s: u32,
    expires_at: u64,
    last_use: u64,
}

impl fmt::Debug for ServerKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServerKey")
            .field("key_id_len", &self.key_id.len())
            .field("expires_at", &self.expires_at())
            .finish_non_exhaustive()
    }
}

impl ServerKey {
    /// Check a key record, which is the raw body of a key GET.
    ///
    /// The use time of the key starts at this call.
    ///
    /// # Errors
    ///
    /// - [`Error::UnsupportedKeyRecord`]: the record has another version or key type.
    /// - [`Error::MalformedEnvelope`]: the record is cut, too long or not valid.
    /// - [`Error::UntrustedKey`]: no root in the list signed the record.
    /// - [`Error::ExpiredKey`]: the end date passed.
    /// - [`Error::ClockUnavailable`]: the platform clock cannot be read.
    pub fn from_record(record: &[u8], roots: &TrustedRoots) -> Result<Self, Error> {
        Self::from_record_at(record, roots, unix_time_seconds()?)
    }

    /// Check a key record at a Unix time that the host supplies.
    ///
    /// The use time of the key starts at `now_unix_s`. Take this time before the key
    /// GET, so that a slow reply does not make the use time longer.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`ServerKey::from_record`], without the clock error.
    pub fn from_record_at(
        record: &[u8],
        roots: &TrustedRoots,
        now_unix_s: u64,
    ) -> Result<Self, Error> {
        let fields = RecordFields::parse(record)?;
        let signed = |root: &RootPublic| {
            root.verify::<Active>(fields.signed, RECORD_CONTEXT, fields.signature)
        };
        if !roots.0.iter().any(signed) {
            return Err(Error::UntrustedKey);
        }
        // After the signature, so that a changed date gives the correct error.
        if now_unix_s >= fields.expires_at {
            return Err(Error::ExpiredKey);
        }
        let mut key = Self::from_fields(&fields.public).map_err(|_| Error::MalformedEnvelope)?;
        key.life = Some(Life {
            use_for_s: fields.use_for_s,
            expires_at: fields.expires_at,
            last_use: now_unix_s.saturating_add(u64::from(fields.use_for_s)),
        });
        Ok(key)
    }

    /// Trust a server public key with no signature and no end date.
    ///
    /// `public_key` is the PEM text of the server public key file, which also
    /// holds the key ID. Get it over a channel that you trust.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] if the text is not one valid
    /// server public key.
    pub fn pinned(public_key: &str) -> Result<Self, Error> {
        let block = pem::decode_one(public_key)
            .filter(|block| block.label == KeyFileKind::ServerPublic)
            .ok_or(Error::InvalidConfiguration)?;
        let fields = PublicFields::parse(&block.bytes).map_err(|_| Error::InvalidConfiguration)?;
        if !fields.rest.is_empty() {
            return Err(Error::InvalidConfiguration);
        }
        Self::from_fields(&fields)
    }

    fn from_fields(fields: &PublicFields<'_>) -> Result<Self, Error> {
        let key =
            hpke::PublicKey::from_bytes(fields.key).map_err(|_| Error::InvalidConfiguration)?;
        Ok(Self {
            key: Arc::new(key),
            key_id: fields.key_id.to_vec(),
            life: None,
        })
    }

    /// Public ID of this key.
    #[must_use]
    pub fn key_id(&self) -> &[u8] {
        &self.key_id
    }

    /// Seconds for which a client keeps this key before the next key GET.
    /// `None` for a pinned key.
    #[must_use]
    pub fn use_for_s(&self) -> Option<u32> {
        self.life.map(|life| life.use_for_s)
    }

    /// Unix second from which this key is not valid. `None` for a pinned key.
    #[must_use]
    pub fn expires_at(&self) -> Option<u64> {
        self.life.map(|life| life.expires_at)
    }

    /// Refuse the key after its use time or its end date, whichever comes first.
    ///
    /// The clock counts whole seconds. So the use time can be up to one second longer, but never
    /// shorter. A host with a finer clock ends the key itself.
    pub(crate) fn check_time(&self, now_unix_s: u64) -> Result<(), Error> {
        if self
            .life
            .is_some_and(|life| now_unix_s > life.last_use || now_unix_s >= life.expires_at)
        {
            return Err(Error::ExpiredKey);
        }
        Ok(())
    }
}

/// A private key with its ID and, if the host has one, its signed record.
pub(crate) struct ServerPrivate {
    pub(crate) key: hpke::PrivateKey<Active>,
    pub(crate) key_id: Vec<u8>,
    pub(crate) record: Option<Vec<u8>>,
}

impl ServerPrivate {
    /// `public` is the PEM text of the matching public key or of its key record.
    pub(crate) fn load(private: &str, public: &str) -> Result<Self, Error> {
        let (key, expected) = load_private(private)?;
        let block = pem::decode_one(public).ok_or(Error::InvalidConfiguration)?;
        let (fields, record) = match block.label {
            KeyFileKind::ServerPublic => (PublicFields::parse(&block.bytes), None),
            KeyFileKind::KeyRecord => (
                RecordFields::parse(&block.bytes).map(|record| record.public),
                Some(block.bytes.to_vec()),
            ),
            _ => return Err(Error::InvalidConfiguration),
        };
        let fields = fields.map_err(|_| Error::InvalidConfiguration)?;
        if fields.key != expected || (record.is_none() && !fields.rest.is_empty()) {
            return Err(Error::InvalidConfiguration);
        }
        Ok(Self {
            key,
            key_id: fields.key_id.to_vec(),
            record,
        })
    }
}

/// Read a server private key file. Gives its public key too.
pub(crate) fn load_private(text: &str) -> Result<(hpke::PrivateKey<Active>, Vec<u8>), Error> {
    let block = pem::decode_one(text)
        .filter(|block| block.label == KeyFileKind::ServerPrivate)
        .ok_or(Error::InvalidConfiguration)?;
    let seed = block
        .bytes
        .strip_prefix(&KEM_ID.to_be_bytes())
        .and_then(|seed| <&[u8; SEED_LEN]>::try_from(seed).ok())
        .ok_or(Error::InvalidConfiguration)?;
    hpke::key_pair(seed).map_err(|_| Error::InvalidConfiguration)
}

/// Read a server public key file and return its bytes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn server_public_bytes(text: &str) -> Result<Vec<u8>, Error> {
    ServerKey::pinned(text)?;
    pem::decode_one(text)
        .map(|block| block.bytes.to_vec())
        .ok_or(Error::InvalidConfiguration)
}

#[cfg(test)]
mod tests;
