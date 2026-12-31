//! Stable public error categories.

use thiserror::Error;

/// Errors returned by the protocol engine.
///
/// Messages contain no credentials, clear text, or encrypted bytes.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A setting, a key file, or a message from the caller is not valid, or the
    /// caller uses a closed writer or SSE splitter. A closed reader gives
    /// [`Error::MalformedEnvelope`].
    #[error("invalid configuration")]
    InvalidConfiguration,
    /// A value from the caller or from the peer is larger than a limit, a request body is
    /// longer than its `content-length`, or one key reached its limit of chunks or bytes.
    #[error("limit exceeded")]
    LimitExceeded,
    /// A protected body, a socket message or a key record is cut, has bytes after its end, or
    /// has an invalid field.
    #[error("malformed envelope")]
    MalformedEnvelope,
    /// The request names another cryptographic suite.
    #[error("unsupported cryptographic suite")]
    UnsupportedSuite,
    /// The request uses another HTTP method than those of [`crate::Method`].
    #[error("unsupported HTTP method")]
    UnsupportedMethod,
    /// The request names a server key ID that this server does not have.
    #[error("unknown recipient key")]
    UnknownRecipientKey,
    /// The PSK given to the server has fewer than 32 bytes or equals its public ID.
    #[error("invalid credential")]
    InvalidCredential,
    /// A tag did not match: wrong PSK, wrong key, or changed bytes. A server also gives this
    /// error if it has no PSK for the PSK ID.
    #[error("authentication failed")]
    AuthenticationFailed,
    /// The replay store did not accept this request.
    #[error("request replay rejected")]
    ReplayRejected,
    /// The time of the request is too old or too far in the future, or the replay
    /// decision came at or after its deadline.
    #[error("invalid request time")]
    InvalidRequestTime,
    /// The platform could not provide a usable Unix time.
    #[error("system clock unavailable")]
    ClockUnavailable,
    /// The platform could not provide cryptographically secure entropy.
    #[error("secure entropy unavailable")]
    EntropyUnavailable,
    /// No trusted root signed the key record.
    #[error("no trusted root signed this server key")]
    UntrustedKey,
    /// The end date or the lease of the server key passed.
    #[error("the server key is expired")]
    ExpiredKey,
    /// The key record has a version or a key type that this implementation does not support.
    #[error("unsupported key record")]
    UnsupportedKeyRecord,
    /// The crypto library or zstd failed.
    #[error("cryptographic operation failed")]
    CryptoFailure,
}

impl Error {
    /// Return the stable language-neutral error code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::InvalidConfiguration => "invalid_configuration",
            Self::LimitExceeded => "limit_exceeded",
            Self::MalformedEnvelope => "malformed_envelope",
            Self::UnsupportedSuite => "unsupported_suite",
            Self::UnsupportedMethod => "unsupported_method",
            Self::UnknownRecipientKey => "unknown_recipient_key",
            Self::InvalidCredential => "invalid_credential",
            Self::AuthenticationFailed => "authentication_failed",
            Self::ReplayRejected => "replay_rejected",
            Self::InvalidRequestTime => "invalid_request_time",
            Self::ClockUnavailable => "clock_unavailable",
            Self::EntropyUnavailable => "entropy_unavailable",
            Self::UntrustedKey => "untrusted_key",
            Self::ExpiredKey => "expired_key",
            Self::UnsupportedKeyRecord => "unsupported_key_record",
            Self::CryptoFailure => "crypto_failure",
        }
    }
}
