//! Stable public error categories.

use thiserror::Error;

/// Errors returned by the protocol engine.
///
/// Messages contain no credentials, plaintext, ciphertext, or parser offsets.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A setting, a key file, or a message from the caller is not valid, or the
    /// caller uses a closed writer or SSE splitter. A closed reader gives
    /// [`Error::MalformedEnvelope`].
    #[error("invalid configuration")]
    InvalidConfiguration,
    /// A value from the caller or from the peer is larger than a limit, or one key
    /// reached its limit of records or bytes.
    #[error("limit exceeded")]
    LimitExceeded,
    /// An envelope or key record is truncated, has trailing data, or has an invalid field.
    #[error("malformed envelope")]
    MalformedEnvelope,
    /// The request has a protocol version that this implementation does not support.
    /// A reply with another version gives [`Error::MalformedEnvelope`].
    #[error("unsupported protocol version")]
    UnsupportedVersion,
    /// The envelope names a cryptographic suite outside protocol version 4.
    #[error("unsupported cryptographic suite")]
    UnsupportedSuite,
    /// The request uses an HTTP method outside protocol version 4.
    #[error("unsupported HTTP method")]
    UnsupportedMethod,
    /// The request names a server key ID that this server does not have.
    #[error("unknown recipient key")]
    UnknownRecipientKey,
    /// The PSK given to the server has fewer than 32 bytes or equals its public ID.
    #[error("invalid credential")]
    InvalidCredential,
    /// A tag did not match: wrong PSK, wrong key, or changed bytes.
    #[error("authentication failed")]
    AuthenticationFailed,
    /// The replay-admission provider rejected this authenticated request.
    #[error("request replay rejected")]
    ReplayRejected,
    /// The time of the request is too old or too far in the future, or the replay
    /// decision came at or after its deadline.
    #[error("invalid request time")]
    InvalidRequestTime,
    /// A replay decision was created for another authenticated request.
    #[error("replay decision does not match request")]
    ReplayDecisionMismatch,
    /// The platform could not provide a usable Unix time.
    #[error("system clock unavailable")]
    ClockUnavailable,
    /// The platform could not provide cryptographically secure entropy.
    #[error("secure entropy unavailable")]
    EntropyUnavailable,
    /// No trusted root signed the key record.
    #[error("no trusted root signed this server key")]
    UntrustedKey,
    /// The end date or the use time of the server key passed.
    #[error("the server key is expired")]
    ExpiredKey,
    /// The key record has a version or a key type that this implementation does not support.
    #[error("unsupported key record")]
    UnsupportedKeyRecord,
    /// A cryptographic primitive rejected otherwise bounded input.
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
            Self::UnsupportedVersion => "unsupported_version",
            Self::UnsupportedSuite => "unsupported_suite",
            Self::UnsupportedMethod => "unsupported_method",
            Self::UnknownRecipientKey => "unknown_recipient_key",
            Self::InvalidCredential => "invalid_credential",
            Self::AuthenticationFailed => "authentication_failed",
            Self::ReplayRejected => "replay_rejected",
            Self::InvalidRequestTime => "invalid_request_time",
            Self::ReplayDecisionMismatch => "replay_decision_mismatch",
            Self::ClockUnavailable => "clock_unavailable",
            Self::EntropyUnavailable => "entropy_unavailable",
            Self::UntrustedKey => "untrusted_key",
            Self::ExpiredKey => "expired_key",
            Self::UnsupportedKeyRecord => "unsupported_key_record",
            Self::CryptoFailure => "crypto_failure",
        }
    }
}
