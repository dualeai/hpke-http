//! The limits of one engine.

use crate::Error;

/// Largest value of [`Limits::max_body_len`] (64 MiB).
pub const HARD_MAX_BODY_LEN: usize = 64 * 1024 * 1024;
/// Largest value of [`Limits::max_header_bytes`] (48 KiB).
pub const HARD_MAX_HEADER_BYTES: usize = 48 * 1024;
/// Largest value of [`Limits::max_header_count`].
pub const HARD_MAX_HEADER_COUNT: usize = 256;
/// Largest value of [`Limits::max_target_len`] (8 KiB).
pub const HARD_MAX_TARGET_LEN: usize = 8 * 1024;
/// Largest size of a PSK ID, in bytes.
pub const HARD_MAX_ID_LEN: usize = 255;
/// Largest value of [`Limits::max_request_bytes`] (4 GiB).
pub const HARD_MAX_REQUEST_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Limits of one client or server. Each value has a hard maximum.
///
/// All sizes count bytes. Each value can be zero except `max_request_bytes`,
/// which must be at least one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    /// Largest clear body that the engine holds whole: a finite reply, an SSE event that
    /// the server writes, a message that a socket receives, and the request body of
    /// `Client::protect` and `RequestReader::read_to_end`. A request must also fit
    /// `max_request_bytes`. Default: 8 MiB.
    pub max_body_len: usize,
    /// Largest sum of header name and value bytes in one message, with the fields that the
    /// library writes. Default: 16 KiB.
    pub max_header_bytes: usize,
    /// Largest number of header fields in one message. Default: 64.
    pub max_header_count: usize,
    /// Largest sum of authority and path bytes. Default: 8 KiB.
    pub max_target_len: usize,
    /// Largest clear request body. Default: 1 GiB.
    pub max_request_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_body_len: 8 * 1024 * 1024,
            max_header_bytes: 16 * 1024,
            max_header_count: 64,
            max_target_len: HARD_MAX_TARGET_LEN,
            max_request_bytes: 1024 * 1024 * 1024,
        }
    }
}

impl Limits {
    /// Validate limits before an engine accepts credentials or messages.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] if a value is larger than its hard
    /// limit or `max_request_bytes` is zero.
    pub fn validate(self) -> Result<Self, Error> {
        if self.max_body_len > HARD_MAX_BODY_LEN
            || self.max_header_bytes > HARD_MAX_HEADER_BYTES
            || self.max_header_count > HARD_MAX_HEADER_COUNT
            || self.max_target_len > HARD_MAX_TARGET_LEN
            || self.max_request_bytes == 0
            || self.max_request_bytes > HARD_MAX_REQUEST_BYTES
        {
            return Err(Error::InvalidConfiguration);
        }
        Ok(self)
    }
}
