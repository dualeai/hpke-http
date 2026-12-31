//! Supported HTTP request methods.

use crate::Error;

/// Supported HTTP request methods.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    /// GET.
    Get,
    /// POST.
    Post,
    /// PUT.
    Put,
    /// PATCH.
    Patch,
    /// DELETE.
    Delete,
    /// HEAD.
    Head,
    /// OPTIONS.
    Options,
}

impl Method {
    /// Each method.
    pub const ALL: [Self; 7] = [
        Self::Get,
        Self::Post,
        Self::Put,
        Self::Patch,
        Self::Delete,
        Self::Head,
        Self::Options,
    ];

    /// Return the method name used at the HTTP boundary.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
            Self::Head => "HEAD",
            Self::Options => "OPTIONS",
        }
    }

    pub(crate) const fn as_bytes(self) -> &'static [u8] {
        self.as_str().as_bytes()
    }

    /// Read a supported HTTP method name. The name must be in capitals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedMethod`] for any other name.
    pub fn from_bytes(value: &[u8]) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|method| method.as_bytes() == value)
            .ok_or(Error::UnsupportedMethod)
    }
}
