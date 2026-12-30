//! Requests, replies, and their fields, with the checks of hpke-http/4 on them.
//!
//! The form is not Binary HTTP (RFC 9292). A decoder checks each limit before it
//! copies a field.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::{Error, Limits, Method, bhttp::Field, varint};

/// Names of fields for one connection. The engine refuses them in each message, so an
/// adapter removes them first.
pub const CONNECTION_FIELDS: [&str; 12] = [
    "connection",
    "expect",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authentication-info",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// One canonical end-to-end HTTP field in an ordered field section.
///
/// Fields for one connection, such as `host`, `connection`, `te`, and
/// `transfer-encoding`, are not permitted. A value holds only tab and 0x20 to 0x7e.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HeaderField {
    /// Lower-case HTTP field name. Repeated names preserve their original order.
    pub name: Vec<u8>,
    /// Canonical ASCII field value without outer optional whitespace.
    pub value: Vec<u8>,
}

/// A complete plaintext request supplied to or returned by the engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Request {
    /// Supported HTTP method.
    pub method: Method,
    /// URI authority, such as `api.example.com` or `api.example.com:8443`.
    pub authority: Vec<u8>,
    /// Path and optional query, beginning with `/`, or `*` for `OPTIONS`.
    pub path: Vec<u8>,
    /// Ordered end-to-end HTTP fields.
    pub headers: Vec<HeaderField>,
    /// Complete bounded request body. Empty bodies remain authenticated.
    pub body: Vec<u8>,
}

/// Request fields without a body. Client input before protection and checked
/// fields after server admission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestHead {
    /// Supported HTTP method.
    pub method: Method,
    /// URI authority.
    pub authority: Vec<u8>,
    /// Path and optional query.
    pub path: Vec<u8>,
    /// Ordered end-to-end HTTP fields.
    pub headers: Vec<HeaderField>,
}

pub(crate) fn encode_stream_head(head: &RequestHead, limits: Limits) -> Result<Vec<u8>, Error> {
    validate_target(head.method, &head.authority, &head.path, limits)?;
    validate_fields(&head.headers, limits)?;
    let fields = encode_fields(&head.headers);
    let mut output = Vec::with_capacity(fields.len() + head.authority.len() + head.path.len() + 64);
    varint::write_vec(&mut output, head.method.as_bytes());
    varint::write_vec(&mut output, &head.authority);
    varint::write_vec(&mut output, &head.path);
    varint::write_vec(&mut output, &fields);
    Ok(output)
}

/// Gives the Content-Length too.
pub(crate) fn decode_stream_head(
    mut input: &[u8],
    limits: Limits,
) -> Result<(RequestHead, Option<u64>), Error> {
    let method = Method::from_bytes(read_vector(&mut input)?)?;
    let authority = read_vector(&mut input)?;
    let path = read_vector(&mut input)?;
    validate_target(method, authority, path, limits).map_err(decode_error)?;
    let headers = decode_fields(read_vector(&mut input)?, limits)?;
    if !input.is_empty() {
        return Err(Error::MalformedEnvelope);
    }
    let length = content_length(&headers).map_err(decode_error)?;
    let head = RequestHead {
        method,
        authority: authority.to_vec(),
        path: path.to_vec(),
        headers,
    };
    Ok((head, length))
}

fn values<'a>(headers: &'a [HeaderField], name: &str) -> impl Iterator<Item = &'a [u8]> {
    headers
        .iter()
        .filter(move |field| field.name == name.as_bytes())
        .map(|field| field.value.as_slice())
}

/// The value of the Content-Length field: a decimal with no leading zero. A value above 64 bits gives
/// `u64::MAX`, which is above each limit and each body length.
pub(crate) fn content_length(headers: &[HeaderField]) -> Result<Option<u64>, Error> {
    let mut fields = values(headers, "content-length");
    let Some(value) = fields.next() else {
        return Ok(None);
    };
    if fields.next().is_some()
        || !value.iter().all(u8::is_ascii_digit)
        || matches!(value, [] | [b'0', _, ..])
    {
        return Err(Error::InvalidConfiguration);
    }
    Ok(Some(value.iter().fold(0, |length: u64, digit| {
        length
            .saturating_mul(10)
            .saturating_add(u64::from(digit - b'0'))
    })))
}

/// Whether the content has the coding zstd. A message has no other coding.
pub(crate) fn is_zstd(headers: &[HeaderField]) -> Result<bool, Error> {
    let mut codings = values(headers, "content-encoding");
    match (codings.next(), codings.next()) {
        (None, _) => Ok(false),
        (Some(coding), None) if coding.eq_ignore_ascii_case(b"zstd") => Ok(true),
        _ => Err(Error::InvalidConfiguration),
    }
}

/// What the head of a reply says about its content.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ReplyContent {
    /// The size of the content in the message, before zstd decoding.
    pub length: Option<u64>,
    pub zstd: bool,
    /// The content is an event stream, which a reader releases chunk by chunk.
    pub sse: bool,
}

impl ReplyContent {
    pub(crate) fn of(method: Method, status: u16, headers: &[HeaderField]) -> Result<Self, Error> {
        let (length, zstd) = (content_length(headers)?, is_zstd(headers)?);
        let mut types = values(headers, "content-type");
        let media_type = types.next();
        if types.next().is_some() {
            return Err(Error::InvalidConfiguration);
        }
        if method == Method::Head || matches!(status, 204 | 205 | 304) {
            // Such a reply has no content. With HEAD and 304, content-length is only metadata.
            let valid = match status {
                204 => length.is_none(),
                205 => length.is_none_or(|length| length == 0),
                _ => true,
            };
            return if valid && !zstd {
                Ok(Self {
                    length: Some(0),
                    zstd,
                    sse: false,
                })
            } else {
                Err(Error::InvalidConfiguration)
            };
        }
        let sse = status == 200 && length.is_none() && media_type.is_some_and(is_event_stream);
        Ok(Self { length, zstd, sse })
    }
}

fn is_event_stream(media_type: &[u8]) -> bool {
    media_type
        .split(|byte| *byte == b';')
        .next()
        .is_some_and(|name| name.trim_ascii().eq_ignore_ascii_case(b"text/event-stream"))
}

/// The fields that the library sends: `date` in a request, the fields of the app, and the content coding.
/// All of them count in the limits. With zstd it leaves out the content-length of the app, which counts
/// the clear content.
pub(crate) fn sent_fields(
    app: &[HeaderField],
    date: Option<String>,
    zstd: bool,
    limits: Limits,
) -> Result<Vec<HeaderField>, Error> {
    let own = |name: &str, value: &str| HeaderField {
        name: name.into(),
        value: value.into(),
    };
    // The library writes these two fields itself.
    if values(app, "content-encoding").next().is_some()
        || (date.is_some() && values(app, "date").next().is_some())
    {
        return Err(Error::InvalidConfiguration);
    }
    let mut fields = Vec::with_capacity(app.len() + 2);
    fields.extend(date.map(|date| own("date", &date)));
    fields.extend(
        app.iter()
            .filter(|field| !zstd || field.name != b"content-length")
            .cloned(),
    );
    if zstd {
        fields.push(own("content-encoding", "zstd"));
    }
    validate_fields(&fields, limits)?;
    Ok(fields)
}

/// Name and value of each field, for the Binary HTTP writer.
pub(crate) fn pairs(headers: &[HeaderField]) -> impl Iterator<Item = Field<'_>> {
    headers
        .iter()
        .map(|field| (field.name.as_slice(), field.value.as_slice()))
}

/// Check the fields of a peer. The reader of the head checked their limits.
pub(crate) fn received_fields(fields: &[Field<'_>]) -> Result<Vec<HeaderField>, Error> {
    fields
        .iter()
        .map(|&(name, value)| {
            valid_field(name, value)
                .then(|| HeaderField {
                    name: name.to_vec(),
                    value: value.to_vec(),
                })
                .ok_or(Error::MalformedEnvelope)
        })
        .collect()
}

/// What the app gets after zstd decoding: without the two fields that describe the coded content.
pub(crate) fn drop_coded_fields(headers: &mut Vec<HeaderField>) {
    headers.retain(|field| field.name != b"content-encoding" && field.name != b"content-length");
}

/// A complete plaintext response supplied to or returned by the engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Response {
    /// Final HTTP status code in the inclusive range 200 through 599.
    pub status: u16,
    /// Ordered end-to-end HTTP fields.
    pub headers: Vec<HeaderField>,
    /// Complete bounded response body. Empty bodies remain authenticated.
    pub body: Vec<u8>,
}

/// The peer sent a value that a local caller cannot use.
pub(crate) const fn decode_error(error: Error) -> Error {
    match error {
        Error::InvalidConfiguration => Error::MalformedEnvelope,
        other => other,
    }
}

pub(crate) fn encode_fields(headers: &[HeaderField]) -> Vec<u8> {
    let mut output = Vec::new();
    for field in headers {
        varint::write_vec(&mut output, &field.name);
        varint::write_vec(&mut output, &field.value);
    }
    output
}

pub(crate) fn decode_fields(mut input: &[u8], limits: Limits) -> Result<Vec<HeaderField>, Error> {
    let mut headers = Vec::new();
    let mut header_bytes = 0;
    while !input.is_empty() {
        if headers.len() >= limits.max_header_count {
            return Err(Error::LimitExceeded);
        }
        let name = read_vector(&mut input)?;
        let value = read_vector(&mut input)?;
        header_bytes += name.len() + value.len();
        if header_bytes > limits.max_header_bytes {
            return Err(Error::LimitExceeded);
        }
        if !valid_field(name, value) {
            return Err(Error::MalformedEnvelope);
        }
        headers.push(HeaderField {
            name: name.to_vec(),
            value: value.to_vec(),
        });
    }
    Ok(headers)
}

pub(crate) fn validate_request(request: &Request, limits: Limits) -> Result<(), Error> {
    validate_target(request.method, &request.authority, &request.path, limits)?;
    let body_len = request.body.len();
    if body_len > limits.max_body_len {
        return Err(Error::LimitExceeded);
    }
    validate_fields(&request.headers, limits)?;
    if content_length(&request.headers)?.is_some_and(|length| length != body_len as u64) {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

pub(crate) fn validate_response_head(
    status: u16,
    headers: &[HeaderField],
    limits: Limits,
) -> Result<(), Error> {
    if !(200..=599).contains(&status) {
        return Err(Error::InvalidConfiguration);
    }
    validate_fields(headers, limits)
}

pub(crate) fn validate_target(
    method: Method,
    authority: &[u8],
    path: &[u8],
    limits: Limits,
) -> Result<(), Error> {
    if authority.len() + path.len() > limits.max_target_len {
        return Err(Error::LimitExceeded);
    }
    if !valid_authority(authority) || !valid_request_target(method, path) {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

fn valid_authority(authority: &[u8]) -> bool {
    let Ok(authority) = std::str::from_utf8(authority) else {
        return false;
    };
    if let Some(rest) = authority.strip_prefix('[') {
        return rest.split_once(']').is_some_and(|(address, port)| {
            (port.is_empty() || port.strip_prefix(':').is_some_and(valid_port))
                && (address.parse::<Ipv6Addr>().is_ok() || valid_ipv_future(address))
        });
    }
    let (host, port) = authority.rsplit_once(':').unwrap_or((authority, "0"));
    let looks_like_ipv4 = host.split('.').count() == 4
        && host
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.');
    !host.is_empty()
        && host.bytes().all(is_host)
        && valid_port(port)
        && (!looks_like_ipv4 || host.parse::<Ipv4Addr>().is_ok())
}

fn valid_ipv_future(value: &str) -> bool {
    value
        .strip_prefix(['v', 'V'])
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(version, address)| {
            !version.is_empty()
                && version.bytes().all(|byte| byte.is_ascii_hexdigit())
                && !address.is_empty()
                && address.bytes().all(|byte| is_host(byte) || byte == b':')
        })
}

fn valid_port(value: &str) -> bool {
    value.bytes().all(|byte| byte.is_ascii_digit()) && value.parse::<u16>().is_ok()
}

/// The unreserved characters and sub-delims of RFC 3986. A host has no percent escape.
fn is_host(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"-._~!$&'()*+,;=".contains(&byte)
}

fn validate_fields(headers: &[HeaderField], limits: Limits) -> Result<(), Error> {
    if headers.len() > limits.max_header_count {
        return Err(Error::LimitExceeded);
    }
    let mut header_bytes = 0;
    for field in headers {
        if !valid_field(&field.name, &field.value) {
            return Err(Error::InvalidConfiguration);
        }
        header_bytes += field.name.len() + field.value.len();
    }
    if header_bytes > limits.max_header_bytes {
        return Err(Error::LimitExceeded);
    }
    Ok(())
}

fn valid_field(name: &[u8], value: &[u8]) -> bool {
    !name.is_empty()
        && name.iter().copied().all(is_lower_tchar)
        && !CONNECTION_FIELDS
            .iter()
            .any(|field| field.as_bytes() == name)
        && value.iter().all(|byte| matches!(byte, b'\t' | b' '..=b'~'))
        && !matches!(value, [b' ' | b'\t', ..] | [.., b' ' | b'\t'])
}

fn is_lower_tchar(byte: u8) -> bool {
    byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

fn valid_request_target(method: Method, path: &[u8]) -> bool {
    if path == b"*" {
        return method == Method::Options;
    }
    let path_only = path.split(|byte| *byte == b'?').next().unwrap_or_default();
    path.starts_with(b"/")
        && path
            .iter()
            .all(|byte| byte.is_ascii_graphic() && !matches!(byte, b'#' | b'\\'))
        && valid_percent_encoding(&path[path_only.len()..])
        && decode_path(path_only).is_some_and(|decoded| {
            std::str::from_utf8(&decoded).is_ok()
                && !decoded
                    .iter()
                    .any(|byte| byte.is_ascii_control() || *byte == b'\\')
                && !decoded
                    .split(|byte| *byte == b'/')
                    .any(|segment| segment == b"." || segment == b"..")
        })
}

/// Two hexadecimal digits must follow each `%`.
fn valid_percent_encoding(value: &[u8]) -> bool {
    value.split(|byte| *byte == b'%').skip(1).all(|part| {
        part.first_chunk::<2>()
            .is_some_and(|code| code.iter().all(u8::is_ascii_hexdigit))
    })
}

/// Gives `None` for a bad escape, and for `%2F`, because the app would see one more segment.
fn decode_path(path: &[u8]) -> Option<Vec<u8>> {
    let digit = |byte: Option<&u8>| char::from(*byte?).to_digit(16);
    let mut decoded = Vec::with_capacity(path.len());
    let mut bytes = path.iter();
    while let Some(&byte) = bytes.next() {
        if byte == b'%' {
            let code = digit(bytes.next())? * 16 + digit(bytes.next())?;
            decoded.push(u8::try_from(code).ok().filter(|byte| *byte != b'/')?);
        } else {
            decoded.push(byte);
        }
    }
    Some(decoded)
}

/// hpke-http/4 permits only the shortest form.
fn read_varint(input: &mut &[u8]) -> Result<u64, Error> {
    let (value, width) = varint::read(input)
        .filter(|(value, width)| varint::length(*value) == *width)
        .ok_or(Error::MalformedEnvelope)?;
    *input = &input[width..];
    Ok(value)
}

fn read_vector<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let length = usize::try_from(read_varint(input)?).map_err(|_| Error::MalformedEnvelope)?;
    let (value, rest) = input
        .split_at_checked(length)
        .ok_or(Error::MalformedEnvelope)?;
    *input = rest;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::decode_stream_head;
    use crate::{Error, Limits};

    #[test]
    fn decoder_applies_its_own_limits() {
        let exact = Limits {
            max_header_count: 3,
            max_header_bytes: 4,
            max_target_len: 5,
            ..Limits::default()
        };
        let mut small = [exact; 3];
        small[0].max_header_count -= 1;
        small[1].max_header_bytes -= 1;
        small[2].max_target_len -= 1;
        let head = b"\x04POST\x04a.io\x01/\x0a\x01a\0\x01b\0\x01c\x01x";
        assert!(decode_stream_head(head, exact).is_ok());
        for limits in small {
            assert_eq!(
                decode_stream_head(head, limits).err(),
                Some(Error::LimitExceeded)
            );
        }
    }

    /// A client with a valid credential can seal any bytes, so the decoder checks all of them.
    #[test]
    fn stream_head_decoder_refuses_bad_clear_bytes() {
        const METHOD: &[u8] = b"\x04POST";
        const AUTHORITY: &[u8] = b"\x10api.example.test";
        const PATH: &[u8] = b"\x06/items";
        let decode = |parts: [&[u8]; 4]| decode_stream_head(&parts.concat(), Limits::default());
        assert!(decode([METHOD, AUTHORITY, PATH, b"\0"]).is_ok());
        for (name, parts) in [
            (
                "a length in two bytes",
                [b"\x40\x04POST", AUTHORITY, PATH, b"\0"],
            ),
            (
                "a path with two dots",
                [METHOD, AUTHORITY, b"\x07/a/../b", b"\0"],
            ),
            (
                "a field name with a capital",
                [METHOD, AUTHORITY, PATH, b"\x07\x04Host\x01x"],
            ),
            (
                "a field name with no value",
                [METHOD, AUTHORITY, PATH, b"\x02\x01x"],
            ),
            (
                "an authority with one bracket",
                [METHOD, b"\x05[a.io", PATH, b"\0"],
            ),
            (
                "a Content-Length that is not a number",
                [METHOD, AUTHORITY, PATH, b"\x11\x0econtent-length\x01x"],
            ),
        ] {
            assert_eq!(
                decode(parts).err(),
                Some(Error::MalformedEnvelope),
                "{name}"
            );
        }
    }
}
