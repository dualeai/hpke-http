//! Requests, replies, and their fields, with the checks of hpke-http/4 on them.
//!
//! The form is not Binary HTTP (RFC 9292). A decoder checks each limit before it
//! copies a field.

use std::net::{Ipv4Addr, Ipv6Addr};

use crate::{Error, Limits, Method};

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
    write_vector(&mut output, head.method.as_bytes());
    write_vector(&mut output, &head.authority);
    write_vector(&mut output, &head.path);
    write_vector(&mut output, &fields);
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

/// The value of the Content-Length field. A value above 64 bits gives `u64::MAX`, which is above
/// each limit and each body length.
pub(crate) fn content_length(headers: &[HeaderField]) -> Result<Option<u64>, Error> {
    let mut fields = headers
        .iter()
        .filter(|field| field.name == b"content-length");
    let Some(field) = fields.next() else {
        return Ok(None);
    };
    if fields.next().is_some()
        || field.value.is_empty()
        || !field.value.iter().all(u8::is_ascii_digit)
    {
        return Err(Error::InvalidConfiguration);
    }
    Ok(Some(field.value.iter().fold(0, |length: u64, digit| {
        length
            .saturating_mul(10)
            .saturating_add(u64::from(digit - b'0'))
    })))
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
        write_vector(&mut output, &field.name);
        write_vector(&mut output, &field.value);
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

fn validate_target(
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
    valid_reg_name(host)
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

fn valid_reg_name(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|byte| is_host(byte) || byte == b'%')
        && valid_percent_encoding(value.as_bytes())
}

fn valid_port(value: &str) -> bool {
    value.bytes().all(|byte| byte.is_ascii_digit()) && value.parse::<u16>().is_ok()
}

/// The unreserved characters and sub-delims of RFC 3986.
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

fn write_vector(output: &mut Vec<u8>, value: &[u8]) {
    write_varint(output, value.len() as u64);
    output.extend_from_slice(value);
}

/// Write the shortest form of RFC 9000, section 16. The first two bits give the size.
fn write_varint(output: &mut Vec<u8>, value: u64) {
    let size = varint_length(value);
    let coded = value | (u64::from(size.trailing_zeros()) << (8 * size - 2));
    output.extend_from_slice(&coded.to_be_bytes()[8 - size..]);
}

fn read_varint(input: &mut &[u8]) -> Result<u64, Error> {
    let first = *input.first().ok_or(Error::MalformedEnvelope)?;
    let (coded, rest) = input
        .split_at_checked(1 << (first >> 6))
        .ok_or(Error::MalformedEnvelope)?;
    let value = coded[1..]
        .iter()
        .fold(u64::from(first & 0x3f), |value, byte| {
            (value << 8) | u64::from(*byte)
        });
    if varint_length(value) != coded.len() {
        return Err(Error::MalformedEnvelope);
    }
    *input = rest;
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

const fn varint_length(value: u64) -> usize {
    match value {
        0..=0x3f => 1,
        0x40..=0x3fff => 2,
        0x4000..=0x3fff_ffff => 4,
        _ => 8,
    }
}

#[cfg(test)]
mod tests {
    use super::{decode_stream_head, read_varint, write_varint};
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

    #[test]
    fn varint_round_trips_boundaries_and_rejects_non_minimal_values() {
        let cases: &[(u64, &[u8])] = &[
            (0, &[0x00]),
            (63, &[0x3f]),
            (64, &[0x40, 0x40]),
            (16_383, &[0x7f, 0xff]),
            (16_384, &[0x80, 0x00, 0x40, 0x00]),
            (0x3fff_ffff, &[0xbf, 0xff, 0xff, 0xff]),
            (
                0x4000_0000,
                &[0xc0, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00],
            ),
        ];
        for (value, expected) in cases {
            let mut encoded = Vec::new();
            write_varint(&mut encoded, *value);
            assert_eq!(&encoded, expected);
            let mut input = *expected;
            assert_eq!(read_varint(&mut input), Ok(*value));
            assert_eq!(input, b"");
        }
        let non_minimal = read_varint(&mut &[0x40, 0x01][..]);
        assert_eq!(non_minimal, Err(Error::MalformedEnvelope));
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
