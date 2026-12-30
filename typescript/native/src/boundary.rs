//! Conversions that the WASM module and the Node add-on share.

use std::fmt::Write as _;

use hpke_http::{
    CONNECTION_FIELDS, Error, HeaderField, Limits, MAX_KEY_RECORD_LEN, Method, Refusal,
    RequestHead, ResponsePart, VERSION,
};

type NativeHeaders = Vec<(String, String)>;

/// An error for the TypeScript code: one line with the code, then the message.
pub(crate) struct Fault(pub(crate) String);

impl Fault {
    fn new(code: &str, message: &str) -> Self {
        Self(format!("{code}\n{message}"))
    }
}

impl From<Error> for Fault {
    fn from(error: Error) -> Self {
        Self::new(error.code(), &error.to_string())
    }
}

/// A refusal has one more line before the message: the status, one space, and the reply as hexadecimal
/// digits. An error that has only text is the one form that both modules can throw.
impl From<Refusal> for Fault {
    fn from(refusal: Refusal) -> Self {
        let (code, status) = (refusal.error.code(), refusal.status);
        let mut text = format!("{code}\n{status} ");
        for byte in refusal.reply.unwrap_or_default() {
            // A write to a String cannot fail.
            let _ = write!(text, "{byte:02x}");
        }
        let _ = write!(text, "\n{}", refusal.error);
        Self(text)
    }
}

pub(crate) fn consumed_error() -> Fault {
    Fault::new("state_consumed", "continuation already consumed")
}

/// Values of the engine for the TypeScript code, with one space between them: version, largest key
/// record, default body limit, the methods with commas, and the connection fields.
pub(crate) fn facts() -> String {
    let max_body_len = Limits::default().max_body_len;
    let methods = Method::ALL.map(Method::as_str).join(",");
    let fields = CONNECTION_FIELDS.join(" ");
    format!("{VERSION} {MAX_KEY_RECORD_LEN} {max_body_len} {methods} {fields}")
}

/// Build checked limits. Missing values use the defaults of the engine.
pub(crate) fn limits(
    max_body_len: Option<u32>,
    max_header_bytes: Option<u32>,
    max_header_count: Option<u32>,
    max_target_len: Option<u32>,
    max_request_bytes: Option<f64>,
) -> Result<Limits, Fault> {
    let defaults = Limits::default();
    let size = |value: Option<u32>, default| value.map_or(default, |value| value as usize);
    let limits = Limits {
        max_body_len: size(max_body_len, defaults.max_body_len),
        max_header_bytes: size(max_header_bytes, defaults.max_header_bytes),
        max_header_count: size(max_header_count, defaults.max_header_count),
        max_target_len: size(max_target_len, defaults.max_target_len),
        max_request_bytes: request_limit(max_request_bytes, defaults.max_request_bytes)?,
    };
    Ok(limits.validate()?)
}

fn request_limit(value: Option<f64>, default: u64) -> Result<u64, Fault> {
    match value {
        None => Ok(default),
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some(value) if value >= 0.0 && value.fract() == 0.0 => Ok(value as u64),
        Some(_) => Err(Fault::new(
            "invalid_configuration",
            "invalid request byte limit",
        )),
    }
}

/// Read pairs of a private key and its public key from one flat list.
pub(crate) fn key_pairs(keys: &[String]) -> Result<Vec<(&str, &str)>, Fault> {
    keys.chunks(2)
        .map(|pair| match pair {
            [private_key, public_key] => Ok((private_key.as_str(), public_key.as_str())),
            _ => Err(Error::InvalidConfiguration.into()),
        })
        .collect()
}

pub(crate) fn unix_seconds(value: f64) -> Result<u64, Fault> {
    // The largest safe integer of JavaScript less 360, so that the replay deadline is also exact.
    const MAX_SAFE_WITH_DEADLINE: f64 = 9_007_199_254_740_631.0;
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > MAX_SAFE_WITH_DEADLINE {
        return Err(Fault::new(
            "clock_unavailable",
            "Unix time must be a non-negative safe integer",
        ));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let seconds = value as u64;
    Ok(seconds)
}

pub(crate) fn request_head(
    method: &str,
    authority: String,
    path: String,
    headers_json: &str,
) -> Result<RequestHead, Fault> {
    Ok(RequestHead {
        method: Method::from_bytes(method.as_bytes())?,
        authority: authority.into_bytes(),
        path: path.into_bytes(),
        headers: parse_headers(headers_json)?,
    })
}

pub(crate) fn parse_headers(input: &str) -> Result<Vec<HeaderField>, Fault> {
    let headers: NativeHeaders = serde_json::from_str(input)
        .map_err(|_| Fault::new("invalid_configuration", "invalid header boundary data"))?;
    Ok(headers
        .into_iter()
        .map(|(name, value)| HeaderField {
            name: name.into_bytes(),
            value: value.into_bytes(),
        })
        .collect())
}

pub(crate) fn serialize_headers(headers: &[HeaderField]) -> Result<String, Fault> {
    let headers = headers
        .iter()
        .map(|field| Ok((text(field.name.clone())?, text(field.value.clone())?)))
        .collect::<Result<NativeHeaders, Fault>>()?;
    serde_json::to_string(&headers)
        .map_err(|_| Fault::new("crypto_failure", "could not serialize native result"))
}

/// Read one authenticated text field. The engine lets only ASCII through.
pub(crate) fn text(bytes: Vec<u8>) -> Result<String, Fault> {
    Ok(String::from_utf8(bytes).map_err(|_| Error::MalformedEnvelope)?)
}

/// What a reader of the engine gives, and the number of input bytes that it used for that.
#[derive(Default)]
pub(crate) struct PartData {
    pub(crate) used: u32,
    /// 1: the head of an SSE reply. 2: clear bytes. 3: a whole finite reply.
    pub(crate) kind: u32,
    pub(crate) status: u32,
    pub(crate) headers_json: String,
    pub(crate) bytes: Vec<u8>,
}

impl PartData {
    pub(crate) fn clear(used: u32, bytes: Vec<u8>) -> Self {
        Self {
            used,
            kind: 2,
            bytes,
            ..Self::default()
        }
    }

    pub(crate) fn reply(used: u32, part: ResponsePart) -> Result<Self, Fault> {
        let (kind, status, headers, bytes) = match part {
            ResponsePart::Head(head) => (1, head.status, head.headers, Vec::new()),
            ResponsePart::Sse(bytes) => return Ok(Self::clear(used, bytes)),
            ResponsePart::Finite(reply) => (3, reply.status, reply.headers, reply.body),
        };
        Ok(Self {
            used,
            kind,
            status: status.into(),
            headers_json: serialize_headers(&headers)?,
            bytes,
        })
    }
}

/// Call a reader of the engine once. `None`: it used the whole input and needs more bytes.
pub(crate) fn read<T, E>(
    input: &[u8],
    call: impl FnOnce(&mut &[u8]) -> Result<Option<T>, E>,
) -> Result<Option<(u32, T)>, Fault>
where
    Fault: From<E>,
{
    let mut rest = input;
    let Some(output) = call(&mut rest)? else {
        return Ok(None);
    };
    let used = u32::try_from(input.len() - rest.len()).map_err(|_| Error::LimitExceeded)?;
    Ok(Some((used, output)))
}
