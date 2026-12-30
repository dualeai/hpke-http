//! Binary HTTP (RFC 9292), as PROTOCOL.md, "The HTTP message inside", uses it.
//!
//! This code checks the form and the size of a message. The callers check the HTTP rules.

use crate::{Error, Limits, varint};

/// Largest head, from the framing indicator to the end of the header section.
const MAX_HEAD: usize = 48 * 1024;
/// What a writer sends after the last content chunk: the end of the content and no trailers.
pub(crate) const END: [u8; 2] = [0, 0];

/// The two forms of RFC 9292, section 3. A writer uses only the second one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Form {
    /// Lengths in front of the whole field section and of the whole content.
    Known,
    /// Fields and content chunks up to a zero.
    Indeterminate,
}

/// Name and value of one field.
pub(crate) type Field<'a> = (&'a [u8], &'a [u8]);

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct RawRequest<'a> {
    pub method: &'a [u8],
    pub scheme: &'a [u8],
    pub authority: &'a [u8],
    pub path: &'a [u8],
    pub fields: Vec<Field<'a>>,
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct RawResponse<'a> {
    /// The fields of all informational responses.
    pub informational: Vec<Field<'a>>,
    pub status: u16,
    pub fields: Vec<Field<'a>>,
}

/// What comes after a head.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Rest {
    /// Size of the head: the content starts here.
    pub at: usize,
    pub form: Form,
}

pub(crate) fn integer(input: &mut &[u8]) -> Result<u64, Error> {
    let (value, width) = varint::read(input).ok_or(Error::MalformedEnvelope)?;
    *input = &input[width..];
    Ok(value)
}

pub(crate) fn vector<'a>(input: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let length = usize::try_from(integer(input)?).map_err(|_| Error::MalformedEnvelope)?;
    let (value, later) = input
        .split_at_checked(length)
        .ok_or(Error::MalformedEnvelope)?;
    *input = later;
    Ok(value)
}

/// Reads a head out of chunk 0.
struct HeadReader<'a> {
    /// The bytes after the ones that are read.
    input: &'a [u8],
    /// Size of chunk 0.
    size: usize,
    /// Chunk 0 is the final chunk. Only then can the message end before its fields.
    last: bool,
    /// What the limits still permit.
    fields: usize,
    field_bytes: usize,
}

impl<'a> HeadReader<'a> {
    /// `known` and `indeterminate` are the framing indicators of the message.
    fn new(
        chunk: &'a [u8],
        last: bool,
        limits: Limits,
        [known, indeterminate]: [u64; 2],
    ) -> Result<(Self, Form), Error> {
        let mut input = chunk;
        let form = match integer(&mut input)? {
            framing if framing == known => Form::Known,
            framing if framing == indeterminate => Form::Indeterminate,
            _ => return Err(Error::MalformedEnvelope),
        };
        let reader = Self {
            input,
            size: chunk.len(),
            last,
            fields: limits.max_header_count,
            field_bytes: limits.max_header_bytes,
        };
        Ok((reader, form))
    }

    /// Append one field section to `out`.
    fn section(&mut self, form: Form, out: &mut Vec<Field<'a>>) -> Result<(), Error> {
        // RFC 9292, sections 3.1 and 3.8: the message can end here.
        if self.last && self.input.is_empty() {
            return Ok(());
        }
        let mut known = match form {
            Form::Known => Some(vector(&mut self.input)?),
            Form::Indeterminate => None,
        };
        while known.is_none_or(|section| !section.is_empty()) {
            let input = known.as_mut().unwrap_or(&mut self.input);
            let name = vector(input)?;
            if name.is_empty() {
                // A zero ends the second form. In the first form it is a field with no name.
                return known.map_or(Ok(()), |_| Err(Error::MalformedEnvelope));
            }
            let value = vector(input)?;
            let left = self
                .field_bytes
                .checked_sub(name.len() + value.len())
                .zip(self.fields.checked_sub(1));
            (self.field_bytes, self.fields) = left.ok_or(Error::LimitExceeded)?;
            out.push((name, value));
        }
        Ok(())
    }

    fn finish(&self, form: Form) -> Result<Rest, Error> {
        let at = self.size - self.input.len();
        if at > MAX_HEAD {
            return Err(Error::LimitExceeded);
        }
        Ok(Rest { at, form })
    }
}

/// Read the head of a request. `last`: `chunk` is also the final chunk of the message.
pub(crate) fn read_request(
    chunk: &[u8],
    last: bool,
    limits: Limits,
) -> Result<(RawRequest<'_>, Rest), Error> {
    let (mut reader, form) = HeadReader::new(chunk, last, limits, [0, 2])?;
    let mut request = RawRequest {
        method: vector(&mut reader.input)?,
        scheme: vector(&mut reader.input)?,
        authority: vector(&mut reader.input)?,
        path: vector(&mut reader.input)?,
        fields: Vec::new(),
    };
    reader.section(form, &mut request.fields)?;
    Ok((request, reader.finish(form)?))
}

/// Read the head of a response, with its informational responses.
pub(crate) fn read_response(
    chunk: &[u8],
    last: bool,
    limits: Limits,
) -> Result<(RawResponse<'_>, Rest), Error> {
    let (mut reader, form) = HeadReader::new(chunk, last, limits, [1, 3])?;
    let mut informational = Vec::new();
    loop {
        // A message that ends after an informational response has no status here.
        match u16::try_from(integer(&mut reader.input)?) {
            Ok(100..=199) => reader.section(form, &mut informational)?,
            Ok(status @ 200..=599) => {
                let mut fields = Vec::new();
                reader.section(form, &mut fields)?;
                let response = RawResponse {
                    informational,
                    status,
                    fields,
                };
                return Ok((response, reader.finish(form)?));
            }
            _ => return Err(Error::MalformedEnvelope),
        }
    }
}

fn write_head<'a>(
    mut out: Vec<u8>,
    fields: impl IntoIterator<Item = Field<'a>>,
) -> Result<Vec<u8>, Error> {
    for (name, value) in fields {
        varint::write_vec(&mut out, name);
        varint::write_vec(&mut out, value);
    }
    varint::write(&mut out, 0);
    if out.len() > MAX_HEAD {
        return Err(Error::LimitExceeded);
    }
    Ok(out)
}

/// The head of a request in the indeterminate-length form, with the scheme `https`.
pub(crate) fn write_request<'a>(
    method: &[u8],
    authority: &[u8],
    path: &[u8],
    fields: impl IntoIterator<Item = Field<'a>>,
) -> Result<Vec<u8>, Error> {
    let mut out = vec![2];
    for part in [method, b"https", authority, path] {
        varint::write_vec(&mut out, part);
    }
    write_head(out, fields)
}

/// The head of a response in the indeterminate-length form.
pub(crate) fn write_response<'a>(
    status: u16,
    fields: impl IntoIterator<Item = Field<'a>>,
) -> Result<Vec<u8>, Error> {
    let mut out = vec![3];
    varint::write(&mut out, u64::from(status));
    write_head(out, fields)
}

/// Append one content chunk. No content gives no chunk: a zero ends the content.
pub(crate) fn write_content(out: &mut Vec<u8>, content: &[u8]) {
    if !content.is_empty() {
        // The length has at most 8 bytes. With room for `END`, the end does not copy the whole message.
        out.reserve(8 + content.len() + END.len());
        varint::write_vec(out, content);
    }
}

/// Walks over the bytes after a head, cut at any place: the content, the trailers and the padding.
pub(crate) struct Body {
    next: Next,
    /// The first bytes of an integer.
    integer: Vec<u8>,
    /// Size of the padding until now.
    pub padding: u64,
}

/// What the next byte belongs to.
#[derive(Clone, Copy)]
enum Next {
    /// The length of the content, in the known-length form.
    Length,
    /// The length of the first content chunk, or the zero that ends the content.
    FirstChunk,
    /// The same after a content chunk. Here the message cannot end.
    Chunk,
    /// This many bytes of content. After them comes the length of the next chunk, or the trailers.
    Content {
        left: usize,
        form: Form,
    },
    /// The length of the trailer section, or of the first name in it.
    Trailers,
    Padding,
}

impl Body {
    pub(crate) const fn new(form: Form) -> Self {
        Self {
            next: match form {
                Form::Known => Next::Length,
                Form::Indeterminate => Next::FirstChunk,
            },
            integer: Vec::new(),
            padding: 0,
        }
    }

    /// Step over all bytes of `input` in front of the next content. Gives this content without a step
    /// over it, or nothing if `input` has no more. Call [`Self::used`] after it.
    pub(crate) fn content<'a>(&mut self, input: &mut &'a [u8]) -> Result<&'a [u8], Error> {
        while let Some(&byte) = input.first() {
            match self.next {
                Next::Content { left, .. } => return Ok(&input[..left.min(input.len())]),
                Next::Padding if input.iter().any(|byte| *byte != 0) => {
                    return Err(Error::MalformedEnvelope);
                }
                Next::Padding => {
                    self.padding += input.len() as u64;
                    *input = &[];
                }
                next => {
                    self.integer.push(byte);
                    *input = &input[1..];
                    let Some((value, _)) = varint::read(&self.integer) else {
                        continue;
                    };
                    self.integer.clear();
                    let left = usize::try_from(value).map_err(|_| Error::LimitExceeded)?;
                    self.next = match (next, left) {
                        (Next::Trailers, 0) => Next::Padding,
                        // No message has trailer fields.
                        (Next::Trailers, _) => return Err(Error::MalformedEnvelope),
                        (_, 0) => Next::Trailers,
                        (Next::Length, _) => Next::Content {
                            left,
                            form: Form::Known,
                        },
                        _ => Next::Content {
                            left,
                            form: Form::Indeterminate,
                        },
                    };
                }
            }
        }
        Ok(&[])
    }

    /// The caller used this many bytes of the content that [`Self::content`] gave last.
    pub(crate) fn used(&mut self, count: usize) {
        if let Next::Content { left, form } = &mut self.next {
            *left -= count;
            if *left == 0 {
                self.next = match form {
                    Form::Known => Next::Trailers,
                    Form::Indeterminate => Next::Chunk,
                };
            }
        }
    }

    /// The end of the message. RFC 9292, section 3.8: it can come after the head, after the content with
    /// its end, or after the trailers.
    pub(crate) fn finish(&self) -> Result<(), Error> {
        let whole = !matches!(self.next, Next::Chunk | Next::Content { .. });
        if whole && self.integer.is_empty() {
            Ok(())
        } else {
            Err(Error::MalformedEnvelope)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use serde_json::Value;

    use super::{
        Body, END, Form, MAX_HEAD, RawResponse, read_request, read_response, write_request,
        write_response,
    };
    use crate::{Error, Limits, vectors::hex};

    const FIELDS: [(&[u8], &[u8]); 3] = [
        (
            b"user-agent",
            b"curl/7.16.3 libcurl/7.16.3 OpenSSL/0.9.7l zlib/1.2.3",
        ),
        (b"host", b"www.example.com"),
        (b"accept-language", b"en, mi"),
    ];

    fn figure(name: &str) -> Vec<u8> {
        let vectors: Value =
            serde_json::from_str(include_str!("../tests/vectors/ohttp-rfc.json")).unwrap();
        hex(&vectors["binary_http"][name])
    }

    /// Walk over `input` in parts of `size` bytes. Gives the content.
    fn walk(form: Form, input: &[u8], size: usize) -> Result<Vec<u8>, Error> {
        let (mut body, mut all) = (Body::new(form), Vec::new());
        for mut part in input.chunks(size) {
            loop {
                let content = body.content(&mut part)?;
                if content.is_empty() {
                    break;
                }
                all.extend_from_slice(content);
                part = &part[content.len()..];
                body.used(content.len());
            }
        }
        body.finish()?;
        Ok(all)
    }

    #[test]
    fn reads_the_requests_of_rfc_9292() {
        for (name, form) in [
            ("figure_8_known_length_request", Form::Known),
            ("figure_9_indeterminate_length_request", Form::Indeterminate),
        ] {
            let message = figure(name);
            let (request, rest) = read_request(&message, true, Limits::default()).unwrap();
            assert_eq!(
                (request.method, request.scheme),
                (&b"GET"[..], &b"https"[..])
            );
            assert_eq!(
                (request.authority, request.path),
                (&b""[..], &b"/hello.txt"[..])
            );
            assert_eq!(request.fields, FIELDS);
            assert_eq!(rest.form, form);
            assert_eq!(walk(form, &message[rest.at..], 1), Ok(Vec::new()));
        }
    }

    #[test]
    fn reads_the_response_of_rfc_9292() {
        let message = figure("figure_11_indeterminate_length_response");
        let (response, rest) = read_response(&message, true, Limits::default()).unwrap();
        // 102 has one field, and 103 has two.
        assert_eq!(response.informational.len(), 3);
        assert_eq!(
            response.informational[0],
            (&b"running"[..], &b"\"sleep 15\""[..])
        );
        assert_eq!((response.status, response.fields.len()), (200, 8));
        let text = b"Hello World! My content includes a trailing CRLF.\r\n";
        for size in 1..=message.len() {
            assert_eq!(
                walk(rest.form, &message[rest.at..], size).as_deref(),
                Ok(&text[..])
            );
        }
    }

    #[test]
    fn writes_the_indeterminate_length_form() {
        let head = write_request(b"GET", b"", b"/hello.txt", FIELDS).unwrap();
        // The figure has 10 more zeros of padding.
        let figure = figure("figure_9_indeterminate_length_request");
        assert_eq!([&head[..], &END, &[0; 10]].concat(), figure);

        let head = write_response(404, FIELDS).unwrap();
        let (response, rest) = read_response(&head, false, Limits::default()).unwrap();
        assert_eq!(
            response,
            RawResponse {
                informational: Vec::new(),
                status: 404,
                fields: FIELDS.to_vec(),
            }
        );
        assert_eq!((rest.at, rest.form), (head.len(), Form::Indeterminate));
    }

    #[test]
    fn a_cut_head_is_an_error() {
        for (name, control) in [
            ("figure_8_known_length_request", 23),
            ("figure_9_indeterminate_length_request", 23),
        ] {
            let message = figure(name);
            let (_, rest) = read_request(&message, true, Limits::default()).unwrap();
            for cut in 0..rest.at {
                for last in [false, true] {
                    let result = read_request(&message[..cut], last, Limits::default());
                    // RFC 9292, sections 3.1 and 3.8: the message can end after its control data.
                    assert_eq!(result.is_ok(), last && cut == control, "{name} {cut}");
                }
            }
        }
        let message = figure("figure_11_indeterminate_length_response");
        let (_, rest) = read_response(&message, true, Limits::default()).unwrap();
        for cut in 0..rest.at {
            assert!(read_response(&message[..cut], false, Limits::default()).is_err());
        }
    }

    #[test]
    fn refuses_other_framing_and_other_status_codes() {
        for framing in [1, 3, 4, 0x3f] {
            assert!(read_request(&[framing, 0, 0, 0, 0, 0], true, Limits::default()).is_err());
        }
        for framing in [0, 2, 4, 0x3f] {
            assert!(read_response(&[framing, 0x40, 200, 0], true, Limits::default()).is_err());
        }
        for (status, valid) in [(0, false), (99, false), (200, true), (599, true)] {
            let head = write_response(status, []).unwrap();
            assert_eq!(
                read_response(&head, false, Limits::default()).is_ok(),
                valid
            );
        }
        for status in [600, 1000, u16::MAX] {
            let head = write_response(status, []).unwrap();
            assert!(read_response(&head, false, Limits::default()).is_err());
        }
        // Only an informational response: there is no final one.
        let head = write_response(103, []).unwrap();
        assert!(read_response(&head, true, Limits::default()).is_err());
    }

    #[test]
    fn a_field_must_have_a_name() {
        // The known-length form: a section of 2 bytes, with an empty name and an empty value.
        assert_eq!(
            read_request(&[0, 0, 0, 0, 0, 2, 0, 0], true, Limits::default()).unwrap_err(),
            Error::MalformedEnvelope
        );
        // A section that ends in the middle of a field.
        assert!(read_request(&[0, 0, 0, 0, 0, 2, 1, b'a', 0], true, Limits::default()).is_err());
    }

    #[test]
    fn applies_the_limits_to_a_head() {
        let limits = Limits {
            max_header_count: 3,
            max_header_bytes: FIELDS
                .iter()
                .map(|(name, value)| name.len() + value.len())
                .sum(),
            ..Limits::default()
        };
        let head = write_request(b"GET", b"", b"/", FIELDS).unwrap();
        assert!(read_request(&head, false, limits).is_ok());
        for limits in [
            Limits {
                max_header_count: 2,
                ..limits
            },
            Limits {
                max_header_bytes: limits.max_header_bytes - 1,
                ..limits
            },
        ] {
            let result = read_request(&head, false, limits);
            assert_eq!(result.unwrap_err(), Error::LimitExceeded);
        }

        // The fields of informational responses count too.
        let interim = write_response(103, FIELDS).unwrap();
        let end = write_response(200, [FIELDS[0]]).unwrap();
        let both = [&interim[..], &end[1..]].concat();
        assert!(read_response(&both, false, Limits::default()).is_ok());
        assert_eq!(
            read_response(&both, false, limits).unwrap_err(),
            Error::LimitExceeded
        );
    }

    #[test]
    fn a_head_has_at_most_48_kib() {
        let empty = write_request(b"GET", b"", b"/", []).unwrap().len();
        let write = |size: usize| write_request(b"GET", b"", &vec![b'a'; size + 1], []);
        // A length over 16,383 has 4 bytes, not 1.
        let largest = MAX_HEAD - empty - 3;
        let head = write(largest).unwrap();
        assert_eq!(head.len(), MAX_HEAD);
        assert!(read_request(&head, false, Limits::default()).is_ok());
        assert_eq!(write(largest + 1), Err(Error::LimitExceeded));

        // The reader checks it too, also with informational responses.
        let interim = write_response(103, []).unwrap();
        let mut message = vec![3];
        while message.len() <= MAX_HEAD {
            message.extend_from_slice(&interim[1..]);
        }
        message.extend_from_slice(&write_response(200, []).unwrap()[1..]);
        assert_eq!(
            read_response(&message, false, Limits::default()).unwrap_err(),
            Error::LimitExceeded
        );
    }

    #[test]
    fn walks_over_a_body() {
        use Form::{Indeterminate, Known};
        for (form, input, content) in [
            // The message ends after the head, after the content, or after the trailers.
            (Known, &b""[..], Some(&b""[..])),
            (Known, b"\x03abc", Some(b"abc")),
            (Known, b"\x03abc\x00", Some(b"abc")),
            (Known, b"\x03abc\x00\x00\x00", Some(b"abc")),
            (Known, b"\x00\x00", Some(b"")),
            (Indeterminate, b"", Some(b"")),
            (Indeterminate, b"\x03abc\x01d\x00", Some(b"abcd")),
            (
                Indeterminate,
                b"\x03abc\x40\x01d\x00\x00\x00",
                Some(b"abcd"),
            ),
            // It ends in the content, or without the zero after it.
            (Known, b"\x03ab", None),
            (Known, b"\x40", None),
            (Indeterminate, b"\x03ab", None),
            (Indeterminate, b"\x03abc", None),
            (Indeterminate, b"\x03abc\x40", None),
            // Trailers.
            (Known, b"\x01a\x04\x01b\x01c", None),
            (Indeterminate, b"\x01a\x00\x01b\x01c\x00", None),
            // Padding that is not zero.
            (Known, b"\x01a\x00\x00\x01", None),
            (Indeterminate, b"\x01a\x00\x00\x00\x01", None),
        ] {
            for size in 1..=input.len().max(1) {
                let result = walk(form, input, size);
                assert_eq!(result.ok().as_deref(), content, "{form:?} {input:?} {size}");
            }
        }
    }
}
