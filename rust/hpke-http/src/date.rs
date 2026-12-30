//! The clock, and the `date` field of a request (PROTOCOL.md, "The HTTP message inside"). The crate `httpdate`
//! reads and writes it.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::Error;

/// The first second of the year 10000: an HTTP date has a year of four digits.
const END: u64 = 253_402_300_800;

pub(crate) fn unix_time_seconds() -> Result<u64, Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::ClockUnavailable)
        .map(|duration| duration.as_secs())
}

/// The IMF-fixdate form of a Unix time.
pub(crate) fn write(unix_s: u64) -> Result<String, Error> {
    if unix_s >= END {
        return Err(Error::ClockUnavailable);
    }
    Ok(httpdate::fmt_http_date(
        UNIX_EPOCH + Duration::from_secs(unix_s),
    ))
}

/// Read one of the three forms of RFC 9110, section 5.6.7. Gives `None` for each other text, and
/// for a date that does not exist or that has the name of another day.
pub(crate) fn read(value: &[u8]) -> Option<u64> {
    let time = httpdate::parse_http_date(std::str::from_utf8(value).ok()?).ok()?;
    Some(time.duration_since(UNIX_EPOCH).ok()?.as_secs())
}

#[cfg(test)]
mod tests {
    use super::{END, read, write};
    use crate::Error;

    #[test]
    fn reads_the_three_forms_and_writes_the_first() {
        // RFC 9110, section 5.6.7.
        let text = "Sun, 06 Nov 1994 08:49:37 GMT";
        for form in [
            text,
            "Sunday, 06-Nov-94 08:49:37 GMT",
            "Sun Nov  6 08:49:37 1994",
        ] {
            assert_eq!(read(form.as_bytes()), Some(784_111_777), "{form}");
        }
        assert_eq!(write(784_111_777).as_deref(), Ok(text));
        assert_eq!(write(0).as_deref(), Ok("Thu, 01 Jan 1970 00:00:00 GMT"));
        assert_eq!(
            write(END - 1).as_deref(),
            Ok("Fri, 31 Dec 9999 23:59:59 GMT")
        );
        for unix_s in [END, u64::MAX] {
            assert_eq!(write(unix_s), Err(Error::ClockUnavailable));
        }
    }

    #[test]
    fn refuses_what_is_not_a_date() {
        for text in [
            "",
            "yesterday",
            "784111777",
            "Sun, 6 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 06 Nov 1994 08:49:37 +0000",
            "sun, 06 nov 1994 08:49:37 gmt",
            "Mon, 06 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 1994 24:00:00 GMT",
            "Sun, 06 Nov 1994 08:60:00 GMT",
            "Sun, 06 Nov 1994 08:49:60 GMT",
            "Sun, 00 Nov 1994 08:49:37 GMT",
            "Tue, 30 Feb 2027 08:00:00 GMT",
            "Wed, 31 Dec 1969 23:59:59 GMT",
            "Sun, 06 Nov 1994 08:49:3\u{663} GMT",
        ] {
            assert_eq!(read(text.as_bytes()), None, "{text}");
        }
        assert_eq!(read(&[0xff; 29]), None);
    }
}
