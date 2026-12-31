//! Reads the vector files.
#![allow(clippy::unwrap_used)]
use serde_json::Value;

/// The bytes of a hexadecimal text.
pub(crate) fn hex(value: &Value) -> Vec<u8> {
    let text = value.as_str().unwrap();
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}
