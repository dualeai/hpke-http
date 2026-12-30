//! The rules of the HPKE layer, its published vectors, and a random comparison with the `hpke` crate.
//! Each check runs on both crypto libraries.
//!
//! The drafts have vectors for this KEM and for base mode. The only vector with a PSK comes from an
//! open change of the draft, so the random comparison is the stronger check of PSK mode. The
//! vector file names each source.
#![allow(clippy::unwrap_used, clippy::cast_possible_truncation)]
use serde_json::Value;

use super::*;
use crate::{
    chunk::{ChunkOpener, ChunkSealer},
    crypto::{
        Active,
        aws_lc::AwsLc,
        rust_crypto::{self, RustCrypto},
    },
    vectors::hex,
};

mod compare;

const VECTORS: &str = include_str!("../../tests/vectors/mlkem1024-p384.json");
const PSK: (&[u8], &[u8]) = (&[9; 32], b"id");

fn vectors(name: &str, count: usize) -> Vec<Value> {
    let mut file: Value = serde_json::from_str(VECTORS).unwrap();
    let list: Vec<Value> = serde_json::from_value(file[name].take()).unwrap();
    assert_eq!(list.len(), count);
    list
}

/// One 32-byte value for ML-KEM and then 48 bytes for P-384, as `ikmE` in the drafts.
fn encapsulate_with(
    key: &PublicKey<RustCrypto>,
    random: &[u8; 80],
) -> Result<(Vec<u8>, Secret<32>), Error> {
    let (pq, ec) = random.split_first_chunk::<32>().unwrap();
    finish(
        key,
        &rust_crypto::pq_encapsulate_with(&key.pq, pq)?,
        &RustCrypto::ec_private(ec.try_into().unwrap())?,
    )
}

fn schedule<B: Backend>() -> (Sealer<B>, Opener<B>) {
    let schedule = || key_schedule::<B>(&[0; 32], b"", Some(PSK)).unwrap();
    (Sealer(schedule().records), Opener(schedule().records))
}

fn published_vectors<B: Backend>() {
    for vector in vectors("hpke", 3) {
        let (key, public) = key_pair::<B>(&hex(&vector["skRm"]).try_into().unwrap()).unwrap();
        assert_eq!(public, hex(&vector["pkRm"]));
        let shared = decapsulate(&key, &hex(&vector["enc"])).unwrap();
        assert_eq!(shared[..], hex(&vector["shared_secret"]));

        let psk = (vector["mode"] == 1).then(|| (hex(&vector["psk"]), hex(&vector["psk_id"])));
        let psk = psk.as_ref().map(|(psk, id)| (&psk[..], &id[..]));
        let schedule = || key_schedule::<B>(&shared, &hex(&vector["info"]), psk).unwrap();
        let (mut sealer, mut opener) = (Sealer(schedule().records), Opener(schedule().records));
        for record in vector["encryptions"].as_array().unwrap() {
            let (clear, aad) = (hex(&record["pt"]), hex(&record["aad"]));
            let mut buffer = clear.clone();
            let tag = sealer.seal(&aad, &mut buffer).unwrap();
            assert_eq!([&buffer[..], &tag].concat(), hex(&record["ct"]));
            opener.open(&aad, &mut buffer, &tag).unwrap();
            assert_eq!(buffer, clear);
        }
        for export in vector["exports"].as_array().unwrap() {
            let mut output = vec![0; export["L"].as_u64().unwrap() as usize];
            schedule()
                .exporter
                .export(&hex(&export["exporter_context"]), &mut output)
                .unwrap();
            assert_eq!(output, hex(&export["exported_value"]));
        }
    }
    for vector in vectors("kem", 10) {
        let (key, public) = key_pair::<B>(&hex(&vector["seed"]).try_into().unwrap()).unwrap();
        assert_eq!(public, hex(&vector["encapsulation_key"]));
        assert_eq!(
            decapsulate(&key, &hex(&vector["ciphertext"])).unwrap()[..],
            hex(&vector["shared_secret"])
        );
    }
}

#[test]
fn published_vectors_on_both_libraries() {
    published_vectors::<AwsLc>();
    published_vectors::<RustCrypto>();
}

/// Only `RustCrypto` lets a test choose the random bytes. The random comparison checks the
/// encapsulation of AWS-LC.
#[test]
fn published_vectors_for_encapsulation() {
    let fields = |vector: &Value, names: [&str; 4]| names.map(|name| hex(&vector[name]));
    let hpke = vectors("hpke", 3);
    let kem = vectors("kem", 10);
    let hpke = hpke
        .iter()
        .map(|vector| fields(vector, ["pkRm", "ikmE", "enc", "shared_secret"]));
    let kem = kem.iter().map(|vector| {
        fields(
            vector,
            [
                "encapsulation_key",
                "randomness",
                "ciphertext",
                "shared_secret",
            ],
        )
    });
    for [public, random, enc, shared] in hpke.chain(kem) {
        let public = PublicKey::from_bytes(&public).unwrap();
        let result = encapsulate_with(&public, &random.try_into().unwrap()).unwrap();
        assert_eq!(result.0, enc);
        assert_eq!(result.1[..], shared);
    }
}

/// Two requests to one key share no random part: neither the ML-KEM part nor the point.
fn fresh_randomness<B: Backend>() {
    let public = PublicKey::<B>::from_bytes(&key_pair::<B>(&[3; 32]).unwrap().1).unwrap();
    let sent: Vec<_> = (0..8).map(|_| encapsulate(&public).unwrap().0).collect();
    for (index, one) in sent.iter().enumerate() {
        for other in &sent[..index] {
            assert_ne!(one[..PQ_LEN], other[..PQ_LEN]);
            assert_ne!(one[PQ_LEN..], other[PQ_LEN..]);
        }
    }
}

#[test]
fn each_request_has_fresh_randomness() {
    fresh_randomness::<AwsLc>();
    fresh_randomness::<RustCrypto>();
}

/// A bad public key stops when it is read, before any request.
fn key_import<B: Backend>() {
    let good = key_pair::<B>(&[3; 32]).unwrap().1;
    assert!(PublicKey::<B>::from_bytes(&good).is_ok());
    let bad = |name: &str, change: &dyn Fn(&mut Vec<u8>)| {
        let mut key = good.clone();
        change(&mut key);
        assert!(PublicKey::<B>::from_bytes(&key).is_err(), "{name}");
    };
    bad("first ML-KEM value is 4095", &|key| {
        key[0] = 0xff;
        key[1] |= 0x0f;
    });
    bad("last ML-KEM value is 3329", &|key| {
        key[1534] = (key[1534] & 0x0f) | 0x10;
        key[1535] = 0xd0;
    });
    bad("point not on the curve", &|key| key[1600] ^= 1);
    bad("point with the hybrid form", &|key| {
        key[PQ_LEN] = 6 | (key[1664] & 1);
    });
    bad("point at infinity", &|key| key[PQ_LEN..].fill(0));
    bad("compressed point", &|key| {
        key[PQ_LEN] = 2 | (key[1664] & 1);
        key.truncate(PQ_LEN + 49);
    });
    bad("one byte less", &|key| key.truncate(1664));
    bad("one byte more", &|key| key.push(0));
}

#[test]
fn a_bad_public_key_stops_at_import() {
    key_import::<AwsLc>();
    key_import::<RustCrypto>();
}

/// After a wrong tag the buffer holds only zeros, and the object refuses all other work.
fn wrong_tag<B: Backend>() {
    let (mut sealer, mut opener) = schedule::<B>();
    let mut record = [7; 64];
    let tag = sealer.seal(b"a", &mut record).unwrap();
    let (mut buffer, mut bad) = (record, tag);
    bad[15] ^= 1;
    assert_eq!(
        opener.open(b"a", &mut buffer, &bad),
        Err(Error::CryptoFailure)
    );
    assert_eq!(buffer, [0; 64]);
    assert_eq!(
        opener.open(b"a", &mut record, &tag),
        Err(Error::CryptoFailure)
    );
    assert_eq!(record, [0; 64]);

    // The next good record does not open either.
    let (mut sealer, mut opener) = schedule::<B>();
    let mut first = [1; 8];
    sealer.seal(b"", &mut first).unwrap();
    let mut second = [2; 8];
    let tag = sealer.seal(b"", &mut second).unwrap();
    opener.open(b"", &mut first, &[0; 16]).unwrap_err();
    assert_eq!(
        opener.open(b"", &mut second, &tag),
        Err(Error::CryptoFailure)
    );
}

#[test]
fn a_wrong_tag_clears_the_buffer_and_ends_the_reader() {
    wrong_tag::<AwsLc>();
    wrong_tag::<RustCrypto>();
}

/// The numbers of PROTOCOL.md, and the error that a caller gets.
#[test]
fn limits_have_fixed_numbers_and_their_own_error() {
    assert_eq!(
        (MAX_RECORDS, MAX_BYTES),
        (4_294_967_296, 64 * 1024 * 1024 * 1024)
    );
    let (mut sealer, mut opener) = schedule::<Active>();
    (sealer.0.next, opener.0.next) = (MAX_RECORDS, MAX_RECORDS);
    let chunk = ChunkSealer::new(sealer).seal(b"a", false, &mut Vec::new());
    assert_eq!(chunk, Err(Error::LimitExceeded));
    let chunk = ChunkOpener::new(opener).open(vec![0; 17], false);
    assert_eq!(chunk, Err(Error::LimitExceeded));
}

/// A socket must end before its key does.
#[test]
fn a_key_near_its_limit_says_so() {
    for (records, bytes, near) in [
        (0, 0, false),
        (MAX_RECORDS / 8 * 7 - 1, MAX_BYTES / 8 * 7 - 1, false),
        (MAX_RECORDS / 8 * 7, 0, true),
        (0, MAX_BYTES / 8 * 7, true),
    ] {
        let (mut sealer, mut opener) = schedule::<Active>();
        for keys in [&mut sealer.0, &mut opener.0] {
            (keys.next, keys.bytes) = (records, bytes);
        }
        assert_eq!(ChunkSealer::new(sealer).near_limit(), near);
        assert_eq!(ChunkOpener::new(opener).near_limit(), near);
    }
}

fn limits<B: Backend>() {
    // The last record passes. The next one ends the object.
    let (mut sealer, mut opener) = schedule::<B>();
    (sealer.0.next, opener.0.next) = (MAX_RECORDS - 1, MAX_RECORDS - 1);
    let tag = sealer.seal(b"", &mut []).unwrap();
    opener.open(b"", &mut [], &tag).unwrap();
    assert_eq!(sealer.seal(b"", &mut []), Err(Error::LimitExceeded));
    assert_eq!(opener.open(b"", &mut [], &tag), Err(Error::LimitExceeded));
    assert_eq!(sealer.seal(b"", &mut []), Err(Error::CryptoFailure));
    assert_eq!(opener.open(b"", &mut [], &tag), Err(Error::CryptoFailure));

    // The same for bytes: 16 bytes are left.
    let (mut sealer, mut opener) = schedule::<B>();
    (sealer.0.bytes, opener.0.bytes) = (MAX_BYTES - 16, MAX_BYTES - 16);
    let mut buffer = [1; 16];
    let tag = sealer.seal(b"", &mut buffer).unwrap();
    opener.open(b"", &mut buffer, &tag).unwrap();
    assert_eq!(buffer, [1; 16]);
    assert_eq!(sealer.seal(b"", &mut [0]), Err(Error::LimitExceeded));
    assert_eq!(opener.open(b"", &mut [0], &tag), Err(Error::LimitExceeded));
}

#[test]
fn one_key_has_a_limit_for_records_and_bytes() {
    limits::<AwsLc>();
    limits::<RustCrypto>();
}

/// The last eight bytes of the nonce hold the record number, and the number rises by one.
#[test]
fn each_record_has_its_own_nonce() {
    let mut records = Records::<AwsLc>::new(&[0; 32], Zeroizing::new([0xa5; 12])).unwrap();
    for number in [0, 1, 255, 256, 257, 65_536, MAX_RECORDS - 1] {
        records.next = number;
        let nonce = records.step(0, |_, nonce| Ok(nonce)).unwrap();
        assert_eq!(nonce[..4], [0xa5; 4]);
        let value = u64::from_be_bytes(nonce[4..].try_into().unwrap());
        assert_eq!(value ^ 0xa5a5_a5a5_a5a5_a5a5, number);
        assert_eq!(records.next, number + 1);
    }
}

#[test]
fn a_psk_needs_32_bytes_and_an_id() {
    let accepted = |psk: usize, id: usize| {
        key_schedule::<Active>(&[0; 32], b"", Some((&vec![1; psk], &vec![1; id]))).is_ok()
    };
    assert!(accepted(32, 1) && accepted(64, 255));
    assert!(!accepted(31, 1) && !accepted(0, 1) && !accepted(32, 0) && !accepted(0, 0));
}
