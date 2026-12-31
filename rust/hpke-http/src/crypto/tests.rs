//! The Wycheproof cases on both libraries. Each library must give the published result.
#![allow(clippy::unwrap_used)]
use wycheproof::{TestResult, aead, ecdh, ecdsa, hkdf, mldsa_verify, mlkem};

use super::{aws_lc::AwsLc, rust_crypto::RustCrypto, *};

thread_local! {
    static NO_ENTROPY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The random source of `random`, which a test can stop.
pub(super) fn fill(output: &mut [u8]) -> Result<(), getrandom::Error> {
    if NO_ENTROPY.get() {
        return Err(getrandom::Error::UNSUPPORTED);
    }
    getrandom::fill(output)
}

/// Run one operation while the random source fails.
pub(crate) fn without_entropy<T>(operation: impl FnOnce() -> T) -> T {
    NO_ENTROPY.set(true);
    let result = operation();
    NO_ENTROPY.set(false);
    result
}

/// Counts the cases that reached the library, so that a filter cannot remove all of them.
fn both(run: fn() -> [usize; 2], other: fn() -> [usize; 2], expected: [usize; 2]) {
    assert_eq!(run(), expected, "AWS-LC");
    assert_eq!(other(), expected, "RustCrypto");
}

fn ml_kem_decapsulation<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = mlkem::TestSet::load(mlkem::TestName::MlKem1024).unwrap();
    for test in set.test_groups.into_iter().flat_map(|group| group.tests) {
        let (seed, ciphertext) = (test.seed.unwrap(), test.ct.unwrap());
        let (Ok(seed), Ok(ciphertext)) = (seed[..].try_into(), ciphertext[..].try_into()) else {
            assert_eq!(test.result, TestResult::Invalid);
            continue;
        };
        let (key, public) = B::pq_private(seed).unwrap();
        assert_eq!(public[..], test.encaps_key.unwrap()[..]);
        let shared = B::pq_decapsulate(&key, ciphertext).unwrap();
        let same = shared[..] == test.shared_secret.unwrap()[..];
        assert_eq!(same, test.result == TestResult::Valid, "{}", test.tc_id);
        count[usize::from(same)] += 1;
    }
    count
}

fn ml_kem_public_key<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = mlkem::TestSet::load(mlkem::TestName::MlKem1024Encaps).unwrap();
    for test in set.test_groups.into_iter().flat_map(|group| group.tests) {
        let key = test.encaps_key.unwrap();
        let Ok(key) = key[..].try_into() else {
            assert_eq!(test.result, TestResult::Invalid);
            continue;
        };
        let accepted = B::pq_public(key).is_ok();
        assert_eq!(accepted, test.result == TestResult::Valid, "{}", test.tc_id);
        count[usize::from(accepted)] += 1;
    }
    count
}

fn p384_agreement<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = ecdh::TestSet::load(ecdh::TestName::EcdhSecp384r1Ecpoint).unwrap();
    for test in set.test_groups.into_iter().flat_map(|group| group.tests) {
        // The type excludes each form with another length.
        let Ok(point) = <&[u8; POINT_LEN]>::try_from(&test.public_key[..]) else {
            continue;
        };
        let private = &test.private_key[test.private_key.len().saturating_sub(48)..];
        let mut scalar = [0; 48];
        scalar[48 - private.len()..].copy_from_slice(private);
        let key = B::ec_private(&scalar).unwrap().0;
        let shared = B::ec_public(point).and_then(|point| B::ec_agree(&key, &point));
        let same = shared.is_ok_and(|shared| shared[..] == test.shared_secret[..]);
        assert_eq!(same, test.result == TestResult::Valid, "{}", test.tc_id);
        count[usize::from(same)] += 1;
    }
    count
}

fn aes_256_gcm<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = aead::TestSet::load(aead::TestName::AesGcm).unwrap();
    let groups = set
        .test_groups
        .into_iter()
        .filter(|group| (group.key_size, group.nonce_size, group.tag_size) == (256, 96, 128));
    for test in groups.flat_map(|group| group.tests) {
        let key = B::aead_key(test.key[..].try_into().unwrap()).unwrap();
        let nonce = test.nonce[..].try_into().unwrap();
        let tag = test.tag[..].try_into().unwrap();
        let mut buffer = test.ct.to_vec();
        let accepted = B::open(&key, nonce, &test.aad, &mut buffer, tag).is_ok();
        assert_eq!(accepted, test.result == TestResult::Valid, "{}", test.tc_id);
        if accepted {
            assert_eq!(buffer, test.pt[..]);
            assert_eq!(B::seal(&key, nonce, &test.aad, &mut buffer).unwrap(), *tag);
            assert_eq!(buffer, test.ct[..]);
        }
        count[usize::from(accepted)] += 1;
    }
    count
}

fn hkdf_sha384<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = hkdf::TestSet::load(hkdf::TestName::HkdfSha384).unwrap();
    for test in set.test_groups.into_iter().flat_map(|group| group.tests) {
        // Two parts, as the HPKE layer gives them.
        let (first, second) = test.ikm.split_at(test.ikm.len() / 2);
        let prk = B::hkdf_extract(&test.salt, &[first, second]).unwrap();
        let mut output = vec![0; test.size];
        let accepted = B::hkdf_expand(&prk, &[&test.info], &mut output).is_ok();
        assert_eq!(accepted, test.result == TestResult::Valid, "{}", test.tc_id);
        if accepted {
            assert_eq!(output, test.okm[..]);
        }
        count[usize::from(accepted)] += 1;
    }
    count
}

fn ml_dsa_87<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = mldsa_verify::TestSet::load(mldsa_verify::TestName::MlDsa87Verify).unwrap();
    for group in set.test_groups {
        let Ok(key) = group.pubkey[..].try_into() else {
            assert!(
                group
                    .tests
                    .iter()
                    .all(|test| test.result == TestResult::Invalid)
            );
            continue;
        };
        for test in group.tests {
            let Ok(signature) = test.sig[..].try_into() else {
                assert_eq!(test.result, TestResult::Invalid);
                continue;
            };
            let context = test.ctx.as_deref().map_or(&[][..], Vec::as_slice);
            let accepted = B::verify_ml_dsa(key, &test.msg, context, signature);
            assert_eq!(accepted, test.result == TestResult::Valid, "{}", test.tc_id);
            count[usize::from(accepted)] += 1;
        }
    }
    count
}

fn ecdsa_p384<B: Backend>() -> [usize; 2] {
    let mut count = [0; 2];
    let set = ecdsa::TestSet::load(ecdsa::TestName::EcdsaSecp384r1Sha384).unwrap();
    for group in set.test_groups {
        let key = group.key.key[..].try_into().unwrap();
        for test in group.tests {
            let accepted = B::verify_ecdsa(key, &test.msg, &test.sig);
            assert_eq!(accepted, test.result == TestResult::Valid, "{}", test.tc_id);
            count[usize::from(accepted)] += 1;
        }
    }
    count
}

#[test]
fn a_failed_random_source_gives_no_key() {
    let public = RustCrypto::pq_private(&[1; 64]).unwrap().1;
    let public = RustCrypto::pq_public(&public).unwrap();
    without_entropy(|| {
        assert_eq!(random::<32>().err(), Some(Error::EntropyUnavailable));
        assert_eq!(
            RustCrypto::pq_encapsulate(&public).err(),
            Some(Error::EntropyUnavailable)
        );
        assert_eq!(
            RustCrypto::ec_generate().err(),
            Some(Error::EntropyUnavailable)
        );
        assert_eq!(
            crate::generate_key_pair(7).err(),
            Some(Error::EntropyUnavailable)
        );
        assert_eq!(
            crate::signing::generate_root_key_pair().err(),
            Some(Error::EntropyUnavailable)
        );
    });
}

/// `sha256` takes its input in parts. Wycheproof has no cases for a plain hash, so this is the one-block
/// example of NIST, "abc": <https://csrc.nist.gov/projects/cryptographic-standards-and-guidelines/example-values>.
#[test]
fn sha256_hashes_each_part_on_both_libraries() {
    const ABC: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];
    for parts in [&[&b"a"[..], b"bc"][..], &[b"", b"ab", b"c"]] {
        assert_eq!(AwsLc::sha256(parts), ABC);
        assert_eq!(RustCrypto::sha256(parts), ABC);
    }
}

#[test]
fn wycheproof_ml_kem_1024() {
    both(
        ml_kem_decapsulation::<AwsLc>,
        ml_kem_decapsulation::<RustCrypto>,
        [0, 162],
    );
    both(
        ml_kem_public_key::<AwsLc>,
        ml_kem_public_key::<RustCrypto>,
        [116, 133],
    );
}

#[test]
fn wycheproof_p384_agreement() {
    both(
        p384_agreement::<AwsLc>,
        p384_agreement::<RustCrypto>,
        [16, 771],
    );
}

#[test]
fn wycheproof_aes_256_gcm() {
    both(aes_256_gcm::<AwsLc>, aes_256_gcm::<RustCrypto>, [27, 39]);
}

#[test]
fn wycheproof_hkdf_sha384() {
    both(hkdf_sha384::<AwsLc>, hkdf_sha384::<RustCrypto>, [3, 80]);
}

#[test]
fn wycheproof_signatures() {
    both(ml_dsa_87::<AwsLc>, ml_dsa_87::<RustCrypto>, [163, 71]);
    both(ecdsa_p384::<AwsLc>, ecdsa_p384::<RustCrypto>, [310, 194]);
}
