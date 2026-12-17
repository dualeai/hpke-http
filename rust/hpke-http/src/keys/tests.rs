//! Key files, root signatures and key records. The frozen files come from independent code.
#![allow(clippy::unwrap_used)]
use serde_json::Value;

use super::*;
use crate::{
    Client, Limits, Method, Request, RequestHead, Server,
    crypto::{PQ_SIGNATURE_LEN, aws_lc::AwsLc, rust_crypto::RustCrypto},
    signature::MIN_SIGNATURE_LEN,
    signing,
};

const KEYS: &str = include_str!("../../tests/vectors/key-discovery-v3.json");
const RFC_10073: &str = include_str!("../../tests/vectors/mldsa87-ecdsa-p384.json");
const END: u64 = 10_000_000_000;
const PSK: &[u8] = b"a 32-byte minimum key record credential";

fn file(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

fn text<'a>(file: &'a Value, name: &str) -> &'a str {
    file[name].as_str().unwrap()
}

fn hex(file: &Value, name: &str) -> Vec<u8> {
    crate::corpus_tests::hex(&file[name])
}

fn roots(keys: &Value) -> TrustedRoots {
    TrustedRoots::new(&[text(keys, "root_public_key_pem")]).unwrap()
}

fn verify_on_both(root: &RootPublic, message: &[u8], context: &[u8], signature: &[u8]) -> bool {
    let result = root.verify::<AwsLc>(message, context, signature);
    assert_eq!(
        result,
        root.verify::<RustCrypto>(message, context, signature)
    );
    result
}

/// The official key, message and signatures of RFC 10073.
#[test]
fn root_signature_official_vectors_and_changes() {
    let file = file(RFC_10073);
    let [public, private, message, context, plain, with_context] = [
        "public_key",
        "private_key",
        "message",
        "context",
        "signature",
        "signature_with_context",
    ]
    .map(|name| hex(&file, name));
    let root = RootPublic::from_bytes::<AwsLc>(&public).unwrap();
    assert!(verify_on_both(&root, &message, b"", &plain));
    assert!(verify_on_both(&root, &message, &context, &with_context));

    // A signature for one use is not valid for another use.
    assert!(!verify_on_both(&root, &message, &context, &plain));
    assert!(!verify_on_both(&root, &message, b"", &with_context));
    assert!(!verify_on_both(&root, b"other", b"", &plain));
    assert!(!verify_on_both(&root, &message, &[0; 256], &plain));

    // Each part counts: one valid part with the other part of another valid signature.
    let private = pem::encode(
        KeyFileKind::RootPrivate,
        &[
            &b"\x30\x71\x02\x01\x00\x30\x0a\x06\x08\x2b\x06\x01\x05\x05\x07\x06\x31\x04\x60"[..],
            &private,
        ]
        .concat(),
    );
    let other = signing::sign_bytes(&private, b"other", b"").unwrap();
    assert!(verify_on_both(&root, b"other", b"", &other));
    for (pq, ec) in [(&plain, &other), (&other, &plain)] {
        let mixed = [&pq[..PQ_SIGNATURE_LEN], &ec[PQ_SIGNATURE_LEN..]].concat();
        assert!(!verify_on_both(&root, &message, b"", &mixed));
        assert!(!verify_on_both(&root, b"other", b"", &mixed));
    }

    for length in [0, PQ_SIGNATURE_LEN, MIN_SIGNATURE_LEN, plain.len() - 1] {
        assert!(!verify_on_both(&root, &message, b"", &plain[..length]));
    }
    assert!(!verify_on_both(
        &root,
        &message,
        b"",
        &[&plain[..], &[0]].concat()
    ));
}

#[test]
fn root_public_key_has_one_form() {
    let good = hex(&file(RFC_10073), "public_key");
    let refused = |key: &[u8]| {
        assert!(RootPublic::from_bytes::<AwsLc>(key).is_err());
        assert!(RootPublic::from_bytes::<RustCrypto>(key).is_err());
    };
    let point = crate::crypto::PQ_VERIFY_KEY_LEN;
    refused(&good[..good.len() - 1]);
    refused(&[&good[..], &[0]].concat());
    let mut hybrid = good.clone();
    hybrid[point] = 6 | (hybrid[good.len() - 1] & 1);
    refused(&hybrid);
    let mut not_on_curve = good.clone();
    not_on_curve[point + 60] ^= 1;
    refused(&not_on_curve);
}

#[test]
fn frozen_record_gives_the_frozen_key() {
    let keys = file(KEYS);
    for (record, use_for_s) in [("record", 60), ("long_record", 257)] {
        let key =
            ServerKey::from_record_at(&hex(&keys, record), &roots(&keys), END - 1000).unwrap();
        assert_eq!(key.key_id(), hex(&keys, "key_id"));
        assert_eq!(key.expires_at(), Some(END));
        assert_eq!(key.use_for_s(), Some(use_for_s));
    }
    let pinned = ServerKey::pinned(text(&keys, "server_public_key_pem")).unwrap();
    assert_eq!(pinned.key_id(), hex(&keys, "key_id"));
    assert_eq!((pinned.expires_at(), pinned.use_for_s()), (None, None));
}

/// The date and the use time end a key, whichever comes first.
#[test]
fn key_time_ends_at_the_first_limit() {
    let keys = file(KEYS);
    let record = hex(&keys, "record");
    let at = |now| ServerKey::from_record_at(&record, &roots(&keys), now);
    assert!(at(END - 1).is_ok());
    for now in [END, END + 1, u64::MAX] {
        assert_eq!(at(now).err(), Some(Error::ExpiredKey));
    }
    let request = Request {
        method: Method::Get,
        authority: b"api.example.test".to_vec(),
        path: b"/".to_vec(),
        headers: Vec::new(),
        body: Vec::new(),
    };
    let head = RequestHead {
        method: Method::Get,
        authority: b"api.example.test".to_vec(),
        path: b"/".to_vec(),
        headers: Vec::new(),
    };
    for (now, end) in [(END - 1000, END - 939), (END - 10, END), (END - 60, END)] {
        let client = Client::new(
            at(now).unwrap(),
            PSK.to_vec(),
            b"id".to_vec(),
            Limits::default(),
        )
        .unwrap();
        assert!(client.protect_at(&request, end - 1).is_ok());
        assert!(client.begin_stream_at(&head, end - 1).is_ok());
        assert_eq!(
            client.protect_at(&request, end).err(),
            Some(Error::ExpiredKey)
        );
        assert_eq!(
            client.begin_stream_at(&head, end).err(),
            Some(Error::ExpiredKey)
        );
    }
}

#[test]
fn only_a_listed_root_gives_trust() {
    let keys = file(KEYS);
    let record = hex(&keys, "record");
    let good = text(&keys, "root_public_key_pem").to_owned();
    let other = signing::generate_root_key_pair().unwrap().into_parts().1;
    let check = |roots: &[&str]| {
        ServerKey::from_record_at(&record, &TrustedRoots::new(roots).unwrap(), END - 9)
            .map(|key| key.key_id)
    };
    assert!(check(&[&other, &good]).is_ok());
    assert!(check(&[&format!("{other}{good}")]).is_ok());
    assert_eq!(check(&[&other]).err(), Some(Error::UntrustedKey));

    // No empty list, and no other file in place of a root.
    assert_eq!(
        TrustedRoots::new::<&str>(&[]).err(),
        Some(Error::InvalidConfiguration)
    );
    for text in [
        "",
        "not a key",
        text(&keys, "root_private_key_pem"),
        text(&keys, "server_public_key_pem"),
        text(&keys, "key_record_pem"),
        &good[..good.len() - 30],
        &format!("{good}{}", text(&keys, "server_public_key_pem")),
    ] {
        assert_eq!(
            TrustedRoots::new(&[&good, text]).err(),
            Some(Error::InvalidConfiguration)
        );
    }
}

#[test]
fn every_changed_byte_and_wrong_length_is_refused() {
    let keys = file(KEYS);
    let record = hex(&keys, "record");
    let roots = roots(&keys);
    let check = |record: &[u8]| ServerKey::from_record_at(record, &roots, END - 9).err();
    assert_eq!(check(&record), None);
    for length in 0..record.len() {
        assert_eq!(
            check(&record[..length]),
            Some(Error::MalformedEnvelope),
            "{length}"
        );
    }
    for extra in [1, 300] {
        let long = [&record[..], &vec![0; extra]].concat();
        assert_eq!(check(&long), Some(Error::MalformedEnvelope));
    }
    let signature = FIXED_LEN + usize::from(record[7]) + PUBLIC_KEY_LEN + LIFE_LEN;
    let der = signature + PQ_SIGNATURE_LEN;
    // The first 30 bytes, each byte of the ECDSA part, and one byte in 89 of the rest.
    for at in (0..record.len()).filter(|at| *at < 30 || at % 89 == 0 || at + 130 > record.len()) {
        let mut changed = record.clone();
        changed[at] ^= 1;
        let error = check(&changed);
        assert!(error.is_some(), "{at}");
        if (der..der + 2).contains(&at) {
            assert_eq!(error, Some(Error::MalformedEnvelope), "{at}");
        } else if at >= FIXED_LEN {
            // The signature comes first, also for a key that is not on the curve.
            assert_eq!(error, Some(Error::UntrustedKey), "{at}");
            let late = ServerKey::from_record_at(&changed, &roots, END);
            assert_eq!(late.err(), Some(Error::UntrustedKey), "{at}");
        }
    }
    let late = ServerKey::from_record_at(&record, &roots, END);
    assert_eq!(late.err(), Some(Error::ExpiredKey));
}

#[test]
fn a_root_signature_has_the_size_that_it_names() {
    let accepted = |size: usize, named: u8| {
        has_exact_size(
            &[
                &[0; PQ_SIGNATURE_LEN][..],
                &[0x30, named],
                &vec![0; size - 2],
            ]
            .concat(),
        )
    };
    assert!(accepted(8, 6) && accepted(104, 102));
    assert!(!accepted(7, 5) && !accepted(105, 103) && !accepted(103, 102) && !accepted(103, 100));
}

/// A changed byte breaks the signature, which hides a missing field check. So the real root signs
/// these bad fields.
#[test]
fn a_root_signature_does_not_replace_the_field_checks() {
    let keys = file(KEYS);
    let record = hex(&keys, "record");
    let id_len = usize::from(record[7]);
    let fields = record[..FIXED_LEN + id_len + PUBLIC_KEY_LEN + LIFE_LEN].to_vec();
    let sign = |fields: &[u8], context: &[u8]| {
        let signature =
            signing::sign_bytes(text(&keys, "root_private_key_pem"), fields, context).unwrap();
        let record = [fields, &signature].concat();
        ServerKey::from_record_at(&record, &roots(&keys), END - 9).map(|key| key.key_id)
    };
    let changed = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut fields = fields.clone();
        change(&mut fields);
        sign(&fields, RECORD_CONTEXT).err()
    };
    assert_eq!(changed(&|_| ()), None);
    assert_eq!(
        sign(&fields, b"").err(),
        Some(Error::UntrustedKey),
        "a signature for another use"
    );
    assert_eq!(
        changed(&|fields| fields[4] = 2),
        Some(Error::UnsupportedKeyRecord)
    );
    assert_eq!(
        changed(&|fields| fields[6] = 0x42),
        Some(Error::UnsupportedKeyRecord)
    );
    assert_eq!(
        changed(&|fields| fields[0] = b'X'),
        Some(Error::MalformedEnvelope)
    );
    assert_eq!(
        changed(&|fields| {
            let end = fields.len();
            fields[end - 4..].fill(0);
        }),
        Some(Error::MalformedEnvelope),
        "use_for_s is zero"
    );
    assert_eq!(
        changed(&|fields| {
            fields.drain(FIXED_LEN..FIXED_LEN + id_len);
            fields[7] = 0;
        }),
        Some(Error::MalformedEnvelope),
        "no key ID"
    );
    assert_eq!(
        changed(&|fields| fields[FIXED_LEN + id_len + 1600] ^= 1),
        Some(Error::MalformedEnvelope),
        "a point that is not on the curve"
    );
}

#[test]
fn frozen_files_make_a_server() {
    let keys = file(KEYS);
    let private = text(&keys, "server_private_key_pem");
    let record = text(&keys, "key_record_pem");
    let public = text(&keys, "server_public_key_pem");
    let new = |private: &str, public: &str| Server::new(private, public, Limits::default());

    assert_eq!(
        new(private, record).unwrap().key_record(),
        Some(&hex(&keys, "record")[..])
    );
    assert_eq!(new(private, public).unwrap().key_record(), None);
    // One line, as in an environment file.
    assert!(new(&private.replace('\n', " "), &record.replace('\n', " ")).is_ok());

    let (other_private, other_public) = generate_key_pair(&hex(&keys, "key_id"))
        .unwrap()
        .into_parts();
    let mut longer = pem::decode_one(public).unwrap().bytes.to_vec();
    longer.push(0);
    let longer = pem::encode(KeyFileKind::ServerPublic, &longer);
    assert_eq!(
        ServerKey::pinned(&longer).err(),
        Some(Error::InvalidConfiguration)
    );
    let raw_seed = pem::encode(KeyFileKind::ServerPrivate, &[0; 32]);
    let other_kem = pem::encode(KeyFileKind::ServerPrivate, &[0; 34]);
    for (name, private, public) in [
        ("another private key", other_private.as_str(), record),
        ("another public key", private, &other_public),
        ("one byte after the public key", private, &longer),
        ("the files in the wrong order", public, private),
        ("two private keys", private, private),
        (
            "a root in place of a record",
            private,
            text(&keys, "root_public_key_pem"),
        ),
        (
            "a root private key",
            text(&keys, "root_private_key_pem"),
            record,
        ),
        ("a seed without its KEM ID", &raw_seed, public),
        ("another KEM ID", &other_kem, public),
        ("no file", "", ""),
    ] {
        assert_eq!(
            new(private, public).err(),
            Some(Error::InvalidConfiguration),
            "{name}"
        );
    }
}

#[test]
fn signed_keys_work_from_start_to_end() {
    let (root_private, root_public) = signing::generate_root_key_pair().unwrap().into_parts();
    let (private, public) = generate_key_pair(b"api-2026").unwrap().into_parts();
    let record = signing::sign_key_record(&root_private, &public, END, 3600).unwrap();
    let server = Server::new(&private, &record, Limits::default()).unwrap();
    let roots = TrustedRoots::new(&[&root_public]).unwrap();
    let key = ServerKey::from_record_at(server.key_record().unwrap(), &roots, END - 9).unwrap();
    assert_eq!((key.expires_at(), key.use_for_s()), (Some(END), Some(3600)));
    let client = Client::new(key, PSK.to_vec(), b"id".to_vec(), Limits::default()).unwrap();
    let request = Request {
        method: Method::Post,
        authority: b"api.example.test".to_vec(),
        path: b"/items".to_vec(),
        headers: Vec::new(),
        body: b"body".to_vec(),
    };
    let envelope = client.protect_at(&request, END - 9).unwrap().into_parts().0;
    let parsed = server.preparse(&envelope).unwrap();
    let authenticated = server.authenticate_at(parsed.token, PSK, END - 9).unwrap();
    let opened = authenticated
        .token
        .admit_at(authenticated.replay.decision(true), END - 9)
        .unwrap();
    assert_eq!(opened.request, request);

    // Wrong files and values for the signer.
    for (root, server, use_for_s) in [
        (root_private.as_str(), public.as_str(), 0),
        (&root_public, &public, 1),
        (&private, &public, 1),
        (&root_private, &private, 1),
        (&root_private, &record, 1),
        (&root_private, &root_public, 1),
    ] {
        assert_eq!(
            signing::sign_key_record(root, server, END, use_for_s).err(),
            Some(Error::InvalidConfiguration)
        );
    }
}

/// The public key file comes from the private key file and the key ID alone.
#[test]
fn public_key_from_private_gives_the_frozen_file() {
    let keys = file(KEYS);
    let private = text(&keys, "server_private_key_pem");
    let key_id = hex(&keys, "key_id");
    assert_eq!(
        public_key_from_private(private, &key_id).unwrap(),
        text(&keys, "server_public_key_pem")
    );
    // One file case: the label rule has its own test, and other tests give other files to `load_private`.
    for (name, private, key_id) in [
        ("an empty ID", private, &[][..]),
        // 257 also finds a length that wraps: as one byte, 256 is 0 and 257 is 1.
        ("an ID of 257 bytes", private, &[7; 257]),
        ("a key record", text(&keys, "key_record_pem"), &key_id),
    ] {
        assert_eq!(
            public_key_from_private(private, key_id).err(),
            Some(Error::InvalidConfiguration),
            "{name}"
        );
    }
}

#[test]
fn a_key_id_has_one_to_255_bytes() {
    let (root_private, root_public) = signing::generate_root_key_pair().unwrap().into_parts();
    let roots = TrustedRoots::new(&[&root_public]).unwrap();
    for key_id in [&b"k"[..], &[0xff; 255]] {
        let (private, public) = generate_key_pair(key_id).unwrap().into_parts();
        let file = signing::sign_key_record(&root_private, &public, END, 3600).unwrap();
        let server = Server::new(&private, &file, Limits::default()).unwrap();
        let record = server.key_record().unwrap();
        let key = ServerKey::from_record_at(record, &roots, END - 9).unwrap();
        assert_eq!(key.key_id(), key_id);
        assert!(record.len() <= MAX_KEY_RECORD_LEN);
    }
}

/// A root private key has one form with a fixed size.
#[test]
fn root_private_key_has_one_form() {
    let keys = file(KEYS);
    let text = text(&keys, "root_private_key_pem");
    let good = pem::decode_one(text).unwrap().bytes;
    assert_eq!(good.len(), 115);
    let read = |bytes: &[u8]| {
        signing::sign_bytes(
            &pem::encode(KeyFileKind::RootPrivate, bytes),
            b"message",
            b"",
        )
        .is_ok()
    };
    assert!(read(&good));
    for at in [0, 18, 51, 57, 106, 114] {
        let mut changed = good.to_vec();
        changed[at] ^= 1;
        assert!(!read(&changed), "{at}");
    }
    assert!(!read(&good[..114]));
    assert!(!read(&[&good[..], &[0]].concat()));
}

/// The label counts, also when the bytes are correct.
#[test]
fn a_good_key_with_another_label_is_refused() {
    let keys = file(KEYS);
    let relabel = |name: &str, label| {
        let bytes = pem::decode_one(text(&keys, name)).unwrap().bytes;
        pem::encode(label, &bytes)
    };
    let root_private = relabel("root_private_key_pem", KeyFileKind::ServerPrivate);
    let root_public = relabel("root_public_key_pem", KeyFileKind::ServerPublic);
    let private = relabel("server_private_key_pem", KeyFileKind::RootPrivate);
    let public = relabel("server_public_key_pem", KeyFileKind::RootPublic);
    let good_public = text(&keys, "server_public_key_pem");
    for error in [
        signing::sign_key_record(&root_private, good_public, END, 1).err(),
        TrustedRoots::new(&[root_public.as_str()]).err(),
        load_private(&private).err(),
        ServerKey::pinned(&public).err(),
    ] {
        assert_eq!(error, Some(Error::InvalidConfiguration));
    }
}

#[test]
fn describe_names_each_file() {
    use signing::{KeyFileKind, describe};
    let keys = file(KEYS);
    let read = |name: &str| describe(text(&keys, name).as_bytes()).unwrap();
    let (root, root_public) = (read("root_private_key_pem"), read("root_public_key_pem"));
    assert_eq!(root.kind, KeyFileKind::RootPrivate);
    assert_eq!(root_public.kind, KeyFileKind::RootPublic);
    assert_eq!(root.fingerprint, root_public.fingerprint);

    let (private, public, record) = (
        read("server_private_key_pem"),
        read("server_public_key_pem"),
        read("key_record_pem"),
    );
    assert_eq!(private.kind, KeyFileKind::ServerPrivate);
    assert_eq!(public.kind, KeyFileKind::ServerPublic);
    assert_eq!(record.kind, KeyFileKind::KeyRecord);
    assert_eq!(private.fingerprint, public.fingerprint);
    assert_eq!(private.fingerprint, record.fingerprint);
    assert_eq!(public.key_id, Some(hex(&keys, "key_id")));
    assert_eq!(record.expires_at, Some(END));
    assert_eq!(record.use_for_s, Some(60));
    assert_eq!(describe(&hex(&keys, "record")).unwrap(), record);

    assert_eq!(describe(b"").err(), Some(Error::InvalidConfiguration));
    assert_eq!(describe(&[0xff]).err(), Some(Error::InvalidConfiguration));
    assert_eq!(
        describe(b"HHKD\x02old").err(),
        Some(Error::UnsupportedKeyRecord)
    );
}
