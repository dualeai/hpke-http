//! Random messages between this layer and the `hpke` crate, which shares no code with AWS-LC.
use ::hpke_peer::{
    Deserializable, Kem as _, OpModeR, OpModeS, PskBundle, Serializable, aead::AesGcm256,
    kdf::HkdfSha384, kem::MlKem1024P384 as Peer, setup_receiver, setup_sender,
};

use super::*;

type PeerPrivate = <Peer as ::hpke_peer::Kem>::PrivateKey;
type PeerPublic = <Peer as ::hpke_peer::Kem>::PublicKey;
type PeerEnc = <Peer as ::hpke_peer::Kem>::EncappedKey;

/// Random bytes that depend only on the number of the case.
struct Random(<Shake256 as ExtendableOutput>::Reader);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        let mut bytes = [0; 4];
        self.0.read(&mut bytes);
        u32::from_be_bytes(bytes) as usize % limit
    }

    /// `minimum` bytes and 0 to 4095 more. Small sizes come more often.
    fn bytes(&mut self, minimum: usize) -> Vec<u8> {
        let mut bytes = vec![0; minimum + (self.below(4096) >> self.below(13))];
        self.0.read(&mut bytes);
        bytes
    }
}

/// What both sides know, and the records to send.
struct Case {
    private: [u8; 32],
    public: Vec<u8>,
    info: Vec<u8>,
    psk: Vec<u8>,
    psk_id: Vec<u8>,
    aad: Vec<u8>,
    clear: Vec<Vec<u8>>,
    export: Vec<u8>,
}

impl Case {
    fn new(random: &mut Random) -> Self {
        let private = random.bytes(32)[..32].try_into().unwrap();
        Self {
            private,
            public: key_pair::<AwsLc>(&private).unwrap().1,
            info: random.bytes(0),
            psk: random.bytes(MIN_PSK_LEN),
            psk_id: random.bytes(1),
            aad: random.bytes(0),
            clear: (0..3).map(|_| random.bytes(0)).collect(),
            export: random.bytes(0),
        }
    }
}

struct Message {
    enc: Vec<u8>,
    records: Vec<Vec<u8>>,
}

type Export = [u8; 48];

fn peer_send(case: &Case) -> (Message, Export) {
    let key = PeerPublic::from_bytes(&case.public).unwrap();
    let mode = OpModeS::Psk(PskBundle::new(&case.psk, &case.psk_id).unwrap());
    let (enc, mut context) =
        setup_sender::<AesGcm256, HkdfSha384, Peer>(&mode, &key, &case.info).unwrap();
    let seal = |clear: &Vec<u8>| context.seal(clear, &case.aad).unwrap();
    let records = case.clear.iter().map(seal).collect();
    let mut secret = [0; 48];
    context.export(&case.export, &mut secret).unwrap();
    let enc = enc.to_bytes().to_vec();
    (Message { enc, records }, secret)
}

fn own_send<B: Backend>(case: &Case) -> (Message, Export) {
    let key = PublicKey::<B>::from_bytes(&case.public).unwrap();
    let (enc, mut sealer, exporter) = sender(&key, &case.info, (&case.psk, &case.psk_id)).unwrap();
    let seal = |clear: &Vec<u8>| {
        let mut buffer = clear.clone();
        let tag = sealer.seal(&case.aad, &mut buffer).unwrap();
        [&buffer[..], &tag].concat()
    };
    let records = case.clear.iter().map(seal).collect();
    let mut secret = [0; 48];
    exporter.export(&case.export, &mut secret).unwrap();
    (Message { enc, records }, secret)
}

/// The clear records and the export, or `None` if the receiver refuses one part.
type Received = Option<(Vec<Vec<u8>>, Export)>;

fn peer_receive(case: &Case, message: &Message) -> Received {
    let key = PeerPrivate::from_bytes(&case.private).unwrap();
    assert_eq!(Peer::sk_to_pk(&key).to_bytes().to_vec(), case.public);
    let enc = PeerEnc::from_bytes(&message.enc).ok()?;
    let mode = OpModeR::Psk(PskBundle::new(&case.psk, &case.psk_id).unwrap());
    let mut context =
        setup_receiver::<AesGcm256, HkdfSha384, Peer>(&mode, &key, &enc, &case.info).ok()?;
    let open = |record: &Vec<u8>| context.open(record, &case.aad).ok();
    let clear = message.records.iter().map(open).collect::<Option<_>>()?;
    let mut secret = [0; 48];
    context.export(&case.export, &mut secret).unwrap();
    Some((clear, secret))
}

fn own_receive<B: Backend>(case: &Case, message: &Message) -> Received {
    let (key, public) = key_pair::<B>(&case.private).unwrap();
    assert_eq!(public, case.public);
    let psk = (&case.psk[..], &case.psk_id[..]);
    let (mut opener, exporter) = receiver(&key, &message.enc, &case.info, psk).ok()?;
    let open = |record: &Vec<u8>| {
        let (body, tag) = record.split_last_chunk()?;
        let mut buffer = body.to_vec();
        opener.open(&case.aad, &mut buffer, tag).ok()?;
        Some(buffer)
    };
    let clear = message.records.iter().map(open).collect::<Option<_>>()?;
    let mut secret = [0; 48];
    exporter.export(&case.export, &mut secret).unwrap();
    Some((clear, secret))
}

/// Each receiver accepts each message, and refuses it after one random bit changes.
#[test]
fn each_sender_works_with_each_receiver() {
    for number in 0..32_u64 {
        let seed = Shake256::default().chain(number.to_be_bytes());
        let mut random = Random(seed.finalize_xof());
        let case = Case::new(&mut random);
        for send in [peer_send, own_send::<AwsLc>, own_send::<RustCrypto>] {
            let (mut message, secret) = send(&case);
            let expected = Some((case.clear.clone(), secret));
            let receivers = [
                peer_receive,
                own_receive::<AwsLc>,
                own_receive::<RustCrypto>,
            ];
            for receive in receivers {
                let received = receive(&case, &message);
                assert!(received == expected, "case {number}: {:02x?}", message.enc);
            }
            let part = match random.below(4) {
                3 => &mut message.enc,
                record => &mut message.records[record],
            };
            let at = random.below(part.len());
            part[at] ^= 1 << random.below(8);
            for receive in receivers {
                let received = receive(&case, &message);
                assert!(received.is_none(), "case {number}: {:02x?}", message.enc);
            }
        }
    }
}
