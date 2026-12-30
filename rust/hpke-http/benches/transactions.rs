//! `CodSpeed` measures the public Rust transaction without transport or fixture setup.

#[path = "../tests/support/mod.rs"]
mod support;

use hpke_http::{
    Client, Error, HeaderField, Limits, Method, RequestHead, Response, ResponsePart, Server,
    ServerKey, generate_key_pair,
};

const PSK: &[u8] = b"a 32-byte minimum benchmark credential";

fn main() {
    divan::main();
}

fn transaction(
    client: &Client,
    server: &Server,
    (head, body): (&RequestHead, &[u8]),
    response: &Response,
    psk: &[u8],
) -> Result<usize, Error> {
    let (wire, reader) = client.protect(head, body)?;
    let (_, _, right) = support::open(server, &wire, psk)?;
    let wire = right.protect(response.status, &response.headers, &response.body)?;
    Ok(support::read_finite(reader, &wire)?.body.len())
}

fn engines() -> Result<(Client, Server), Error> {
    let (private_key, public_key) = generate_key_pair(26)?.into_parts();
    Ok((
        Client::new(
            ServerKey::pinned(&public_key)?,
            PSK.to_vec(),
            b"benchmark-tenant".to_vec(),
            Limits::default(),
        )?,
        Server::new(&private_key, &public_key, Limits::default())?,
    ))
}

fn engines_or_exit() -> (Client, Server) {
    match engines() {
        Ok(engines) => engines,
        Err(error) => {
            eprintln!("benchmark setup failed: {error}");
            std::process::exit(1);
        }
    }
}

#[divan::bench(args = [0, 1024, 1024 * 1024, 8 * 1024 * 1024])]
fn roundtrip(bencher: divan::Bencher, size: usize) {
    bench_roundtrip(bencher, size, false);
}

#[divan::bench(args = [1024 * 1024, 8 * 1024 * 1024])]
fn roundtrip_random(bencher: divan::Bencher, size: usize) {
    bench_roundtrip(bencher, size, true);
}

fn varied_bytes(size: usize) -> Vec<u8> {
    let mut state = 0x71f4_993d_5bea_2a51_u64;
    (0..size)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[3]
        })
        .collect()
}

fn bench_roundtrip(bencher: divan::Bencher, size: usize, random: bool) {
    let (client, server) = engines_or_exit();
    let head = RequestHead {
        method: Method::Post,
        authority: b"api.example.test".to_vec(),
        path: b"/benchmark".to_vec(),
        headers: Vec::new(),
    };
    let body = if random {
        varied_bytes(size)
    } else {
        vec![0x42; size]
    };
    let response = Response {
        status: 200,
        headers: Vec::new(),
        body: if random {
            varied_bytes(size)
        } else {
            vec![0x43; size]
        },
    };

    bencher.bench(|| {
        let result = divan::black_box(transaction(
            &client,
            &server,
            (&head, &body),
            &response,
            PSK,
        ));
        assert_eq!(result, Ok(size));
    });
}

#[divan::bench(args = [false, true])]
fn upload_stream_1_mib(bencher: divan::Bencher, random: bool) {
    let (client, _) = engines_or_exit();
    let head = RequestHead {
        method: Method::Post,
        authority: b"api.example.test".to_vec(),
        path: b"/upload".to_vec(),
        headers: Vec::new(),
    };
    let body = if random {
        varied_bytes(1024 * 1024)
    } else {
        vec![0x42; 1024 * 1024]
    };
    bencher.bench(|| {
        let result = divan::black_box(seal_upload(&client, &head, &body));
        assert!(matches!(result, Ok(size) if size > 0));
    });
}

fn seal_upload(client: &Client, head: &RequestHead, body: &[u8]) -> Result<usize, Error> {
    let (mut writer, _reader, first) = client.begin(head)?;
    let mut wire_bytes = first.len();
    for part in body.chunks(64 * 1024) {
        wire_bytes += writer.push(part)?.len();
    }
    Ok(wire_bytes + writer.finish()?.len())
}

fn sse_transaction(
    client: &Client,
    server: &Server,
    head: &RequestHead,
    block: &[u8],
    count: usize,
    psk: &[u8],
) -> Result<usize, Error> {
    let (wire, mut reader) = client.protect(head, b"")?;
    let (_, _, right) = support::open(server, &wire, psk)?;
    let headers = [HeaderField {
        name: b"content-type".to_vec(),
        value: b"text/event-stream".to_vec(),
    }];
    let (mut writer, first) = right.begin(200, &headers)?;
    let mut total = 0;
    let mut read = |mut wire: &[u8]| {
        while let Some(part) = reader.feed(&mut wire)? {
            if let ResponsePart::Sse(part) = part {
                total += part.len();
            }
        }
        Ok::<_, Error>(())
    };
    read(&first)?;
    for _ in 0..count {
        read(&writer.seal_event(block)?)?;
    }
    read(&writer.finish()?)?;
    match reader.finish()? {
        None => Ok(total),
        Some(_) => Err(Error::MalformedEnvelope),
    }
}

#[divan::bench]
fn sse_100_small_blocks(bencher: divan::Bencher) {
    bench_sse(bencher, 1, 100);
}

#[divan::bench]
fn sse_one_large_block(bencher: divan::Bencher) {
    bench_sse(bencher, 1024 * 1024, 1);
}

fn bench_sse(bencher: divan::Bencher, payload_len: usize, count: usize) {
    let (client, server) = engines_or_exit();
    let head = RequestHead {
        method: Method::Get,
        authority: b"api.example.test".to_vec(),
        path: b"/events".to_vec(),
        headers: Vec::new(),
    };
    let mut block = Vec::with_capacity(payload_len + 7);
    block.extend_from_slice(b"data:");
    block.extend(std::iter::repeat_n(b'x', payload_len));
    block.extend_from_slice(b"\n\n");
    bencher.bench(|| {
        let result = divan::black_box(sse_transaction(&client, &server, &head, &block, count, PSK));
        assert_eq!(result, Ok(block.len() * count));
    });
}
