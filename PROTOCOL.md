# hpke-http protocol

This specification defines the protected requests and responses (message format
hpke-http/4), the signed server key records (HHKD v3), and their HTTPS exchange.
Package version 5 uses both, in Rust, Python, and TypeScript. There is one cipher
suite and no fallback to hpke-http/3.

Rust owns the wire format. Python and TypeScript use that engine and add HTTP
policy for timeouts, bodies, and CORS. The sections below identify adapter rules.

The encryption is post-quantum. The [suite](#cipher-suite) section gives its
bytes and its sources. Use
[RFC 9180](https://www.rfc-editor.org/rfc/rfc9180.html) for HPKE,
[RFC 9000, Section 16](https://www.rfc-editor.org/rfc/rfc9000.html#section-16)
for QUIC integers, [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878.html)
for zstd frames, and [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html)
for HTTP terms. This format uses QUIC lengths but is neither
[Binary HTTP](https://www.rfc-editor.org/rfc/rfc9292.html) nor
[Oblivious HTTP](https://www.rfc-editor.org/rfc/rfc9458.html).
It has no Binary HTTP framing indicator, scheme vector, or trailers.

For installation and working examples, use the [Python guide](python/README.md),
[TypeScript guide](typescript/README.md), or
[Rust crate guide](https://docs.rs/hpke-http/latest/hpke_http/).
To implement the format, read all sections in order.

## Terms used below

| Term | Meaning |
| --- | --- |
| App or logical message | The HTTP request or reply before encryption or after decryption |
| Outer exchange | The HTTPS request and response carrying discovery data or a protected message |
| SSE | Server-sent events; a live reply delivered one checked block at a time |
| Finite reply | A non-SSE reply; the reader holds its body until all checks pass |
| One-shot call | An API call that works with a complete message in memory |
| START, DATA, END | Protected records for message fields, body data, and the end marker, respectively |
| EOF | The actual end of the HTTP body, as reported by the transport. For protected messages, also check END. |
| Response right | An object that can encrypt or decrypt one matching reply |
| Key lease | The time in which a client can use a public key from a GET to start a POST |
| Root key | An offline signing key. Clients hold its public part and trust the server keys that it signs. |

## Exchange at a glance

The configured outer endpoint is one full HTTPS URL with no user
information, query, or fragment, for example
https://api.example.test/protected. The logical target can be a different
path on the same origin. A gateway can use a different logical origin only
when the client and server set that origin explicitly. A pinned public key
skips the GET. Later sections define each value:
[info](#request-hpke-steps), [replay_id](#request-time-and-replay),
[response_label](#protected-response), and [key lease](#hhkd-v3-key-record).

~~~text
CLIENT
  key = pinned key, or GET one HHKD v3 key record and check its root signature
  make public request header with a fresh issue time
  (enc, request_context) = HPKE SetupPSKS(public_key, info, psk, psk_id)
  response_secret = HPKE Export(request_context, response_label, 48)
  start = header || enc || seal(START)
  check that the key lease still permits POST START
  POST start || seal(each DATA) || seal(END)
  end the outer POST body
  check the outer 200 response and open its protected START
  for a finite reply, hold DATA until END and true outer body EOF
  for SSE, release each checked complete block; still require END and EOF

SERVER, STAGED UPLOAD
  read a bounded public header, enc, and complete START frame
  find the private key by key_id; find the PSK by the untrusted psk_id
  check issue time, then open and check START
  atomically reserve replay_id until its exclusive deadline
  check the time again and admit the reserved request
  check the app host, port, and path (the target policy)
  check each DATA; keep clear bytes away from the app
  check END, logical length, and true outer request body EOF
  only then call the app
  use the one response right to seal START, DATA, and END
  end the outer reply body
~~~

For a one-shot call, the host first collects the whole outer body through
true EOF. The API then checks that END ends that supplied envelope before it
asks the host for replay admission. The staged upload API
admits replay after START and checks DATA, END, and EOF after that.

## HTTPS binding

GET and POST use the **same** configured endpoint URL. A discovery client
sends no logical authorization, cookies, or PSK ID in GET. The first-party
adapters do not follow redirects for either call. Both calls need HTTPS.
A lost reply leaves the
app result unknown. Outer HTTP status is separate from the protected logical
status.

The examples use HTTP/1.1 syntax only to show fields. The protocol does not
require a specific HTTP version. Angle brackets mark binary body bytes.
HTTP transfer framing and any outer Content-Length describe the outer body,
not the clear logical body.

~~~http
GET /protected HTTP/1.1
Host: api.example.test
Accept: application/octet-stream
Cache-Control: no-store

HTTP/1.1 200 OK
Content-Type: application/octet-stream
Cache-Control: no-store

<one HHKD v3 record>

POST /protected HTTP/1.1
Host: api.example.test
Content-Type: message/hpke-http-request
Accept: message/hpke-http-response
Cache-Control: no-store

<one HHRQ v4 request through END, then outer body EOF>

HTTP/1.1 200 OK
Content-Type: message/hpke-http-response
Cache-Control: no-store

<one HHRP v4 response through END, then outer body EOF>
~~~

- **Status:** a successful POST has outer status 200; the protected START holds the
  logical status and fields. An outer fault can use an ordinary HTTP status and
  body; do not parse it as a protected reply.
- **Content-Type:** send one field with the exact value shown above. The Python
  adapter accepts parameters on a protected reply; the Fetch adapter does not.
- **Content-Encoding:** send outer bodies without content coding. Receivers accept an
  absent field or identity.

Before the first-party clients read the request body or send GET, they check the
origin of the app URL. They fold DNS case, use IDNA names, normalize IPv6 and
default port 443, and keep other ports distinct. A gateway needs an
explicit client target origin and server expected authority.

## Byte notation and lengths

All fixed-size integers are unsigned and big endian: u16be has 16 bits, u32be 32,
and u64be 64. The symbol || means byte concatenation. ASCII labels are exact byte strings; 0x00 means
one NUL byte. A frame's ciphertext_len counts ciphertext **and** the
16-byte tag, but excludes its own four-byte length. A record number n starts
at zero for START and rises by one for each DATA and END.

~~~text
vec(x)   = quic_varint(len(x)) || x
fields   = vec(name_1) || vec(value_1) || ... || vec(name_N) || vec(value_N)
frame(P) = ciphertext_len:u32be || AEAD_seal(P, aad_for_this_frame)
~~~

The first two bits of a QUIC integer select its 1, 2, 4, or 8 byte width.
The remaining bits hold a 6, 14, 30, or 62 bit value in network byte order.
Use the **shortest** width. Reject a longer encoding of the same value, a
short vector, an odd field vector, and bytes after a complete field section.
The field section has no pair count. The request START has one length around
its field section; the response START uses the remaining record bytes for
its field section.

## HHKD v3 key record

The operator makes this record offline with the root private key. The server
returns its bytes without a change. Read the GET body to its real EOF.

| # | Field | Size | Value |
| ---: | --- | ---: | --- |
| 1 | Magic | 4 bytes | ASCII HHKD |
| 2 | Version | 1 byte | 0x03 |
| 3 | KEM ID | 2 bytes | 0x0051: MLKEM1024-P384 |
| 4 | Key ID length | 1 byte | 1..255 |
| 5 | Key ID | Key ID length | Opaque public ID |
| 6 | Server public key | 1665 bytes | See [Cipher suite](#cipher-suite) |
| 7 | expires_at | 8 bytes | Unix seconds, big endian. The key is not valid from this second. |
| 8 | use_for_s | 4 bytes | Positive unsigned seconds, big endian |
| 9 | Signature | 4635..4731 bytes | Signature of the root key, to the end of the record |

The complete record is 6321..6671 bytes.

~~~text
signature = Sign(root_private_key,
                 message = fields 1 to 8,
                 context = ASCII("hpke-http/4 key record"))
~~~

Sign is id-MLDSA87-ECDSA-P384-SHA512 of
[RFC 10073](https://www.rfc-editor.org/rfc/rfc10073.html): an ML-DSA-87
signature of 4627 bytes, then an ECDSA P-384 signature in DER form. Both parts
must be valid. The DER length must agree with the size of the record, so a
record that is cut or has extra bytes is malformed.

A client holds a list of root public keys. An empty list is a configuration
error, before any GET. For each record, a client does these steps in this order
and stops at the first failure. It then sends no POST.

1. Check outer status 200, Content-Type application/octet-stream with or without
   parameters, absent or identity Content-Encoding, a body of at most 6671 bytes,
   and EOF.
2. Check the magic, the version, the KEM ID, all lengths, and use_for_s.
3. Check the signature with each root key in the list until one accepts it.
4. Check that the current time is before expires_at.
5. Import the server public key, with the checks in [Cipher suite](#cipher-suite).
6. Use the key during its lease: less than use_for_s seconds, counted from
   **before** the GET, and never at or after expires_at.

Check the lease again just before POST START. If it ended and the body can be read
only once, fail before POST START. The client can keep a checked key for its lease,
also with Cache-Control: no-store on the reply.

The record does not name its service, so a client accepts each key of its roots.
Do not use the signature bytes as an identity: a second valid form can exist. A
client with a pinned server public key sends no GET and needs no root key.
There is no HHKD v1 or v2 fallback.

For a planned change of the server key, follow the
[key change steps](README.md#change-or-replace-a-key). The wait in these steps covers
the last lease, the 330 seconds in which a server accepts a request, and a clock
margin. Do not use a key ID again.

### Key files

Keys are PEM text. The bytes on the network are never PEM.

| PEM label | Content |
| --- | --- |
| PRIVATE KEY | Root private key: PKCS#8, with the ML-DSA seed and the P-384 key of RFC 10073 |
| PUBLIC KEY | Root public key: SubjectPublicKeyInfo of RFC 10073 |
| HPKE-HTTP SERVER PRIVATE KEY | KEM ID, then the 32-byte seed |
| HPKE-HTTP SERVER PUBLIC KEY | Fields 1 to 6 of the key record |
| HPKE-HTTP KEY RECORD | The complete key record |

## Cipher suite

| Part | Algorithm | HPKE ID | Size |
| --- | --- | --- | --- |
| KEM | MLKEM1024-P384 | 0x0051 | Public key and enc 1665 bytes; private seed and shared secret 32 bytes |
| KDF | HKDF-SHA384 | 0x0002 | Hash 48 bytes |
| AEAD | AES-256-GCM | 0x0002 | Key 32 bytes, nonce 12 bytes, tag 16 bytes |

The KEM joins ML-KEM-1024 ([FIPS 203](https://doi.org/10.6028/NIST.FIPS.203))
and ECDH with P-384. It stays safe if one of the two is broken. Its definition
is not an RFC yet. This format fixes the bytes of these drafts:
[hpke-06](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-hpke-06),
[hpke-pq-05](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-pq-05),
[hybrid-kems-12](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-hybrid-kems-12), and
[concrete-hybrid-kems-04](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-concrete-hybrid-kems-04).
If a later RFC changes the bytes, that form gets a new message version.

~~~text
Key pair from a 32-byte seed:
    x = SHAKE256(seed, 112)
    (ek, dk) = ML-KEM-1024.KeyGen(d = x[0..32], z = x[32..64])
    s = x[64..112] as a big-endian P-384 scalar; refuse 0 and values >= n
    public_key = ek || s*G                      # 1568 + 97 bytes

Sender:
    (pq_secret, pq_ct) = ML-KEM-1024.Encaps(ek)
    e = new random P-384 scalar
    ec_secret = x coordinate of e * server_point  # 48 bytes
    enc = pq_ct || e*G                          # 1568 + 97 bytes

Both sides:
    shared_secret = SHA3-256(pq_secret || ec_secret || e*G || s*G
                             || ASCII("MLKEM1024-P384"))
~~~

Each P-384 point has the uncompressed form: 0x04, x, and y. Refuse all other
forms, a point that is not on the curve, and an ML-KEM key that fails the
check of FIPS 203, section 7.2. The shared_secret goes into the key schedule
of RFC 9180 with this suite ID:

~~~text
suite_id = ASCII("HPKE") || 0x0051 || 0x0002 || 0x0002
~~~

One AES-256-GCM key protects at most 2^32 records, START and END included, and
at most 2^36 bytes (64 GiB) of record plaintext. Each request and each
response has its own key. The peer that reaches a limit stops with an error.

## Protected request

The request has exactly one START, zero or more DATA records, one END, and
then true outer POST body EOF. This form also applies to an empty body.

| Order | Field | Size | Value |
| ---: | --- | ---: | --- |
| 1 | Magic | 4 bytes | ASCII HHRQ |
| 2 | Version | 1 byte | 0x04 |
| 3 | key_id_len | 1 byte | 1..255 |
| 4 | psk_id_len | 1 byte | 1..255 |
| 5 | KEM ID | 2 bytes | 0x0051: MLKEM1024-P384 |
| 6 | KDF ID | 2 bytes | 0x0002: HKDF-SHA384 |
| 7 | AEAD ID | 2 bytes | 0x0002: AES-256-GCM |
| 8 | issued_at_unix_s | 8 bytes | Unix seconds |
| 9 | key_id | key_id_len | Public recipient key ID |
| 10 | psk_id | psk_id_len | Public PSK lookup ID |
| 11 | enc | 1665 bytes | HPKE encapsulated key |
| 12 | records | To EOF | Four-byte length and ciphertext per record |

Fields 1..10 are the public_header. Its fixed prefix is 21 bytes; its
full size is 23..531 bytes. The PSK ID in this header is an **untrusted
lookup hint** until the START tag passes. Neither ID is secret, but an
ID can identify a tenant or client to an observer.

| Record | Clear bytes before encryption | Count |
| --- | --- | --- |
| START | 0x01, vec(method), vec(authority), vec(path), vec(fields) | Exactly one, first |
| DATA | 0x02, coding:u8, coded_body | Zero or more |
| END | 0x03 | Exactly one, last |

The path vector holds the path and the query. The scheme is HTTPS and has no
vector. Each DATA decodes to a nonempty clear
part of at most 64 KiB. A DATA record count cannot exceed 1,048,576. The
sum of clear DATA bytes is bounded separately. Request START can carry an
empty field section. END has no body. An unknown kind, bad order, missing
END, short frame, or any bytes after END fails the request.

### Request HPKE steps

Use RFC 9180 PSK mode with the IDs above. The client and server share the
PSK and its public PSK ID. A PSK has at least 32 bytes and must differ from
its ID; provision at least 32 bytes of **entropy**. 48 bytes are recommended.

~~~text
info = ASCII("message/hpke-http request") || 0x00
       || ASCII("v4") || 0x00 || public_header
(enc, ctx) = HPKE.SetupPSKS(recipient_public_key, info, psk, psk_id)

for n, clear_record in START, each DATA, END:
    ciphertext_len = len(clear_record) + 16
    aad = ASCII("hpke-http/4 request record") || 0x00
          || public_header || u64be(n) || u32be(ciphertext_len)
    ciphertext = ctx.Seal(aad, clear_record)  # RFC 9180 sequence advances
    append u32be(ciphertext_len) || ciphertext
~~~

Do not make a new HPKE context for each record. Use the one context and its
RFC 9180 nonce sequence. The server uses SetupPSKR with the same inputs and
opens records in order with the same AAD.
Make a new encapsulation for each protected attempt. Do not resend the same
envelope after a failed or lost outer POST.

### Request time and replay

Let t be issued_at_unix_s and now be trusted Unix seconds at START
authentication. Accept only if t <= now + 30 and now < t + 330, with checked
integer arithmetic. The exclusive replay deadline is t + 330. A replay ID
is:

~~~text
SHA-256(ASCII("hpke-http/replay") || 0x00 || ASCII("v4") || 0x00
        || public_header || enc)
~~~

The host atomically reserves this 32-byte ID only once, across all workers
that can accept the same credentials, until the exclusive deadline. The
admission result must match this ID and deadline. Check now < deadline again
when applying it. A denied or uncertain reserve result fails closed. Do not
give clear request bytes to the app until replay admission, all DATA checks,
END, Content-Length if present, outer EOF, and the target policy pass.

## Protected response

One admitted request grants one response right. The response uses a new
48-byte random server_nonce and a key bound to the request HPKE context.
The response writer consumes that right; it cannot make a second protected
response with the same material.

~~~text
response_secret = HPKE.Export(
    request_context,
    ASCII("message/hpke-http response") || 0x00 || ASCII("v4"),
    48
)
salt = enc || server_nonce
prk = HKDF-SHA384.Extract(salt, response_secret)  # RFC 5869, no HPKE labels
response_key = HKDF-SHA384.Expand(prk, ASCII("hpke-http/4 response key"), 32)
base_nonce = HKDF-SHA384.Expand(prk, ASCII("hpke-http/4 response nonce"), 12)

response_prefix = ASCII("HHRP") || 0x04 || server_nonce
for n, clear_record in START, each DATA, END:
    ciphertext_len = len(clear_record) + 16
    nonce = base_nonce
    nonce[4..12] ^= u64be(n)    # XOR the last eight bytes
    aad = ASCII("hpke-http/4 response record") || 0x00
          || response_prefix || u64be(n) || u32be(ciphertext_len)
    ciphertext = AES-256-GCM.Seal(response_key, nonce, aad, clear_record)
    append u32be(ciphertext_len) || ciphertext
~~~

The response_prefix has 53 bytes. The wire is that prefix followed by
length-prefixed records through END and true outer response body EOF.

| Record | Clear bytes before encryption | Count |
| --- | --- | --- |
| START | 0x01, status:u16be, fields | Exactly one, first |
| DATA | 0x02, coding:u8, coded_body | Finite: zero or one; SSE: zero or more |
| END | 0x03 | Exactly one, last |

The logical status is 200..599. A duplicate Content-Type fails. The receiver checks the START
tag before it uses status or fields.

A finite response has an empty body with no DATA, or one DATA with a
nonempty body. Hold finite DATA until END and **real outer EOF** pass. For
SSE, one DATA holds one complete checked block; it can reach the caller as
soon as its own tag, coding, and block checks pass. The stream as a whole
still fails if END or EOF is missing. No DATA may follow END. The
Content-Length rules are in the [logical checks](#data-coding-and-logical-http-checks).

SSE mode applies when the one Content-Type value, before any semicolon
parameter and after trimming ASCII space or tab, equals text/event-stream
without case. The reply then fails if its logical status is not 200, the request
method is HEAD, or it has a logical Content-Length or Content-Encoding. Each
decoded DATA block uses LF line ends with no CR. It ends with an empty line and
has no other empty line. A block can consist of one LF byte. The engine checks
block shape; the caller parses UTF-8, fields, comments, and dispatch under the
[SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html).
There is no total SSE stream body cap except the limit of one key in
[Cipher suite](#cipher-suite), but each block has a body limit.

## DATA coding and logical HTTP checks

Each DATA uses coding 0 for raw clear bytes or 1 for **one** zstd frame
(RFC 8878). The coding byte and the coded bytes are inside the protected record;
they do not set HTTP Content-Encoding.

- **A receiver** checks the DATA tag first. It then refuses a bad checksum, extra
  coded bytes, an empty result, and a declared or decoded size over the part limit.
  It refuses a zstd window above the larger of 1 MiB and the clear part limit. It
  accepts a frame that is not shorter than its content.
- **A writer** can choose the coding for each DATA. It keeps the zstd window at or
  below the larger of 1 MiB and the clear part size. Thus a request part allows no
  window above 1 MiB: a one-shot writer that gives the content size meets this, but
  many streaming writers declare a 2 MiB window. The Rust writer uses zstd level 3
  for clear parts of at least 64 bytes, if the frame is shorter. Its frames give
  their content size and have no checksum, because the DATA tag protects them.

The engine checks these logical message rules:

- The request method is exactly GET, POST, PUT, PATCH, DELETE, HEAD, or
  OPTIONS in uppercase ASCII.
- Authority is nonempty graphic ASCII. It is an RFC 3986 reg-name with an
  optional decimal port, a valid numeric IPv4 address, or a bracketed IPv6
  or IPvFuture literal with an optional decimal port. A four-part host made
  only of digits and dots must be an IPv4 address with no leading zeros. Percent
  escapes in a reg-name have two hex digits. A port has at least one digit and
  can have leading zeros; its value must fit 0..65535. User information is not
  allowed.
- Path is exactly * only for OPTIONS, or starts with /. Its raw bytes are
  graphic ASCII with valid percent escapes, no #, and no backslash. The
  part before ? must decode as UTF-8 and must have no control byte,
  backslash, encoded slash, or . or .. segment. The query still needs
  valid percent escapes but has no decoded UTF-8 check.
- Each field name is a nonempty lowercase HTTP token: ASCII a..z, 0..9,
  or one of ! # $ % & ' * + - . ^ _ ~ or the backtick or vertical bar.
  Each value uses only tab or ASCII 0x20..0x7e, with no leading or trailing
  space or tab. Ordered duplicate fields stay separate.
- The engine rejects these names in either message: connection, expect,
  host, keep-alive, proxy-authenticate, proxy-authentication-info,
  proxy-authorization, proxy-connection, te, trailer, transfer-encoding,
  and upgrade.
- A request Content-Length, if present, is one nonempty ASCII decimal
  u64 value equal to the sum of **clear** DATA bytes. A response
  Content-Length, if present, is one nonempty decimal field. It equals
  the clear finite body size, except for HEAD and status 304, where it
  is metadata. Status 204 forbids it; 205 permits only zero.
  HEAD and status 204, 205, or 304 have no response body.

The Rust wire engine treats logical Content-Encoding as an ordinary allowed
field. The Python and Fetch HTTP adapters accept only absent or identity
logical Content-Encoding, since they do not add a second logical body
decoder. The adapters also drop transport-only fields before protection.
This adapter policy does not change DATA coding. A direct Rust HTTP host
must apply its own logical content-coding policy.

### Current engine limits

These are version 5 engine limits, not new fields in the format. MiB, KiB, and
GiB use powers of 1024. A service can set lower limits in both peers.

| Limit | Setting | Default | Hard maximum | Counts |
| --- | --- | ---: | ---: | --- |
| Request body | max_request_bytes | 1 GiB | 4 GiB | Sum of clear DATA bytes |
| Finite reply, one SSE block, or one-shot request body | max_body_len | 8 MiB | 64 MiB | Clear body bytes |
| Header size | max_header_bytes | 16 KiB | 64 KiB | Sum of name and value bytes per message |
| Header count | max_header_count | 64 | 256 | Pairs per message |
| Target size | max_target_len | 8 KiB | 8 KiB | Authority plus path bytes |
| Request DATA part | None | 64 KiB | 64 KiB | Clear bytes per record |
| Request DATA records | None | 1,048,576 | 1,048,576 | Records |
| Server key ID or PSK ID | None | 255 bytes | 255 bytes | Each ID; minimum 1 byte |

A one-shot request must fit both body limits. A setting can be zero, except
max_request_bytes, whose minimum is one byte.

The engine also bounds START and DATA ciphertext frame storage before it
allocates it. The request START ciphertext bound is
max_header_bytes + max_target_len + 16 * max_header_count + 256 + 16.
Later request ciphertext lengths cannot exceed 64 KiB + 2 + 16.
The response reader uses
4 + max_header_bytes + 16 * max_header_count + 16 for its START bound
and 2 + max_body_len + 16 for later records. The limits on **clear** bytes
do not bound the whole outer body byte-for-byte.

## Failure and test data

Reject a bad tag, unsupported version or suite, invalid field, broken
frame, limit breach, repeated or missing END, or missing real outer EOF.
Do not release a partial finite reply or dispatch a partial request.
Errors must not include PSK, private key, or clear payload bytes.
This format adds no padding. See the
[visibility table](README.md#what-observers-can-see) for the observer cases.
The outer URL and endpoint path are absent from HPKE info and record AAD, so the
server has its own [duties](README.md#server-duties).

The frozen [hpke-http/4 wire vectors](rust/hpke-http/tests/vectors/protocol-v4.json)
give request, finite response, SSE, and compressed request bytes, including
AAD and nonce inputs. The separate
[HHKD v3 record vectors](rust/hpke-http/tests/vectors/key-discovery-v3.json)
give exact key record bytes. The
[KEM vectors](rust/hpke-http/tests/vectors/mlkem1024-p384.json) and
[signature vectors](rust/hpke-http/tests/vectors/mldsa87-ecdsa-p384.json) check
the two parts that do not come from this project. The first come from the
drafts and, for PSK mode, from the open pull request 63 of hpkewg/hpke-pq; the
second come from RFC 10073. The
[Python vector check](python/tests/test_protocol_corpus.py) makes the wire
vectors again with another cryptography library and without this engine. The
[Rust corpus test](rust/hpke-http/src/corpus_tests.rs) runs the engine on
them. Use the tables and pseudocode above as the format; use the vectors to
check an implementation.
