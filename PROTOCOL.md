# hpke-http protocol

This specification defines the format hpke-http/6: the protected requests, replies and
sockets, the signed server key records (HHKD v4), and their HTTPS exchange. Package version
6 uses it in Rust, Python, and TypeScript. There is one cipher suite, no older format, no
negotiation, and no fallback.

The format is a profile of published RFCs and drafts. Each step names the one that it comes from,
with the section. A part that is ours has the mark **[own Ox]**. [Own parts](#own-parts) lists each
one with its reason, and also the two deviations D1 and D2, where the use differs from that of the
RFCs and drafts. No key step is ours.

A command, such as "Refuse", is a requirement of this format. So is a sentence that gives the form, a
value or a limit of a message or of a key record, and a sentence that says what a client, a server, a
side, a writer or a reader does or must do. "Can" marks a free choice. "The
library" is this project, and "the engine" is its Rust core: a sentence about them says what they do,
and another implementation can do something else. MUST, SHOULD, and MAY in capitals are words of the
RFC or draft that the sentence names.

| Source | Used for |
| --- | --- |
| [RFC 9180](https://www.rfc-editor.org/rfc/rfc9180.html) and [hpke-06](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-hpke-06) | HPKE: PSK mode (5.1.2), Export (5.3), sequence limits (5.2) |
| [hpke-pq-05](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-pq-05), [hybrid-kems-12](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-hybrid-kems-12), [concrete-hybrid-kems-04](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-concrete-hybrid-kems-04) | The KEM MLKEM1024-P384 |
| [RFC 9458](https://www.rfc-editor.org/rfc/rfc9458.html) | Oblivious HTTP: key configuration (3), request (4.1, 4.3), response (4.4), errors (5.2), replay and time (6.5) |
| [chunked-08](https://datatracker.ietf.org/doc/html/draft-ietf-ohai-chunked-ohttp-08) | Chunked Oblivious HTTP: chunks (3, 4, 6.1, 6.2) |
| [RFC 9292](https://www.rfc-editor.org/rfc/rfc9292.html) | Binary HTTP: the HTTP message inside |
| [RFC 6455](https://www.rfc-editor.org/rfc/rfc6455.html), [RFC 8441](https://www.rfc-editor.org/rfc/rfc8441.html), [RFC 9220](https://www.rfc-editor.org/rfc/rfc9220.html) | The outer WebSocket, and the socket inside: extended CONNECT, frames |
| [RFC 10073](https://www.rfc-editor.org/rfc/rfc10073.html) | The signature of the key record |
| [RFC 9000, section 16](https://www.rfc-editor.org/rfc/rfc9000.html#section-16), [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878.html), [RFC 9659](https://www.rfc-editor.org/rfc/rfc9659.html), [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html), [RFC 10036](https://www.rfc-editor.org/rfc/rfc10036.html) | Integers, zstd, the zstd window, HTTP terms, the Incremental field |
| [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.html) | The field rules of HTTP/2, which Binary HTTP uses |
| [RFC 3986](https://www.rfc-editor.org/rfc/rfc3986.html), [RFC 5891](https://www.rfc-editor.org/rfc/rfc5891.html), [RFC 5322](https://www.rfc-editor.org/rfc/rfc5322.html), [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457.html), [RFC 7468](https://www.rfc-editor.org/rfc/rfc7468.html) | Authority and path, IDNA2008 names, the day name in a date, the content of the date refusal, PEM text |
| [RFC 6838](https://www.rfc-editor.org/rfc/rfc6838.html), [RFC 9540](https://www.rfc-editor.org/rfc/rfc9540.html) | Named in [Own parts](#own-parts) only: the vendor tree of media types, another way to get the key configuration |
| [RFC 9846](https://www.rfc-editor.org/rfc/rfc9846.html) | Named in [deviation D1](#deviation-d1) only: TLS 1.3 |

The [repository README](README.md) has the installation and the guides.

## Terms used below

| Term | Meaning |
| --- | --- |
| App message | The HTTP request or reply before encryption or after decryption |
| Endpoint | The one HTTPS URL for the GET of the key record (the **key GET**), each POST, and each outer WebSocket |
| Outer exchange | The HTTPS request and response, or the WebSocket, that carries the protected bytes |
| Outer EOF | The end of the outer HTTP body, as HTTP marks it. The end of a lost connection is not one. For a chunk on a socket, it is the end of the outer message. |
| Protected request, protected response | The Encapsulated Request and the Encapsulated Response of RFC 9458, in chunks |
| Reply | A response of the server. The formulas and the names from the RFCs keep the word response. |
| Refusal | A reply of the server in place of the app. It is **plain** (a status or a close code with no protected bytes) or **encapsulated** (a protected response). |
| Chunk | One encrypted part of a protected message (chunked-08, section 4) |
| Head | The start of a Binary HTTP message: framing indicator, control data, and header section. A response head includes its informational responses. |
| SSE | Server-sent events; a live reply that the reader releases as it arrives |
| Finite reply | A reply that is not SSE; the reader holds it until all checks pass |
| Socket | A protected WebSocket: the WebSocket of the app inside the outer one |
| Lease | The time in which a client can use a public key from a GET to start a POST or a socket |
| PSK, PSK ID | The pre-shared key, a secret of one client and the server, and its public name; see [Protected request](#protected-request) |
| Writer, reader | The side, client or server, that makes a message, and the side that gets it |
| Seal, open a chunk | Encrypt it with its tag, and decrypt it with a check of the tag (RFC 9180, section 5.2) |
| Root key | An offline signing key. Clients hold its public part and trust the server keys that it signs. |

## Exchange at a glance

The endpoint is one full HTTPS URL with no user information, query, or fragment, for example
`https://api.example.test/protected`. The app URL can have another path on the same origin. It can
have another origin only when the client and the server set that origin explicitly.

~~~text
CLIENT
  key_config = pinned, or GET one HHKD v4 record and check its root signature
  hdr = key_id || suite IDs || vec(psk_id)
  (enc, ctx) = HPKE SetupPSKS(public_key, "hpke-http/6 request" || 0x00 || hdr, psk, psk_id)
  check that the lease of the key still permits the POST
  POST hdr || enc || chunk 0 (the Binary HTTP head, with a fresh date) || ... || final chunk
  read the outer 200 reply: response_nonce, then chunks
  for a finite reply, hold the content until the final chunk and the outer EOF
  for SSE, release the content of each chunk; still require the final chunk and the outer EOF

SERVER
  parse hdr, enc, and chunk 0                                -> plain 400
  find the key by key_id and the PSK by psk_id; open chunk 0 -> plain 422
  read the head in chunk 0; check its fields and its date    -> encapsulated 400
  reserve SHA-256(enc) in the replay store                   -> encapsulated 409
  check the target host, port, and path                      -> encapsulated 421
  open each later chunk; check the final chunk and the outer EOF
  only then call the app; seal its reply as chunks with the response key
~~~

## HTTPS binding

A client sends the GET and the POST to the server itself, with no relay (D2 in [Own
parts](#own-parts)). It sends no app authorization, cookies, or PSK ID in the key GET. The library
adapters do not follow redirects, for the GET or the POST.

The examples use HTTP/1.1 syntax only to show fields. Angle brackets mark binary body bytes.

~~~http
GET /protected HTTP/1.1
Host: api.example.test
Accept: application/octet-stream
Cache-Control: no-store

HTTP/1.1 200 OK
Content-Type: application/octet-stream
Cache-Control: no-store

<one HHKD v4 record>

POST /protected HTTP/1.1
Host: api.example.test
Content-Type: message/vnd.dualeai.hpke-http-req
Accept: message/vnd.dualeai.hpke-http-res
Cache-Control: no-store
Incremental: ?1

<one protected request, through its final chunk, then the outer EOF>

HTTP/1.1 200 OK
Content-Type: message/vnd.dualeai.hpke-http-res
Cache-Control: no-store, no-transform
Incremental: ?1

<one protected response, through its final chunk, then the outer EOF>
~~~

- **Status:** a protected reply has outer status 200; its own status is inside. A refusal
  before decapsulation is a plain status with no protected body; see the
  [server steps](#server-steps-replay-and-time).
- **Content-Type:** send one field with the exact value shown above.
- **Content-Encoding:** send outer bodies without content coding. A reader accepts an absent field or
  identity.
- **Cache-Control:** each reply of the server has `no-store` (RFC 9458, section 6.5.2, a SHOULD for a
  server that checks the date).
- **Incremental:** chunked-08, section 3, asks for `Incremental: ?1` (RFC 10036), so that
  proxies send each chunk on at once.

## Byte notation and lengths

All fixed-size integers are unsigned and big endian. The symbol || means byte concatenation.
ASCII labels are exact byte strings; 0x00 means one NUL byte.

~~~text
varint(n) = the variable-length integer of RFC 9000, section 16
vec(x)    = varint(len(x)) || x
~~~

The first two bits of a varint select its 1, 2, 4, or 8 byte width. A writer uses the
shortest width. A reader also accepts a longer width, as RFC 9000, section 16, and RFC 9292,
section 3, permit.

### Chunks

These rules hold in both directions (chunked-08, sections 4 and 6). A chunk that is not final is
`vec(ciphertext)`. The final chunk is `varint(0) || ciphertext`. The ciphertext is the encrypted
plaintext and its 16-byte tag.

- The plaintext of a chunk that is not final has 1 to 65,536 bytes. The plaintext of the final chunk
  has 0 to 65,536 bytes **[own O9]**. chunked-08, section 3, asks a writer for at most 2^14 bytes,
  unless it knows that the reader takes more; here each reader does.
- A reader refuses a length over 65,552, the largest plaintext and its tag, when it reads the length.
- A reader treats a non-final chunk with an empty plaintext as a chunk that does not open
  (chunked-08, section 6).
- The final chunk has no length: it runs to the outer EOF (chunked-08, section 4). A
  reader reads at most 65,552 bytes after the varint(0); more bytes are bad bytes.
- A chunk that is shorter than the 16-byte tag is a chunk that does not open.

## Cipher suite

| Part | Algorithm | HPKE ID | Size |
| --- | --- | --- | --- |
| KEM | MLKEM1024-P384 | 0x0051 | Public key and enc 1665 bytes; private seed and shared secret 32 bytes |
| KDF | HKDF-SHA384 | 0x0002 | Hash 48 bytes |
| AEAD | AES-256-GCM | 0x0002 | Key 32 bytes, nonce 12 bytes, tag 16 bytes |

The KEM joins ML-KEM-1024 ([FIPS 203](https://doi.org/10.6028/NIST.FIPS.203)) and ECDH with
P-384. It stays safe if ECDH is broken. If ML-KEM is broken, it stays safe against an attacker
with no quantum computer, as long as nobody can make a second ML-KEM ciphertext with the same
secret (C2PRI; hybrid-kems-12, sections 5.1.3 and 6.2.1).

Its definition is not an RFC yet. This format fixes the bytes of the drafts above. If a later RFC
changes the bytes, that form gets a new format version.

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

Receiver, with enc = pq_ct || e*G:
    pq_secret = ML-KEM-1024.Decaps(dk, pq_ct)
    ec_secret = x coordinate of s * (e*G)       # 48 bytes

Both sides:
    shared_secret = SHA3-256(pq_secret || ec_secret || e*G || s*G
                             || ASCII("MLKEM1024-P384"))
~~~

Each P-384 point has the uncompressed form: 0x04, x, and y. Refuse all other forms, a point
that is not on the curve, and an ML-KEM key that fails the check of FIPS 203, section 7.2.
The shared_secret goes into the key schedule of RFC 9180 with this suite ID:

~~~text
suite_id = ASCII("HPKE") || 0x0051 || 0x0002 || 0x0002
~~~

One AES-256-GCM key protects at most 2^32 chunks and at most 2^36 bytes (64 GiB) of chunk plaintext
**[own O9]**: chunked-08, section 7.3, asks for a limit and leaves its value open. For AES-256-GCM,
[aead-limits-13](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-aead-limits-13), section
7.1.1, then gives an attacker an advantage of at most (q + v) / 2^82: q counts the chunks under all
keys together, and v the attempts to forge a chunk. Each request and each response has its own key.
The side that reaches a limit stops with an error.

## Server key

The key configuration has the form of RFC 9458, section 3.1, with one suite:

~~~text
key_config = key_id (1 byte) || 0x0051 || public_key (1665 bytes)
             || 0x0004 || 0x0002 || 0x0002          # 1674 bytes
~~~

A client gets the key configuration in one of two ways: the operator pins it in the client,
with no GET; or the client gets a key record that a root key signed **[own O8]**.

### HHKD v4 key record

The operator makes this record offline with the root private key. The server returns its
bytes without a change.

| # | Field | Size | Value |
| ---: | --- | ---: | --- |
| 1 | Magic | 4 bytes | ASCII HHKD |
| 2 | Version | 1 byte | 0x04 |
| 3 | key_config | 1674 bytes | See above |
| 4 | expires_at | 8 bytes | Unix seconds: the end date. The key is not valid from this second. |
| 5 | use_for_s | 4 bytes | Positive seconds: the longest lease |
| 6 | Signature | 4635..4731 bytes | Signature of the root key, to the end of the record |

The complete record is 6326..6422 bytes.

~~~text
signature = Sign(root_private_key,
                 message = fields 1 to 5,
                 context = ASCII("hpke-http/6 key record"))
~~~

Sign is id-MLDSA87-ECDSA-P384-SHA512 of RFC 10073: an ML-DSA-87 signature of 4627 bytes,
then an ECDSA P-384 signature in DER form. Both parts must be valid. The DER length must
agree with the size of the record, so a record that is cut or has extra bytes is malformed.

A client holds a list of root public keys. An empty list is a configuration error, before any
GET. For each record, a client does these steps in this order and stops at the first failure.
It then sends no POST.

1. Check outer status 200, Content-Type application/octet-stream with or without parameters,
   absent or identity Content-Encoding, a body of at most 6422 bytes, and the outer EOF.
2. Check the magic, the version, the key configuration form and its suite, and use_for_s.
3. Check the signature with each root key in the list until one accepts it.
4. Check that the current time is before expires_at.
5. Import the server public key, with the checks in [Cipher suite](#cipher-suite).
6. Use the key during its lease: less than use_for_s seconds, counted from **before** the
   GET, and never at or after expires_at.

- Check the lease again just before the POST or client chunk 0. If it ended, send nothing with this
  key: get a new record and start again, or fail. If the body can be read only once and its reading
  has begun, fail.
- The client can keep a checked key for its lease, also with Cache-Control: no-store on the reply.
- The record does not name its service, so a client accepts each key of its roots.
- Do not use the signature bytes as an identity: a second valid form can exist (RFC 10073,
  section 9.2.2).

### Key rotation

While a server key exists, its messages have no forward secrecy. Rotation gives "a measure" of it
(RFC 9458, section 6.6):

- Make a new server key at least each 24 hours **[own O9]**, with the [key change
  steps](README.md#new-server-key).
- Delete the old private key when its last lease has ended, plus 330 seconds and a clock margin. A
  server accepts a request until 330 seconds after its date: see step 4 of the [server
  steps](#server-steps-replay-and-time).
- Use one of the 256 key IDs again only after the old private key of that ID is deleted **[own O9]**.
  RFC 9458, section 6.4, says only that new keys "can be assigned new key identifiers".

### Key files

Keys are PEM text (RFC 7468). The three labels that start with `HPKE-HTTP`, and their content, are
ours **[own O3]**. The bytes on the network are never PEM.

| PEM label | Content |
| --- | --- |
| PRIVATE KEY | Root private key: PKCS#8, with the ML-DSA seed and the P-384 key of RFC 10073 |
| PUBLIC KEY | Root public key: SubjectPublicKeyInfo of RFC 10073 |
| HPKE-HTTP SERVER PRIVATE KEY | KEM ID, then the 32-byte seed |
| HPKE-HTTP SERVER PUBLIC KEY | The key configuration |
| HPKE-HTTP KEY RECORD | The complete key record |

## Labels and media types

RFC 9458, sections 4.5, 4.6, and 6.4, asks for new labels and media types for a new format
**[own O3]**. Each label holds the version.

| Use | Request label | Response label | Body media type |
| --- | --- | --- | --- |
| HTTP: each request and its reply | `hpke-http/6 request` | `hpke-http/6 response` | `message/vnd.dualeai.hpke-http-req`, `message/vnd.dualeai.hpke-http-res` |
| Socket | `hpke-http/6 channel request` | `hpke-http/6 channel response` | None: the outer WebSocket subprotocol is `hpke-http-6` |

With two labels for each direction, a request of one use does not open as the other. The
server also checks the method inside: only CONNECT on a socket, and never CONNECT in HTTP.

## Protected request

The request follows RFC 9458, sections 4.1 and 4.3, and chunked-08, section 6.1, in PSK mode
**[own O1]**.

| Field | Size | Value |
| --- | ---: | --- |
| key_id | 1 byte | From the key configuration |
| KEM ID | 2 bytes | 0x0051 |
| KDF ID | 2 bytes | 0x0002 |
| AEAD ID | 2 bytes | 0x0002 |
| PSK ID **[own O2]** | vec, 1..255 bytes | Public PSK lookup hint |
| enc | 1665 bytes | HPKE encapsulated key |
| chunks | To the outer EOF | See below |

The first five fields are hdr. The PSK ID is an **untrusted lookup hint** until chunk 0
opens. Neither ID is secret, but an ID can identify a tenant or a client to an observer.

~~~text
info = ASCII(request label) || 0x00 || hdr       # "hpke-http/6 request", or the socket label
(enc, ctx) = HPKE.SetupPSKS(public_key, info, psk, psk_id)     # RFC 9180, 5.1.2

request = hdr || enc || chunk ... || final chunk               # chunked-08, 6.1
  chunk       = vec(ctx.Seal("", plaintext))
  final chunk = varint(0) || ctx.Seal("final", plaintext)
~~~

- The info uses the hdr bytes exactly as sent, also the varint width of the PSK ID length.
- The info can have up to 298 bytes, with the socket label. Check that your HPKE library takes
  it: hpke-06, section 7.2.1, guarantees only 64 bytes.
- The endpoint URL is not in the info, so the server has its own [duties](README.md#server-duties).
- A PSK MUST have at least 32 bytes of **entropy**, and SHOULD have at least Nh bytes, 48 here (RFC
  9180, section 9.5): make each PSK 48 random bytes. A client and a server refuse a PSK of less than
  32 bytes, and a PSK that equals its ID **[own O9]**.
- The plaintexts, joined in order, give one Binary HTTP request; see
  [The HTTP message inside](#the-http-message-inside).
- Chunk 0 holds the whole head of that request **[own O9]**. The server can then check the
  time and the replay ID before it reads more.
- A small request can be one final chunk.
- Use the one context and its RFC 9180 nonce sequence for all chunks. Make a new
  encapsulation for each attempt.

## Protected response

The response follows RFC 9458, section 4.4, and chunked-08, section 6.2.

~~~text
secret         = ctx.Export(ASCII(response label), 32)           # 32 = max(Nn, Nk)
response_nonce = 32 random bytes
prk            = HKDF-SHA384.Extract(salt = enc || response_nonce, ikm = secret)
key            = HKDF-SHA384.Expand(prk, ASCII("key"), 32)
nonce          = HKDF-SHA384.Expand(prk, ASCII("nonce"), 12)

response = response_nonce || chunk ... || final chunk
  chunk i       = vec(AES-256-GCM.Seal(key, nonce XOR i, "", plaintext))
  final chunk i = varint(0) || AES-256-GCM.Seal(key, nonce XOR i, "final", plaintext)
~~~

The chunk counter i starts at 0. `nonce XOR i` takes i as a 12-byte big-endian number. The
plaintexts, joined in order, give one Binary HTTP response. Chunk 0 holds the whole head of
the response, with its informational responses **[own O9]**, as in a request.

The server seals at most one response for each request, and sends no refusal after it seals a
chunk. A second response with the same response_nonce would use the same key and chunk nonces: a
person who knows one plaintext could then read the other.

The server can send a refusal before the request ends. A client that reads a reply before the end of
its upload stops the upload ([deviation D1](#deviation-d1)).

A reply is SSE when all of these are true **[own O9]**. Each other reply is finite.

- The status is 200, and the method is not HEAD.
- There is no content-length.
- The Content-Type value, before any parameter and after trimming space and tab, equals
  `text/event-stream` without case.

The reader releases the content in one of two ways (chunked-08, section 7.1, permits early
processing):

- **Finite reply:** hold the content until the final chunk and the **outer EOF** pass.
- **SSE:** a reader can release the content of each chunk as soon as the chunk opens. With zstd, it
  decodes the frames as one stream and releases the bytes that each chunk completes. The stream as a
  whole still fails if the final chunk or the outer EOF is missing, or if the last frame is cut. The
  engine does not check where events start and end; the caller parses them under the [SSE
  rules](https://html.spec.whatwg.org/multipage/server-sent-events.html).

## The HTTP message inside

Each message is Binary HTTP (RFC 9292). The control data of a request is the method, the scheme
(`https` only **[own O9]**), the authority, and the path. The control data of a final response is its
status, from 200 to 599 (RFC 9292, section 3.5).

### Form of the message

| Part | Writer | Reader |
| --- | --- | --- |
| Form | Indeterminate length (RFC 9292, section 3.2): framing indicator 2 for a request, 3 for a response | Also accepts the known-length form, as chunked-08, section 3, says |
| End | Ends the content and sends an empty trailer section | Also accepts a message that ends after its control data, after its header section, or after its content with the varint(0) that ends it (RFC 9292, sections 3.1, 3.2, and 3.8; RFC 9458, appendix A, uses this form) |
| Trailer fields | Sends none | Refuses them **[own O9]**, because the adapters have no place for them |
| Padding | Sends none | Accepts 0x00 bytes (RFC 9292, section 3.8), and refuses each other byte |

A [socket](#socket) has stricter rules. The format adds no padding, so an observer sees the lengths:
see the [visibility table](README.md#what-observers-can-see).

### Head and fields

- **Size:** the head of one message has at most 48 KiB **[own O9]**, from the framing indicator to
  the end of the header section.
- **Names and values:** see the [field rules](#method-target-and-field-rules).
- **Pseudo-fields:** only `:protocol` **[own O9]**, exactly once, only in a socket request, and
  before the other fields (RFC 9292, section 3.6; RFC 8441, section 4, where it is single valued).
- **date:** each request has exactly one `date` field. RFC 9458, section 6.5.1, makes it a SHOULD;
  this format requires it **[own O9]**. It counts in the field limits.
  - A writer sends it in the IMF-fixdate form (RFC 9110, section 5.6.7, a MUST). The library writer
    adds it from the time of the call, and refuses a `date` field of the app.
  - A reader accepts the three forms of RFC 9110, section 5.6.7.
  - A reader refuses a date that does not exist, such as 30 February or hour 24, and a day name that
    is not the day of the date (RFC 5322, section 3.3). It also refuses second 60, even at 23:59
    **[own O9]**; RFC 9110, section 5.6.7, permits 23:59:60 for a leap second.
- **Order of the library writer:** `:protocol` on a socket, then `date` in a request, then the app
  fields, then `content-encoding`. A reader accepts each order, except that `:protocol` comes first.
- **Informational responses** (RFC 9292, section 3.5.1) have a status from 100 to 199. A reader
  checks their field names and values, refuses a content-length (RFC 9110, section 8.6, forbids it
  to a server), and drops them.

### Compression with zstd

A writer can compress the content with zstd (RFC 8878). It then sends `content-encoding: zstd`. The
library writer refuses a `content-encoding` field of the app. It does not look at
`accept-encoding` **[own O9]**, because each reader of this format knows zstd. RFC 9110, section
12.5.3, says that a server SHOULD obey that field.

A head is never compressed, and neither is the content of a socket that the app accepted: a
`content-encoding` in a socket request is a bad head, and a client refuses a 200 reply that has one
**[own O9]**. A reply of the app that refuses the socket is a finite reply, and can have zstd.

A writer obeys these rules:

- A finite body is one zstd frame **[own O9]**. An SSE body has one zstd frame for each event
  **[own O9]**: no event compresses against another, so the size of one event tells nothing about the
  data of another. An event is its lines and the blank line that ends it.
- Each zstd frame of an SSE body starts in a new chunk. A frame that is longer than a chunk goes on
  in the next chunks, and no chunk has bytes of two frames **[own O9]**.
- The window of a frame is at most 8 MiB (2^23 bytes): RFC 9659, section 3, says that an encoder MUST
  NOT need a larger one.
- If there was no event, the final chunk holds one empty zstd frame, because zstd content has at
  least one frame (RFC 8878, section 3.1).

A reader obeys these rules:

- It compares the value of `content-encoding` without case (RFC 9110, section 8.4.1). It refuses
  each other or second content coding **[own O9]**.
- It decodes one or more frames, in each chunk layout. It refuses content with no frame, a frame
  that is cut, a Dictionary_ID that is not zero, and a skippable frame **[own O9]**. RFC 8878,
  section 3.1.2, has a decoder pass over a skippable frame.
- It accepts each window up to 8 MiB (2^23 bytes), the 8 MB of RFC 9659, section 3, and refuses a
  larger one. In a single-segment frame, the window is the content size. Read the window in the
  frame header: a zstd library can decode a whole frame before it checks its own window limit.
- It gives the app the decoded content, without `content-encoding` and `content-length`. After
  the whole content, it can add a `content-length` with the decoded size (RFC 9110, section 8.6).

The library writers compress at level 3:

- A finite body of at least 64 bytes, if zstd makes it shorter.
- An upload, unless its content-length is under 64 bytes.
- Each SSE event. The writer changes CR and CRLF to LF, and drops a last event with no blank line.

They do not compress a refusal of the server.

### Lengths and body limits

- **content-length with zstd:** the field counts the content as it is in the Binary HTTP message,
  after zstd coding (RFC 9110, section 8.6). A writer that compresses sets it to the coded length or
  leaves it out. A reader checks a present value against the coded length.
- **Other app fields with zstd:** both sides leave them as they are. So `content-range` and `etag`
  describe the decoded content **[own O9]**; in RFC 9110, sections 8.4 and 14.1.2, they describe the
  coded content.
- **Body limits:** a limit of [Current engine limits](#current-engine-limits) counts the content
  after zstd decoding. The coded content and the padding together have at most `2 * limit + 1 MiB`
  **[own O9]**: a writer that sends small parts at once adds some bytes to each. Without this second
  rule, empty zstd blocks and padding would cost work up to the 64 GiB limit of the key. An SSE
  reply has neither limit; only the key limits of [Cipher suite](#cipher-suite) bound it.
- **HEAD, 204, 205, and 304:** the reply has no content (RFC 9110, sections 9.3.2, 15.3.5, 15.3.6,
  and 15.4.5) and no `content-encoding` **[own O9]**. For HEAD, RFC 9110, section 9.3.2, lets a
  server leave out a field only if it finds the value while it makes the content.
- **content-length with HEAD and 304:** a writer sends the `content-length` of the app as it is, and
  a reader checks its form, not its value. This value counts the bytes before zstd **[own O9]**. RFC
  9110, section 8.6, forbids it: the value MUST be the length of the content that the reply to a GET
  would have, here after zstd.

### Method, target, and field rules

A writer and a reader check these rules in each app message:

- **Method:** exactly GET, POST, PUT, PATCH, DELETE, HEAD, or OPTIONS in uppercase ASCII
  **[own O9]**. Each other method is a bad head, with status 400; RFC 9110, section 9.1, says that an
  origin server SHOULD reply 501. A socket request has the method CONNECT instead; see
  [Socket](#socket).
- **Authority:** not empty, only bytes 0x21..0x7e, with no user information. These rules are stricter
  than RFC 3986 and RFC 9292 **[own O9]**:
  - The host is an RFC 3986 reg-name, a valid numeric IPv4 address, or a bracketed IPv6 or IPvFuture
    literal. A reg-name has no percent escape. A four-part host made only of digits and dots must be
    an IPv4 address with no leading zeros.
  - A decimal port is optional. It has at least one digit and can have leading zeros; its value must
    fit 0..65535.
- **Path:** it starts with `/`, or is exactly `*` for OPTIONS only **[own O9]**:
  - The raw bytes are 0x21..0x7e with valid percent escapes, no `#`, and no backslash. RFC 3986,
    section 3.3, permits fewer: not `"<>[]^{|}` and not the backtick.
  - The part before `?` has no encoded slash. After percent decoding, it must be UTF-8 with no
    control byte (0x00..0x1f or 0x7f), no backslash, and no `.` or `..` segment.
  - No check looks at the decoded bytes of the query.
- **Field name:** a nonempty HTTP token (RFC 9110, section 5.1) in lowercase **[own O9]**: `a` to
  `z`, `0` to `9`, and ``! # $ % & ' * + - . ^ _ ` | ~``. RFC 9292 does not forbid capitals; RFC
  9113, section 8.2.1, forbids them in HTTP/2. Ordered duplicate fields stay separate. Who joins two
  `cookie` fields puts a semicolon between them, not a comma (RFC 9292, section 3.6).
- **Field value:** only tab or ASCII 0x20..0x7e **[own O9]**. RFC 9110, section 5.5, also permits
  bytes 0x80..0xff, and says that a recipient SHOULD take them as opaque data. There is no space or
  tab at the start or the end (RFC 9292, section 3.6, with RFC 9113, section 8.2.1).
- **Refused names:** these 12 names fail in either message **[own O9]**: `connection`, `expect`,
  `host`, `keep-alive`, `proxy-authenticate`, `proxy-authentication-info`, `proxy-authorization`,
  `proxy-connection`, `te`, `trailer`, `transfer-encoding`, and `upgrade`. RFC 9292, section 3.6,
  says that the fields of RFC 9110, section 7.6.1, "SHOULD be removed" but "do not cause a message
  to be invalid", and RFC 9458, section 5.1, has the gateway refuse `expect: 100-continue`. RFC
  9110, section 9.3.6, says that a client MUST ignore `transfer-encoding` in a 200 reply to CONNECT;
  here the client refuses that reply.
- **content-length:** at most one field, with one ASCII decimal value and no leading zero
  **[own O9]**. It equals the length of the content, with these exceptions:
  - In a reply to HEAD and in status 304: see [Lengths and body limits](#lengths-and-body-limits).
  - Status 204 forbids it, and 205 permits only zero, also in a reply to HEAD.
  - A socket request and its 200 reply have none (RFC 9110, section 8.6, for the reply; **[own O9]**
    for the request). A client ignores one in that reply (RFC 9110, section 9.3.6).
- **content-type:** a reply has at most one field (RFC 9110, sections 5.3 and 8.3). A reader refuses
  two **[own O9]**.

## Server steps, replay and time

The server does these steps in this order (RFC 9458, sections 5.2 and 6.5). On a socket, steps
7 and 8 are different; see [Socket](#socket).

1. **Parse** hdr, enc, and chunk 0 only, under the [chunk rules](#chunks). The enc has 1665 bytes,
   whatever the suite in hdr.
   - Bad bytes: a plain 400.
2. **Open chunk 0.** Find the key by key_id and the PSK by PSK ID. Read the clock and draw the
   response nonce. Then open chunk 0 with SetupPSKR.
   - An unknown key ID or PSK ID, another suite, or a chunk 0 that does not open: a plain 422 with
     no body (RFC 9458, section 6.4). The reply does not say which check failed.
3. **Check the head** in chunk 0. Do each check that needs no later chunk: the framing, the control
   data, the fields, one `date` field, the content coding, and the form of content-length. From here,
   each error goes in an encapsulated response (RFC 9458, section 5.2).
   - A bad head: 400.
4. **Check the time.** Let t be the time of the `date` field, and now the trusted Unix time of the
   server.
   - The field does not parse, or `t > now + 30`, or `now >= t + 330` **[own O9]**: the date refusal
     below.
5. **Reserve the replay ID** `SHA-256(enc)` in the one replay store of all workers that hold the
   key, until `t + 330` plus the largest clock difference between those workers and the store
   **[own O9]**. RFC 9458, section 6.5.1, keeps enc for this. Then read the clock a second time.
   - The store gives no clear yes, for example because the ID is there already: 409 **[own O9]**.
   - The second reading is at or after `t + 330`: 409 **[own O9]**.
   - The store or the second reading fails: 503 **[own O9]**.
6. **Check the target.** Compare the authority with the server policy: the authority that the
   operator set, or that of the outer request. Check the path too, or leave it to the routes of the
   app. Compare two authorities in their normal form:
   - The host has no case, and port 443 is the default (RFC 9110, section 4.2.3).
   - A name has its ASCII form of IDNA2008 (RFC 5891, section 5).
   - An IPv6 address counts by its value **[own O9]**.
   - Port 0, and a host that is neither an address nor a valid IDNA2008 name, match no policy
     **[own O9]**.
   - A mismatch: 421 (RFC 9110, section 15.5.20).
7. **Open each later chunk** in order. Check the final chunk, the outer EOF, and the whole
   message.
   - A later chunk that does not open, a bad chunk length, a missing final chunk, bad framing,
     trailer fields, bad zstd content, content that does not agree with its content-length, or a
     body over its limit: 400 while the outer exchange can still carry it. Otherwise the server ends
     the outer exchange.
8. **Call the app.** Only then give the request to it.
   - An app fault: 500.

If the server itself fails before chunk 0 opens, it gives a plain 503 with no body, or closes
the outer WebSocket with 1011: for example if its clock, its random source, or the PSK lookup
fails, or if the lookup gives a PSK that the [PSK rules](#protected-request) refuse.

An encapsulated refusal is one final chunk. It has no fields and no content, except these two:

- **Date refusal** (RFC 9458, section 6.5.2): status 400, a `date` field with the server time,
  then `content-type: application/problem+json` (RFC 9457), and this content, with no other byte:
  `{"type":"https://iana.org/assignments/http-problem-types#date","title":"date field in request outside of acceptable range"}`
  In reply to HEAD, the refusal has the two fields and no content (RFC 9110, section 9.3.2). The
  title is that of the example in RFC 9458. The registered title is "Date Not Acceptable".
- **Version refusal** on a socket: status 400 and `sec-websocket-version: 13`.

The library adds a `date` to no other reply **[own O9]**. RFC 9110, section 6.6.1, makes it a MUST
for an origin server in each 2xx, 3xx, and 4xx reply; an app can set its own.

A client does not send a request again by itself (RFC 9458, section 6.5), with one exception: after
a date refusal, it can make one new try (RFC 9458, section 6.5.2). The new request has a new
encapsulation and the `date` value of the refusal. The client keeps no clock offset for later
requests. The library clients do not make this try themselves.

## Socket

The outer WebSocket carries the chunks **[own O7]**. The content inside is one extended CONNECT
exchange with RFC 6455 frames **[own O6]**. For this long use, see [deviation D1](#deviation-d1).

### Outer WebSocket

The client opens a WebSocket (RFC 6455, RFC 8441 on HTTP/2, or RFC 9220 on HTTP/3) on the endpoint
with the subprotocol `hpke-http-6`. The server refuses an opening that does not offer this
subprotocol. If the server does not select it, the client sends nothing, and closes the outer
WebSocket with 1000. A browser adds `Origin` to the opening, and can add its cookies for the endpoint
host: this format uses neither. Each outer message is binary and holds exactly one chunk with
its varint prefix. Joined in order, the messages of each direction give the exact bytes of the
protected request and response above, with the socket labels.

A message limit of 67,485 bytes at the server and 65,588 bytes at the client is enough for each
message: hdr and enc, or the response nonce, with the largest chunk.

### Request and frames inside

The request is a Binary HTTP extended CONNECT request (RFC 8441, section 4). Its method is
CONNECT, and it has these fields:

- `:protocol: websocket`, first and exactly once.
- `date`.
- `sec-websocket-version: 13` (RFC 8441, section 5; RFC 6455, section 4.1). A request without
  exactly one such field is a bad head in step 3. If the head has no other fault, another value
  gives the version refusal (RFC 6455, sections 4.2.2 and 4.4). A 426 would need an `Upgrade` field
  (RFC 9110, section 15.5.22).
- The app fields, such as `sec-websocket-protocol`, `origin`, and cookies. The library adds no
  `origin`, but RFC 6455, section 4.1, makes it a MUST for a browser **[own O9]**: here the PSK
  authenticates the client.

After the head, the content holds RFC 6455 frames, as if the stream were the TCP connection (RFC
8441, section 5). Each client frame is masked with a new mask key, and no server frame is masked
(RFC 6455, sections 5.1 and 5.3). There is no RFC 6455 extension.

### Layout of the chunks

~~~text
client message 0 : hdr || enc || chunk 0        chunk 0 = Binary HTTP head of the CONNECT request
server message 0 : response_nonce || chunk 0    chunk 0 = Binary HTTP response head with status 200
  or, to refuse  : response_nonce || final chunk 0 = one whole Binary HTTP response with a
                   status that is not 2xx: head, content (not RFC 6455 frames), end of content,
                   no trailers
each later message: one chunk = one Binary HTTP content chunk = exactly one RFC 6455 frame
end of a direction: the final chunk = the RFC 6455 Close frame in a content chunk,
                    then varint(0) (end of content) and varint(0) (no trailers)
~~~

- Each direction of a socket that the app accepted is one message in the indeterminate-length form,
  with exactly the chunks above **[own O7]**.
- Because one chunk holds one frame **[own O7]**, a client frame has at most 65,524 bytes of payload
  and a server frame 65,528.
- A writer sends a longer text or binary message in fragments (RFC 6455, section 5.4). A side that
  joins such a message has a limit for it, and ends the socket with Close 1009 if the message is
  longer (RFC 6455, section 7.4.1).
- Each exchange and each direction has its own key, so no chunk can move to another exchange or go
  back to its sender.

### Opening

1. The client sends chunk 0. It sends nothing more before server chunk 0 opens with status 200
   (RFC 6455, section 4.1).
2. The server does steps 1 to 6 of [Server steps](#server-steps-replay-and-time). In place of a
   plain 400, 422, or 503, it closes the outer WebSocket with 4400, 4422, or 1011. In step 3, these
   are a bad head too: a final chunk 0, because more client chunks must follow it; a chunk 0 with
   more than the head; and a head in the known-length form.
3. In place of steps 7 and 8, the server asks the app.
   - The app accepts: the server sends server chunk 0 with status 200. Then it gives the later frames
     to the app as they open.
   - The app refuses: the server sends the whole reply of the app, with its fields and content, in a
     final chunk 0. The status is from 300 to 599. The whole reply, after zstd, must fit this one
     chunk: a client refuses a longer one.
   - The app fails, or ends with no answer: an encapsulated refusal with 500.
   - After this reply or an encapsulated refusal, the server closes the outer WebSocket with 1000. It
     does not wait for the client.
4. The client accepts the two answers in the layout above. After each other one, it sends nothing
   inside and closes the outer WebSocket with 4400: for example after a status from 201 to 299
   **[own O9]** (RFC 9110, section 9.3.6, takes each 2xx as a success), a refusal in a chunk that is
   not final, or a subprotocol or an extension that the client did not ask for (RFC 6455, section
   4.1).

### End

- Each direction ends with a final chunk. After it, a side sends nothing more, also no Pong for a
  later Ping **[own O7]**. A side that gets a Close replies with its own final
  chunk (RFC 6455, section 5.5.1). After both final chunks, the server closes the outer
  WebSocket with 1000.
- An app that fails after the 200 gives Close 1011, and the outer WebSocket closes as after each
  other Close.
- An outer close with no final chunk is a cut. The app sees a cut, not a normal close.

### Time limits

| Limit | Counted from | What happens |
| --- | --- | --- |
| 10 seconds **[own O9]** | The outer opening | If chunk 0 of the client did not come, the server closes the outer WebSocket with 4408. |
| Set by the client | The start of the outer opening | The client ends its wait for server chunk 0, and closes the outer WebSocket with 1000. |
| 20 seconds **[own O9]** | The last outer message from the peer, from server chunk 0 on | A side sends an RFC 6455 Ping inside, and then one each 20 seconds until a message comes. If none came 20 seconds after the third Ping, it closes the outer WebSocket with 4408 **[own O9]**, and the app sees a cut. |
| 80 seconds **[own O9]** | The Close of the app, and then each message that goes out before the final chunk | If the peer takes no message in this time, the side closes the outer WebSocket with 4408. The app of the peer can be slow, so this is the time for a silent peer. |
| 10 seconds **[own O9]** | A Close or a fault of the peer, a message that is too long, or the Close 1001 of the last row | The side sends no more messages of the app. If its final chunk does not go out in this time, it closes the outer WebSocket with 4408, or with 4400 after a fault. This limit replaces the 80 seconds. |
| 10 seconds **[own O9]** | The final chunk that a side sent | If the final chunk of the peer did not come, the side closes the outer WebSocket with 4408. A protocol fault ends the wait. |
| One hour **[own O9]** | Server chunk 0 | Before this limit, or the key limits of [Cipher suite](#cipher-suite), the server sends Close 1001 inside. The Python middleware starts 30 seconds before the hour: 10 for its final chunk, 10 for that of the peer, and 10 for the outer close. The client can then open a new socket. |

A side that cannot see when a message goes out, such as a client in a browser, gives all messages
and the final chunk to its platform at once. Then only the time for the final chunk of the peer
counts. If the peer does not read, its connection can stay open until it leaves.

### Protocol faults

- **Outer message:** a text message, a message that is not exactly one chunk under the [chunk
  rules](#chunks), a message after the final chunk, or a later chunk that does not open. Also a
  client message before server chunk 0: the server then sends no chunk, and only closes with 4400.
- **Layout:** a Close frame in a non-final chunk; a final chunk without a Close; a chunk that holds
  zero frames, two frames, or part of a frame; trailers; padding; or a missing varint(0) at the end.
- **Frame that RFC 6455, section 5, forbids:** a wrong mask bit, a reserved bit or opcode, a length
  that is not in its shortest form, a control frame over 125 bytes or in fragments, a fragment out
  of order, a Close body of one byte, or a Close reason that is not UTF-8.
- **Close code:** each code other than 1000 to 1003, 1007 to 1014, and 3000 to 4999 (RFC 6455,
  section 7.4, and its IANA registry) **[own O9]**.
- **Text:** a text message that is not UTF-8 (RFC 6455, section 8.1). The fault is the first frame
  after which the message cannot be valid UTF-8.

After a fault, a side that can still send puts a Close in its final chunk (RFC 6455, section 7.1.7,
a SHOULD). For the server, RFC 9458, section 5.2, asks the same: an error after decapsulation goes
inside. The code is 1007 for the text fault and 1002 for each other fault (RFC 6455, section 7.4.1).
Then the side closes the outer WebSocket with 4400.

### Outer close codes

The outer codes are 1000, 1011, and the range 4400 to 4499 **[own O9]**. The table has each code that
a side sends; a client takes each other code of the range as an error of the server too. After the
socket opens, no outer code reaches the app.

| Code | Meaning |
| --- | --- |
| 1000 | The socket ended with both final chunks, the app refused it, the server sent an encapsulated refusal, or the client left |
| 1011 | The server failed before chunk 0 opened, or a side failed later (RFC 6455, section 7.4.1; its erratum 3227 permits the code to a client) |
| 4400 | Bad bytes, or a protocol fault |
| 4408 | A timeout |
| 4422 | The key ID, the PSK ID, or the suite is unknown, or chunk 0 does not open |

### Deviation D1

chunked-08, section 7.2, says that applications that need interactivity "SHOULD avoid" chunked
Oblivious HTTP, and names TLS in CONNECT as another way. For each interactive application, it
recommends an analysis that says why the loss of privacy is acceptable. Section 1.1 says that
chunked Oblivious HTTP is "not intended to be used for long-lived sessions" or in place of a proxied
TLS session.

This is the part of the analysis that is the same for all apps:

- **Round-trip time:** in section 7.2, the gateway and a network observer can measure the round-trip
  time of the client. RFC 9458, section 6.5.2, says that such a delay might show something about the
  location of the client. Here the gateway is the application server, and there is no relay (D2).
  The proxy, and an observer of the connection of the client, can already measure this time and see
  the IP address of the client. Behind a proxy, interactive use also shows this time to the server,
  which knows the client by its PSK ID, and to an observer between the proxy and the server.
- **Linking:** the server can link the requests of a client; see D2 in [Own parts](#own-parts).
- **Upload:** a client that reads a refusal before the end of its upload stops the upload. This is
  interactive too: the server and an observer can measure the round-trip time from it.
- **Replay:** section 7.2 says that interactive use does not reduce the risk of a replay, unless the
  server checks that the client is live. This format does not check it: the client chunks do not
  depend on the response nonce. Only the `date` field and the replay store stop a copy of a request
  or of a whole socket, so the [server duties](README.md#server-duties) say what to do if the store
  loses IDs. An app that needs more can send a random value on the socket, and wait until the client
  sends it back.
- **Forward secrecy:** each direction has one key for the whole socket, and chunked-08, section 7,
  says that it "does not add forward secrecy between chunks". A thief of the server key and the PSK
  can read each saved socket, short or long, just as it can read each saved call. [Key
  rotation](#key-rotation) bounds this, and so does a new PSK if both sides delete the old one.
- **Long use:** the one-hour limit and the limits of [Cipher suite](#cipher-suite) bound the use of
  one key. The one-hour limit also bounds the time that a socket goes on after you remove its PSK or
  its server key. An SSE reply can be long too, and has only the limits of Cipher suite. But it is
  not interactive: the server calls the app after the whole request, so the client sends nothing
  more.
- **TLS inside:** a TLS 1.3 connection in the content, with a fresh key exchange and no 0-RTT data,
  has forward secrecy, and stops a replay with the random value of the server ([RFC
  9846](https://www.rfc-editor.org/rfc/rfc9846.html), section 2.3 and appendix F.1). The outer TLS
  does not help: the proxy that ends it is our attacker. But TLS inside needs a second handshake and
  a TLS library in the browser. If it uses only the PSK, a thief of the server key and the PSK can
  still act as the server on a new socket. To prevent this, it needs one more server credential.

## Errors

The [server steps](#server-steps-replay-and-time) and the [socket rules](#socket) give the
status or the close code of each refusal. Before step 3, the HTTP server can also give other
plain statuses, such as 415 for a wrong Content-Type. The library does not send `ohttp-key` (RFC
9458, section 5.3, a MAY), because a 422 with no body says less.

A client refuses each reply that breaks a rule of this specification, and it releases no partial
finite reply. Errors must not include PSK, private key, or clear payload bytes.

## Current engine limits

These are engine limits, not fields of the format. MiB, KiB, and GiB use powers of 1024.

| Limit | Setting | Default | Hard maximum | Counts |
| --- | --- | ---: | ---: | --- |
| Request body | max_request_bytes | 1 GiB | 4 GiB | Clear content bytes, without zstd |
| Whole body or message | max_body_len | 8 MiB | 64 MiB | Clear body bytes, without zstd |
| Header size | max_header_bytes | 16 KiB | 48 KiB | Sum of name and value bytes per message, with its informational responses |
| Header count | max_header_count | 64 | 256 | Pairs per message, with its informational responses |
| Target size | max_target_len | 8 KiB | 8 KiB | Authority plus path bytes |
| PSK ID | None | 255 bytes | 255 bytes | Minimum 1 byte |

`max_body_len` limits each of these: a finite reply, one SSE event that the server writes, one
joined text or binary message of a socket, and a request body that the library holds whole
(`Client.protect` and `read_to_end`). Such a request body must fit both body limits.

A setting can be zero, except max_request_bytes, whose minimum is one byte. Whatever the limits, a
writer and a reader refuse a head over 48 KiB. No engine limit covers one SSE event in a reader: an
app that joins an event sets its own limit.

## Own parts

| ID | Part | What the RFCs and drafts say |
| --- | --- | --- |
| O1 | PSK mode in place of base mode | RFC 9458 uses base mode. RFC 9180, section 5.1.2, defines PSK mode. hpke-06, section 9.1.1, names a proof of it, AJKL23, and section 9.1.2 says that it also holds with a post-quantum KEM. The proof does not cover a context with many chunks, or Export: section 9.1.1 of hpke-06 leaves these to "future work". Without PSK mode, the private server key alone opens messages, and anybody can make them with the public key. |
| O2 | The PSK ID field after the header | RFC 9458, section 4.1, has no field for it |
| O3 | Labels, media types, the subprotocol name, and three PEM labels | RFC 9458, sections 4.5, 4.6, and 6.4, ask for new ones. The media types are in the vendor tree (RFC 6838, section 3.2), and none of the names is registered with IANA. RFC 7468 has no label for the three files. |
| O6 | CONNECT and RFC 6455 frames inside Binary HTTP | RFC 9292, section 6: CONNECT needs "additional mechanisms" |
| O7 | One chunk for each outer WebSocket message, one frame for each chunk, the Close frame in the final chunk, only the head in chunk 0, and one Binary HTTP form with no padding | chunked-08, section 6, and RFC 9292, section 3, permit other layouts. Two rules go against a MUST: a reader refuses a message that leaves out its last zeros (RFC 9292, section 3.8), and a side sends no Pong after its own Close (RFC 6455, section 5.5.2). |
| O8 | A signed key record with a lease and an end date | RFC 9458, section 3: the key configuration MUST be authenticated, and the way is open. The key GET of RFC 9540, section 6, has no signature, so only TLS can protect it, and our attacker can change what TLS carries. |
| O9 | Parameters: see [the list](#parameters-of-o9) | The RFCs and drafts leave these values open, or permit more. Where one goes against its source, the text at its mark says so. |
| D1 | Interactive and long use of chunked OHTTP: a socket, an upload that stops when a reply comes, and a long SSE reply | A SHOULD of chunked-08, section 7.2, and the scope in its section 1.1, with the analysis in [Deviation D1](#deviation-d1) |
| D2 | No relay | RFC 9458, section 2.1, and chunked-08, section 1.1, need an Oblivious Relay. Here the client sends to the server itself, so the server sees the address of the client and can link its requests. The PSK ID names the client in any case, also to a proxy: RFC 9458, section 6.1, says that the request to the relay MUST NOT hold such information unless the relay removes it. For the same reason, nothing here stops a server key made for one client only, but RFC 9458, section 7, says that an application MUST mitigate tracking by such client configurations. |

### State of the analysis

We know of no computational proof of PSK mode inside RFC 9458 (O1), and no outside reviewer has
checked this specification.

The replay check compares SHA-256(enc), so it must not be possible to make a second enc with the same
shared secret. Our own argument: an attacker who finds one without the server private key breaks the
IND-CCA security of the KEM, or the key schedule of HPKE. Against a thief of this key who has no PSK,
two binding properties of the KEM are enough: LEAK-BIND-K-CT for the second enc, and LEAK-BIND-K-PK,
so that a request does not open with another server key. hpke-pq-05, section 7, claims both for its
hybrid KEMs. There is no full proof yet: hybrid-kems-12, section 6.4.2, gives an informal reason, and
its [shepherd](https://datatracker.ietf.org/doc/draft-irtf-cfrg-hybrid-kems/shepherdwriteup/) asked in
October 2026 for a correction, because one seed makes the ML-KEM key and the P-384 key, as here.

### Parameters of O9

| Subject | Parameters |
| --- | --- |
| Time and replay | SHA-256(enc) as replay ID, kept until t + 330 s plus the largest clock difference; 30 s and 330 s; 409 for a replay or a late reserve; 503 for a store or a second clock reading that fails; a required date in a request, and none added to a reply; no second 60 in a date |
| Chunks | The head of each message in chunk 0; 64 KiB chunks; 2^32 chunks and 2^36 bytes for each key |
| Keys and PSKs | Rotation each 24 hours; a key ID used again only after its private key is deleted; a PSK of at least 32 bytes that differs from its ID |
| Method and target | Seven methods; `https` as the only scheme; stricter authority rules; our own path rules; no policy for port 0 or for a host that is not an IDNA2008 name; an IPv6 address by its value |
| Fields | A 48 KiB head; stricter field name and value rules; 12 refused field names; one Content-Type field in a reply; the test for an SSE reply; only the `:protocol` pseudo-field; no trailers |
| content-length and content-encoding | No leading zero; no content-length and no content-encoding on a socket; the app's content-length for HEAD and 304; no content-encoding for them, 204, and 205 |
| zstd | The only content coding; no use of `accept-encoding`; app fields that describe the decoded content; no dictionary; no skippable frame; one frame for each finite body and for each SSE event; no chunk with bytes of two SSE frames; at most `2 * limit + 1 MiB` of coded content and padding |
| Socket | Status 200 as the only 2xx; no `origin` from the library; no other Close codes; outer codes 1011 and 4400 to 4499; 10 s for chunk 0, for a final chunk that must go out at once, and for the final chunk of the peer; 80 s for each message that waits in front of the Close of an app; a Ping after each 20 s and a close after three; one hour |

## Test data

An [independent program](python/tests/ohttp_v6.py), written from this specification with another
cryptography library and without the engine, makes the vectors of this format, and the tests of
the engine read them. The text above is the format; use the vectors to check an implementation.

- [ohttp-rfc.json](rust/hpke-http/tests/vectors/ohttp-rfc.json): RFC 9458, appendix A;
  chunked-08, appendix A; RFC 9292, figures 8, 9, and 11; and RFC 9180, appendix A.1.2 (PSK
  mode), byte for byte. These vectors use X25519, SHA-256, AES-128-GCM, and the RFC labels.
- [protocol-v6.json](rust/hpke-http/tests/vectors/protocol-v6.json): this format, with its
  labels and its PSK ID field. Joined, the `request_chunks` of a case give its HTTP body, and
  the `request_plaintexts` its Binary HTTP message.
  - `cases`, with each key and nonce: a request in one chunk with a finite reply (`finite`), an
    upload in three chunks (`upload`), an SSE reply (`sse`), one with an event that is longer than a
    chunk (`sse-long-event`), one with no event (`sse-no-event`), and a socket in both directions
    (`socket`). Their `fields` are the fields in the message.
  - `requests`: requests with their result, for steps 1 to 7 of HTTP and steps 1 to 6 of a
    socket. One server with one replay store and the policy `api.example.test` reads them in the
    order of the file. The `result` of an entry is one of these:
    - `plain`: the entry gives the outer status.
    - `close`, on a socket: the entry gives the outer close code.
    - `encapsulated`: the entry gives the reply, its fixed response nonce, and the reply bytes.
    - `admitted`: the entry gives the fields that the app gets, and the SHA-256 of the decoded
      content.
  - `replies`: replies that use the keys of the case `finite` and the `method` of the entry. An
    `accepted` entry gives the fields that the app gets, the decoded content, and `sse`: whether
    the reply is SSE.
  - `socket_streams`: the messages of a client on an admitted socket. The result is `closed`,
    `cut`, or `fault`. A fault has the number of the bad message, from 0, and
    `inner_close_code`, the code of the Close frame that answers it. The entry has no code if
    the server has already sent its final chunk, because it replied to a Close.
  - Set the engine limit `max_header_bytes` to the value of an entry that has one, so that the
    entry shows the 48 KiB limit of the head.

  Not each rule of this specification has an entry. For example, the file has none for timeouts, a
  store that fails, the body limits and the other engine limits. For server chunk 0 of a socket and
  the frames of a server, it has only the good case `socket`.
- [key-discovery-v4.json](rust/hpke-http/tests/vectors/key-discovery-v4.json): HHKD v4
  records and the key files.
- The [KEM vectors](rust/hpke-http/tests/vectors/mlkem1024-p384.json) of hpke-pq-05 and
  concrete-hybrid-kems-04. They also have one PSK-mode vector from pull request 63 of the hpke-pq
  repository, which closed without a merge.
- The [signature vectors](rust/hpke-http/tests/vectors/mldsa87-ecdsa-p384.json) of RFC 10073.
