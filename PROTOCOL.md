# hpke-http protocol

This specification defines the format hpke-http/6: the protected requests, replies and
sockets, the signed server key records (HHKD v4), and their HTTPS exchange. Package version
6 uses it in Rust, Python, and TypeScript. There is one cipher suite, no older format, no
negotiation, and no fallback.

The format is a profile of published texts. Each step comes from a text, with its section. A
part that is ours has the mark **[own Ox]**, and [Own parts](#own-parts) lists each one with
its reason. No key step is ours.

| Text | Used for |
| --- | --- |
| [RFC 9180](https://www.rfc-editor.org/rfc/rfc9180.html) and [hpke-06](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-hpke-06) | HPKE: PSK mode (5.1.2), Export (5.3), sequence limits (5.2) |
| [hpke-pq-05](https://datatracker.ietf.org/doc/html/draft-ietf-hpke-pq-05), [hybrid-kems-12](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-hybrid-kems-12), [concrete-hybrid-kems-04](https://datatracker.ietf.org/doc/html/draft-irtf-cfrg-concrete-hybrid-kems-04) | The KEM MLKEM1024-P384 |
| [RFC 9458](https://www.rfc-editor.org/rfc/rfc9458.html) | Oblivious HTTP: key configuration (3), request (4.1, 4.3), response (4.4), errors (5.2), replay and time (6.5) |
| [chunked-08](https://datatracker.ietf.org/doc/html/draft-ietf-ohai-chunked-ohttp-08) | Chunked Oblivious HTTP: chunks (3, 4, 6.1, 6.2) |
| [RFC 9292](https://www.rfc-editor.org/rfc/rfc9292.html) | Binary HTTP: the HTTP message inside |
| [RFC 8441](https://www.rfc-editor.org/rfc/rfc8441.html), [RFC 6455](https://www.rfc-editor.org/rfc/rfc6455.html) | The socket inside: extended CONNECT, frames |
| [RFC 10073](https://www.rfc-editor.org/rfc/rfc10073.html) | The signature of the key record |
| [RFC 9000, section 16](https://www.rfc-editor.org/rfc/rfc9000.html#section-16), [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878.html), [RFC 9659](https://www.rfc-editor.org/rfc/rfc9659.html), [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html), [RFC 10036](https://www.rfc-editor.org/rfc/rfc10036.html) | Integers, zstd, the zstd window, HTTP terms, the Incremental field |

Rust owns the wire format. Python and TypeScript use that engine and add HTTP policy for
timeouts, bodies, and CORS. For installation and examples, use the
[Python guide](python/README.md), [TypeScript guide](typescript/README.md), or
[Rust crate guide](https://docs.rs/hpke-http/latest/hpke_http/). To implement the format,
read all sections in order.

## Terms used below

| Term | Meaning |
| --- | --- |
| App or logical message | The HTTP request or reply before encryption or after decryption |
| Outer exchange | The HTTPS request and response, or the WebSocket, that carries the protected bytes |
| Chunk | One encrypted part of a protected message (chunked-08, section 4) |
| Head | The start of a Binary HTTP message: framing indicator, control data, and header section. A response head includes its informational responses. |
| SSE | Server-sent events; a live reply that the reader releases as it arrives |
| Finite reply | A reply that is not SSE; the reader holds it until all checks pass |
| Key lease | The time in which a client can use a public key from a GET to start a POST |
| Root key | An offline signing key. Clients hold its public part and trust the server keys that it signs. |

## Exchange at a glance

The configured outer endpoint is one full HTTPS URL with no user information, query, or
fragment, for example https://api.example.test/protected. The logical target can be another
path on the same origin. A gateway can use another logical origin only when the client and
server set that origin explicitly. A pinned key configuration skips the GET.

~~~text
CLIENT
  key_config = pinned, or GET one HHKD v4 record and check its root signature
  hdr = key_id || suite IDs || vec(psk_id)
  (enc, ctx) = HPKE SetupPSKS(public_key, "hpke-http/6 request" || 0x00 || hdr, psk, psk_id)
  check that the key lease still permits the POST
  POST hdr || enc || chunk 0 (the Binary HTTP head, with a fresh date) || ... || final chunk
  read the outer 200 reply: response_nonce, then chunks
  for a finite reply, hold the content until the final chunk and the outer EOF
  for SSE, release the content of each chunk; still require the final chunk and EOF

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

GET and POST use the **same** configured endpoint URL. A discovery client sends no logical
authorization, cookies, or PSK ID in the GET. The first-party adapters do not follow
redirects for either call. Both calls need HTTPS. A lost reply leaves the app result unknown.

The examples use HTTP/1.1 syntax only to show fields. Angle brackets mark binary body bytes.
HTTP transfer framing and any outer Content-Length describe the outer body.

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

<one encapsulated request, through its final chunk, then outer body EOF>

HTTP/1.1 200 OK
Content-Type: message/vnd.dualeai.hpke-http-res
Cache-Control: no-store
Incremental: ?1

<one encapsulated response, through its final chunk, then outer body EOF>
~~~

- **Status:** a protected reply has outer status 200; its own status is inside. A refusal
  before decapsulation is a plain status with no protected body; see the
  [server steps](#server-steps-replay-and-time).
- **Content-Type:** send one field with the exact value shown above. The Python adapter
  accepts parameters on a protected reply; the Fetch adapter does not.
- **Content-Encoding:** send outer bodies without content coding. Receivers accept an absent
  field or identity.
- **Incremental:** chunked-08, section 3, asks for `Incremental: ?1` (RFC 10036), so that
  proxies send each chunk on at once.

Before the first-party clients read the request body or send the GET, they check the origin
of the app URL. They fold DNS case, use IDNA names, normalize IPv6 and default port 443, and
keep other ports distinct. A gateway needs an explicit client target origin and server
expected authority.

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

These rules hold in both directions (chunked-08, sections 4 and 6):

- The plaintext of a chunk that is not final has 1 to 65,536 bytes; the plaintext of the final
  chunk has 0 to 65,536 bytes **[own O9]**. A reader refuses a larger chunk when it reads the
  length; it does not wait for the bytes.
- A reader treats a non-final chunk with an empty plaintext as a chunk that does not open
  (chunked-08, section 6).
- The final chunk has no length: it runs to the real outer EOF (chunked-08, section 4). A
  reader reads at most 65,552 bytes, the largest plaintext and its tag, after its varint(0);
  more bytes are bad bytes.
- A chunk that is shorter than the 16-byte tag is a chunk that does not open.

## Cipher suite

| Part | Algorithm | HPKE ID | Size |
| --- | --- | --- | --- |
| KEM | MLKEM1024-P384 | 0x0051 | Public key and enc 1665 bytes; private seed and shared secret 32 bytes |
| KDF | HKDF-SHA384 | 0x0002 | Hash 48 bytes |
| AEAD | AES-256-GCM | 0x0002 | Key 32 bytes, nonce 12 bytes, tag 16 bytes |

The KEM joins ML-KEM-1024 ([FIPS 203](https://doi.org/10.6028/NIST.FIPS.203)) and ECDH with
P-384. It stays safe if one of the two is broken. Its definition is not an RFC yet. This
format fixes the bytes of the drafts above. If a later RFC changes the bytes, that form gets
a new format version.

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

Each P-384 point has the uncompressed form: 0x04, x, and y. Refuse all other forms, a point
that is not on the curve, and an ML-KEM key that fails the check of FIPS 203, section 7.2.
The shared_secret goes into the key schedule of RFC 9180 with this suite ID:

~~~text
suite_id = ASCII("HPKE") || 0x0051 || 0x0002 || 0x0002
~~~

One AES-256-GCM key protects at most 2^32 chunks and at most 2^36 bytes (64 GiB) of chunk
plaintext **[own O9]**. Each request and each response has its own key. The peer that
reaches a limit stops with an error.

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
bytes without a change. Read the GET body to its real EOF.

| # | Field | Size | Value |
| ---: | --- | ---: | --- |
| 1 | Magic | 4 bytes | ASCII HHKD |
| 2 | Version | 1 byte | 0x04 |
| 3 | key_config | 1674 bytes | See above |
| 4 | expires_at | 8 bytes | Unix seconds. The key is not valid from this second. |
| 5 | use_for_s | 4 bytes | Positive seconds |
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
   absent or identity Content-Encoding, a body of at most 6422 bytes, and EOF.
2. Check the magic, the version, the key configuration form and its suite, and use_for_s.
3. Check the signature with each root key in the list until one accepts it.
4. Check that the current time is before expires_at.
5. Import the server public key, with the checks in [Cipher suite](#cipher-suite).
6. Use the key during its lease: less than use_for_s seconds, counted from **before** the
   GET, and never at or after expires_at.

Check the lease again just before the POST. If it ended and the body can be read only once,
fail before the POST. The client can keep a checked key for its lease, also with
Cache-Control: no-store on the reply. The record does not name its service, so a client
accepts each key of its roots. Do not use the signature bytes as an identity: a second valid
form can exist.

### Key rotation

Rotation gives the forward secrecy of RFC 9458, section 6.6. Make a new server key at least
each 24 hours **[own O9]**, with the [key change steps](README.md#new-server-key). The server
deletes the private key of an old key when its last lease has ended, plus 330 seconds and a
clock margin. RFC 9458 has an 8-bit key ID, and its section 6.4 says that replacement keys
"can be assigned new key identifiers". With 256 IDs, a server uses a key ID again only after
it has deleted the old private key of that ID **[own O9]**. A client that still holds the old
key then gets 422.

### Key files

Keys are PEM text. The bytes on the network are never PEM.

| PEM label | Content |
| --- | --- |
| PRIVATE KEY | Root private key: PKCS#8, with the ML-DSA seed and the P-384 key of RFC 10073 |
| PUBLIC KEY | Root public key: SubjectPublicKeyInfo of RFC 10073 |
| HPKE-HTTP SERVER PRIVATE KEY | KEM ID, then the 32-byte seed |
| HPKE-HTTP SERVER PUBLIC KEY | The key configuration |
| HPKE-HTTP KEY RECORD | The complete key record |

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
| chunks | To EOF | See below |

The first five fields are hdr. The PSK ID is an **untrusted lookup hint** until chunk 0
opens. Neither ID is secret, but an ID can identify a tenant or a client to an observer.

~~~text
info = ASCII("hpke-http/6 request") || 0x00 || hdr
(enc, ctx) = HPKE.SetupPSKS(public_key, info, psk, psk_id)     # RFC 9180, 5.1.2

request = hdr || enc || chunk ... || final chunk               # chunked-08, 6.1
  chunk       = vec(ctx.Seal("", plaintext))
  final chunk = varint(0) || ctx.Seal("final", plaintext)
~~~

- The info uses the hdr bytes exactly as sent, also the varint width of the PSK ID length. The
  info can have up to 298 bytes, with the socket label; hpke-06, section 7.2.1, asks for
  more than 64 bytes only when the implementation supports them, and both peers are this
  library.
- The client and the server share the PSK and its PSK ID. RFC 9180, section 9.5, asks for a
  PSK with at least 32 bytes of **entropy** and a length of at least Nh, 48 bytes here: make
  each PSK 48 random bytes. The library refuses a PSK of less than 32 bytes, and a PSK that
  equals its ID **[own O9]**.
- The plaintexts, joined in order, give one Binary HTTP request; see
  [The HTTP message inside](#the-http-message-inside).
- Chunk 0 holds the whole head of that request **[own O9]**. The server can then check the
  time and the replay ID before it reads more.
- The chunk sizes follow [Chunks](#chunks). A small finite call can be one final chunk.
- Use the one context and its RFC 9180 nonce sequence for all chunks. Make a new
  encapsulation for each attempt. Do not send the same request again after a failed or lost
  POST.

## Protected response

The response follows RFC 9458, section 4.4, and chunked-08, section 6.2.

~~~text
secret         = ctx.Export(ASCII("hpke-http/6 response"), 32)   # 32 = max(Nn, Nk)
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

One response_nonce seals one response. A second response with the same nonce would use the same
key and the same chunk nonces: who knows one text could then read the other. So the server
seals at most one response for each request, and after it seals a chunk it sends no refusal.
The server can reply before the request ends; a client that reads such a reply stops its
upload.

- **Finite reply:** hold the content until the final chunk and the **real outer EOF** pass.
- **SSE:** a reader can release the content of each chunk as soon as the chunk opens. With
  zstd, it decodes the frames as one stream and releases the bytes that each chunk
  completes. The stream as a whole still fails if the final chunk or EOF is missing, or if
  the last frame is cut. The engine does not check where events start and end; the caller
  parses them under the
  [SSE rules](https://html.spec.whatwg.org/multipage/server-sent-events.html).
- A reply has at most one Content-Type field (RFC 9110, sections 5.3 and 8.3); a reader refuses
  two **[own O9]**. A reply is SSE when its status is 200, the method is not HEAD, it has no
  content-length, and its Content-Type value, before any parameter and after trimming space and
  tab, equals text/event-stream without case. Each other reply is finite.

## The HTTP message inside

Each message is Binary HTTP (RFC 9292). A writer uses the indeterminate-length form (section
3.2): framing indicator 2 for a request, 3 for a response. It ends the content and sends an
empty trailer section, and it sends no padding. A reader accepts both forms, as chunked-08,
section 3, says. It accepts a message that ends after its control data, after its header
section, or after its content with the varint(0) that ends it (RFC 9292, sections 3.1 and 3.8;
RFC 9458, appendix A, uses this form). It accepts padding made of 0x00 bytes (RFC 9292,
section 3.8) and refuses padding with another byte. A [socket](#socket) has stricter rules.

- **Control data:** method, scheme, authority, and path. The scheme is `https`.
- **Fields:** each name is a lowercase token, and each value follows the rules of the
  [logical checks](#logical-http-checks). The head of one message has at most 48 KiB
  **[own O9]**, from the framing indicator to the end of the header section.
- **Pseudo-fields:** only `:protocol` **[own O9]**, exactly once, only in a socket request,
  and before the other fields (RFC 9292, section 3.6; RFC 8441, section 4, where it is
  single valued).
- **Trailers:** a writer sends none. A reader refuses a message with trailer fields
  **[own O9]**, because the adapters have no place for them.
- **date:** each request has exactly one `date` field. RFC 9458, section 6.5.1, makes it a
  SHOULD; this format makes it a MUST **[own O9]**. The library writer adds it from the time
  of the call, in the IMF-fixdate form, and refuses a `date` field of the app. The field
  counts in the field limits. A reader accepts the three forms of RFC 9110, section 5.6.7,
  and refuses a date that does not exist, such as 30 February or hour 24, and a day name that is
  not the day of the date (RFC 5322, section 3.3). It also refuses second 60, even at 23:59
  **[own O9]**.
- **Field order of the library writer:** `:protocol` on a socket, then `date` in a request,
  then the app fields, then `content-encoding`. A reader accepts each order, except that
  `:protocol` comes first.
- **Informational responses** (RFC 9292, section 3.5.1) have a status from 100 to 199. A
  reader checks their field names and values, refuses a content-length (RFC 9110, section
  8.6, forbids it to a server), and drops them.
- **Compression:** a writer can compress the content with zstd (RFC 8878) and then sends
  `content-encoding: zstd`. A reader compares the value without case (RFC 9110, section
  8.4.1) and refuses each other or second content coding **[own O9]**. The library writer
  refuses a `content-encoding` field of the app. A finite body is one zstd frame. An SSE body
  has one zstd frame for each event **[own O9]**: no event compresses against another, so the
  size of one event tells nothing about the data of another. The writer starts each frame in
  a new chunk; a frame that is longer than a chunk goes on in the next chunks, and no chunk
  has bytes of two frames **[own O9]**. If there was no event, the final chunk holds one empty
  zstd frame, because zstd content has at least one frame (RFC 8878, section 3.1). A socket has
  no compression.
- **zstd reader:** it decodes one or more frames, in each chunk layout. It refuses content
  with no frame, a frame that is cut, a Dictionary_ID that is not zero, and a skippable frame
  (RFC 8878, section 3.1.2) **[own O9]**. The window of a frame is at most 8 MiB (2^23 bytes),
  the 8 MB of RFC 9659, section 3; in a single-segment frame it is the content size. A reader
  accepts each window up to that size and refuses a larger one. Read the window in the frame
  header: a zstd library can decode a whole frame before it checks its own window limit.
- **What the library writers compress:** a finite body of at least 64 bytes, an upload unless
  its content-length is under 64 bytes, and each SSE event, at level 3. A finite body that zstd
  does not make shorter goes without compression. The head of an upload goes out at once, in
  chunk 0, so the server can refuse the request early. A refusal of the server has no
  compression.
- **content-length with zstd:** the field counts the content as it is in the Binary HTTP
  message, after zstd coding (RFC 9110, section 8.6). A writer that compresses sets it to
  the coded length or leaves it out. A reader checks a present value against the coded
  length. The app gets the decoded content, without `content-encoding` and `content-length`.
- **Body limits** count the content after zstd decoding. The content before it, together with
  the padding, has at most two times the limit plus 1 MiB **[own O9]**: a writer that sends
  small parts at once adds some bytes to each. Without this second rule, empty zstd blocks and
  padding would cost work up to the 64 GiB limit of the key.
- **HEAD, 204, 205, and 304:** the reply has no content and no `content-encoding` **[own O9]**;
  for HEAD, RFC 9110, section 9.3.2, asks for the fields of the reply to a GET. With HEAD and
  304, a writer sends the `content-length` of the app as it is, and a reader checks its form,
  not its value. This value counts the bytes before zstd **[own O9]**; RFC 9110, section 8.6,
  asks for the length that the reply to a GET would have.

### Logical HTTP checks

The engine checks these logical message rules:

- The request method is exactly GET, POST, PUT, PATCH, DELETE, HEAD, or OPTIONS in uppercase
  ASCII **[own O9]**. A socket request has the method CONNECT instead; see [Socket](#socket).
- Authority is nonempty graphic ASCII. It is an RFC 3986 reg-name with an optional decimal
  port, a valid numeric IPv4 address, or a bracketed IPv6 or IPvFuture literal with an
  optional decimal port. A four-part host made only of digits and dots must be an IPv4
  address with no leading zeros. A reg-name has no percent escape. A port
  has at least one digit and can have leading zeros; its value must fit 0..65535. User
  information is not allowed. These authority and path rules are stricter than RFC 3986
  and RFC 9292 **[own O9]**.
- Path is exactly * only for OPTIONS, or starts with /. Its raw bytes are graphic ASCII with
  valid percent escapes, no #, and no backslash. The part before ? must decode as UTF-8 and
  must have no control byte (0x00..0x1f or 0x7f), backslash, encoded slash, or . or ..
  segment. The query still
  needs valid percent escapes but has no decoded UTF-8 check.
- Each field name is a nonempty lowercase HTTP token: ASCII a..z, 0..9, or one of
  ! # $ % & ' * + - . ^ _ ~ or the backtick or vertical bar. Each value uses only tab or
  ASCII 0x20..0x7e **[own O9]**, with no leading or trailing space or tab; RFC 9110, section
  5.5, also permits bytes 0x80..0xff. Ordered duplicate fields stay separate.
- These 12 names fail in either message: connection, expect, host, keep-alive,
  proxy-authenticate, proxy-authentication-info, proxy-authorization, proxy-connection, te,
  trailer, transfer-encoding, and upgrade. RFC 9292, section 3.6, says that the fields of
  RFC 9110, section 7.6.1, "SHOULD be removed", and RFC 9458, section 5.1, has the gateway
  refuse `expect: 100-continue`. This format refuses all 12 names **[own O9]**.
- A content-length, if present, is one field with one ASCII decimal value and no leading zero
  **[own O9]**. It equals the length of the content, except in a reply to HEAD and in status
  304, where it is metadata. Status 204 forbids it and 205 permits only zero, also in a reply
  to HEAD. A socket request
  and its 200 reply have none (RFC 9110, section 8.6, for the reply; **[own O9]** for the
  request). A client ignores one in that reply (RFC 9110, section 9.3.6). HEAD and status 204,
  205, or 304 have no response content.

The adapters also drop transport-only fields before protection.

## Labels and media types

RFC 9458, sections 4.5, 4.6, and 6.4, asks for new labels and media types for a new format
**[own O3]**. Each label holds the version.

| Use | Request label | Response label | Body media type |
| --- | --- | --- | --- |
| HTTP: finite call, upload, SSE | `hpke-http/6 request` | `hpke-http/6 response` | `message/vnd.dualeai.hpke-http-req`, `message/vnd.dualeai.hpke-http-res` |
| Socket | `hpke-http/6 channel request` | `hpke-http/6 channel response` | None: the outer WebSocket subprotocol is `hpke-http-6` |

With two labels for each direction, a request of one use does not open as the other. The
server also checks that the method inside agrees with the use: CONNECT only on a socket, and
never CONNECT in HTTP.

## Server steps, replay and time

The server does these steps in this order (RFC 9458, sections 5.2 and 6.5). On a socket, steps
7 and 8 are different; see [Socket](#socket).

If the server itself fails before chunk 0 opens, it gives a plain 503 with no body, or closes
the outer socket with 1011: for example if its clock, its random source, or a host callback
fails.

1. Parse hdr, enc, and chunk 0 only, under the [chunk rules](#chunks). The enc has 1665 bytes,
   whatever the suite in hdr. Bad bytes give a plain 400.
2. Find the key by key_id and the PSK by PSK ID. Read the clock and draw the response nonce.
   Then open chunk 0 with SetupPSKR. An unknown
   key ID or PSK ID, another suite, or a chunk 0 that does not open gives a plain 422 with no
   body (RFC 9458, section 6.4). The reply does not say which check failed.
3. From here, each error goes in an encapsulated response (RFC 9458, section 5.2). Read the
   head in chunk 0 and check all that it shows alone: the framing, the control data, the
   fields, one `date` field, the content coding, and the form of content-length. A bad head
   gives 400.
4. Let t be the time of the `date` field, and now the trusted Unix time of the server. If the
   field does not parse, or if `t > now + 30` or `now >= t + 330` **[own O9]**, send the date
   refusal below.
5. Reserve `SHA-256(enc)` in the one replay store of all workers that hold the key, until
   `t + 330` plus the largest clock difference between those workers and the store
   **[own O9]**. RFC 9458, section 6.5.1, keeps enc for this. If it is there, or if the
   result comes at or after `t + 330`, by a second reading of the clock, send 409. If the
   store fails or gives no clear result, or if this reading fails, send 503 **[own O9]**.
6. Compare the authority with the server policy, and check the path against it. Two
   authorities are equal when their normal forms are: the host without case and port 443 as the
   default (RFC 9110, section 4.2.3), and an IPv6 address by its value **[own O9]**. An IDNA
   name has its ASCII form. Port 0, and a host that is neither an address nor a valid IDNA2008
   name, match no policy **[own O9]**. A mismatch gives 421.
7. Open each later chunk in order. Check the final chunk, the real outer EOF, and the whole
   message. A later chunk that does not open, a bad chunk length, a missing final chunk,
   trailer fields, a content fault, or a body limit gives 400 while the outer exchange can
   still carry it; otherwise the server ends the outer exchange.
8. Only then give the request to the app. An app fault gives 500.

No app code runs before step 8. A refusal is one final chunk. It has no fields and no content,
except these two:

- **Date refusal** (RFC 9458, section 6.5.2): status 400, a `date` field with the server time,
  then `content-type: application/problem+json`, and this content, with no other byte:
  `{"type":"https://iana.org/assignments/http-problem-types#date","title":"date field in request outside of acceptable range"}`
- **Version refusal** on a socket: status 400 and `sec-websocket-version: 13`.

The client never sends a request again by itself (RFC 9458, section 6.5). Only the `date`
error permits one new try: the new request has a new encapsulation and the `date` value of
the problem reply, and the client keeps no clock offset for later requests (RFC 9458,
section 6.5.2). The library clients do not make this try themselves.

A replay store on enc is sound only if the KEM has the binding property LEAK-BIND-K-CT, and
the binding to the server key needs LEAK-BIND-K-PK. hpke-pq-05, section 7, claims both for
MLKEM1024-P384.

## Socket

**Outer carrier [own O7].** The client opens a WebSocket (RFC 6455, or RFC 8441 on HTTP/2)
on the endpoint path with the subprotocol `hpke-http-6`. Each outer message is binary and
holds exactly one chunk with its varint prefix. Joined in order, the messages of each
direction give the exact bytes of the protected request and response above, with the channel
labels.

**Inner content [own O6].** The request is a Binary HTTP extended CONNECT request (RFC 8441,
section 4): the method CONNECT, exactly one field `:protocol: websocket` first, then `date`,
`sec-websocket-version: 13` (RFC 8441, section 5; RFC 6455, section 4.1), and the app
fields, such as `sec-websocket-protocol`, `origin`, and cookies. A request without exactly
one `sec-websocket-version` field is a bad head in step 3. If the head has no other fault,
another value gives the version refusal, 400 with `sec-websocket-version: 13` (RFC 6455,
sections 4.2.2 and 4.4). A 426 would need an `Upgrade` field (RFC 9110, section 15.5.22).
After the head, the content holds RFC 6455 frames, as if the stream were the TCP connection
(RFC 8441, section 5). Each client frame is masked with a new mask key, and no server frame is
masked (RFC 6455, sections 5.1 and 5.3). There is no RFC 6455 extension.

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

- **Layout:** each direction of a socket that goes on is one message in the
  indeterminate-length form, with exactly the chunks above **[own O7]**. Chunk 0 holds the head
  and no other byte. There is no padding, and the final chunk does not leave out a varint(0).
- **In place of steps 7 and 8:** the client sends nothing between its chunk 0 and the reply, so
  after step 6 the server asks the app, sends server chunk 0 with status 200, and gives the
  later frames to the app as they open. A final chunk 0 from the client is a bad head in step
  3, because a socket goes on after it. So is a chunk 0 with more than the head, or with a
  head in the known-length form.
- **Server chunk 0:** a client accepts the two answers above. After each other one, it sends
  nothing inside and closes the outer socket with 4400: for example after a status from 201 to
  299 **[own O9]**, a refusal in a chunk that is not final, or a subprotocol or an extension
  that the client did not ask for (RFC 6455, section 4.1).
- The client sends chunk 0 within 10 seconds of the outer opening **[own O9]**; otherwise the
  server closes the outer socket with 4408. The client sends no frame before server chunk 0
  opens with status 200 (RFC 6455, section 4.1), and it sets its own limit for this wait. After
  a refusal, the server closes the outer
  socket with 1000 and does not wait for the client.
- Each direction ends with a final chunk. A side that gets a Close replies with its own final
  chunk (RFC 6455, section 5.5.1). After it sends its final chunk, a side waits at most 10
  seconds for the final chunk of the peer **[own O9]**, then closes the outer socket with
  4408; the server closes with 1000 after both final chunks. A protocol fault ends the wait.
- An outer close with no final chunk is a cut. The app sees a cut, not a normal close.
- One chunk holds one frame, and the Close frame is in the final chunk **[own O7]**. So a
  client frame has at most 65,524 bytes of payload and a server frame 65,528. A writer sends a
  longer text or binary message in fragments (RFC 6455, section 5.4). A side that joins such a
  message has a limit for it, and ends the socket with Close 1009 if the message is longer (RFC
  6455, section 7.4.1).
- **Protocol faults:** an outer text message, an outer message that is not exactly one chunk
  under the [chunk rules](#chunks), an outer message after the final chunk, or a later chunk
  that does not open. A chunk that does not have the layout above is one too: a Close frame in
  a non-final chunk, a final chunk without a Close, a chunk that holds zero frames, two frames,
  or part of a frame, trailers, padding, or a missing varint(0) at the end. So is a frame that
  RFC 6455, section 5, forbids: a wrong mask bit, a reserved bit or opcode, a length that is
  not in its shortest form, a control frame over 125 bytes or in fragments, a fragment out of
  order, a Close body of one byte, or a Close reason that is not UTF-8. A Close code is 1000 to
  1003, 1007 to 1014, or 3000 to 4999 (RFC 6455, section 7.4, and its IANA registry); each
  other code is a fault **[own O9]**.
- After a protocol fault, a side that can still send puts a Close 1002 (RFC 6455, section
  7.4.1) in its final chunk, as RFC 9458, section 5.2, asks for errors after decapsulation. For
  a text message that is not UTF-8, the code is 1007 (RFC 6455, sections 7.4.1 and 8.1); the
  fault is the first frame after which the message cannot be valid UTF-8. Then the side
  closes the outer socket with 4400. An app that fails after the 200 gives Close 1011, and the
  outer socket closes as after each other Close.
- Outer close codes: 1000, 1011, and 4400 to 4499 **[own O9]**. 1011 means that the server
  failed before chunk 0 opened (RFC 6455, section 7.4.1); 4400 means bad bytes or a protocol
  fault; 4408 means a timeout; 4422 means that the key ID, the PSK ID, or the suite is unknown,
  or that chunk 0 does not open. No outer code reaches the app.
- After 20 seconds with no outer message from the peer, counted from server chunk 0 on, a side
  sends an RFC 6455 Ping inside, and then one each 20 seconds until one comes **[own O9]**. 20
  seconds after the third Ping with no outer message, it closes the outer socket with 4408, and
  the app sees a cut.
- A socket lives at most one hour **[own O9]**. Before that limit, or the key limits of
  [Cipher suite](#cipher-suite), the server sends Close 1001 inside, and the client opens a
  new socket.
- A client chunk cannot move to another exchange, because it uses the request context of its
  own exchange. The two directions use different keys, so no chunk can go back to its sender.
- **Deviation D1:** chunked-08, section 7.2, says that interactive use "SHOULD avoid" chunked
  Oblivious HTTP, names TLS in CONNECT as another way, and recommends an analysis. Section
  1.1 says that it is "not intended to be used for long-lived sessions" or in place of a
  proxied TLS session. This is the analysis:
  - **Round-trip time:** section 7.2 gives one reason: interactive use lets the gateway and a
    network observer measure the round-trip time of the client. Here the gateway is the
    application server, there is no relay, and an observer of the outer HTTPS connection can
    already measure this time.
  - **Linking:** section 1.1 speaks of separate requests that the server cannot link. This format
    has no such goal: the PSK ID names the client.
  - **Long sessions:** each direction has one key for the whole socket, so the one-hour limit
    and the limits of [Cipher suite](#cipher-suite) bound its use. A thief of the server key
    and the PSK can read a saved socket, as each saved call; [Key rotation](#key-rotation)
    bounds this. Both sides keep state for the socket, as each WebSocket server does.
  - **TLS inside** with the PSK alone would not prove the server key: each holder of the PSK
    could act as the server. With a certificate or a raw key, it needs one more server
    credential. In both cases it needs a second handshake and a TLS library in the browser, and
    it would not share its keys or its records with HTTP calls.

## Errors

Before decapsulation, a refusal is a plain HTTP status: 400 or 422. The host can also give
other plain statuses at that stage, such as 415 for a wrong Content-Type or 503 when a
callback fails. After decapsulation, each refusal is an encapsulated response with its
status (RFC 9458, section 5.2). The library does not send `ohttp-key` (RFC 9458, section
5.3, a MAY), because a 422 with no body says less. On a socket, a refusal before
decapsulation is the outer close 1011, 4400 or 4422 with no chunk, and a refusal after it is one
final chunk 0 with a Binary HTTP response whose status is not 2xx.

Reject a bad tag, an unknown suite, an invalid field, a broken chunk, a limit breach, a
missing final chunk, or a missing real outer EOF. Do not release a partial finite reply or
dispatch a partial request. Errors must not include PSK, private key, or clear payload bytes.
This format adds no padding. See the [visibility table](README.md#what-observers-can-see) for
the observer cases. The outer URL and endpoint path are not in the HPKE info, so the server
has its own [duties](README.md#server-duties).

### Current engine limits

These are engine limits, not fields of the format. MiB, KiB, and GiB use powers of 1024. A
service can set lower limits in both peers.

| Limit | Setting | Default | Hard maximum | Counts |
| --- | --- | ---: | ---: | --- |
| Request body | max_request_bytes | 1 GiB | 4 GiB | Clear content bytes, after zstd |
| Finite reply, one SSE event that the server writes, one joined text or binary message of a socket, or a request body that the library holds whole: `Client.protect` and `read_to_end` | max_body_len | 8 MiB | 64 MiB | Clear body bytes, after zstd |
| Header size | max_header_bytes | 16 KiB | 48 KiB | Sum of name and value bytes per message, with its informational responses |
| Header count | max_header_count | 64 | 256 | Pairs per message, with its informational responses |
| Target size | max_target_len | 8 KiB | 8 KiB | Authority plus path bytes |
| Server key ID | None | 1 byte | 1 byte | Fixed by RFC 9458 |
| PSK ID | None | 255 bytes | 255 bytes | Minimum 1 byte |

A request body that the library holds whole must fit both body limits. A setting can be zero, except
max_request_bytes, whose minimum is one byte. Whatever the limits, a writer and a reader refuse
a head over 48 KiB. No limit covers one SSE event in a reader, because it does not look for the
end of an event: an app that joins an event sets its own limit.

## Own parts

| ID | Part | Why the texts do not cover it |
| --- | --- | --- |
| O1 | PSK mode in place of base mode | RFC 9458 uses base mode. RFC 9180, section 5.1.2, defines PSK mode, and hpke-06, section 9.1, analyses it. Without it, the server key alone opens and makes messages. |
| O2 | The PSK ID field after the header | RFC 9458, section 4.1, has no field for it |
| O3 | Labels, media types, and the subprotocol name | RFC 9458, sections 4.5, 4.6, and 6.4, ask for new ones. The media types are in the vendor tree (RFC 6838, section 3.2), and none of the names is registered with IANA. |
| O6 | CONNECT and RFC 6455 frames inside Binary HTTP | RFC 9292, section 6: CONNECT needs "additional mechanisms" |
| O7 | One chunk for each outer WebSocket message, one frame for each chunk, the Close frame in the final chunk, only the head in chunk 0, and one Binary HTTP form with no padding | chunked-08, section 6, and RFC 9292, section 3, permit other layouts |
| O8 | A signed key record with a lease and an end date | RFC 9458, section 6.7, counts on TLS, and our attacker can read TLS |
| O9 | Parameters: SHA-256(enc) as replay ID, 30 s and 330 s, 409 for a replay or a late reserve, 503 for a store that fails, a required date, the head of each message in chunk 0, 64 KiB chunks, a 48 KiB head, a PSK that differs from its ID, seven methods, stricter authority, path, and field value rules, no policy for port 0 or for a host that is not an IDNA2008 name, an IPv6 address by its value, no second 60 in a date, 12 refused field names, one Content-Type field in a reply, only the `:protocol` pseudo-field, no trailers, zstd as the only content coding, no dictionary, no skippable frame, one zstd frame for each finite body and for each SSE event, no chunk with bytes of two SSE frames, two times the body limit plus 1 MiB for content before zstd decoding, content-length with no leading zero and none on a socket, the app's content-length for HEAD and 304, no content-encoding for them, 204, and 205, status 200 as the only 2xx for a socket, no other Close codes, 2^32 chunks and 2^36 bytes for each key, a key ID used again only after its private key is deleted, outer codes 1011 and 4400 to 4499, 10 s for chunk 0 and for the final chunk of the peer, a Ping after each 20 s and a close after three, one hour for a socket, rotation each 24 hours | The texts leave them open, or permit more |
| D1 | Interactive and long use of chunked OHTTP | A SHOULD of chunked-08, section 7.2, and the scope in its section 1.1, with the analysis in [Socket](#socket) |

**Analysis.** A symbolic model in Tamarin proves the security goals of this profile, and a
fault breaks each goal. No computational proof covers PSK mode inside RFC 9458. An outside
review of this text is a step before the release.

## Failure and test data

- [ohttp-rfc.json](rust/hpke-http/tests/vectors/ohttp-rfc.json): RFC 9458, appendix A;
  chunked-08, appendix A; RFC 9292, figures 8, 9, and 11; and RFC 9180, appendix A.1.2 (PSK
  mode), byte for byte. These vectors use X25519, SHA-256, AES-128-GCM, and the RFC labels.
  The independent program makes their encrypted messages again; the engine, which has one
  suite, reads the Binary HTTP figures and the chunk framing.
- [protocol-v6.json](rust/hpke-http/tests/vectors/protocol-v6.json): this format, with its
  labels and its PSK ID field. Joined, the `request_chunks` of a case give its HTTP body, and
  the `request_plaintexts` its Binary HTTP message.
  - `cases`: a finite call, an upload in three chunks, an SSE reply, an SSE reply with an event
    that is longer than a chunk, an SSE reply with no event, and a socket in both directions,
    with each key and nonce. Their `fields` are the fields in the message.
  - `requests`: requests with their result, for steps 1 to 7 of HTTP and steps 1 to 6 of a
    socket. One server with one replay store and the policy `api.example.test` reads them in the
    order of the file. A `plain`
    entry gives the outer status; a `close` entry, on a socket, the outer close code; an
    `encapsulated` entry the reply, with a fixed response nonce and the reply bytes; an
    `admitted` entry the fields that the app gets and the SHA-256 of the decoded content.
  - `replies`: replies that use the keys of the finite case and the `method` of the entry. An
    `accepted` entry gives the fields that the app gets, the decoded content, and `sse`: whether
    the reply is SSE.
  - `socket_streams`: the messages of a client on an admitted socket. The result is `closed`,
    `cut`, or `fault`. A fault has the number of the bad message, from 0, and
    `inner_close_code`, the code of the Close frame that answers it. The entry has no code if
    the server has already sent its final chunk, because it replied to a Close.
  - Set the engine limit `max_header_bytes` to the value of an entry that has one, so that the
    entry shows the 48 KiB limit of the head.

  Not each rule of this text has an entry. For example, the file has none for timeouts, a store
  that fails, the body limits and the other engine limits, server chunk 0 of a socket, and the
  frames of a server.
- [key-discovery-v4.json](rust/hpke-http/tests/vectors/key-discovery-v4.json): HHKD v4
  records and the key files.
- The [KEM vectors](rust/hpke-http/tests/vectors/mlkem1024-p384.json) of hpke-pq-05, with a
  PSK-mode vector from pull request 63 of the hpke-pq repository, and the
  [signature vectors](rust/hpke-http/tests/vectors/mldsa87-ecdsa-p384.json) check the two
  parts that do not come from this project.

An [independent program](python/tests/ohttp_v6.py), written from this text with another
cryptography library and without the engine, makes the vectors of this format. It has no
reader: its tables give the result of each entry, as this text says it. Its
[tests](python/tests/test_protocol_v6.py) show that it makes the RFC messages and each
frozen case, byte for byte. The tests of the engine read the frozen files and compare each
result. Use the tables and the pseudocode above as the format; use the vectors to check an
implementation.
