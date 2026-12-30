//! Private wasm-bindgen boundary. The TypeScript facade owns public API names.

#![forbid(unsafe_code)]

mod boundary;
mod socket;

use boundary::{
    Fault, PartData, consumed_error, key_pairs, limits, parse_headers, read, request_head,
    serialize_headers, socket_head, text, unix_seconds,
};
use hpke_http::{
    Admitted, Authenticated, Client, Error, Limits, RequestReader, RequestStart, RequestWriter,
    ResponsePart, ResponseReader, ResponseRight, ResponseWriter, Server, ServerKey, StartReader,
    TrustedRoots, generate_key_pair, public_key_from_private,
};
use js_sys::Uint8Array;
use socket::{WasmAuthenticatedSocket, WasmSocketOpening};
use wasm_bindgen::prelude::*;
use zeroize::Zeroizing;

impl From<Fault> for JsValue {
    fn from(fault: Fault) -> Self {
        JsValue::from_str(&fault.0)
    }
}

fn fail(error: impl Into<Fault>) -> JsValue {
    error.into().into()
}

fn live<T>(value: &mut Option<T>) -> Result<&mut T, JsValue> {
    Ok(value.as_mut().ok_or_else(consumed_error)?)
}

fn take<T>(value: &mut Option<T>) -> Result<T, JsValue> {
    Ok(value.take().ok_or_else(consumed_error)?)
}

/// Values of the engine as text: see `boundary::facts`.
#[wasm_bindgen]
#[must_use]
pub fn facts() -> String {
    boundary::facts()
}

/// The limits of one client or server.
#[wasm_bindgen(js_name = Limits)]
pub struct WasmLimits(Limits);

#[wasm_bindgen(js_class = Limits)]
impl WasmLimits {
    /// Check the limits. A missing value uses the default of the engine.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value when a limit is invalid.
    #[wasm_bindgen(constructor)]
    pub fn new(
        max_body_len: Option<u32>,
        max_header_bytes: Option<u32>,
        max_header_count: Option<u32>,
        max_target_len: Option<u32>,
        max_request_bytes: Option<f64>,
    ) -> Result<WasmLimits, JsValue> {
        Ok(Self(limits(
            max_body_len,
            max_header_bytes,
            max_header_count,
            max_target_len,
            max_request_bytes,
        )?))
    }
}

/// Server key pair as PEM text.
#[wasm_bindgen(js_name = KeyPair)]
pub struct WasmKeyPair {
    private_key: Zeroizing<String>,
    public_key: String,
}

#[wasm_bindgen(js_class = KeyPair)]
impl WasmKeyPair {
    /// Return a copy of the private key file.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn private_key(&self) -> js_sys::JsString {
        // JavaScript reads the text from the `Zeroizing` buffer. Rust clears that buffer on drop.
        // A returned `String` is a second copy, and wasm-bindgen frees it without clearing it.
        js_sys::JsString::from(self.private_key.as_str())
    }

    /// Return a copy of the public key file.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn public_key(&self) -> String {
        self.public_key.clone()
    }
}

/// Generate a server key pair. The public key file also holds the key ID.
///
/// # Errors
///
/// Returns a stable JavaScript error value if secure entropy is unavailable, or if the crypto library
/// fails.
#[wasm_bindgen(js_name = generateKeyPair)]
pub fn generate_wasm_key_pair(key_id: u8) -> Result<WasmKeyPair, JsValue> {
    let (private_key, public_key) = generate_key_pair(key_id).map_err(fail)?.into_parts();
    Ok(WasmKeyPair {
        private_key,
        public_key,
    })
}

/// Return the public key file of a server private key file. Give the ID of this key.
///
/// # Errors
///
/// Returns a stable JavaScript error value for an invalid file.
#[wasm_bindgen(js_name = publicKeyFromPrivate)]
pub fn public_key_from_wasm_private(private_key: String, key_id: u8) -> Result<String, JsValue> {
    // Take an owned `String`, so that `Zeroizing` clears it on drop.
    // wasm-bindgen frees a `&str` copy without clearing it.
    let private_key = Zeroizing::new(private_key);
    public_key_from_private(&private_key, key_id).map_err(fail)
}

/// Root public keys that can sign a server key.
#[wasm_bindgen(js_name = TrustedRoots)]
pub struct WasmTrustedRoots(TrustedRoots);

#[wasm_bindgen(js_class = TrustedRoots)]
impl WasmTrustedRoots {
    /// Read root public keys from PEM texts.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value for an invalid or empty list.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(roots: Vec<String>) -> Result<WasmTrustedRoots, JsValue> {
        TrustedRoots::new(&roots).map(Self).map_err(fail)
    }
}

/// One checked or pinned server public key.
#[wasm_bindgen(js_name = ServerKey)]
pub struct WasmServerKey(ServerKey);

#[wasm_bindgen(js_class = ServerKey)]
impl WasmServerKey {
    /// Check the signature and the end date of a key record.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value when the key is not usable.
    pub fn from_record(
        record: &[u8],
        roots: &WasmTrustedRoots,
        now_unix_s: f64,
    ) -> Result<WasmServerKey, JsValue> {
        ServerKey::from_record_at(record, &roots.0, unix_seconds(now_unix_s)?)
            .map(Self)
            .map_err(fail)
    }

    /// Trust one server public key file.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value for an invalid file.
    pub fn pinned(public_key: &str) -> Result<WasmServerKey, JsValue> {
        ServerKey::pinned(public_key).map(Self).map_err(fail)
    }

    /// Public key ID.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn key_id(&self) -> u8 {
        self.0.key_id()
    }

    /// Unix second from which the key is not valid.
    #[wasm_bindgen(getter)]
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn expires_at(&self) -> Option<f64> {
        self.0.expires_at().map(|value| value as f64)
    }

    /// Seconds until the next key GET.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn use_for_s(&self) -> Option<u32> {
        self.0.use_for_s()
    }
}

/// The client of the engine, with one server key and one PSK.
#[wasm_bindgen(js_name = Client)]
pub struct WasmClient(Client);

#[wasm_bindgen(js_class = Client)]
impl WasmClient {
    /// Make a client for one server key, one PSK and its ID.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value for invalid configuration.
    #[wasm_bindgen(constructor)]
    pub fn new(
        server_key: &WasmServerKey,
        psk: Vec<u8>,
        psk_id: Vec<u8>,
        limits: &WasmLimits,
    ) -> Result<WasmClient, JsValue> {
        Client::new(server_key.0.clone(), psk, psk_id, limits.0)
            .map(Self)
            .map_err(fail)
    }

    /// Protect one whole request.
    ///
    /// # Errors
    ///
    /// Returns a validation, key time, entropy, or cryptographic error.
    pub fn protect(
        &self,
        method: &str,
        authority: String,
        path: String,
        headers_json: &str,
        body: &[u8],
        now_unix_s: f64,
    ) -> Result<WasmOutgoing, JsValue> {
        let head = request_head(method, authority, path, headers_json)?;
        let (bytes, reader) = self
            .0
            .protect_at(&head, body, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(WasmOutgoing {
            bytes,
            reader: Some(reader),
            writer: None,
        })
    }

    /// Start an upload in parts.
    ///
    /// # Errors
    ///
    /// Returns a validation, key time, entropy, or cryptographic error.
    pub fn begin(
        &self,
        method: &str,
        authority: String,
        path: String,
        headers_json: &str,
        now_unix_s: f64,
    ) -> Result<WasmOutgoing, JsValue> {
        let head = request_head(method, authority, path, headers_json)?;
        let (writer, reader, bytes) = self
            .0
            .begin_at(&head, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(WasmOutgoing {
            bytes,
            reader: Some(reader),
            writer: Some(writer),
        })
    }

    /// Start a socket.
    ///
    /// # Errors
    ///
    /// Returns a validation, key time, entropy, or cryptographic error.
    pub fn connect(
        &self,
        authority: String,
        path: String,
        headers_json: &str,
        now_unix_s: f64,
    ) -> Result<WasmSocketOpening, JsValue> {
        let head = socket_head(authority, path, headers_json)?;
        let (opening, bytes) = self
            .0
            .connect_at(&head, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(WasmSocketOpening {
            bytes,
            opening: Some(opening),
        })
    }
}

/// The start of one exchange: the first or all bytes to send, the reader of the reply, and the writer
/// of an upload.
#[wasm_bindgen(js_name = Outgoing)]
pub struct WasmOutgoing {
    bytes: Vec<u8>,
    reader: Option<ResponseReader>,
    writer: Option<RequestWriter>,
}

#[wasm_bindgen(js_class = Outgoing)]
impl WasmOutgoing {
    /// Move the bytes into one JavaScript array.
    pub fn take_bytes(&mut self) -> Uint8Array {
        Uint8Array::from(std::mem::take(&mut self.bytes).as_slice())
    }

    /// Take the reader of the reply, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call.
    pub fn take_reader(&mut self) -> Result<WasmResponseReader, JsValue> {
        Ok(WasmResponseReader(take(&mut self.reader)?))
    }

    /// Take the writer of an upload, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call, and for a whole request.
    pub fn take_writer(&mut self) -> Result<WasmRequestWriter, JsValue> {
        Ok(WasmRequestWriter(Some(take(&mut self.writer)?)))
    }
}

/// Writes the body of one upload.
#[wasm_bindgen(js_name = RequestWriter)]
pub struct WasmRequestWriter(Option<RequestWriter>);

#[wasm_bindgen(js_class = RequestWriter)]
impl WasmRequestWriter {
    /// Return the protected bytes of the whole part.
    ///
    /// # Errors
    ///
    /// Returns a state, length, or cryptographic error.
    pub fn push(&mut self, part: &[u8]) -> Result<Uint8Array, JsValue> {
        let bytes = live(&mut self.0)?.push(part).map_err(fail)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Return the last bytes.
    ///
    /// # Errors
    ///
    /// Returns a state, length, or cryptographic error.
    pub fn finish(&mut self) -> Result<Uint8Array, JsValue> {
        let bytes = take(&mut self.0)?.finish().map_err(fail)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }
}

/// One output of a reader: see `boundary::PartData`.
#[wasm_bindgen(js_name = Part)]
pub struct WasmPart(PartData);

#[wasm_bindgen(js_class = Part)]
impl WasmPart {
    /// Number of input bytes that the reader used. 0 for a socket, which reads whole messages.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn used(&self) -> u32 {
        self.0.used
    }

    /// See `boundary::PartData::kind`.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn kind(&self) -> u32 {
        self.0.kind
    }

    /// Status, for kinds 1 and 3. Close code or 0, for kind 9.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn status(&self) -> u32 {
        self.0.status
    }

    /// Fields in private JSON form, for kinds 1 and 3.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn headers_json(&self) -> String {
        self.0.headers_json.clone()
    }

    /// A copy of the clear bytes, for each kind other than 1 and 8. For kind 9, the reason as UTF-8.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn bytes(&self) -> Uint8Array {
        Uint8Array::from(self.0.bytes.as_slice())
    }
}

fn clear_part(output: Option<(u32, Vec<u8>)>) -> Option<WasmPart> {
    output.map(|(used, bytes)| WasmPart(PartData::clear(used, bytes)))
}

fn reply_part(output: Option<(u32, ResponsePart)>) -> Result<Option<WasmPart>, JsValue> {
    let part = output.map(|(used, part)| PartData::reply(used, part));
    Ok(part.transpose()?.map(WasmPart))
}

/// Reads the reply to one request.
#[wasm_bindgen(js_name = ResponseReader)]
pub struct WasmResponseReader(ResponseReader);

#[wasm_bindgen(js_class = ResponseReader)]
impl WasmResponseReader {
    /// Return the next part, or `undefined` if the reader used all input.
    ///
    /// # Errors
    ///
    /// Returns a parse, limit, or authentication error.
    pub fn feed(&mut self, input: &[u8]) -> Result<Option<WasmPart>, JsValue> {
        reply_part(read(input, |rest| self.0.feed(rest))?)
    }

    /// The end of the outer body: return the next part, or `undefined` if the reply is whole.
    ///
    /// # Errors
    ///
    /// Returns the errors of `feed`, also for a cut reply.
    pub fn finish(&mut self) -> Result<Option<WasmPart>, JsValue> {
        reply_part(read(&[], |_| self.0.finish())?)
    }
}

/// The server of the engine, with its private keys.
#[wasm_bindgen(js_name = Server)]
pub struct WasmServer(Server);

#[wasm_bindgen(js_class = Server)]
impl WasmServer {
    /// Make a server that gives one key to clients and also accepts other keys.
    ///
    /// Each accepted key takes two texts: a private key, then its public key.
    ///
    /// # Errors
    ///
    /// Returns a stable JavaScript error value for invalid configuration.
    #[wasm_bindgen(constructor)]
    pub fn new(
        private_key: String,
        public_key: &str,
        accepted_keys: Vec<String>,
        limits: &WasmLimits,
    ) -> Result<WasmServer, JsValue> {
        // Take an owned `String`, so that `Zeroizing` clears it on drop.
        // wasm-bindgen frees a `&str` copy without clearing it.
        let private_key = Zeroizing::new(private_key);
        let accepted_keys = Zeroizing::new(accepted_keys);
        let accepted = key_pairs(&accepted_keys)?;
        Server::with_accepted_keys(&private_key, public_key, &accepted, limits.0)
            .map(Self)
            .map_err(fail)
    }

    /// Raw key record of the advertised key, if it has one.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn key_record(&self) -> Option<Vec<u8>> {
        self.0.key_record().map(<[u8]>::to_vec)
    }

    /// Check the start of a request. `psk` is `undefined` if the host does not know the PSK ID.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn authenticate(
        &self,
        start: &mut WasmRequestStart,
        psk: Option<Vec<u8>>,
        now_unix_s: f64,
    ) -> Result<WasmAuthenticated, JsValue> {
        let psk = psk.map(Zeroizing::new);
        let now = unix_seconds(now_unix_s)?;
        let psk = psk.as_ref().map(|psk| psk.as_slice());
        self.0
            .authenticate_at(take(&mut start.start)?, psk, now)
            .map(|authenticated| WasmAuthenticated(Some(authenticated)))
            .map_err(fail)
    }

    /// `authenticate` for a socket.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn authenticate_socket(
        &self,
        start: &mut WasmRequestStart,
        psk: Option<Vec<u8>>,
        now_unix_s: f64,
    ) -> Result<WasmAuthenticatedSocket, JsValue> {
        let psk = psk.map(Zeroizing::new);
        let now = unix_seconds(now_unix_s)?;
        let psk = psk.as_ref().map(|psk| psk.as_slice());
        self.0
            .authenticate_socket_at(take(&mut start.start)?, psk, now)
            .map(|authenticated| WasmAuthenticatedSocket(Some(authenticated)))
            .map_err(fail)
    }
}

/// Reads the start of a request.
#[wasm_bindgen(js_name = StartReader)]
pub struct WasmStartReader(Option<StartReader>);

#[wasm_bindgen(js_class = StartReader)]
impl WasmStartReader {
    /// Make a reader for one request.
    #[wasm_bindgen(constructor)]
    #[must_use]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(Some(StartReader::default()))
    }

    /// Return the start when it is complete, or `undefined` if the reader used all input.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn feed(&mut self, input: &[u8]) -> Result<Option<WasmRequestStart>, JsValue> {
        let reader = live(&mut self.0)?;
        let output = read(input, |rest| reader.feed(rest))?;
        Ok(output.map(|(used, start)| WasmRequestStart {
            used,
            start: Some(start),
        }))
    }

    /// The end of the outer body, before `feed` gave the start.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn finish(&mut self) -> Result<WasmRequestStart, JsValue> {
        let start = take(&mut self.0)?.finish().map_err(fail)?;
        Ok(WasmRequestStart {
            used: 0,
            start: Some(start),
        })
    }
}

/// The complete start of a request. No check used a key yet.
#[wasm_bindgen(js_name = RequestStart)]
pub struct WasmRequestStart {
    used: u32,
    start: Option<RequestStart>,
}

#[wasm_bindgen(js_class = RequestStart)]
impl WasmRequestStart {
    /// Read the first message of a client socket.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn from_message(message: &[u8]) -> Result<WasmRequestStart, JsValue> {
        let start = RequestStart::from_message(message).map_err(fail)?;
        Ok(Self {
            used: 0,
            start: Some(start),
        })
    }

    /// Number of bytes of the last input that belong to the start.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Public PSK ID.
    ///
    /// # Errors
    ///
    /// Returns a state error after `authenticate`.
    #[wasm_bindgen(getter)]
    pub fn psk_id(&self) -> Result<Vec<u8>, JsValue> {
        let start = self.start.as_ref().ok_or_else(consumed_error)?;
        Ok(start.psk_id().to_vec())
    }
}

/// A request with a good start, before the answer of the replay store.
#[wasm_bindgen(js_name = Authenticated)]
pub struct WasmAuthenticated(Option<Authenticated>);

impl WasmAuthenticated {
    fn live(&self) -> Result<&Authenticated, JsValue> {
        Ok(self.0.as_ref().ok_or_else(consumed_error)?)
    }
}

#[wasm_bindgen(js_class = Authenticated)]
impl WasmAuthenticated {
    /// Key of one replay reservation.
    ///
    /// # Errors
    ///
    /// Returns a state error after `admit` or `refuse`.
    #[wasm_bindgen(getter)]
    pub fn replay_id(&self) -> Result<Vec<u8>, JsValue> {
        Ok(self.live()?.replay_id.to_vec())
    }

    /// Unix second at which the reservation can end.
    ///
    /// # Errors
    ///
    /// Returns a state error after `admit` or `refuse`.
    #[wasm_bindgen(getter)]
    #[allow(clippy::cast_precision_loss)]
    pub fn retain_until(&self) -> Result<f64, JsValue> {
        Ok(self.live()?.retain_until as f64)
    }

    /// Give the answer of the replay store.
    ///
    /// # Errors
    ///
    /// Returns a refusal: see `Fault`.
    pub fn admit(&mut self, accepted: bool, now_unix_s: f64) -> Result<WasmAdmitted, JsValue> {
        let now = unix_seconds(now_unix_s)?;
        let Admitted {
            head,
            reader,
            right,
        } = take(&mut self.0)?.admit_at(accepted, now).map_err(fail)?;
        Ok(WasmAdmitted {
            method: head.method.as_str(),
            authority: text(head.authority)?,
            path: text(head.path)?,
            headers_json: serialize_headers(&head.headers)?,
            reader: Some(reader),
            right: Some(right),
        })
    }

    /// Return a protected reply with only a status, in place of `admit`.
    ///
    /// # Errors
    ///
    /// Returns a state, validation, or cryptographic error.
    pub fn refuse(&mut self, status: u16) -> Result<Vec<u8>, JsValue> {
        take(&mut self.0)?.refuse(status).map_err(fail)
    }
}

/// A request that the replay store accepted.
#[wasm_bindgen(js_name = Admitted)]
pub struct WasmAdmitted {
    method: &'static str,
    authority: String,
    path: String,
    headers_json: String,
    reader: Option<RequestReader>,
    right: Option<ResponseRight>,
}

#[wasm_bindgen(js_class = Admitted)]
impl WasmAdmitted {
    /// Checked method.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn method(&self) -> String {
        self.method.to_owned()
    }

    /// Checked authority.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn authority(&self) -> String {
        self.authority.clone()
    }

    /// Checked path.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn path(&self) -> String {
        self.path.clone()
    }

    /// Checked fields in private JSON form.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn headers_json(&self) -> String {
        self.headers_json.clone()
    }

    /// Take the reader of the body, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call.
    pub fn take_reader(&mut self) -> Result<WasmRequestReader, JsValue> {
        Ok(WasmRequestReader(Some(take(&mut self.reader)?)))
    }

    /// Take the right to reply, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call.
    pub fn take_right(&mut self) -> Result<WasmResponseRight, JsValue> {
        Ok(WasmResponseRight(Some(take(&mut self.right)?)))
    }
}

/// Reads the body of a request.
#[wasm_bindgen(js_name = RequestReader)]
pub struct WasmRequestReader(Option<RequestReader>);

#[wasm_bindgen(js_class = RequestReader)]
impl WasmRequestReader {
    /// Return the next clear part, or `undefined` if the reader used all input.
    ///
    /// # Errors
    ///
    /// Returns a parse, limit, or authentication error.
    pub fn feed(&mut self, input: &[u8]) -> Result<Option<WasmPart>, JsValue> {
        let reader = live(&mut self.0)?;
        Ok(clear_part(read(input, |rest| reader.feed(rest))?))
    }

    /// The end of the outer body: return the next clear part, or `undefined` if the request is whole.
    ///
    /// # Errors
    ///
    /// Returns the errors of `feed`, also for a cut request.
    pub fn finish(&mut self) -> Result<Option<WasmPart>, JsValue> {
        let reader = live(&mut self.0)?;
        Ok(clear_part(read(&[], |_| reader.finish())?))
    }

    /// Read a body that the host holds whole.
    ///
    /// # Errors
    ///
    /// Returns the errors of `finish`.
    pub fn read_to_end(&mut self, input: &[u8]) -> Result<Uint8Array, JsValue> {
        let body = take(&mut self.0)?.read_to_end(input).map_err(fail)?;
        Ok(Uint8Array::from(body.as_slice()))
    }
}

/// The right to protect one reply.
#[wasm_bindgen(js_name = ResponseRight)]
pub struct WasmResponseRight(Option<ResponseRight>);

impl WasmResponseRight {
    /// Use the right up, but keep it if the engine gives it back with an error.
    fn use_up<R>(
        &mut self,
        work: impl FnOnce(ResponseRight) -> Result<R, (Error, ResponseRight)>,
    ) -> Result<R, JsValue> {
        work(take(&mut self.0)?).map_err(|(error, right)| {
            self.0 = Some(right);
            fail(error)
        })
    }
}

#[wasm_bindgen(js_class = ResponseRight)]
impl WasmResponseRight {
    /// Protect one whole reply.
    ///
    /// # Errors
    ///
    /// Returns a state, validation, or cryptographic error. An invalid reply keeps the right.
    pub fn protect(
        &mut self,
        status: u16,
        headers_json: &str,
        body: &[u8],
    ) -> Result<Uint8Array, JsValue> {
        let headers = parse_headers(headers_json)?;
        let bytes = self.use_up(|right| right.protect(status, &headers, body))?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Start an SSE reply.
    ///
    /// # Errors
    ///
    /// Returns the errors of `protect`.
    pub fn begin(
        &mut self,
        status: u16,
        headers_json: &str,
    ) -> Result<WasmResponseWriter, JsValue> {
        let headers = parse_headers(headers_json)?;
        let (writer, bytes) = self.use_up(|right| right.begin(status, &headers))?;
        Ok(WasmResponseWriter {
            bytes,
            writer: Some(writer),
        })
    }
}

/// Writes the events of one SSE reply.
#[wasm_bindgen(js_name = ResponseWriter)]
pub struct WasmResponseWriter {
    bytes: Vec<u8>,
    writer: Option<ResponseWriter>,
}

#[wasm_bindgen(js_class = ResponseWriter)]
impl WasmResponseWriter {
    /// Move the first bytes of the reply into one JavaScript array.
    pub fn take_bytes(&mut self) -> Uint8Array {
        Uint8Array::from(std::mem::take(&mut self.bytes).as_slice())
    }

    /// Protect one whole event with LF line ends.
    ///
    /// # Errors
    ///
    /// Returns a state, shape, limit, or cryptographic error.
    pub fn seal_event(&mut self, event: &[u8]) -> Result<Uint8Array, JsValue> {
        let bytes = live(&mut self.writer)?.seal_event(event).map_err(fail)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }

    /// Return the last bytes.
    ///
    /// # Errors
    ///
    /// Returns a state or cryptographic error.
    pub fn finish(&mut self) -> Result<Uint8Array, JsValue> {
        let bytes = take(&mut self.writer)?.finish().map_err(fail)?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }
}
