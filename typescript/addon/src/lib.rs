//! Private Node-API boundary. The WASM module in `typescript/native` describes each
//! function.
//!
//! The two have the same functions and errors, but only this one has `seed_random`.
//! `free` drops the content now, because JavaScript frees the object later.

// Only the macros of napi and the `Uint8Array` conversion below have unsafe code.
#![deny(unsafe_code)]
#![allow(
    missing_docs,
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value
)]

#[path = "../../native/src/boundary.rs"]
mod boundary;
mod socket;

use std::sync::atomic::{AtomicBool, Ordering};

use boundary::{
    Fault, PartData, consumed_error, key_pairs, limits, parse_headers, read, request_head,
    serialize_headers, socket_head, text, unix_seconds,
};
use hpke_http as engine;
use napi::{
    Env, Task,
    bindgen_prelude::{Either, ToNapiValue, Uint8ArraySlice, Undefined},
    sys,
};
use napi_derive::napi;
use socket::{AuthenticatedSocket, SocketOpening};
use zeroize::Zeroizing;

type Result<T> = napi::Result<T>;

impl From<Fault> for napi::Error {
    fn from(fault: Fault) -> Self {
        Self::from_reason(fault.0)
    }
}

fn fail(error: impl Into<Fault>) -> napi::Error {
    error.into().into()
}

/// Bytes that go into memory of JavaScript, as from the WASM module. The type of
/// napi lends Rust memory: Node frees that late and cannot transfer it.
/// A getter gives `&[u8]`, so that the bytes are copied once, not twice.
pub struct Uint8Array<T = Vec<u8>>(T);

#[allow(unsafe_code)]
impl<T: AsRef<[u8]>> ToNapiValue for Uint8Array<T> {
    unsafe fn to_napi_value(env: sys::napi_env, value: Self) -> Result<sys::napi_value> {
        let copy = Uint8ArraySlice::copy_from(&Env::from_raw(env), value.0)?;
        // SAFETY: the caller gives the environment of the present call.
        unsafe { ToNapiValue::to_napi_value(env, copy) }
    }
}

impl<T> From<T> for Uint8Array<T> {
    fn from(bytes: T) -> Self {
        Self(bytes)
    }
}

/// `undefined` in place of the `null` that napi makes from `None`.
fn optional<T>(value: Option<T>) -> Either<T, Undefined> {
    value.map_or(Either::B(()), Either::A)
}

/// Borrow the content of an object. It has none after `free` and after its last call.
#[allow(clippy::ref_option)]
fn live<T>(value: &Option<T>) -> Result<&T> {
    Ok(value.as_ref().ok_or_else(consumed_error)?)
}

fn live_mut<T>(value: &mut Option<T>) -> Result<&mut T> {
    Ok(value.as_mut().ok_or_else(consumed_error)?)
}

fn take<T>(value: &mut Option<T>) -> Result<T> {
    Ok(value.take().ok_or_else(consumed_error)?)
}

#[napi]
pub fn facts() -> String {
    boundary::facts()
}

/// Ask AWS-LC for one random byte, and drop it. The first call in a process waits about 20 ms for CPU jitter
/// (`tree_drbg_jitter_entropy.c`): a thread of the pool of Node.js waits here, so that the first request does not.
struct SeedRandom;

impl Task for SeedRandom {
    type Output = ();
    type JsValue = ();

    fn compute(&mut self) -> Result<()> {
        // The first request asks again, and reports an error.
        let _ = aws_lc_rs::rand::fill(&mut [0]);
        Ok(())
    }

    fn resolve(&mut self, _env: Env, (): ()) -> Result<()> {
        Ok(())
    }
}

/// Start `SeedRandom`, one time for each process. Only a client needs it: a server takes no random bytes from AWS-LC.
#[napi]
pub fn seed_random(env: Env) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Ordering::Relaxed) {
        // Without the task, the first request waits.
        let _ = env.spawn(SeedRandom);
    }
}

#[napi]
pub struct Limits(engine::Limits);

#[napi]
impl Limits {
    #[napi(constructor)]
    pub fn new(
        max_body_len: Option<u32>,
        max_header_bytes: Option<u32>,
        max_header_count: Option<u32>,
        max_target_len: Option<u32>,
        max_request_bytes: Option<f64>,
    ) -> Result<Self> {
        Ok(Self(limits(
            max_body_len,
            max_header_bytes,
            max_header_count,
            max_target_len,
            max_request_bytes,
        )?))
    }

    #[napi]
    pub fn free(&self) {}
}

#[napi]
pub struct KeyPair {
    private_key: Zeroizing<String>,
    public_key: String,
}

#[napi]
impl KeyPair {
    #[napi(getter, js_name = "private_key")]
    pub fn private_key(&self) -> &str {
        &self.private_key
    }

    #[napi(getter, js_name = "public_key")]
    pub fn public_key(&self) -> &str {
        &self.public_key
    }

    #[napi]
    pub fn free(&mut self) {
        self.private_key = Zeroizing::default();
    }
}

#[napi(catch_unwind)]
pub fn generate_key_pair(key_id: u8) -> Result<KeyPair> {
    let (private_key, public_key) = engine::generate_key_pair(key_id)
        .map_err(fail)?
        .into_parts();
    Ok(KeyPair {
        private_key,
        public_key,
    })
}

#[napi(catch_unwind)]
pub fn public_key_from_private(private_key: String, key_id: u8) -> Result<String> {
    let private_key = Zeroizing::new(private_key);
    engine::public_key_from_private(&private_key, key_id).map_err(fail)
}

#[napi]
pub struct TrustedRoots(Option<engine::TrustedRoots>);

#[napi]
impl TrustedRoots {
    #[napi(constructor, catch_unwind)]
    pub fn new(roots: Vec<String>) -> Result<Self> {
        let roots = engine::TrustedRoots::new(&roots).map_err(fail)?;
        Ok(Self(Some(roots)))
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct ServerKey(engine::ServerKey);

#[napi]
impl ServerKey {
    #[napi(factory, catch_unwind, js_name = "from_record")]
    pub fn from_record(record: &[u8], roots: &TrustedRoots, now_unix_s: f64) -> Result<Self> {
        engine::ServerKey::from_record_at(record, live(&roots.0)?, unix_seconds(now_unix_s)?)
            .map(Self)
            .map_err(fail)
    }

    #[napi(factory, catch_unwind)]
    pub fn pinned(public_key: String) -> Result<Self> {
        engine::ServerKey::pinned(&public_key)
            .map(Self)
            .map_err(fail)
    }

    #[napi(getter, js_name = "key_id")]
    pub fn key_id(&self) -> u8 {
        self.0.key_id()
    }

    #[napi(getter, js_name = "expires_at")]
    #[allow(clippy::cast_precision_loss)]
    pub fn expires_at(&self) -> Either<f64, Undefined> {
        optional(self.0.expires_at().map(|value| value as f64))
    }

    #[napi(getter, js_name = "use_for_s")]
    pub fn use_for_s(&self) -> Either<u32, Undefined> {
        optional(self.0.use_for_s())
    }
}

#[napi]
pub struct Client(Option<engine::Client>);

#[napi]
impl Client {
    #[napi(constructor, catch_unwind)]
    pub fn new(server_key: &ServerKey, psk: &[u8], psk_id: &[u8], limits: &Limits) -> Result<Self> {
        engine::Client::new(
            server_key.0.clone(),
            psk.to_vec(),
            psk_id.to_vec(),
            limits.0,
        )
        .map(|client| Self(Some(client)))
        .map_err(fail)
    }

    #[napi(catch_unwind)]
    pub fn protect(
        &self,
        method: String,
        authority: String,
        path: String,
        headers_json: String,
        body: &[u8],
        now_unix_s: f64,
    ) -> Result<Outgoing> {
        let head = request_head(&method, authority, path, &headers_json)?;
        let (bytes, reader) = live(&self.0)?
            .protect_at(&head, body, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(Outgoing {
            bytes,
            reader: Some(reader),
            writer: None,
        })
    }

    #[napi(catch_unwind)]
    pub fn begin(
        &self,
        method: String,
        authority: String,
        path: String,
        headers_json: String,
        now_unix_s: f64,
    ) -> Result<Outgoing> {
        let head = request_head(&method, authority, path, &headers_json)?;
        let (writer, reader, bytes) = live(&self.0)?
            .begin_at(&head, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(Outgoing {
            bytes,
            reader: Some(reader),
            writer: Some(writer),
        })
    }

    #[napi(catch_unwind)]
    pub fn connect(
        &self,
        authority: String,
        path: String,
        headers_json: String,
        now_unix_s: f64,
    ) -> Result<SocketOpening> {
        let head = socket_head(authority, path, &headers_json)?;
        let (opening, bytes) = live(&self.0)?
            .connect_at(&head, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(SocketOpening {
            bytes,
            opening: Some(opening),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
#[derive(Default)]
pub struct Outgoing {
    bytes: Vec<u8>,
    reader: Option<engine::ResponseReader>,
    writer: Option<engine::RequestWriter>,
}

#[napi]
impl Outgoing {
    #[napi(js_name = "take_bytes")]
    pub fn take_bytes(&mut self) -> Uint8Array {
        std::mem::take(&mut self.bytes).into()
    }

    #[napi(js_name = "take_reader")]
    pub fn take_reader(&mut self) -> Result<ResponseReader> {
        Ok(ResponseReader(Some(take(&mut self.reader)?)))
    }

    #[napi(js_name = "take_writer")]
    pub fn take_writer(&mut self) -> Result<RequestWriter> {
        Ok(RequestWriter(Some(take(&mut self.writer)?)))
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
pub struct RequestWriter(Option<engine::RequestWriter>);

#[napi]
impl RequestWriter {
    #[napi(catch_unwind)]
    pub fn push(&mut self, part: &[u8]) -> Result<Uint8Array> {
        let bytes = live_mut(&mut self.0)?.push(part).map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<Uint8Array> {
        let bytes = take(&mut self.0)?.finish().map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

// TODO: A `feed` has a fixed cost of 1.3 to 2.9 microseconds, about 10 times that of WASM. The
// call itself is 10 % of it. The rest is this class object, its GC finalizer, and 3 more calls to
// read it (getters, `free`). Return plain values: `#[napi(object)]` or `#[napi(array)]`. This
// changes the `NativeModule` members of both modules. Source: https://napi.rs/docs/concepts/class
#[napi]
#[derive(Default)]
pub struct Part(PartData);

#[napi]
impl Part {
    #[napi(getter)]
    pub fn used(&self) -> u32 {
        self.0.used
    }

    #[napi(getter)]
    pub fn kind(&self) -> u32 {
        self.0.kind
    }

    #[napi(getter)]
    pub fn status(&self) -> u32 {
        self.0.status
    }

    #[napi(getter, js_name = "headers_json")]
    pub fn headers_json(&self) -> &str {
        &self.0.headers_json
    }

    #[napi(getter)]
    pub fn bytes(&self) -> Uint8Array<&[u8]> {
        self.0.bytes.as_slice().into()
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

fn clear_part(output: Option<(u32, Vec<u8>)>) -> Either<Part, Undefined> {
    optional(output.map(|(used, bytes)| Part(PartData::clear(used, bytes))))
}

#[napi]
pub struct ResponseReader(Option<engine::ResponseReader>);

impl ResponseReader {
    fn part(output: Option<(u32, engine::ResponsePart)>) -> Result<Either<Part, Undefined>> {
        let part = output.map(|(used, part)| PartData::reply(used, part));
        Ok(optional(part.transpose()?.map(Part)))
    }
}

#[napi]
impl ResponseReader {
    #[napi(catch_unwind)]
    pub fn feed(&mut self, input: &[u8]) -> Result<Either<Part, Undefined>> {
        let reader = live_mut(&mut self.0)?;
        Self::part(read(input, |rest| reader.feed(rest))?)
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<Either<Part, Undefined>> {
        let reader = live_mut(&mut self.0)?;
        Self::part(read(&[], |_| reader.finish())?)
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct Server(Option<engine::Server>);

#[napi]
impl Server {
    #[napi(constructor, catch_unwind)]
    pub fn new(
        private_key: String,
        public_key: String,
        accepted_keys: Vec<String>,
        limits: &Limits,
    ) -> Result<Self> {
        let private_key = Zeroizing::new(private_key);
        let accepted_keys = Zeroizing::new(accepted_keys);
        let accepted = key_pairs(&accepted_keys)?;
        engine::Server::with_accepted_keys(&private_key, &public_key, &accepted, limits.0)
            .map(|server| Self(Some(server)))
            .map_err(fail)
    }

    #[napi(getter, js_name = "key_record")]
    pub fn key_record(&self) -> Result<Either<Uint8Array<&[u8]>, Undefined>> {
        let record = live(&self.0)?.key_record();
        Ok(optional(record.map(Uint8Array::from)))
    }

    #[napi(catch_unwind)]
    pub fn authenticate(
        &self,
        start: &mut RequestStart,
        psk: Option<Uint8ArraySlice<'_>>,
        now_unix_s: f64,
    ) -> Result<Authenticated> {
        let server = live(&self.0)?;
        let now = unix_seconds(now_unix_s)?;
        server
            .authenticate_at(take(&mut start.start)?, psk.as_deref(), now)
            .map(|authenticated| Authenticated(Some(authenticated)))
            .map_err(fail)
    }

    #[napi(catch_unwind, js_name = "authenticate_socket")]
    pub fn authenticate_socket(
        &self,
        start: &mut RequestStart,
        psk: Option<Uint8ArraySlice<'_>>,
        now_unix_s: f64,
    ) -> Result<AuthenticatedSocket> {
        let server = live(&self.0)?;
        let now = unix_seconds(now_unix_s)?;
        server
            .authenticate_socket_at(take(&mut start.start)?, psk.as_deref(), now)
            .map(|authenticated| AuthenticatedSocket(Some(authenticated)))
            .map_err(fail)
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct StartReader(Option<engine::StartReader>);

#[napi]
impl StartReader {
    #[napi(constructor)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(Some(engine::StartReader::default()))
    }

    #[napi(catch_unwind)]
    pub fn feed(&mut self, input: &[u8]) -> Result<Either<RequestStart, Undefined>> {
        let reader = live_mut(&mut self.0)?;
        let output = read(input, |rest| reader.feed(rest))?;
        Ok(optional(output.map(|(used, start)| RequestStart {
            used,
            start: Some(start),
        })))
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<RequestStart> {
        let start = take(&mut self.0)?.finish().map_err(fail)?;
        Ok(RequestStart {
            used: 0,
            start: Some(start),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct RequestStart {
    used: u32,
    start: Option<engine::RequestStart>,
}

#[napi]
impl RequestStart {
    #[napi(factory, catch_unwind, js_name = "from_message")]
    pub fn from_message(message: &[u8]) -> Result<Self> {
        let start = engine::RequestStart::from_message(message).map_err(fail)?;
        Ok(Self {
            used: 0,
            start: Some(start),
        })
    }

    #[napi(getter)]
    pub fn used(&self) -> u32 {
        self.used
    }

    #[napi(getter, js_name = "psk_id")]
    pub fn psk_id(&self) -> Result<Uint8Array<&[u8]>> {
        Ok(live(&self.start)?.psk_id().into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.start = None;
    }
}

#[napi]
pub struct Authenticated(Option<engine::Authenticated>);

#[napi]
impl Authenticated {
    #[napi(getter, js_name = "replay_id")]
    pub fn replay_id(&self) -> Result<Uint8Array> {
        Ok(live(&self.0)?.replay_id.to_vec().into())
    }

    #[napi(getter, js_name = "retain_until")]
    #[allow(clippy::cast_precision_loss)]
    pub fn retain_until(&self) -> Result<f64> {
        Ok(live(&self.0)?.retain_until as f64)
    }

    #[napi(catch_unwind)]
    pub fn admit(&mut self, accepted: bool, now_unix_s: f64) -> Result<Admitted> {
        let now = unix_seconds(now_unix_s)?;
        let engine::Admitted {
            head,
            reader,
            right,
        } = take(&mut self.0)?.admit_at(accepted, now).map_err(fail)?;
        Ok(Admitted {
            method: head.method.as_str(),
            authority: text(head.authority)?,
            path: text(head.path)?,
            headers_json: serialize_headers(&head.headers)?,
            reader: Some(reader),
            right: Some(right),
        })
    }

    #[napi(catch_unwind)]
    pub fn refuse(&mut self, status: u16) -> Result<Uint8Array> {
        let reply = take(&mut self.0)?.refuse(status).map_err(fail)?;
        Ok(reply.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
#[derive(Default)]
pub struct Admitted {
    method: &'static str,
    authority: String,
    path: String,
    headers_json: String,
    reader: Option<engine::RequestReader>,
    right: Option<engine::ResponseRight>,
}

#[napi]
impl Admitted {
    #[napi(getter)]
    pub fn method(&self) -> &str {
        self.method
    }

    #[napi(getter)]
    pub fn authority(&self) -> &str {
        &self.authority
    }

    #[napi(getter)]
    pub fn path(&self) -> &str {
        &self.path
    }

    #[napi(getter, js_name = "headers_json")]
    pub fn headers_json(&self) -> &str {
        &self.headers_json
    }

    #[napi(js_name = "take_reader")]
    pub fn take_reader(&mut self) -> Result<RequestReader> {
        Ok(RequestReader(Some(take(&mut self.reader)?)))
    }

    #[napi(js_name = "take_right")]
    pub fn take_right(&mut self) -> Result<ResponseRight> {
        Ok(ResponseRight(Some(take(&mut self.right)?)))
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
pub struct RequestReader(Option<engine::RequestReader>);

#[napi]
impl RequestReader {
    #[napi(catch_unwind)]
    pub fn feed(&mut self, input: &[u8]) -> Result<Either<Part, Undefined>> {
        let reader = live_mut(&mut self.0)?;
        Ok(clear_part(read(input, |rest| reader.feed(rest))?))
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<Either<Part, Undefined>> {
        let reader = live_mut(&mut self.0)?;
        Ok(clear_part(read(&[], |_| reader.finish())?))
    }

    #[napi(catch_unwind, js_name = "read_to_end")]
    pub fn read_to_end(&mut self, input: &[u8]) -> Result<Uint8Array> {
        let body = take(&mut self.0)?.read_to_end(input).map_err(fail)?;
        Ok(body.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct ResponseRight(Option<engine::ResponseRight>);

impl ResponseRight {
    fn use_up<R>(
        &mut self,
        work: impl FnOnce(
            engine::ResponseRight,
        ) -> std::result::Result<R, (engine::Error, engine::ResponseRight)>,
    ) -> Result<R> {
        work(take(&mut self.0)?).map_err(|(error, right)| {
            self.0 = Some(right);
            fail(error)
        })
    }
}

#[napi]
impl ResponseRight {
    #[napi(catch_unwind)]
    pub fn protect(
        &mut self,
        status: u16,
        headers_json: String,
        body: &[u8],
    ) -> Result<Uint8Array> {
        let headers = parse_headers(&headers_json)?;
        let bytes = self.use_up(|right| right.protect(status, &headers, body))?;
        Ok(bytes.into())
    }

    #[napi(catch_unwind)]
    pub fn begin(&mut self, status: u16, headers_json: String) -> Result<ResponseWriter> {
        let headers = parse_headers(&headers_json)?;
        let (writer, bytes) = self.use_up(|right| right.begin(status, &headers))?;
        Ok(ResponseWriter {
            bytes,
            writer: Some(writer),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct ResponseWriter {
    bytes: Vec<u8>,
    writer: Option<engine::ResponseWriter>,
}

#[napi]
impl ResponseWriter {
    #[napi(js_name = "take_bytes")]
    pub fn take_bytes(&mut self) -> Uint8Array {
        std::mem::take(&mut self.bytes).into()
    }

    #[napi(catch_unwind, js_name = "seal_event")]
    pub fn seal_event(&mut self, event: &[u8]) -> Result<Uint8Array> {
        let bytes = live_mut(&mut self.writer)?
            .seal_event(event)
            .map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<Uint8Array> {
        let bytes = take(&mut self.writer)?.finish().map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.writer = None;
        self.bytes = Vec::new();
    }
}
