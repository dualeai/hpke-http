//! Private Node-API boundary. The WASM module in `typescript/native` describes each
//! function.
//!
//! The two have the same functions and errors.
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

use boundary::{
    Fault, consumed_error, key_pairs, limits, parse_headers, parse_method, serialize_headers, text,
    unix_seconds,
};
use hpke_http as engine;
use napi::{
    Env,
    bindgen_prelude::{Either, ToNapiValue, Uint8ArraySlice, Undefined},
    sys,
};
use napi_derive::napi;
use zeroize::Zeroizing;

type Result<T> = napi::Result<T>;

impl From<Fault> for napi::Error {
    fn from(fault: Fault) -> Self {
        Self::from_reason(fault.0)
    }
}

fn fail(error: engine::Error) -> napi::Error {
    Fault::from(error).into()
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

fn optional_bytes(value: Option<Vec<u8>>) -> Either<Uint8Array, Undefined> {
    optional(value.map(Uint8Array::from))
}

/// Borrow the content of an object that has no one-use stage.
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

fn size(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| fail(engine::Error::LimitExceeded))
}

#[napi(js_name = "engine_version")]
pub fn engine_version() -> &'static str {
    engine::build_info().version
}

#[napi(js_name = "protocol_id")]
pub fn protocol_id() -> &'static str {
    engine::build_info().protocol
}

#[napi(js_name = "binding_abi")]
pub fn binding_abi() -> u32 {
    engine::build_info().binding_abi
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
pub fn generate_key_pair(key_id: &[u8]) -> Result<KeyPair> {
    let (private_key, public_key) = engine::generate_key_pair(key_id)
        .map_err(fail)?
        .into_parts();
    Ok(KeyPair {
        private_key,
        public_key,
    })
}

#[napi(catch_unwind)]
pub fn public_key_from_private(private_key: String, key_id: &[u8]) -> Result<String> {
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
    pub fn key_id(&self) -> Uint8Array<&[u8]> {
        self.0.key_id().into()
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

    #[napi(catch_unwind, js_name = "begin_stream")]
    pub fn begin_stream(
        &self,
        method: String,
        authority: String,
        path: String,
        headers_json: String,
        now_unix_s: f64,
    ) -> Result<StreamRequestSealer> {
        let head = engine::RequestHead {
            method: parse_method(&method)?,
            authority: authority.into_bytes(),
            path: path.into_bytes(),
            headers: parse_headers(&headers_json)?,
        };
        let (inner, first) = live(&self.0)?
            .begin_stream_at(&head, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(StreamRequestSealer {
            inner: Some(inner),
            first,
        })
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
    ) -> Result<ProtectedRequest> {
        let request = engine::Request {
            method: parse_method(&method)?,
            authority: authority.into_bytes(),
            path: path.into_bytes(),
            headers: parse_headers(&headers_json)?,
            body: body.to_vec(),
        };
        let (envelope, token) = live(&self.0)?
            .protect_at(&request, unix_seconds(now_unix_s)?)
            .map_err(fail)?
            .into_parts();
        Ok(ProtectedRequest {
            envelope,
            token: Some(token),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct StreamRequestSealer {
    inner: Option<engine::StreamRequestSealer>,
    first: Vec<u8>,
}

#[napi]
impl StreamRequestSealer {
    #[napi(js_name = "take_start")]
    pub fn take_start(&mut self) -> Uint8Array {
        std::mem::take(&mut self.first).into()
    }

    #[napi(catch_unwind)]
    pub fn push(&mut self, input: &[u8]) -> Result<StreamPush> {
        let (consumed, record) = live_mut(&mut self.inner)?.push(input).map_err(fail)?;
        Ok(StreamPush {
            consumed: size(consumed)?,
            record,
        })
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<ProtectedRequest> {
        let (envelope, token) = take(&mut self.inner)?.finish().map_err(fail)?;
        Ok(ProtectedRequest {
            envelope,
            token: Some(token),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.inner = None;
        self.first = Vec::new();
    }
}

#[napi]
#[derive(Default)]
pub struct StreamPush {
    consumed: u32,
    record: Option<Vec<u8>>,
}

#[napi]
impl StreamPush {
    #[napi(getter)]
    pub fn consumed(&self) -> u32 {
        self.consumed
    }

    #[napi(js_name = "take_record")]
    pub fn take_record(&mut self) -> Either<Uint8Array, Undefined> {
        optional_bytes(self.record.take())
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
pub struct ProtectedRequest {
    envelope: Vec<u8>,
    token: Option<engine::ResponseToken>,
}

#[napi]
impl ProtectedRequest {
    #[napi(js_name = "take_envelope")]
    pub fn take_envelope(&mut self) -> Uint8Array {
        std::mem::take(&mut self.envelope).into()
    }

    #[napi(js_name = "into_opener")]
    pub fn into_opener(&mut self) -> Result<ResponseOpener> {
        Ok(ResponseOpener(Some(take(&mut self.token)?.into_opener())))
    }

    #[napi]
    pub fn free(&mut self) {
        self.token = None;
        self.envelope = Vec::new();
    }
}

#[napi]
pub struct ResponseOpener(Option<engine::ResponseOpener>);

#[napi]
impl ResponseOpener {
    #[napi(catch_unwind)]
    pub fn feed(&mut self, input: &[u8]) -> Result<FeedResult> {
        let (consumed, record) = live_mut(&mut self.0)?.feed(input).map_err(fail)?;
        FeedResult::new(consumed, record)
    }

    #[napi(catch_unwind, js_name = "finish_eof")]
    pub fn finish_eof(&mut self) -> Result<Either<Response, Undefined>> {
        let response = live_mut(&mut self.0)?.finish_eof().map_err(fail)?;
        Ok(optional(response.map(Response::from_engine).transpose()?))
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
pub struct FeedResult {
    consumed: u32,
    kind: u32,
    status: u32,
    headers_json: String,
    mode: u32,
    block: Vec<u8>,
}

impl FeedResult {
    fn new(consumed: usize, record: Option<engine::ResponseRecord>) -> Result<Self> {
        let mut result = Self {
            consumed: size(consumed)?,
            ..Self::default()
        };
        match record {
            Some(engine::ResponseRecord::Start(head)) => {
                result.kind = 1;
                result.status = head.status.into();
                result.headers_json = serialize_headers(&head.headers)?;
                result.mode = match head.mode {
                    engine::ResponseMode::Finite => 1,
                    engine::ResponseMode::Sse => 2,
                };
            }
            Some(engine::ResponseRecord::SseData(block)) => {
                result.kind = 2;
                result.block = block;
            }
            Some(engine::ResponseRecord::End) => result.kind = 3,
            None => {}
        }
        Ok(result)
    }
}

#[napi]
impl FeedResult {
    #[napi(getter)]
    pub fn consumed(&self) -> u32 {
        self.consumed
    }

    #[napi(getter)]
    pub fn kind(&self) -> u32 {
        self.kind
    }

    #[napi(getter)]
    pub fn status(&self) -> u32 {
        self.status
    }

    #[napi(getter, js_name = "headers_json")]
    pub fn headers_json(&self) -> &str {
        &self.headers_json
    }

    #[napi(getter)]
    pub fn mode(&self) -> u32 {
        self.mode
    }

    #[napi(getter)]
    pub fn block(&self) -> Uint8Array<&[u8]> {
        self.block.as_slice().into()
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
#[derive(Default)]
pub struct Response {
    status: u32,
    headers_json: String,
    body: Vec<u8>,
}

impl Response {
    fn from_engine(response: engine::Response) -> Result<Self> {
        Ok(Self {
            status: response.status.into(),
            headers_json: serialize_headers(&response.headers)?,
            body: response.body,
        })
    }
}

#[napi]
impl Response {
    #[napi(getter)]
    pub fn status(&self) -> u32 {
        self.status
    }

    #[napi(getter, js_name = "headers_json")]
    pub fn headers_json(&self) -> &str {
        &self.headers_json
    }

    #[napi(getter)]
    pub fn body(&self) -> Uint8Array<&[u8]> {
        self.body.as_slice().into()
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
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
    pub fn preparse(&self, envelope: &[u8]) -> Result<PreparsedRequest> {
        let request = live(&self.0)?.preparse(envelope).map_err(fail)?;
        Ok(PreparsedRequest {
            psk_id: request.credential.psk_id,
            token: Some(request.token),
        })
    }

    #[napi(js_name = "max_complete_envelope_len")]
    #[allow(clippy::cast_precision_loss)]
    pub fn max_complete_envelope_len(&self) -> Result<f64> {
        let length = live(&self.0)?.max_complete_envelope_len().map_err(fail)?;
        Ok(length as f64)
    }

    #[napi(catch_unwind, js_name = "stream_start_length")]
    pub fn stream_start_length(&self, input: &[u8]) -> Result<Either<u32, Undefined>> {
        let length = live(&self.0)?.stream_start_length(input).map_err(fail)?;
        Ok(optional(length.map(size).transpose()?))
    }

    #[napi(catch_unwind, js_name = "preparse_stream")]
    pub fn preparse_stream(&self, first: &[u8]) -> Result<PreparsedStreamRequest> {
        let request = live(&self.0)?.preparse_stream(first).map_err(fail)?;
        Ok(PreparsedStreamRequest {
            psk_id: request.credential.psk_id,
            token: Some(request.token),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct PreparsedRequest {
    psk_id: Vec<u8>,
    token: Option<engine::StartToken>,
}

#[napi]
impl PreparsedRequest {
    #[napi(getter, js_name = "psk_id")]
    pub fn psk_id(&self) -> Uint8Array<&[u8]> {
        self.psk_id.as_slice().into()
    }

    #[napi(catch_unwind)]
    pub fn authenticate(
        &mut self,
        server: &Server,
        psk: &[u8],
        now_unix_s: f64,
    ) -> Result<AuthenticatedRequest> {
        let token = take(&mut self.token)?;
        let request = live(&server.0)?
            .authenticate_at(token, psk, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(AuthenticatedRequest {
            replay: request.replay,
            token: Some(request.token),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.token = None;
    }
}

#[napi]
pub struct PreparsedStreamRequest {
    psk_id: Vec<u8>,
    token: Option<engine::StreamStartToken>,
}

#[napi]
impl PreparsedStreamRequest {
    #[napi(getter, js_name = "psk_id")]
    pub fn psk_id(&self) -> Uint8Array<&[u8]> {
        self.psk_id.as_slice().into()
    }

    #[napi(catch_unwind)]
    pub fn authenticate(
        &mut self,
        server: &Server,
        psk: &[u8],
        now_unix_s: f64,
    ) -> Result<AuthenticatedStreamRequest> {
        let token = take(&mut self.token)?;
        let request = live(&server.0)?
            .authenticate_stream_at(token, psk, unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        Ok(AuthenticatedStreamRequest {
            replay: request.replay,
            token: Some(request.token),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        self.token = None;
    }
}

#[napi]
pub struct AuthenticatedRequest {
    replay: engine::ReplayRequest,
    token: Option<engine::ReplayToken>,
}

#[napi]
impl AuthenticatedRequest {
    #[napi(getter, js_name = "replay_id")]
    pub fn replay_id(&self) -> Uint8Array {
        self.replay.id.to_vec().into()
    }

    #[napi(getter, js_name = "retain_until_exclusive")]
    #[allow(clippy::cast_precision_loss)]
    pub fn retain_until_exclusive(&self) -> f64 {
        self.replay.retain_until_exclusive as f64
    }

    #[napi(catch_unwind)]
    pub fn admit(&mut self, accepted: bool, now_unix_s: f64) -> Result<OpenedRequest> {
        let opened = take(&mut self.token)?
            .admit_at(self.replay.decision(accepted), unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        OpenedRequest::from_engine(opened.request, opened.response)
    }

    #[napi]
    pub fn free(&mut self) {
        self.token = None;
    }
}

#[napi]
pub struct AuthenticatedStreamRequest {
    replay: engine::ReplayRequest,
    token: Option<engine::StreamReplayToken>,
}

#[napi]
impl AuthenticatedStreamRequest {
    #[napi(getter, js_name = "replay_id")]
    pub fn replay_id(&self) -> Uint8Array {
        self.replay.id.to_vec().into()
    }

    #[napi(getter, js_name = "retain_until_exclusive")]
    #[allow(clippy::cast_precision_loss)]
    pub fn retain_until_exclusive(&self) -> f64 {
        self.replay.retain_until_exclusive as f64
    }

    #[napi(catch_unwind)]
    pub fn admit(&mut self, accepted: bool, now_unix_s: f64) -> Result<OpenedStreamRequest> {
        let opened = take(&mut self.token)?
            .admit_at(self.replay.decision(accepted), unix_seconds(now_unix_s)?)
            .map_err(fail)?;
        OpenedStreamRequest::from_engine(opened.head, opened.reader)
    }

    #[napi]
    pub fn free(&mut self) {
        self.token = None;
    }
}

#[napi]
#[derive(Default)]
pub struct OpenedStreamRequest {
    method: &'static str,
    authority: String,
    path: String,
    headers_json: String,
    reader: Option<engine::StreamRequestOpener>,
}

impl OpenedStreamRequest {
    fn from_engine(head: engine::RequestHead, reader: engine::StreamRequestOpener) -> Result<Self> {
        Ok(Self {
            method: head.method.as_str(),
            authority: text(head.authority)?,
            path: text(head.path)?,
            headers_json: serialize_headers(&head.headers)?,
            reader: Some(reader),
        })
    }
}

#[napi]
impl OpenedStreamRequest {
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

    #[napi(catch_unwind)]
    pub fn feed(&mut self, input: &[u8]) -> Result<RequestFeed> {
        let (consumed, record) = live_mut(&mut self.reader)?.feed(input).map_err(fail)?;
        let (kind, block) = match record {
            None => (0, Vec::new()),
            Some(engine::StreamRequestRecord::Data(block)) => (1, block),
            Some(engine::StreamRequestRecord::End) => (2, Vec::new()),
        };
        Ok(RequestFeed {
            consumed: size(consumed)?,
            kind,
            block,
        })
    }

    #[napi(catch_unwind, js_name = "finish_eof")]
    pub fn finish_eof(&mut self) -> Result<OpenedRequest> {
        let capability = take(&mut self.reader)?.finish_eof().map_err(fail)?;
        // The head moves to the new object, so that its fields stay true.
        Ok(OpenedRequest {
            method: self.method,
            authority: std::mem::take(&mut self.authority),
            path: std::mem::take(&mut self.path),
            headers_json: std::mem::take(&mut self.headers_json),
            body: Vec::new(),
            response: Some(capability),
        })
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
#[derive(Default)]
pub struct RequestFeed {
    consumed: u32,
    kind: u32,
    block: Vec<u8>,
}

#[napi]
impl RequestFeed {
    #[napi(getter)]
    pub fn consumed(&self) -> u32 {
        self.consumed
    }

    #[napi(getter)]
    pub fn kind(&self) -> u32 {
        self.kind
    }

    #[napi(getter)]
    pub fn block(&self) -> Uint8Array<&[u8]> {
        self.block.as_slice().into()
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
#[derive(Default)]
pub struct OpenedRequest {
    method: &'static str,
    authority: String,
    path: String,
    headers_json: String,
    body: Vec<u8>,
    response: Option<engine::ResponseCapability>,
}

impl OpenedRequest {
    fn from_engine(request: engine::Request, response: engine::ResponseCapability) -> Result<Self> {
        Ok(Self {
            method: request.method.as_str(),
            authority: text(request.authority)?,
            path: text(request.path)?,
            headers_json: serialize_headers(&request.headers)?,
            body: request.body,
            response: Some(response),
        })
    }
}

#[napi]
impl OpenedRequest {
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

    #[napi(js_name = "take_body")]
    pub fn take_body(&mut self) -> Uint8Array {
        std::mem::take(&mut self.body).into()
    }

    #[napi(catch_unwind, js_name = "protect_response")]
    pub fn protect_response(
        &mut self,
        status: u16,
        headers_json: String,
        body: &[u8],
    ) -> Result<Uint8Array> {
        let envelope = take(&mut self.response)?
            .protect_finite_parts(status, parse_headers(&headers_json)?, body)
            .map_err(fail)?;
        Ok(envelope.into())
    }

    #[napi(catch_unwind, js_name = "start_response")]
    pub fn start_response(&mut self, status: u16, headers_json: String) -> Result<ResponseSealer> {
        let (inner, first) = take(&mut self.response)?
            .into_sealer(status, parse_headers(&headers_json)?)
            .map_err(fail)?;
        Ok(ResponseSealer {
            inner: Some(inner),
            first,
        })
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
pub struct ResponseSealer {
    inner: Option<engine::ResponseSealer>,
    first: Vec<u8>,
}

#[napi]
impl ResponseSealer {
    #[napi(js_name = "take_start")]
    pub fn take_start(&mut self) -> Uint8Array {
        std::mem::take(&mut self.first).into()
    }

    #[napi(catch_unwind, js_name = "seal_finite_body")]
    pub fn seal_finite_body(&mut self, body: &[u8]) -> Result<Either<Uint8Array, Undefined>> {
        let record = live_mut(&mut self.inner)?
            .seal_finite_body(body)
            .map_err(fail)?;
        Ok(optional_bytes(record))
    }

    #[napi(catch_unwind, js_name = "seal_sse_block")]
    pub fn seal_sse_block(&mut self, block: &[u8]) -> Result<Uint8Array> {
        let record = live_mut(&mut self.inner)?
            .seal_sse_block(block)
            .map_err(fail)?;
        Ok(record.into())
    }

    #[napi(catch_unwind)]
    pub fn finish(&mut self) -> Result<Uint8Array> {
        let record = live_mut(&mut self.inner)?.finish().map_err(fail)?;
        Ok(record.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.inner = None;
        self.first = Vec::new();
    }
}
