//! Private `PyO3` boundary. The Python facade owns all public API names.

#![forbid(unsafe_code)]

use std::sync::{Mutex, MutexGuard, PoisonError};

use hpke_http::{
    Client, Error, HeaderField, Limits, Method, ReplayRequest, ReplayToken, Request, RequestHead,
    Response, ResponseCapability, ResponseMode, ResponseOpener, ResponseRecord, ResponseSealer,
    ResponseToken, Server, ServerKey, SseSplitter, StartToken, StreamReplayToken,
    StreamRequestOpener, StreamRequestRecord, StreamRequestSealer, StreamStartToken, TrustedRoots,
    build_info, generate_key_pair, public_key_from_private, signing,
};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyRuntimeError, PyValueError},
    prelude::*,
    pybacked::PyBackedBytes,
    types::{PyBytes, PyModule},
};

create_exception!(
    _native,
    NativeError,
    PyException,
    "Stable error reported by the native hpke-http engine."
);

type NativeLimitTuple = (
    Option<usize>,
    Option<usize>,
    Option<usize>,
    Option<usize>,
    Option<u64>,
);
type NativeHeaders = Vec<(String, String)>;
type NativeResponse = (u16, NativeHeaders, Vec<u8>);
type NativeRecord = (String, u16, NativeHeaders, String, Vec<u8>);
type NativeStreamRecord = (String, Vec<u8>);
/// Kind, SHA-256 fingerprint, key ID, end date, use time, raw record.
type NativeKeyFile = (
    &'static str,
    Vec<u8>,
    Option<Vec<u8>>,
    Option<u64>,
    Option<u32>,
    Option<Vec<u8>>,
);

/// The state of one native object that a call can work on with the GIL released.
///
/// `Ready`: no call runs and the state is here. `Busy`: one call moved the state out and works on it
/// without the lock. `Closed`: closed, used up, or failed; the state is gone.
enum Slot<T> {
    Ready(Box<T>),
    Busy,
    Closed,
}

/// Why a call cannot start, or why the binding dropped its output.
enum Refused {
    Busy,
    Closed,
}

impl From<Refused> for PyErr {
    fn from(refused: Refused) -> Self {
        match refused {
            Refused::Busy => PyRuntimeError::new_err("object is in use by another call"),
            Refused::Closed => continuation_consumed(),
        }
    }
}

/// One state for a `frozen` class. The lock is held only to move a `Slot`: no Python code, no
/// `py.detach`, no engine code and no drop of the state run under it. So it cannot deadlock with the
/// GIL, and no panic can poison it. `close` from any thread never waits for a call and never fails.
struct Shared<T> {
    slot: Mutex<Slot<T>>,
}

/// Closes the object if a call unwinds. The owned state then drops by unwind.
struct OnUnwind<'a, T> {
    owner: &'a Shared<T>,
    armed: bool,
}

impl<T> Drop for OnUnwind<'_, T> {
    fn drop(&mut self) {
        if self.armed {
            self.owner.close();
        }
    }
}

impl<T> Shared<T> {
    fn new(state: T) -> Self {
        Self {
            slot: Mutex::new(Slot::Ready(Box::new(state))),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Slot<T>> {
        // Only moves run under the lock, so poison cannot occur. If it does, the slot is still whole.
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn begin(&self) -> Result<Box<T>, Refused> {
        let mut slot = self.lock();
        match std::mem::replace(&mut *slot, Slot::Busy) {
            Slot::Ready(state) => Ok(state),
            Slot::Busy => Err(Refused::Busy),
            Slot::Closed => {
                *slot = Slot::Closed;
                Err(Refused::Closed)
            }
        }
    }

    /// `Some` keeps the object usable, `None` closes it. `Err`: `close` came during the call; the
    /// state then drops here, after the lock is released.
    fn end(&self, state: Option<Box<T>>) -> Result<(), Refused> {
        let mut slot = self.lock();
        if matches!(*slot, Slot::Busy) {
            *slot = state.map_or(Slot::Closed, Slot::Ready);
            Ok(())
        } else {
            drop(slot);
            drop(state);
            Err(Refused::Closed)
        }
    }

    /// A call that can keep the object usable; `keep` says if it does. If `close` came during the
    /// call, drop the output and report the object as closed: no record or END after `close`.
    fn call<R>(
        &self,
        keep: impl FnOnce(&R) -> bool,
        work: impl FnOnce(&mut T) -> R,
    ) -> Result<R, Refused> {
        let mut state = self.begin()?;
        let mut unwind = OnUnwind {
            owner: self,
            armed: true,
        };
        let output = work(&mut state);
        unwind.armed = false;
        let kept = keep(&output).then_some(state);
        self.end(kept).map(|()| output)
    }

    /// A call that uses the state up. If `close` came during the call, drop the output and report
    /// the object as closed.
    fn consume<R>(&self, work: impl FnOnce(T) -> R) -> Result<R, Refused> {
        let state = self.begin()?;
        let mut unwind = OnUnwind {
            owner: self,
            armed: true,
        };
        let output = work(*state);
        unwind.armed = false;
        self.end(None).map(|()| output)
    }

    fn close(&self) {
        let old = std::mem::replace(&mut *self.lock(), Slot::Closed);
        drop(old);
    }

    fn consumed(&self) -> bool {
        !matches!(*self.lock(), Slot::Ready(_))
    }
}

/// A value that one call takes once, with no work on it (`take_envelope`, `take_body`).
fn take_once<T: Default>(value: &Mutex<T>) -> T {
    std::mem::take(&mut *value.lock().unwrap_or_else(PoisonError::into_inner))
}

#[pyfunction]
fn native_build_info() -> (&'static str, &'static str, u32) {
    let info = build_info();
    (info.version, info.protocol, info.binding_abi)
}

#[pyfunction]
fn native_generate_key_pair(key_id: &[u8]) -> PyResult<(String, String)> {
    let pair = generate_key_pair(key_id).map_err(native_error)?;
    let (private_key, public_key) = pair.into_parts();
    Ok((private_key.to_string(), public_key))
}

#[pyfunction]
fn native_public_key_from_private(private_key: &str, key_id: &[u8]) -> PyResult<String> {
    public_key_from_private(private_key, key_id).map_err(native_error)
}

#[pyfunction]
fn native_generate_root_key_pair() -> PyResult<(String, String)> {
    let pair = signing::generate_root_key_pair().map_err(native_error)?;
    let (private_key, public_key) = pair.into_parts();
    Ok((private_key.to_string(), public_key))
}

#[pyfunction]
fn native_sign_key_record(
    root_private_key: &str,
    server_public_key: &str,
    expires_at: u64,
    use_for_s: u32,
) -> PyResult<String> {
    signing::sign_key_record(root_private_key, server_public_key, expires_at, use_for_s)
        .map_err(native_error)
}

#[pyfunction]
fn native_describe_key_file(file: &[u8]) -> PyResult<NativeKeyFile> {
    let file = signing::describe(file).map_err(native_error)?;
    let kind = match file.kind {
        signing::KeyFileKind::RootPrivate => "root private key",
        signing::KeyFileKind::RootPublic => "root public key",
        signing::KeyFileKind::ServerPrivate => "server private key",
        signing::KeyFileKind::ServerPublic => "server public key",
        signing::KeyFileKind::KeyRecord => "key record",
    };
    Ok((
        kind,
        file.fingerprint.to_vec(),
        file.key_id,
        file.expires_at,
        file.use_for_s,
        file.record,
    ))
}

#[pyclass(name = "TrustedRoots", module = "hpke_http._native", frozen)]
struct NativeTrustedRoots {
    inner: TrustedRoots,
}

#[pymethods]
impl NativeTrustedRoots {
    #[new]
    #[allow(clippy::needless_pass_by_value)]
    fn new(roots: Vec<String>) -> PyResult<Self> {
        let inner = TrustedRoots::new(&roots).map_err(native_error)?;
        Ok(Self { inner })
    }
}

#[pyclass(name = "ServerKey", module = "hpke_http._native", frozen)]
struct NativeServerKey {
    inner: ServerKey,
}

#[pymethods]
impl NativeServerKey {
    #[staticmethod]
    fn from_record(record: &[u8], roots: &NativeTrustedRoots) -> PyResult<Self> {
        let inner = ServerKey::from_record(record, &roots.inner).map_err(native_error)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn pinned(public_key: &str) -> PyResult<Self> {
        let inner = ServerKey::pinned(public_key).map_err(native_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn key_id(&self) -> Vec<u8> {
        self.inner.key_id().to_vec()
    }

    #[getter]
    fn expires_at(&self) -> Option<u64> {
        self.inner.expires_at()
    }

    #[getter]
    fn use_for_s(&self) -> Option<u32> {
        self.inner.use_for_s()
    }
}

#[pyclass(name = "Client", module = "hpke_http._native")]
struct NativeClient {
    inner: Client,
}

#[pymethods]
impl NativeClient {
    #[new]
    fn new(
        server_key: &NativeServerKey,
        psk: Vec<u8>,
        psk_id: Vec<u8>,
        limits: NativeLimitTuple,
    ) -> PyResult<Self> {
        let inner = Client::new(server_key.inner.clone(), psk, psk_id, make_limits(limits))
            .map_err(native_error)?;
        Ok(Self { inner })
    }

    fn protect(
        &self,
        py: Python<'_>,
        method: &str,
        authority: Vec<u8>,
        path: Vec<u8>,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    ) -> PyResult<NativeProtectedRequest> {
        let request = Request {
            method: parse_method(method)?,
            authority,
            path,
            headers: import_headers(headers),
            body,
        };
        let protected = py
            .detach(|| self.inner.protect(&request))
            .map_err(native_error)?;
        let (envelope, response_token) = protected.into_parts();
        Ok(NativeProtectedRequest::new(envelope, response_token))
    }

    fn begin_stream(
        &self,
        py: Python<'_>,
        method: &str,
        authority: Vec<u8>,
        path: Vec<u8>,
        headers: NativeHeaders,
    ) -> PyResult<(NativeStreamRequestSealer, Vec<u8>)> {
        let head = RequestHead {
            method: parse_method(method)?,
            authority,
            path,
            headers: import_headers(headers),
        };
        let (inner, first) = py
            .detach(|| self.inner.begin_stream(&head))
            .map_err(native_error)?;
        Ok((
            NativeStreamRequestSealer {
                inner: Shared::new(inner),
            },
            first,
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "StreamRequestSealer", module = "hpke_http._native", frozen)]
struct NativeStreamRequestSealer {
    inner: Shared<StreamRequestSealer>,
}

#[pymethods]
impl NativeStreamRequestSealer {
    #[allow(clippy::needless_pass_by_value)]
    fn push(&self, py: Python<'_>, part: PyBackedBytes) -> PyResult<(usize, Option<Vec<u8>>)> {
        self.inner
            .call(Result::is_ok, |inner| py.detach(|| inner.push(&part)))?
            .map_err(native_error)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<(Vec<u8>, NativeProtectedRequest)> {
        let (end, response_token) = self
            .inner
            .consume(|inner| py.detach(move || inner.finish()))?
            .map_err(native_error)?;
        Ok((end, NativeProtectedRequest::new(Vec::new(), response_token)))
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "ProtectedRequest", module = "hpke_http._native", frozen)]
struct NativeProtectedRequest {
    envelope: Mutex<Vec<u8>>,
    response_token: Shared<ResponseToken>,
}

impl NativeProtectedRequest {
    fn new(envelope: Vec<u8>, response_token: ResponseToken) -> Self {
        Self {
            envelope: Mutex::new(envelope),
            response_token: Shared::new(response_token),
        }
    }
}

#[pymethods]
impl NativeProtectedRequest {
    fn take_envelope<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let envelope = take_once(&self.envelope);
        PyBytes::new(py, &envelope)
    }

    fn open_finite_response(
        &self,
        py: Python<'_>,
        envelope: PyBackedBytes,
    ) -> PyResult<NativeResponse> {
        let response = self
            .response_token
            .consume(|token| py.detach(move || token.open_finite(&envelope)))?
            .map_err(native_error)?;
        export_response(response)
    }

    fn take_opener(&self) -> PyResult<NativeResponseOpener> {
        // The work runs in `consume`, so a `discard` during it drops the opener.
        let opener = self
            .response_token
            .consume(hpke_http::ResponseToken::into_opener)?;
        Ok(NativeResponseOpener {
            inner: Shared::new(opener),
        })
    }

    #[getter]
    fn consumed(&self) -> bool {
        self.response_token.consumed()
    }

    fn discard(&self) {
        self.response_token.close();
    }

    fn __repr__(&self) -> String {
        format!(
            "ProtectedRequest(consumed={})",
            self.response_token.consumed()
        )
    }
}

#[pyclass(name = "Server", module = "hpke_http._native")]
struct NativeServer {
    inner: Server,
}

#[pymethods]
impl NativeServer {
    #[new]
    #[allow(clippy::needless_pass_by_value)]
    fn new(
        private_key: &str,
        public_key: &str,
        accepted_keys: Vec<(String, String)>,
        limits: NativeLimitTuple,
    ) -> PyResult<Self> {
        let limits = make_limits(limits);
        let inner = Server::with_accepted_keys(private_key, public_key, &accepted_keys, limits)
            .map_err(native_error)?;
        Ok(Self { inner })
    }

    fn preparse(
        &self,
        py: Python<'_>,
        envelope: PyBackedBytes,
    ) -> PyResult<NativePreparsedRequest> {
        let preparsed = py
            .detach(move || self.inner.preparse(&envelope))
            .map_err(native_error)?;
        Ok(NativePreparsedRequest {
            psk_id: preparsed.credential.psk_id,
            token: Shared::new(preparsed.token),
        })
    }

    fn stream_start_length(&self, input: &[u8]) -> PyResult<Option<usize>> {
        self.inner.stream_start_length(input).map_err(native_error)
    }

    fn preparse_stream(&self, first: &[u8]) -> PyResult<NativePreparsedStreamRequest> {
        let preparsed = self.inner.preparse_stream(first).map_err(native_error)?;
        Ok(NativePreparsedStreamRequest {
            psk_id: preparsed.credential.psk_id,
            token: Shared::new(preparsed.token),
        })
    }

    #[getter]
    fn key_record(&self) -> Option<Vec<u8>> {
        self.inner.key_record().map(<[u8]>::to_vec)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

#[pyclass(name = "PreparsedStreamRequest", module = "hpke_http._native", frozen)]
struct NativePreparsedStreamRequest {
    psk_id: Vec<u8>,
    token: Shared<StreamStartToken>,
}

#[pymethods]
impl NativePreparsedStreamRequest {
    #[getter]
    fn psk_id(&self) -> Vec<u8> {
        self.psk_id.clone()
    }

    #[allow(clippy::needless_pass_by_value)]
    fn authenticate(
        &self,
        py: Python<'_>,
        server: &NativeServer,
        psk: PyBackedBytes,
    ) -> PyResult<NativeAuthenticatedStreamRequest> {
        let authenticated = self
            .token
            .consume(|token| py.detach(|| server.inner.authenticate_stream(token, &psk)))?
            .map_err(native_error)?;
        Ok(NativeAuthenticatedStreamRequest {
            replay: authenticated.replay,
            token: Shared::new(authenticated.token),
        })
    }

    fn discard(&self) {
        self.token.close();
    }
}

#[pyclass(
    name = "AuthenticatedStreamRequest",
    module = "hpke_http._native",
    frozen
)]
struct NativeAuthenticatedStreamRequest {
    replay: ReplayRequest,
    token: Shared<StreamReplayToken>,
}

#[pymethods]
impl NativeAuthenticatedStreamRequest {
    #[getter]
    fn replay_id(&self) -> Vec<u8> {
        self.replay.id.to_vec()
    }

    #[getter]
    fn retain_until_exclusive(&self) -> u64 {
        self.replay.retain_until_exclusive
    }

    fn admit(&self, admitted: bool) -> PyResult<NativeOpenedStreamRequest> {
        // The work runs in `consume`, so a `discard` during it drops the opened request.
        let opened = self
            .token
            .consume(|token| token.admit(self.replay.decision(admitted)))?
            .map_err(native_error)?;
        Ok(NativeOpenedStreamRequest {
            method: opened.head.method.as_str(),
            authority: opened.head.authority,
            path: opened.head.path,
            headers: export_headers(opened.head.headers)?,
            reader: Shared::new(opened.reader),
        })
    }

    fn discard(&self) {
        self.token.close();
    }
}

#[pyclass(name = "OpenedStreamRequest", module = "hpke_http._native", frozen)]
struct NativeOpenedStreamRequest {
    method: &'static str,
    authority: Vec<u8>,
    path: Vec<u8>,
    headers: NativeHeaders,
    reader: Shared<StreamRequestOpener>,
}

#[pymethods]
impl NativeOpenedStreamRequest {
    #[getter]
    fn method(&self) -> &'static str {
        self.method
    }
    #[getter]
    fn authority(&self) -> Vec<u8> {
        self.authority.clone()
    }
    #[getter]
    fn path(&self) -> Vec<u8> {
        self.path.clone()
    }
    #[getter]
    fn headers(&self) -> NativeHeaders {
        self.headers.clone()
    }

    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (input, offset=0))]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
    ) -> PyResult<(usize, Option<NativeStreamRecord>)> {
        let input = unread(&input, offset)?;
        let (used, record) = self
            .reader
            .call(Result::is_ok, |reader| py.detach(|| reader.feed(input)))?
            .map_err(native_error)?;
        Ok((
            used,
            record.map(|record| match record {
                StreamRequestRecord::Data(part) => ("data".to_owned(), part),
                StreamRequestRecord::End => ("end".to_owned(), Vec::new()),
            }),
        ))
    }

    fn finish_eof(&self, py: Python<'_>) -> PyResult<NativeOpenedRequest> {
        let response_capability = self
            .reader
            .consume(|reader| py.detach(|| reader.finish_eof()))?
            .map_err(native_error)?;
        Ok(NativeOpenedRequest {
            method: self.method,
            authority: self.authority.clone(),
            path: self.path.clone(),
            headers: self.headers.clone(),
            body: Mutex::new(None),
            response_capability: Shared::new(response_capability),
        })
    }

    fn close(&self) {
        self.reader.close();
    }
}

#[pyclass(name = "PreparsedRequest", module = "hpke_http._native", frozen)]
struct NativePreparsedRequest {
    psk_id: Vec<u8>,
    token: Shared<StartToken>,
}

#[pymethods]
impl NativePreparsedRequest {
    #[getter]
    fn psk_id(&self) -> Vec<u8> {
        self.psk_id.clone()
    }

    fn authenticate(
        &self,
        py: Python<'_>,
        server: &NativeServer,
        psk: PyBackedBytes,
    ) -> PyResult<NativeAuthenticatedRequest> {
        let authenticated = self
            .token
            .consume(|token| py.detach(move || server.inner.authenticate(token, &psk)))?
            .map_err(native_error)?;
        Ok(NativeAuthenticatedRequest {
            replay: authenticated.replay,
            token: Shared::new(authenticated.token),
        })
    }

    #[getter]
    fn consumed(&self) -> bool {
        self.token.consumed()
    }

    fn discard(&self) {
        self.token.close();
    }
}

#[pyclass(name = "AuthenticatedRequest", module = "hpke_http._native", frozen)]
struct NativeAuthenticatedRequest {
    replay: ReplayRequest,
    token: Shared<ReplayToken>,
}

#[pymethods]
impl NativeAuthenticatedRequest {
    #[getter]
    fn replay_id(&self) -> Vec<u8> {
        self.replay.id.to_vec()
    }

    #[getter]
    fn retain_until_exclusive(&self) -> u64 {
        self.replay.retain_until_exclusive
    }

    fn admit(&self, admitted: bool) -> PyResult<NativeOpenedRequest> {
        // The work runs in `consume`, so a `discard` during it drops the opened request.
        let opened = self
            .token
            .consume(|token| token.admit(self.replay.decision(admitted)))?
            .map_err(native_error)?;
        Ok(NativeOpenedRequest {
            method: opened.request.method.as_str(),
            authority: opened.request.authority,
            path: opened.request.path,
            headers: export_headers(opened.request.headers)?,
            body: Mutex::new(Some(opened.request.body)),
            response_capability: Shared::new(opened.response),
        })
    }

    #[getter]
    fn consumed(&self) -> bool {
        self.token.consumed()
    }

    fn discard(&self) {
        self.token.close();
    }
}

#[pyclass(name = "OpenedRequest", module = "hpke_http._native", frozen)]
struct NativeOpenedRequest {
    method: &'static str,
    authority: Vec<u8>,
    path: Vec<u8>,
    headers: Vec<(String, String)>,
    body: Mutex<Option<Vec<u8>>>,
    response_capability: Shared<ResponseCapability>,
}

#[pymethods]
impl NativeOpenedRequest {
    #[getter]
    fn method(&self) -> &'static str {
        self.method
    }

    #[getter]
    fn authority(&self) -> Vec<u8> {
        self.authority.clone()
    }

    #[getter]
    fn path(&self) -> Vec<u8> {
        self.path.clone()
    }

    #[getter]
    fn headers(&self) -> Vec<(String, String)> {
        self.headers.clone()
    }

    fn take_body<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let body = take_once(&self.body).ok_or_else(continuation_consumed)?;
        Ok(PyBytes::new(py, &body))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn protect_response(
        &self,
        py: Python<'_>,
        status: u16,
        headers: Vec<(String, String)>,
        body: PyBackedBytes,
    ) -> PyResult<Vec<u8>> {
        let headers = import_headers(headers);
        self.response_capability
            .consume(|capability| {
                py.detach(|| capability.protect_finite_parts(status, headers, &body))
            })?
            .map_err(native_error)
    }

    fn take_sealer(
        &self,
        py: Python<'_>,
        status: u16,
        headers: NativeHeaders,
    ) -> PyResult<(NativeResponseSealer, Vec<u8>)> {
        let (inner, first) = self
            .response_capability
            .consume(|capability| {
                py.detach(|| capability.into_sealer(status, import_headers(headers)))
            })?
            .map_err(native_error)?;
        Ok((
            NativeResponseSealer {
                inner: Shared::new(inner),
            },
            first,
        ))
    }

    #[getter]
    fn response_consumed(&self) -> bool {
        self.response_capability.consumed()
    }

    fn discard_response(&self) {
        self.response_capability.close();
    }
}

#[pyclass(name = "ResponseOpener", module = "hpke_http._native", frozen)]
struct NativeResponseOpener {
    inner: Shared<ResponseOpener>,
}

#[pymethods]
impl NativeResponseOpener {
    // PyO3 owns this byte view while the GIL is released.
    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (input, offset=0))]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
    ) -> PyResult<(usize, Option<NativeRecord>)> {
        let input = unread(&input, offset)?;
        // An engine error closes the engine reader, so the state can stay.
        let (used, record) = self
            .inner
            .call(|_| true, |inner| py.detach(|| inner.feed(input)))?
            .map_err(native_error)?;
        let record = match record {
            Some(ResponseRecord::Start(head)) => Some((
                "start".to_owned(),
                head.status,
                export_headers(head.headers)?,
                match head.mode {
                    ResponseMode::Finite => "finite",
                    ResponseMode::Sse => "sse",
                }
                .to_owned(),
                Vec::new(),
            )),
            Some(ResponseRecord::SseData(block)) => {
                Some(("data".to_owned(), 0, Vec::new(), String::new(), block))
            }
            Some(ResponseRecord::End) => {
                Some(("end".to_owned(), 0, Vec::new(), String::new(), Vec::new()))
            }
            None => None,
        };
        Ok((used, record))
    }

    fn finish_eof(&self, py: Python<'_>) -> PyResult<Option<NativeResponse>> {
        // The engine closes itself here. Keep the state after an error:
        // a later call then gets the engine error.
        let response = self
            .inner
            .call(Result::is_err, |inner| py.detach(|| inner.finish_eof()))?
            .map_err(native_error)?;
        response.map(export_response).transpose()
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "ResponseSealer", module = "hpke_http._native", frozen)]
struct NativeResponseSealer {
    inner: Shared<ResponseSealer>,
}

#[pymethods]
impl NativeResponseSealer {
    // An engine error closes the engine writer, so the state can stay.
    #[allow(clippy::needless_pass_by_value)]
    fn seal_finite_body(&self, py: Python<'_>, body: PyBackedBytes) -> PyResult<Option<Vec<u8>>> {
        self.inner
            .call(
                |_| true,
                |inner| py.detach(|| inner.seal_finite_body(&body)),
            )?
            .map_err(native_error)
    }

    // An engine error closes the engine writer, so the state can stay.
    #[allow(clippy::needless_pass_by_value)]
    fn seal_sse_block(&self, py: Python<'_>, block: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.inner
            .call(|_| true, |inner| py.detach(|| inner.seal_sse_block(&block)))?
            .map_err(native_error)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        // The engine closes itself here. Keep the state after an error:
        // a later call then gets the engine error.
        self.inner
            .call(Result::is_err, |inner| py.detach(|| inner.finish()))?
            .map_err(native_error)
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "SseSplitter", module = "hpke_http._native", frozen)]
struct NativeSseSplitter {
    inner: Shared<SseSplitter>,
}

#[pymethods]
impl NativeSseSplitter {
    // TODO: A large `max_block_len`, such as 10**12, lets a block with no blank line fill memory.
    // Unlike the other limits, no code checks it against the hard limits. The sealer rejects a long
    // block only after the splitter holds all of it. Reject a value above `HARD_MAX_BODY_LEN` here.
    // Source: https://doc.rust-lang.org/std/alloc/fn.handle_alloc_error.html
    #[new]
    fn new(max_block_len: usize) -> Self {
        Self {
            inner: Shared::new(SseSplitter::new(max_block_len)),
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    #[pyo3(signature = (input, offset=0, max_bytes=None))]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
        max_bytes: Option<usize>,
    ) -> PyResult<(usize, Option<Vec<u8>>)> {
        let input = unread(&input, offset)?;
        let input = &input[..max_bytes.unwrap_or(input.len()).min(input.len())];
        // An engine error closes the engine splitter, so the state can stay.
        self.inner
            .call(|_| true, |inner| py.detach(|| inner.feed(input)))?
            .map_err(native_error)
    }

    // The engine's `finish` discards the incomplete block and closes the splitter.
    // A drop does the same.
    fn finish(&self) {
        self.inner.close();
    }

    fn close(&self) {
        self.inner.close();
    }
}

/// The engine checks them when it makes a client or a server.
fn make_limits(values: NativeLimitTuple) -> Limits {
    let (max_body_len, max_header_bytes, max_header_count, max_target_len, max_request_bytes) =
        values;
    let defaults = Limits::default();
    Limits {
        max_body_len: max_body_len.unwrap_or(defaults.max_body_len),
        max_header_bytes: max_header_bytes.unwrap_or(defaults.max_header_bytes),
        max_header_count: max_header_count.unwrap_or(defaults.max_header_count),
        max_target_len: max_target_len.unwrap_or(defaults.max_target_len),
        max_request_bytes: max_request_bytes.unwrap_or(defaults.max_request_bytes),
    }
}

/// The bytes after the ones that earlier calls used.
fn unread(input: &[u8], offset: usize) -> PyResult<&[u8]> {
    input
        .get(offset..)
        .ok_or_else(|| PyValueError::new_err("offset exceeds input length"))
}

fn parse_method(value: &str) -> PyResult<Method> {
    Method::from_bytes(value.as_bytes())
        .map_err(|_| PyValueError::new_err("unsupported HTTP method"))
}

fn import_headers(headers: Vec<(String, String)>) -> Vec<HeaderField> {
    headers
        .into_iter()
        .map(|(name, value)| HeaderField {
            name: name.into_bytes(),
            value: value.into_bytes(),
        })
        .collect()
}

/// The engine lets only ASCII through.
fn export_headers(headers: Vec<HeaderField>) -> PyResult<Vec<(String, String)>> {
    let text = |bytes| String::from_utf8(bytes).map_err(|_| native_error(Error::MalformedEnvelope));
    headers
        .into_iter()
        .map(|field| Ok((text(field.name)?, text(field.value)?)))
        .collect()
}

fn export_response(response: Response) -> PyResult<NativeResponse> {
    Ok((
        response.status,
        export_headers(response.headers)?,
        response.body,
    ))
}

fn native_error(error: Error) -> PyErr {
    NativeError::new_err((error.code(), error.to_string()))
}

fn continuation_consumed() -> PyErr {
    PyRuntimeError::new_err("continuation already consumed")
}

#[pymodule]
#[pyo3(name = "_native")]
fn native_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("NativeError", module.py().get_type::<NativeError>())?;
    module.add_function(wrap_pyfunction!(native_build_info, module)?)?;
    module.add_function(wrap_pyfunction!(native_generate_key_pair, module)?)?;
    module.add_function(wrap_pyfunction!(native_public_key_from_private, module)?)?;
    module.add_function(wrap_pyfunction!(native_generate_root_key_pair, module)?)?;
    module.add_function(wrap_pyfunction!(native_sign_key_record, module)?)?;
    module.add_function(wrap_pyfunction!(native_describe_key_file, module)?)?;
    module.add_class::<NativeTrustedRoots>()?;
    module.add_class::<NativeServerKey>()?;
    module.add_class::<NativeClient>()?;
    module.add_class::<NativeProtectedRequest>()?;
    module.add_class::<NativeStreamRequestSealer>()?;
    module.add_class::<NativeServer>()?;
    module.add_class::<NativePreparsedStreamRequest>()?;
    module.add_class::<NativeAuthenticatedStreamRequest>()?;
    module.add_class::<NativeOpenedStreamRequest>()?;
    module.add_class::<NativePreparsedRequest>()?;
    module.add_class::<NativeAuthenticatedRequest>()?;
    module.add_class::<NativeOpenedRequest>()?;
    module.add_class::<NativeResponseOpener>()?;
    module.add_class::<NativeResponseSealer>()?;
    module.add_class::<NativeSseSplitter>()?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::{Refused, Shared};

    /// A state that counts its drops: the binding must drop it exactly once.
    struct Counted(Arc<AtomicUsize>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn shared() -> (Arc<Shared<Counted>>, Arc<AtomicUsize>) {
        let drops = Arc::new(AtomicUsize::new(0));
        (Arc::new(Shared::new(Counted(drops.clone()))), drops)
    }

    #[test]
    fn keep_rules_and_consume() {
        let (state, drops) = shared();
        assert!(matches!(state.call(|_| true, |_| 1), Ok(1)));
        assert!(!state.consumed());
        assert!(matches!(state.call(|_| false, |_| 2), Ok(2)));
        assert!(state.consumed());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(matches!(state.call(|_| true, |_| 3), Err(Refused::Closed)));
        assert!(matches!(state.consume(|_| ()), Err(Refused::Closed)));
    }

    #[test]
    fn a_second_call_during_a_call_is_busy() {
        let (state, _drops) = shared();
        let inner = state.call(|_| true, |_| state.call(|_| true, |_| 0_u8).err());
        assert!(matches!(inner, Ok(Some(Refused::Busy))));
        assert!(!state.consumed());
    }

    #[test]
    fn close_during_a_call_drops_the_state_and_the_output() {
        let (state, drops) = shared();
        let output = state.call(
            |_| true,
            |_| {
                state.close();
                "record"
            },
        );
        assert!(matches!(output, Err(Refused::Closed)));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(state.consumed());
        state.close();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_panic_closes_the_object_and_drops_the_state() {
        let (state, drops) = shared();
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _ = state.call(|_| true, |_| -> u8 { panic!("injected engine panic") });
        }));
        assert!(unwound.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(matches!(
            state.call(|_| true, |_| 0_u8),
            Err(Refused::Closed)
        ));
        state.close();
        assert!(!state.slot.is_poisoned());
    }

    #[test]
    fn close_during_consume_drops_the_output() {
        let (state, drops) = shared();
        let output_drops = Arc::new(AtomicUsize::new(0));
        let output = state.consume(|token| {
            drop(token);
            state.close();
            Counted(output_drops.clone()) // as `admit` builds an opened request from the token
        });
        assert!(matches!(output, Err(Refused::Closed)));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(output_drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_panic_in_consume_closes_the_object_and_drops_the_state() {
        let (state, drops) = shared();
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _ = state.consume(|token| -> u8 {
                let _keep = token;
                panic!("injected engine panic")
            });
        }));
        assert!(unwound.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert!(state.consumed());
        assert!(matches!(state.consume(|_| 0_u8), Err(Refused::Closed)));
        assert!(!state.slot.is_poisoned());
    }

    #[test]
    fn close_from_another_thread_does_not_wait_for_the_call() {
        let (state, drops) = shared();
        let inside = Arc::new(Barrier::new(2));
        let closed = Arc::new(Barrier::new(2));
        let worker = {
            let (state, inside, closed) = (state.clone(), inside.clone(), closed.clone());
            thread::spawn(move || {
                state.call(
                    |_| true,
                    |_| {
                        inside.wait();
                        closed.wait();
                        "record"
                    },
                )
            })
        };
        inside.wait();
        state.close(); // returns while the call is in its work
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        closed.wait();
        let output = worker.join().expect("worker thread");
        assert!(matches!(output, Err(Refused::Closed)));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
