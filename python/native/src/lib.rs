//! Private `PyO3` boundary. The Python facade owns all public API names.

#![forbid(unsafe_code)]

mod socket;

use std::sync::{Mutex, MutexGuard, PoisonError};

use hpke_http::{
    Admitted, Authenticated, CONNECTION_FIELDS, Client, Error, HeaderField, Limits, Method,
    Refusal, RequestHead, RequestReader, RequestStart, RequestWriter, ResponsePart, ResponseReader,
    ResponseRight, ResponseWriter, Server, ServerKey, SseSplitter, StartReader, TrustedRoots,
    check_client, generate_key_pair, public_key_from_private, signing,
};
use pyo3::{
    create_exception,
    exceptions::{PyException, PyRuntimeError, PyValueError},
    intern,
    prelude::*,
    pybacked::PyBackedBytes,
    sync::PyOnceLock,
    types::{PyBytes, PyDict, PyModule},
};
use socket::{
    NativeAdmittedSocket, NativeAuthenticatedSocket, NativeSocketOpening, NativeSocketReader,
    NativeSocketWriter,
};

create_exception!(
    _native,
    NativeError,
    PyException,
    "Stable error reported by the native hpke-http engine."
);

create_exception!(
    _native,
    NativeRefusalError,
    PyException,
    "The server refuses a request: code, message, status, the protected reply, and the close code of a socket."
);

create_exception!(
    _native,
    NativeSocketError,
    PyException,
    "A bad message on a socket: code, message, and the code for the Close."
);

type NativeLimits = (usize, usize, usize, usize, u64);
type NativeHeaders = Vec<(String, String)>;
/// Kind (`head`, `sse` or `finite`), status, headers, and clear bytes.
type NativePart = (&'static str, u16, NativeHeaders, Vec<u8>);
/// Kind, SHA-256 fingerprint, key ID, end date, use time, raw record.
type NativeKeyFile = (
    &'static str,
    Vec<u8>,
    Option<u8>,
    Option<u64>,
    Option<u32>,
    Option<Vec<u8>>,
);

/// The state of one native object that a call can work on with the GIL released.
///
/// `Ready`: no call runs and the state is here. `Busy`: one call moved the state out and works on it
/// without the lock. `Closed`: closed, used up, or failed; the state is gone.
enum Slot<T> {
    Ready(T),
    Busy,
    Closed,
}

/// Why a call cannot start, or why the binding dropped its output.
#[cfg_attr(test, derive(Debug, PartialEq))]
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
/// On free-threaded Python, only this lock keeps two threads apart.
struct Shared<T> {
    slot: Mutex<Slot<T>>,
}

/// Closes the object if a call unwinds. The owned state then drops by unwind.
struct OnUnwind<'a, T>(&'a Shared<T>);

impl<T> Drop for OnUnwind<'_, T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl<T> Shared<T> {
    fn new(state: T) -> Self {
        Self {
            slot: Mutex::new(Slot::Ready(state)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Slot<T>> {
        // Only moves run under the lock, so poison cannot occur. If it does, the slot is still whole.
        self.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn begin(&self) -> Result<T, Refused> {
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
    fn end(&self, state: Option<T>) -> Result<(), Refused> {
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

    /// Run one call. `work` gives the state back to keep the object usable. If `close` came during the
    /// call, drop the output and report the object as closed: no bytes go out after `close`.
    fn run<R>(&self, work: impl FnOnce(T) -> (R, Option<T>)) -> Result<R, Refused> {
        let state = self.begin()?;
        let unwind = OnUnwind(self);
        let (output, state) = work(state);
        std::mem::forget(unwind);
        self.end(state).map(|()| output)
    }

    /// A call that works on the state. An error closes the object.
    fn call<R, E>(
        &self,
        work: impl FnOnce(&mut T) -> Result<R, E>,
    ) -> Result<Result<R, E>, Refused> {
        self.run(|mut state| {
            let output = work(&mut state);
            let kept = output.is_ok().then_some(state);
            (output, kept)
        })
    }

    /// A call that uses the state up.
    fn consume<R>(&self, work: impl FnOnce(T) -> R) -> Result<R, Refused> {
        self.run(|state| (work(state), None))
    }

    /// A call that uses the state up, but keeps it if the engine gives it back with an error.
    fn use_up<R>(&self, work: impl FnOnce(T) -> Result<R, (Error, T)>) -> PyResult<R> {
        self.run(|state| match work(state) {
            Ok(output) => (Ok(output), None),
            Err((error, state)) => (Err(error), Some(state)),
        })?
        .map_err(native_error)
    }

    fn close(&self) {
        let old = std::mem::replace(&mut *self.lock(), Slot::Closed);
        drop(old);
    }
}

#[pyfunction]
fn native_check_client(psk: &[u8], psk_id: &[u8], limits: NativeLimits) -> PyResult<()> {
    check_client(psk, psk_id, make_limits(limits)).map_err(native_error)
}

#[pyfunction]
fn native_generate_key_pair(key_id: u8) -> PyResult<(String, String)> {
    let pair = generate_key_pair(key_id).map_err(native_error)?;
    let (private_key, public_key) = pair.into_parts();
    Ok((private_key.to_string(), public_key))
}

#[pyfunction]
fn native_public_key_from_private(private_key: &str, key_id: u8) -> PyResult<String> {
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
    fn key_id(&self) -> u8 {
        self.inner.key_id()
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
        limits: NativeLimits,
    ) -> PyResult<Self> {
        let inner = Client::new(server_key.inner.clone(), psk, psk_id, make_limits(limits))
            .map_err(native_error)?;
        Ok(Self { inner })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn protect<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        authority: Vec<u8>,
        path: Vec<u8>,
        headers: NativeHeaders,
        body: PyBackedBytes,
    ) -> PyResult<(Bound<'py, PyBytes>, NativeResponseReader)> {
        let head = import_head(method, authority, path, headers)?;
        let (wire, reader) = py
            .detach(|| self.inner.protect(&head, &body))
            .map_err(native_error)?;
        Ok((PyBytes::new(py, &wire), NativeResponseReader::new(reader)))
    }

    fn begin(
        &self,
        py: Python<'_>,
        method: &str,
        authority: Vec<u8>,
        path: Vec<u8>,
        headers: NativeHeaders,
    ) -> PyResult<(NativeRequestWriter, NativeResponseReader, Vec<u8>)> {
        let head = import_head(method, authority, path, headers)?;
        let (writer, reader, first) = py
            .detach(|| self.inner.begin(&head))
            .map_err(native_error)?;
        let writer = NativeRequestWriter {
            inner: Shared::new(writer),
        };
        Ok((writer, NativeResponseReader::new(reader), first))
    }

    fn connect(
        &self,
        py: Python<'_>,
        authority: Vec<u8>,
        path: Vec<u8>,
        headers: NativeHeaders,
    ) -> PyResult<(NativeSocketOpening, Vec<u8>)> {
        let head = socket::import_head(authority, path, headers);
        let (opening, first) = py
            .detach(|| self.inner.connect(&head))
            .map_err(native_error)?;
        Ok((NativeSocketOpening::new(opening), first))
    }
}

#[pyclass(name = "RequestWriter", module = "hpke_http._native", frozen)]
struct NativeRequestWriter {
    inner: Shared<RequestWriter>,
}

#[pymethods]
impl NativeRequestWriter {
    #[allow(clippy::needless_pass_by_value)]
    fn push(&self, py: Python<'_>, part: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.inner
            .call(|writer| run_engine(py, part.len(), || writer.push(&part)))?
            .map_err(native_error)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Vec<u8>> {
        self.inner
            .consume(|writer| run_engine(py, 0, move || writer.finish()))?
            .map_err(native_error)
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "ResponseReader", module = "hpke_http._native", frozen)]
struct NativeResponseReader {
    /// The engine reader, and whether the reply is an event stream.
    inner: Shared<(ResponseReader, bool)>,
}

impl NativeResponseReader {
    fn new(reader: ResponseReader) -> Self {
        Self {
            inner: Shared::new((reader, false)),
        }
    }
}

#[pymethods]
impl NativeResponseReader {
    // PyO3 owns this byte view while the GIL is released.
    #[allow(clippy::needless_pass_by_value)]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
    ) -> PyResult<(usize, Option<NativePart>)> {
        let (used, part) = read(&input, offset, |rest| {
            self.inner
                .call(|(reader, sse)| {
                    // One call gives at most 128 KiB of an event stream. But it decodes all that it can of a
                    // finite reply: 16 KiB of input can give 64 MiB, in 7 ms.
                    let len = if *sse { rest.len() } else { usize::MAX };
                    let part = run_engine(py, len, || reader.feed(rest))?;
                    *sse |= matches!(part, Some(ResponsePart::Head(_)));
                    Ok(part)
                })?
                .map_err(native_error)
        })?;
        Ok((used, part.map(export_part).transpose()?))
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Option<NativePart>> {
        self.inner
            .call(|(reader, _)| py.detach(|| reader.finish()))?
            .map_err(native_error)?
            .map(export_part)
            .transpose()
    }

    fn close(&self) {
        self.inner.close();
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
        limits: NativeLimits,
    ) -> PyResult<Self> {
        let limits = make_limits(limits);
        let inner = Server::with_accepted_keys(private_key, public_key, &accepted_keys, limits)
            .map_err(native_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn key_record(&self) -> Option<Vec<u8>> {
        self.inner.key_record().map(<[u8]>::to_vec)
    }

    #[allow(clippy::needless_pass_by_value)]
    fn authenticate(
        &self,
        py: Python<'_>,
        start: &NativeRequestStart,
        psk: Option<PyBackedBytes>,
    ) -> PyResult<NativeAuthenticated> {
        let authenticated = start
            .inner
            .consume(|start| py.detach(|| self.inner.authenticate(start, psk.as_deref())))?
            .map_err(refusal)?;
        Ok(NativeAuthenticated {
            replay_id: authenticated.replay_id,
            retain_until: authenticated.retain_until,
            inner: Shared::new(authenticated),
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn authenticate_socket(
        &self,
        py: Python<'_>,
        start: &NativeRequestStart,
        psk: Option<PyBackedBytes>,
    ) -> PyResult<NativeAuthenticatedSocket> {
        start
            .inner
            .consume(|start| py.detach(|| self.inner.authenticate_socket(start, psk.as_deref())))?
            .map(NativeAuthenticatedSocket::new)
            .map_err(refusal)
    }
}

#[pyclass(name = "StartReader", module = "hpke_http._native", frozen)]
struct NativeStartReader {
    inner: Shared<StartReader>,
}

#[pymethods]
impl NativeStartReader {
    #[new]
    fn new() -> Self {
        Self {
            inner: Shared::new(StartReader::default()),
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn feed(
        &self,
        input: PyBackedBytes,
        offset: usize,
    ) -> PyResult<(usize, Option<NativeRequestStart>)> {
        let (used, start) = read(&input, offset, |rest| {
            self.inner
                .call(|reader| reader.feed(rest))?
                .map_err(refusal)
        })?;
        Ok((used, start.map(NativeRequestStart::new)))
    }

    fn finish(&self) -> PyResult<NativeRequestStart> {
        self.inner
            .consume(StartReader::finish)?
            .map(NativeRequestStart::new)
            .map_err(refusal)
    }
}

#[pyclass(name = "RequestStart", module = "hpke_http._native", frozen)]
struct NativeRequestStart {
    psk_id: Vec<u8>,
    inner: Shared<RequestStart>,
}

impl NativeRequestStart {
    fn new(start: RequestStart) -> Self {
        Self {
            psk_id: start.psk_id().to_vec(),
            inner: Shared::new(start),
        }
    }
}

#[pymethods]
impl NativeRequestStart {
    #[staticmethod]
    fn from_message(message: &[u8]) -> PyResult<Self> {
        RequestStart::from_message(message)
            .map(Self::new)
            .map_err(refusal)
    }

    #[getter]
    fn psk_id(&self) -> Vec<u8> {
        self.psk_id.clone()
    }
}

#[pyclass(name = "Authenticated", module = "hpke_http._native", frozen)]
struct NativeAuthenticated {
    replay_id: [u8; 32],
    retain_until: u64,
    inner: Shared<Authenticated>,
}

/// Method, authority, path, and headers.
type NativeHead = (&'static str, Vec<u8>, Vec<u8>, NativeHeaders);

#[pymethods]
impl NativeAuthenticated {
    #[getter]
    fn replay_id(&self) -> Vec<u8> {
        self.replay_id.to_vec()
    }

    #[getter]
    fn retain_until(&self) -> u64 {
        self.retain_until
    }

    fn admit(
        &self,
        accepted: bool,
    ) -> PyResult<(NativeHead, NativeRequestReader, NativeResponseRight)> {
        let Admitted {
            head,
            reader,
            right,
        } = self
            .inner
            .consume(|authenticated| authenticated.admit(accepted))?
            .map_err(refusal)?;
        Ok((
            (
                head.method.as_str(),
                head.authority,
                head.path,
                export_headers(head.headers)?,
            ),
            NativeRequestReader {
                inner: Shared::new(reader),
            },
            NativeResponseRight {
                inner: Shared::new(right),
            },
        ))
    }

    /// Refuse the request in place of `admit`.
    fn refuse(&self, status: u16) -> PyResult<Vec<u8>> {
        self.inner
            .consume(|authenticated| authenticated.refuse(status))?
            .map_err(native_error)
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "RequestReader", module = "hpke_http._native", frozen)]
struct NativeRequestReader {
    inner: Shared<RequestReader>,
}

#[pymethods]
impl NativeRequestReader {
    #[allow(clippy::needless_pass_by_value)]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
    ) -> PyResult<(usize, Option<Vec<u8>>)> {
        read(&input, offset, |rest| {
            // One call gives at most 128 KiB, also from a few bytes of input.
            self.inner
                .call(|reader| run_engine(py, rest.len(), || reader.feed(rest)))?
                .map_err(native_error)
        })
    }

    fn finish(&self, py: Python<'_>) -> PyResult<Option<Vec<u8>>> {
        self.inner
            .call(|reader| run_engine(py, 0, || reader.finish()))?
            .map_err(native_error)
    }

    #[allow(clippy::needless_pass_by_value)]
    fn read_to_end(&self, py: Python<'_>, input: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.inner
            .consume(|reader| py.detach(|| reader.read_to_end(&input)))?
            .map_err(native_error)
    }

    fn close(&self) {
        self.inner.close();
    }
}

/// The right of one request to get one protected reply.
#[pyclass(name = "ResponseRight", module = "hpke_http._native", frozen)]
struct NativeResponseRight {
    inner: Shared<ResponseRight>,
}

#[pymethods]
impl NativeResponseRight {
    #[allow(clippy::needless_pass_by_value)]
    fn protect(
        &self,
        py: Python<'_>,
        status: u16,
        headers: NativeHeaders,
        body: PyBackedBytes,
    ) -> PyResult<Vec<u8>> {
        let headers = import_headers(headers);
        self.inner
            .use_up(|right| run_engine(py, body.len(), || right.protect(status, &headers, &body)))
    }

    fn begin(
        &self,
        py: Python<'_>,
        status: u16,
        headers: NativeHeaders,
    ) -> PyResult<(NativeResponseWriter, Vec<u8>)> {
        let headers = import_headers(headers);
        let (writer, first) = self
            .inner
            .use_up(|right| run_engine(py, 0, || right.begin(status, &headers)))?;
        let writer = NativeResponseWriter {
            inner: Shared::new(writer),
        };
        Ok((writer, first))
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "ResponseWriter", module = "hpke_http._native", frozen)]
struct NativeResponseWriter {
    inner: Shared<ResponseWriter>,
}

#[pymethods]
impl NativeResponseWriter {
    #[allow(clippy::needless_pass_by_value)]
    fn seal_event(&self, py: Python<'_>, event: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.inner
            .call(|writer| run_engine(py, event.len(), || writer.seal_event(&event)))?
            .map_err(native_error)
    }

    fn finish(&self) -> PyResult<Vec<u8>> {
        self.inner
            .consume(ResponseWriter::finish)?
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
    #[new]
    fn new(max_block_len: usize) -> PyResult<Self> {
        Ok(Self {
            inner: Shared::new(SseSplitter::new(max_block_len).map_err(native_error)?),
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn feed(
        &self,
        py: Python<'_>,
        input: PyBackedBytes,
        offset: usize,
        max_bytes: Option<usize>,
    ) -> PyResult<(usize, Option<Vec<u8>>)> {
        let input = unread(&input, offset)?;
        let input = &input[..max_bytes.unwrap_or(input.len()).min(input.len())];
        self.inner
            .call(|splitter| run_engine(py, input.len(), || splitter.feed(input)))?
            .map_err(native_error)
    }

    // The engine's `finish` discards the incomplete block and closes the splitter.
    // A drop does the same.
    fn close(&self) {
        self.inner.close();
    }
}

/// An event loop keeps the GIL for work on this many bytes or fewer. To seal 16 KiB takes 10 to 50 us on a laptop.
/// The switch interval is 5 ms. hashlib keeps the GIL too, for up to 2047 bytes.
/// `INLINE_LEN` in `_native_async.py` has the same value, because the middleware and the clients give longer work to
/// a worker thread: change both.
/// Source: <https://docs.python.org/3/library/hashlib.html#hash-algorithms>
const KEEP_GIL_LEN: usize = 16 * 1024;

/// Run engine work on `len` input bytes. It releases the GIL, except for short work in the thread of an event loop.
///
/// A Python thread that computes takes a free GIL at once, and gives it back only after the switch interval of 5 ms.
/// The loop would wait that long for each SSE event. Other threads release the GIL for short work too: a worker that
/// seals many events must let the loop run, and threads must be able to seal at the same time.
/// Free-threaded Python has no GIL to wait for, so there the rule changes almost nothing.
/// Source: <https://docs.python.org/3/library/sys.html#sys.setswitchinterval>
fn run_engine<R: Send>(py: Python<'_>, len: usize, work: impl FnOnce() -> R + Send) -> R {
    if len <= KEEP_GIL_LEN && runs_event_loop(py).unwrap_or(false) {
        work()
    } else {
        py.detach(work)
    }
}

/// Whether this thread runs an asyncio event loop. uvloop tells asyncio about its loops too.
fn runs_event_loop(py: Python<'_>) -> PyResult<bool> {
    static MODULES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    static GET_LOOP: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    // Do not import asyncio for a program that does not use it: the import takes milliseconds.
    let modules = MODULES.import(py, "sys", "modules")?;
    if !modules.contains(intern!(py, "asyncio"))? {
        return Ok(false);
    }
    let get_loop = GET_LOOP.import(py, "asyncio", "_get_running_loop")?;
    Ok(!get_loop.call0()?.is_none())
}

/// The engine checks them when it makes a client or a server.
fn make_limits(values: NativeLimits) -> Limits {
    Limits {
        max_body_len: values.0,
        max_header_bytes: values.1,
        max_header_count: values.2,
        max_target_len: values.3,
        max_request_bytes: values.4,
    }
}

/// The bytes after the ones that earlier calls used.
fn unread(input: &[u8], offset: usize) -> PyResult<&[u8]> {
    input
        .get(offset..)
        .ok_or_else(|| PyValueError::new_err("offset exceeds input length"))
}

/// Call an engine reader with the bytes from `offset`. Gives the number of bytes that it used too.
fn read<R>(
    input: &[u8],
    offset: usize,
    call: impl FnOnce(&mut &[u8]) -> PyResult<R>,
) -> PyResult<(usize, R)> {
    let input = unread(input, offset)?;
    let mut rest = input;
    let output = call(&mut rest)?;
    Ok((input.len() - rest.len(), output))
}

fn import_head(
    method: &str,
    authority: Vec<u8>,
    path: Vec<u8>,
    headers: NativeHeaders,
) -> PyResult<RequestHead> {
    Ok(RequestHead {
        method: Method::from_bytes(method.as_bytes()).map_err(native_error)?,
        authority,
        path,
        headers: import_headers(headers),
    })
}

fn import_headers(headers: NativeHeaders) -> Vec<HeaderField> {
    headers
        .into_iter()
        .map(|(name, value)| HeaderField {
            name: name.into_bytes(),
            value: value.into_bytes(),
        })
        .collect()
}

/// The engine lets only ASCII through.
fn export_headers(headers: Vec<HeaderField>) -> PyResult<NativeHeaders> {
    let text = |bytes| String::from_utf8(bytes).map_err(|_| native_error(Error::MalformedEnvelope));
    headers
        .into_iter()
        .map(|field| Ok((text(field.name)?, text(field.value)?)))
        .collect()
}

fn export_part(part: ResponsePart) -> PyResult<NativePart> {
    let (kind, status, headers, body) = match part {
        ResponsePart::Head(head) => ("head", head.status, head.headers, Vec::new()),
        ResponsePart::Sse(part) => ("sse", 0, Vec::new(), part),
        ResponsePart::Finite(reply) => ("finite", reply.status, reply.headers, reply.body),
    };
    Ok((kind, status, export_headers(headers)?, body))
}

fn refusal(refusal: Refusal) -> PyErr {
    let close_code = refusal.close_code();
    let Refusal {
        status,
        error,
        reply,
    } = refusal;
    let reply = reply.map(|reply| Python::attach(|py| PyBytes::new(py, &reply).unbind()));
    NativeRefusalError::new_err((error.code(), error.to_string(), status, reply, close_code))
}

fn native_error(error: Error) -> PyErr {
    NativeError::new_err((error.code(), error.to_string()))
}

fn continuation_consumed() -> PyErr {
    PyRuntimeError::new_err("the object is closed or already used")
}

// PyO3 tells free-threaded Python that a module works without the GIL, unless it has `gil_used = true`. Here that is
// true: no method changes a `Client` or a `Server`, and each object with a state that changes has the lock of `Shared`.
// Source: <https://pyo3.rs/v0.30.1/free-threading.html>
#[pymodule]
#[pyo3(name = "_native")]
fn native_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("NativeError", module.py().get_type::<NativeError>())?;
    module.add(
        "NativeRefusalError",
        module.py().get_type::<NativeRefusalError>(),
    )?;
    module.add(
        "NativeSocketError",
        module.py().get_type::<NativeSocketError>(),
    )?;
    module.add("VERSION", hpke_http::VERSION)?;
    module.add("SOCKET_PROTOCOL", hpke_http::SOCKET_PROTOCOL)?;
    module.add("MAX_CLIENT_MESSAGE", hpke_http::MAX_CLIENT_MESSAGE)?;
    module.add("MAX_SERVER_MESSAGE", hpke_http::MAX_SERVER_MESSAGE)?;
    module.add("SOCKET_OPEN_SECS", hpke_http::SOCKET_OPEN_SECS)?;
    module.add("SOCKET_CLOSE_SECS", hpke_http::SOCKET_CLOSE_SECS)?;
    module.add("SOCKET_PING_SECS", hpke_http::SOCKET_PING_SECS)?;
    module.add("SOCKET_PINGS", hpke_http::SOCKET_PINGS)?;
    module.add("SOCKET_LIFETIME_SECS", hpke_http::SOCKET_LIFETIME_SECS)?;
    module.add("REQUEST_MEDIA_TYPE", hpke_http::REQUEST_MEDIA_TYPE)?;
    module.add("RESPONSE_MEDIA_TYPE", hpke_http::RESPONSE_MEDIA_TYPE)?;
    module.add("KEY_RECORD_MEDIA_TYPE", hpke_http::KEY_RECORD_MEDIA_TYPE)?;
    module.add("MAX_KEY_RECORD_LEN", hpke_http::MAX_KEY_RECORD_LEN)?;
    module.add("CONNECTION_FIELDS", CONNECTION_FIELDS)?;
    module.add("METHODS", Method::ALL.map(Method::as_str))?;
    let defaults = Limits::default();
    module.add("DEFAULT_MAX_BODY_LEN", defaults.max_body_len)?;
    module.add("DEFAULT_MAX_HEADER_BYTES", defaults.max_header_bytes)?;
    module.add("DEFAULT_MAX_HEADER_COUNT", defaults.max_header_count)?;
    module.add("DEFAULT_MAX_TARGET_LEN", defaults.max_target_len)?;
    module.add("DEFAULT_MAX_REQUEST_BYTES", defaults.max_request_bytes)?;
    module.add_function(wrap_pyfunction!(native_check_client, module)?)?;
    module.add_function(wrap_pyfunction!(native_generate_key_pair, module)?)?;
    module.add_function(wrap_pyfunction!(native_public_key_from_private, module)?)?;
    module.add_function(wrap_pyfunction!(native_generate_root_key_pair, module)?)?;
    module.add_function(wrap_pyfunction!(native_sign_key_record, module)?)?;
    module.add_function(wrap_pyfunction!(native_describe_key_file, module)?)?;
    module.add_class::<NativeTrustedRoots>()?;
    module.add_class::<NativeServerKey>()?;
    module.add_class::<NativeClient>()?;
    module.add_class::<NativeRequestWriter>()?;
    module.add_class::<NativeResponseReader>()?;
    module.add_class::<NativeServer>()?;
    module.add_class::<NativeStartReader>()?;
    module.add_class::<NativeRequestStart>()?;
    module.add_class::<NativeAuthenticated>()?;
    module.add_class::<NativeRequestReader>()?;
    module.add_class::<NativeResponseRight>()?;
    module.add_class::<NativeResponseWriter>()?;
    module.add_class::<NativeSseSplitter>()?;
    module.add_class::<NativeSocketOpening>()?;
    module.add_class::<NativeAuthenticatedSocket>()?;
    module.add_class::<NativeAdmittedSocket>()?;
    module.add_class::<NativeSocketReader>()?;
    module.add_class::<NativeSocketWriter>()?;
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

    const CLOSED: Option<Refused> = Some(Refused::Closed);

    #[test]
    fn an_error_closes_the_object() {
        let (state, drops) = shared();
        assert_eq!(state.call(|_| Ok::<_, ()>(1)).ok(), Some(Ok(1)));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        assert_eq!(state.call(|_| Err::<(), _>(2)).ok(), Some(Err(2)));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(state.call(|_| Ok::<_, ()>(3)).err(), CLOSED);
        assert_eq!(state.consume(|_| ()).err(), CLOSED);
    }

    #[test]
    fn a_call_can_give_the_state_back() {
        let (state, drops) = shared();
        assert_eq!(state.run(|state| (1, Some(state))).ok(), Some(1));
        assert_eq!(state.run(|_| (2, None)).ok(), Some(2));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(state.run(|state| (3, Some(state))).err(), CLOSED);
    }

    #[test]
    fn a_second_call_during_a_call_is_busy() {
        let (state, _drops) = shared();
        let inner = state.call(|_| Ok::<_, ()>(state.call(|_| Ok::<_, ()>(0)).err()));
        assert_eq!(inner.ok(), Some(Ok(Some(Refused::Busy))));
        assert!(state.call(|_| Ok::<_, ()>(0)).is_ok());
    }

    #[test]
    fn close_during_a_call_drops_the_state_and_the_output() {
        let (state, drops) = shared();
        let output = state.call(|_| {
            state.close();
            Ok::<_, ()>("bytes")
        });
        assert_eq!(output.err(), CLOSED);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        state.close();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_panic_closes_the_object_and_drops_the_state() {
        let (state, drops) = shared();
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            let _ = state.call(|_| -> Result<(), ()> { panic!("injected engine panic") });
        }));
        assert!(unwound.is_err());
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(state.call(|_| Ok::<_, ()>(0)).err(), CLOSED);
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
            Counted(output_drops.clone()) // as `admit` builds its output from the state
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
        assert_eq!(state.consume(|_| 0).err(), CLOSED);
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
                state.call(|_| {
                    inside.wait();
                    closed.wait();
                    Ok::<_, ()>("bytes")
                })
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
