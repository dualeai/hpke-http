//! The socket classes. `NativeClient::connect` and `NativeServer::authenticate_socket` start them.

use hpke_http::{
    AdmittedSocket, Authenticated, Error, SocketAnswer, SocketEvent, SocketFault, SocketHead,
    SocketMessage, SocketOpening, SocketReader, SocketWriter,
};
use pyo3::{
    prelude::*,
    pybacked::{PyBackedBytes, PyBackedStr},
    types::{PyBytes, PyString},
};

use crate::{
    NativeHeaders, NativeSocketError, Shared, export_headers, import_headers, native_error, refusal,
};

/// Authority, path, and headers.
type NativeSocketHead = (Vec<u8>, Vec<u8>, NativeHeaders);
/// Status, headers, and body, then the two directions if the socket is open.
type NativeAnswer = (
    u16,
    NativeHeaders,
    Vec<u8>,
    Option<(NativeSocketReader, NativeSocketWriter)>,
);
/// Kind (`text`, `binary`, `ping`, `pong`, `too_long` or `close`), text or bytes, and the close code.
type NativeEvent = (&'static str, Py<PyAny>, Option<u16>);

pub(crate) fn import_head(authority: Vec<u8>, path: Vec<u8>, headers: NativeHeaders) -> SocketHead {
    SocketHead {
        authority,
        path,
        headers: import_headers(headers),
    }
}

#[pyclass(name = "SocketOpening", module = "hpke_http._native", frozen)]
pub(crate) struct NativeSocketOpening {
    inner: Shared<SocketOpening>,
}

impl NativeSocketOpening {
    pub(crate) fn new(opening: SocketOpening) -> Self {
        Self {
            inner: Shared::new(opening),
        }
    }
}

#[pymethods]
impl NativeSocketOpening {
    #[allow(clippy::needless_pass_by_value)]
    fn read(&self, py: Python<'_>, message: PyBackedBytes) -> PyResult<NativeAnswer> {
        let answer = self
            .inner
            .consume(|opening| py.detach(|| opening.read(&message)))?
            .map_err(native_error)?;
        Ok(match answer {
            SocketAnswer::Open {
                headers,
                reader,
                writer,
            } => {
                let both = (
                    NativeSocketReader::new(reader),
                    NativeSocketWriter::new(writer),
                );
                (200, export_headers(headers)?, Vec::new(), Some(both))
            }
            SocketAnswer::Refused(reply) => (
                reply.status,
                export_headers(reply.headers)?,
                reply.body,
                None,
            ),
        })
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "AuthenticatedSocket", module = "hpke_http._native", frozen)]
pub(crate) struct NativeAuthenticatedSocket {
    replay_id: [u8; 32],
    retain_until: u64,
    inner: Shared<Authenticated<AdmittedSocket>>,
}

impl NativeAuthenticatedSocket {
    pub(crate) fn new(authenticated: Authenticated<AdmittedSocket>) -> Self {
        Self {
            replay_id: authenticated.replay_id,
            retain_until: authenticated.retain_until,
            inner: Shared::new(authenticated),
        }
    }
}

#[pymethods]
impl NativeAuthenticatedSocket {
    #[getter]
    fn replay_id(&self) -> Vec<u8> {
        self.replay_id.to_vec()
    }

    #[getter]
    fn retain_until(&self) -> u64 {
        self.retain_until
    }

    fn admit(&self, accepted: bool) -> PyResult<(NativeSocketHead, NativeAdmittedSocket)> {
        let socket = self
            .inner
            .consume(|authenticated| authenticated.admit(accepted))?
            .map_err(refusal)?;
        // The engine keeps the head: it compares the answer with what the client asked for.
        let SocketHead {
            authority,
            path,
            headers,
        } = socket.head.clone();
        let socket = NativeAdmittedSocket {
            inner: Shared::new(socket),
        };
        Ok(((authority, path, export_headers(headers)?), socket))
    }

    /// Refuse the socket in place of `admit`.
    fn refuse(&self, status: u16) -> PyResult<Vec<u8>> {
        self.inner
            .consume(|authenticated| authenticated.refuse(status))?
            .map_err(native_error)
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "AdmittedSocket", module = "hpke_http._native", frozen)]
pub(crate) struct NativeAdmittedSocket {
    inner: Shared<AdmittedSocket>,
}

impl NativeAdmittedSocket {
    /// Use the socket up, but keep it if the engine gives it back with an error.
    fn use_up<R>(
        &self,
        work: impl FnOnce(AdmittedSocket) -> Result<R, (Error, AdmittedSocket)>,
    ) -> PyResult<R> {
        self.inner
            .run(|socket| match work(socket) {
                Ok(output) => (Ok(output), None),
                Err((error, socket)) => (Err(error), Some(socket)),
            })?
            .map_err(native_error)
    }
}

#[pymethods]
impl NativeAdmittedSocket {
    fn accept(
        &self,
        headers: NativeHeaders,
    ) -> PyResult<(NativeSocketReader, NativeSocketWriter, Vec<u8>)> {
        let headers = import_headers(headers);
        let (reader, writer, first) = self.use_up(|socket| socket.accept(&headers))?;
        Ok((
            NativeSocketReader::new(reader),
            NativeSocketWriter::new(writer),
            first,
        ))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn refuse(
        &self,
        status: u16,
        headers: NativeHeaders,
        body: PyBackedBytes,
    ) -> PyResult<Vec<u8>> {
        let headers = import_headers(headers);
        self.use_up(|socket| socket.refuse(status, &headers, &body))
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "SocketReader", module = "hpke_http._native", frozen)]
pub(crate) struct NativeSocketReader {
    inner: Shared<SocketReader>,
}

impl NativeSocketReader {
    fn new(reader: SocketReader) -> Self {
        Self {
            inner: Shared::new(reader),
        }
    }
}

#[pymethods]
impl NativeSocketReader {
    #[allow(clippy::needless_pass_by_value)]
    fn read(&self, py: Python<'_>, message: PyBackedBytes) -> PyResult<Option<NativeEvent>> {
        // The reader closes itself after a fault. Keep the object, so that a later call gives a fault too.
        let event = self
            .inner
            .run(|mut reader| (py.detach(|| reader.read(&message)), Some(reader)))?
            .map_err(fault)?;
        Ok(event.map(|event| export_event(py, event)))
    }

    fn near_limit(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .run(|reader| (reader.near_limit(), Some(reader)))?)
    }

    fn close(&self) {
        self.inner.close();
    }
}

#[pyclass(name = "SocketWriter", module = "hpke_http._native", frozen)]
pub(crate) struct NativeSocketWriter {
    inner: Shared<SocketWriter>,
}

impl NativeSocketWriter {
    fn new(writer: SocketWriter) -> Self {
        Self {
            inner: Shared::new(writer),
        }
    }

    /// The engine keeps a writer usable after a bad argument, and closes it after its Close.
    fn write<R>(&self, work: impl FnOnce(&mut SocketWriter) -> Result<R, Error>) -> PyResult<R> {
        self.inner
            .run(|mut writer| (work(&mut writer), Some(writer)))?
            .map_err(native_error)
    }
}

#[pymethods]
impl NativeSocketWriter {
    #[allow(clippy::needless_pass_by_value)]
    fn send_text(
        &self,
        py: Python<'_>,
        text: PyBackedStr,
        at: usize,
    ) -> PyResult<(Vec<u8>, Option<usize>)> {
        self.write(|writer| py.detach(|| writer.send(SocketMessage::Text(&text), at)))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn send_binary(
        &self,
        py: Python<'_>,
        data: PyBackedBytes,
        at: usize,
    ) -> PyResult<(Vec<u8>, Option<usize>)> {
        self.write(|writer| py.detach(|| writer.send(SocketMessage::Binary(&data), at)))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn ping(&self, data: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.write(|writer| writer.ping(&data))
    }

    #[allow(clippy::needless_pass_by_value)]
    fn pong(&self, data: PyBackedBytes) -> PyResult<Vec<u8>> {
        self.write(|writer| writer.pong(&data))
    }

    #[staticmethod]
    fn check_end(code: Option<u16>, reason: &str) -> PyResult<()> {
        SocketWriter::check_close(code, reason).map_err(native_error)
    }

    fn end(&self, code: Option<u16>, reason: &str) -> PyResult<Vec<u8>> {
        self.write(|writer| writer.close(code, reason))
    }

    fn near_limit(&self) -> PyResult<bool> {
        self.write(|writer| Ok(writer.near_limit()))
    }

    fn close(&self) {
        self.inner.close();
    }
}

fn export_event(py: Python<'_>, event: SocketEvent) -> NativeEvent {
    let bytes = |data: &[u8]| PyBytes::new(py, data).into_any().unbind();
    let text = |data: &str| PyString::new(py, data).into_any().unbind();
    match event {
        SocketEvent::Text(data) => ("text", text(&data), None),
        SocketEvent::Binary(data) => ("binary", bytes(&data), None),
        SocketEvent::Ping(data) => ("ping", bytes(&data), None),
        SocketEvent::Pong(data) => ("pong", bytes(&data), None),
        SocketEvent::TooLong => ("too_long", bytes(b""), None),
        SocketEvent::Close { code, reason } => ("close", text(&reason), code),
    }
}

fn fault(fault: SocketFault) -> PyErr {
    let SocketFault { close_code, error } = fault;
    NativeSocketError::new_err((error.code(), error.to_string(), close_code))
}
