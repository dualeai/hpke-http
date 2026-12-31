//! The socket classes. `typescript/native/src/socket.rs` describes each function.

use hpke_http as engine;
use napi::bindgen_prelude::{Either, Undefined};
use napi_derive::napi;

use crate::{
    Part, Result, Uint8Array,
    boundary::{
        PartData, parse_headers, seal_message, serialize_headers, socket_answer, text, unix_seconds,
    },
    fail, live, live_mut, optional, take,
};

#[napi]
pub struct SocketOpening {
    pub(crate) bytes: Vec<u8>,
    pub(crate) opening: Option<engine::SocketOpening>,
}

#[napi]
impl SocketOpening {
    #[napi(js_name = "take_bytes")]
    pub fn take_bytes(&mut self) -> Uint8Array {
        std::mem::take(&mut self.bytes).into()
    }

    #[napi(catch_unwind)]
    pub fn read(&mut self, message: &[u8]) -> Result<SocketAnswer> {
        let answer = take(&mut self.opening)?.read(message).map_err(fail)?;
        let (part, both) = socket_answer(answer)?;
        Ok(SocketAnswer::new(part, both))
    }

    #[napi]
    pub fn free(&mut self) {
        self.bytes = Vec::new();
        self.opening = None;
    }
}

#[napi]
#[derive(Default)]
pub struct SocketAnswer {
    part: PartData,
    reader: Option<engine::SocketReader>,
    writer: Option<engine::SocketWriter>,
}

impl SocketAnswer {
    fn new(part: PartData, both: Option<(engine::SocketReader, engine::SocketWriter)>) -> Self {
        let (reader, writer) = both.unzip();
        Self {
            part,
            reader,
            writer,
        }
    }
}

#[napi]
impl SocketAnswer {
    #[napi(getter)]
    pub fn status(&self) -> u32 {
        self.part.status
    }

    #[napi(getter, js_name = "headers_json")]
    pub fn headers_json(&self) -> &str {
        &self.part.headers_json
    }

    #[napi(getter)]
    pub fn bytes(&self) -> Uint8Array<&[u8]> {
        self.part.bytes.as_slice().into()
    }

    #[napi(js_name = "take_reader")]
    pub fn take_reader(&mut self) -> Result<SocketReader> {
        Ok(SocketReader(Some(take(&mut self.reader)?)))
    }

    #[napi(js_name = "take_writer")]
    pub fn take_writer(&mut self) -> Result<SocketWriter> {
        Ok(SocketWriter(Some(take(&mut self.writer)?)))
    }

    #[napi]
    pub fn free(&mut self) {
        *self = Self::default();
    }
}

#[napi]
pub struct AuthenticatedSocket(pub(crate) Option<engine::Authenticated<engine::AdmittedSocket>>);

#[napi]
impl AuthenticatedSocket {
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
    pub fn admit(&mut self, accepted: bool, now_unix_s: f64) -> Result<AdmittedSocket> {
        let now = unix_seconds(now_unix_s)?;
        let socket = take(&mut self.0)?.admit_at(accepted, now).map_err(fail)?;
        Ok(AdmittedSocket {
            authority: text(socket.head.authority.clone())?,
            path: text(socket.head.path.clone())?,
            headers_json: serialize_headers(&socket.head.headers)?,
            socket: Some(socket),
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
pub struct AdmittedSocket {
    authority: String,
    path: String,
    headers_json: String,
    socket: Option<engine::AdmittedSocket>,
}

impl AdmittedSocket {
    /// Use the socket up, but keep it if the engine gives it back with an error.
    fn use_up<R>(
        &mut self,
        work: impl FnOnce(
            engine::AdmittedSocket,
        ) -> std::result::Result<R, (engine::Error, engine::AdmittedSocket)>,
    ) -> Result<R> {
        work(take(&mut self.socket)?).map_err(|(error, socket)| {
            self.socket = Some(socket);
            fail(error)
        })
    }
}

#[napi]
impl AdmittedSocket {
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
    pub fn accept(&mut self, headers_json: String) -> Result<SocketAnswer> {
        let headers = parse_headers(&headers_json)?;
        let (reader, writer, first) = self.use_up(|socket| socket.accept(&headers))?;
        let part = PartData::clear(0, first);
        Ok(SocketAnswer::new(part, Some((reader, writer))))
    }

    #[napi(catch_unwind)]
    pub fn refuse(&mut self, status: u16, headers_json: String, body: &[u8]) -> Result<Uint8Array> {
        let headers = parse_headers(&headers_json)?;
        let bytes = self.use_up(|socket| socket.refuse(status, &headers, body))?;
        Ok(bytes.into())
    }

    #[napi]
    pub fn free(&mut self) {
        self.socket = None;
    }
}

#[napi]
pub struct SocketReader(Option<engine::SocketReader>);

#[napi]
impl SocketReader {
    #[napi(catch_unwind)]
    pub fn read(&mut self, message: &[u8]) -> Result<Either<Part, Undefined>> {
        let event = live_mut(&mut self.0)?.read(message).map_err(fail)?;
        Ok(optional(event.map(|event| PartData::event(event).into())))
    }

    #[napi(getter, js_name = "near_limit")]
    pub fn near_limit(&self) -> Result<bool> {
        Ok(live(&self.0)?.near_limit())
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}

#[napi]
pub struct SocketWriter(Option<engine::SocketWriter>);

#[napi]
impl SocketWriter {
    #[napi(catch_unwind)]
    pub fn send(&mut self, is_text: bool, data: &[u8]) -> Result<Vec<Uint8Array>> {
        let messages = seal_message(live_mut(&mut self.0)?, is_text, data)?;
        Ok(messages.into_iter().map(Uint8Array::from).collect())
    }

    #[napi(catch_unwind)]
    pub fn ping(&mut self, data: &[u8]) -> Result<Uint8Array> {
        let bytes = live_mut(&mut self.0)?.ping(data).map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi(catch_unwind)]
    pub fn pong(&mut self, data: &[u8]) -> Result<Uint8Array> {
        let bytes = live_mut(&mut self.0)?.pong(data).map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi(catch_unwind)]
    pub fn end(&mut self, code: Option<u16>, reason: String) -> Result<Uint8Array> {
        let bytes = live_mut(&mut self.0)?.close(code, &reason).map_err(fail)?;
        Ok(bytes.into())
    }

    #[napi(getter, js_name = "near_limit")]
    pub fn near_limit(&self) -> Result<bool> {
        Ok(live(&self.0)?.near_limit())
    }

    #[napi]
    pub fn free(&mut self) {
        self.0 = None;
    }
}
