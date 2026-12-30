//! The socket classes. `WasmClient::connect` and `WasmServer::authenticate_socket` start them.

use hpke_http::{AdmittedSocket, Authenticated, SocketOpening, SocketReader, SocketWriter};
use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use crate::{
    WasmPart,
    boundary::{
        PartData, consumed_error, parse_headers, seal_message, serialize_headers, socket_answer,
        text, unix_seconds,
    },
    fail, take,
};

/// A client socket that waits for the first message of the server.
#[wasm_bindgen(js_name = SocketOpening)]
pub struct WasmSocketOpening {
    pub(crate) bytes: Vec<u8>,
    pub(crate) opening: Option<SocketOpening>,
}

#[wasm_bindgen(js_class = SocketOpening)]
impl WasmSocketOpening {
    /// Move the first message of the client into one JavaScript array.
    pub fn take_bytes(&mut self) -> Uint8Array {
        Uint8Array::from(std::mem::take(&mut self.bytes).as_slice())
    }

    /// Read the first message of the server.
    ///
    /// # Errors
    ///
    /// Returns a state, parse, limit, or authentication error.
    pub fn read(&mut self, message: &[u8]) -> Result<WasmSocketAnswer, JsValue> {
        let answer = take(&mut self.opening)?.read(message).map_err(fail)?;
        let (part, both) = socket_answer(answer)?;
        Ok(WasmSocketAnswer::new(part, both))
    }
}

/// An open socket, or the refusal in place of it.
#[wasm_bindgen(js_name = SocketAnswer)]
pub struct WasmSocketAnswer {
    part: PartData,
    reader: Option<SocketReader>,
    writer: Option<SocketWriter>,
}

impl WasmSocketAnswer {
    fn new(part: PartData, both: Option<(SocketReader, SocketWriter)>) -> Self {
        let (reader, writer) = both.unzip();
        Self {
            part,
            reader,
            writer,
        }
    }
}

#[wasm_bindgen(js_class = SocketAnswer)]
impl WasmSocketAnswer {
    /// 200 for an open socket.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn status(&self) -> u32 {
        self.part.status
    }

    /// Fields of the answer in private JSON form.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn headers_json(&self) -> String {
        self.part.headers_json.clone()
    }

    /// The body of a refusal, or the first message of a server.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn bytes(&self) -> Uint8Array {
        Uint8Array::from(self.part.bytes.as_slice())
    }

    /// Take the reader, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call, and for a refusal.
    pub fn take_reader(&mut self) -> Result<WasmSocketReader, JsValue> {
        Ok(WasmSocketReader(take(&mut self.reader)?))
    }

    /// Take the writer, once.
    ///
    /// # Errors
    ///
    /// Returns a state error after the first call, and for a refusal.
    pub fn take_writer(&mut self) -> Result<WasmSocketWriter, JsValue> {
        Ok(WasmSocketWriter(take(&mut self.writer)?))
    }
}

/// A socket request with a good start, before the answer of the replay store.
#[wasm_bindgen(js_name = AuthenticatedSocket)]
pub struct WasmAuthenticatedSocket(pub(crate) Option<Authenticated<AdmittedSocket>>);

impl WasmAuthenticatedSocket {
    fn live(&self) -> Result<&Authenticated<AdmittedSocket>, JsValue> {
        Ok(self.0.as_ref().ok_or_else(consumed_error)?)
    }
}

#[wasm_bindgen(js_class = AuthenticatedSocket)]
impl WasmAuthenticatedSocket {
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
    pub fn admit(
        &mut self,
        accepted: bool,
        now_unix_s: f64,
    ) -> Result<WasmAdmittedSocket, JsValue> {
        let now = unix_seconds(now_unix_s)?;
        let socket = take(&mut self.0)?.admit_at(accepted, now).map_err(fail)?;
        Ok(WasmAdmittedSocket {
            authority: text(socket.head.authority.clone())?,
            path: text(socket.head.path.clone())?,
            headers_json: serialize_headers(&socket.head.headers)?,
            socket: Some(socket),
        })
    }

    /// Return a refusal with only a status, in place of `admit`.
    ///
    /// # Errors
    ///
    /// Returns a state, validation, or cryptographic error.
    pub fn refuse(&mut self, status: u16) -> Result<Vec<u8>, JsValue> {
        take(&mut self.0)?.refuse(status).map_err(fail)
    }
}

/// A socket request that the replay store accepted.
#[wasm_bindgen(js_name = AdmittedSocket)]
pub struct WasmAdmittedSocket {
    authority: String,
    path: String,
    headers_json: String,
    socket: Option<AdmittedSocket>,
}

#[wasm_bindgen(js_class = AdmittedSocket)]
impl WasmAdmittedSocket {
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

    /// Open the socket. The bytes of the answer are the first message of the server.
    ///
    /// # Errors
    ///
    /// Returns a state, validation, or cryptographic error. Fields that are not valid keep the socket.
    pub fn accept(&mut self, headers_json: &str) -> Result<WasmSocketAnswer, JsValue> {
        let headers = parse_headers(headers_json)?;
        let (reader, writer, first) =
            take(&mut self.socket)?
                .accept(&headers)
                .map_err(|(error, socket)| {
                    self.socket = Some(socket);
                    fail(error)
                })?;
        let part = PartData::clear(0, first);
        Ok(WasmSocketAnswer::new(part, Some((reader, writer))))
    }

    /// Refuse the socket with a whole reply.
    ///
    /// # Errors
    ///
    /// Returns the errors of `accept`.
    pub fn refuse(
        &mut self,
        status: u16,
        headers_json: &str,
        body: &[u8],
    ) -> Result<Uint8Array, JsValue> {
        let headers = parse_headers(headers_json)?;
        let bytes = take(&mut self.socket)?
            .refuse(status, &headers, body)
            .map_err(|(error, socket)| {
                self.socket = Some(socket);
                fail(error)
            })?;
        Ok(Uint8Array::from(bytes.as_slice()))
    }
}

/// Reads the messages of the peer.
#[wasm_bindgen(js_name = SocketReader)]
pub struct WasmSocketReader(SocketReader);

#[wasm_bindgen(js_class = SocketReader)]
impl WasmSocketReader {
    /// Read one outer message. `undefined`: a message goes on.
    ///
    /// # Errors
    ///
    /// Returns a fault with its close code: see `Fault`.
    pub fn read(&mut self, message: &[u8]) -> Result<Option<WasmPart>, JsValue> {
        let event = self.0.read(message).map_err(fail)?;
        Ok(event.map(|event| WasmPart(PartData::event(event))))
    }

    /// The key of the peer is near its limit.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn near_limit(&self) -> bool {
        self.0.near_limit()
    }
}

/// Writes the messages of one side.
#[wasm_bindgen(js_name = SocketWriter)]
pub struct WasmSocketWriter(SocketWriter);

#[wasm_bindgen(js_class = SocketWriter)]
impl WasmSocketWriter {
    /// Write a whole message. Gives one outer message for each frame.
    ///
    /// # Errors
    ///
    /// Returns an error after the Close, and a limit, entropy, or cryptographic error.
    pub fn send(&mut self, is_text: bool, data: &[u8]) -> Result<Vec<Uint8Array>, JsValue> {
        let messages = seal_message(&mut self.0, is_text, data)?;
        Ok(messages
            .iter()
            .map(|message| Uint8Array::from(message.as_slice()))
            .collect())
    }

    /// Write a ping.
    ///
    /// # Errors
    ///
    /// Returns the errors of `send`, also for more than 125 bytes.
    pub fn ping(&mut self, data: &[u8]) -> Result<Vec<u8>, JsValue> {
        self.0.ping(data).map_err(fail)
    }

    /// Reply to a ping with its data.
    ///
    /// # Errors
    ///
    /// Returns the errors of `ping`.
    pub fn pong(&mut self, data: &[u8]) -> Result<Vec<u8>, JsValue> {
        self.0.pong(data).map_err(fail)
    }

    /// End this direction with a Close.
    ///
    /// # Errors
    ///
    /// Returns the errors of `send`, also for a code that no side can send. Such a code keeps the writer.
    pub fn end(&mut self, code: Option<u16>, reason: &str) -> Result<Vec<u8>, JsValue> {
        self.0.close(code, reason).map_err(fail)
    }

    /// The key of this direction is near its limit.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn near_limit(&self) -> bool {
        self.0.near_limit()
    }
}
