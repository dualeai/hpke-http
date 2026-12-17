//! Client and server transactions for complete messages and streamed uploads.

use std::{
    fmt,
    time::{SystemTime, UNIX_EPOCH},
};

use zeroize::Zeroizing;

use crate::{
    CLOCK_SKEW_SECS, Error, HARD_MAX_ID_LEN, HARD_MAX_REQUEST_BYTES, Limits, Method,
    REQUEST_LIFETIME_SECS, ServerKey,
    codec::{
        ENC_LEN, REQUEST_FIXED_LEN, RESPONSE_NONCE_LEN, TAG_LEN, encode_request_header,
        parse_stream_start, stream_start_length,
    },
    compression,
    crypto::{Active, Backend, Secret, random},
    hpke,
    keys::ServerPrivate,
    message::{self, HeaderField, Request, RequestHead, Response},
    record::{RecordOpener, RecordSealer},
    response::{ResponseMode, ResponseOpener, ResponseRecord, ResponseSealer},
};

type Exporter = hpke::Exporter<Active>;

const STREAM_REQUEST_INFO_LABEL: &[u8] = b"message/hpke-http request\0v4\0";
const STREAM_REQUEST_AAD_LABEL: &[u8] = b"hpke-http/4 request record\0";
const STREAM_START: u8 = 1;
const STREAM_DATA: u8 = 2;
const STREAM_END: u8 = 3;
/// Largest clear DATA part in a protected upload (64 KiB).
pub const STREAM_DATA_LEN: usize = 64 * 1024;
/// Largest number of DATA records in one request.
const STREAM_MAX_DATA_RECORDS: u64 = 1_048_576;
/// The writer needs no check of this count, because it fills each record but the last.
const _: () = assert!(HARD_MAX_REQUEST_BYTES / STREAM_DATA_LEN as u64 <= STREAM_MAX_DATA_RECORDS);
const RESPONSE_EXPORT_LABEL: &[u8] = b"message/hpke-http response\0v4";
const REPLAY_LABEL: &[u8] = b"hpke-http/replay\0v4\0";
const RESPONSE_KEY_INFO: &[u8] = b"hpke-http/4 response key";
const RESPONSE_NONCE_INFO: &[u8] = b"hpke-http/4 response nonce";

/// A request envelope and the one-use capability needed to open its response.
#[must_use]
pub struct ProtectedRequest {
    envelope: Vec<u8>,
    response_token: ResponseToken,
}

impl fmt::Debug for ProtectedRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProtectedRequest")
            .field("envelope_len", &self.envelope.len())
            .field("response_token", &self.response_token)
            .finish()
    }
}

impl ProtectedRequest {
    /// Borrow the complete protected request envelope.
    #[must_use]
    pub fn envelope(&self) -> &[u8] {
        &self.envelope
    }

    /// Split the envelope from its one-use response token.
    pub fn into_parts(self) -> (Vec<u8>, ResponseToken) {
        (self.envelope, self.response_token)
    }
}

/// A client configured for one server key and one explicit PSK identity.
pub struct Client {
    server_key: ServerKey,
    psk: Zeroizing<Vec<u8>>,
    psk_id: Vec<u8>,
    limits: Limits,
}

impl fmt::Debug for Client {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Client")
            .field("server_key", &self.server_key)
            .field("psk", &"[REDACTED]")
            .field("psk_id_len", &self.psk_id.len())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl Client {
    /// Validate and create a client.
    ///
    /// `psk` has at least 32 secret random bytes. The client clears it from memory
    /// when you drop the client. `psk_id` has 1 to 255 bytes, is public, and cannot
    /// equal the PSK.
    ///
    /// Each call that starts a request gives [`Error::ExpiredKey`] after the
    /// use time or the end date of a key from a key record. Get a new record then.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for invalid credentials or limits.
    pub fn new(
        server_key: ServerKey,
        psk: Vec<u8>,
        psk_id: Vec<u8>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let psk = Zeroizing::new(psk);
        validate_credential(psk.as_slice(), &psk_id)?;
        let limits = limits.validate()?;
        Ok(Self {
            server_key,
            psk,
            psk_id,
            limits,
        })
    }

    /// Protect one complete request at the time of the platform clock.
    ///
    /// # Errors
    ///
    /// Returns a validation, limit, key time, clock, entropy, or cryptographic
    /// error before exposing a partially protected envelope.
    pub fn protect(&self, request: &Request) -> Result<ProtectedRequest, Error> {
        self.protect_at(request, unix_time_seconds()?)
    }

    /// Protect one complete request at an injected Unix time.
    ///
    /// Use this with your own trusted clock, or for tests at a fixed time. Other
    /// callers use [`Self::protect`].
    ///
    /// # Errors
    ///
    /// Returns a validation, limit, key time, entropy, or cryptographic error.
    pub fn protect_at(
        &self,
        request: &Request,
        now_unix_s: u64,
    ) -> Result<ProtectedRequest, Error> {
        message::validate_request(request, self.limits)?;
        let head = RequestHead {
            method: request.method,
            authority: request.authority.clone(),
            path: request.path.clone(),
            headers: request.headers.clone(),
        };
        let (mut writer, mut envelope) = self.begin_stream_at(&head, now_unix_s)?;
        let mut remaining = request.body.as_slice();
        while !remaining.is_empty() {
            let (used, record) = writer.push(remaining)?;
            remaining = &remaining[used..];
            if let Some(record) = record {
                envelope.extend_from_slice(&record);
            }
        }
        let (end, response_token) = writer.finish()?;
        envelope.extend_from_slice(&end);
        Ok(ProtectedRequest {
            envelope,
            response_token,
        })
    }
}

/// Public information needed by a host credential resolver.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CredentialRequest {
    /// Untrusted public PSK ID for credential lookup before START authentication.
    pub psk_id: Vec<u8>,
}

/// Result of the bounded public preparse stage.
#[must_use]
pub struct PreparsedRequest {
    /// Input for the host credential resolver.
    pub credential: CredentialRequest,
    /// One-use input to [`Server::authenticate`].
    pub token: StartToken,
}

/// Opaque one-use continuation after public preparse.
#[must_use]
pub struct StartToken {
    envelope: Vec<u8>,
}

impl fmt::Debug for StartToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StartToken")
            .field("envelope_len", &self.envelope.len())
            .finish()
    }
}

/// Stable request identifier passed to an atomic replay-admission provider.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ReplayRequest {
    /// SHA-256 replay key for this authenticated attempt.
    pub id: [u8; 32],
    /// Unix second at which this reservation can be evicted.
    pub retain_until_exclusive: u64,
}

impl ReplayRequest {
    /// Make the decision for this request. Use `true` only if the replay store had no
    /// entry for this ID and now holds it until `retain_until_exclusive`.
    #[must_use]
    pub const fn decision(self, admitted: bool) -> ReplayDecision {
        ReplayDecision {
            id: self.id,
            retain_until_exclusive: self.retain_until_exclusive,
            admitted,
        }
    }

    /// Accept the decision only if it is for this request and in time.
    fn check(self, decision: ReplayDecision, now_unix_s: u64) -> Result<(), Error> {
        if decision != self.decision(decision.admitted) {
            return Err(Error::ReplayDecisionMismatch);
        }
        if !decision.admitted {
            return Err(Error::ReplayRejected);
        }
        if now_unix_s >= self.retain_until_exclusive {
            return Err(Error::InvalidRequestTime);
        }
        Ok(())
    }
}

/// One atomic replay-provider result bound to its request ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayDecision {
    id: [u8; 32],
    retain_until_exclusive: u64,
    admitted: bool,
}

/// Result of authentication, paused before replay admission and plaintext release.
#[must_use]
pub struct AuthenticatedRequest {
    /// Input for an atomic replay-admission provider.
    pub replay: ReplayRequest,
    /// One-use input to [`ReplayToken::admit`].
    pub token: ReplayToken,
}

/// Opaque one-use continuation after request authentication.
#[must_use]
pub struct ReplayToken {
    replay: ReplayRequest,
    request: Request,
    response: ResponseCapability,
}

impl fmt::Debug for ReplayToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReplayToken")
            .field("replay_id", &self.replay.id)
            .field(
                "retain_until_exclusive",
                &self.replay.retain_until_exclusive,
            )
            .field("request", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl ReplayToken {
    /// Apply one atomic replay decision before its deadline, then release the
    /// authenticated request.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReplayDecisionMismatch`] when the decision belongs to a
    /// different request, [`Error::ReplayRejected`] when the provider denies
    /// admission, [`Error::InvalidRequestTime`] at or after the deadline, or
    /// [`Error::ClockUnavailable`] when the platform clock cannot be read.
    pub fn admit(self, decision: ReplayDecision) -> Result<OpenedRequest, Error> {
        self.admit_at(decision, unix_time_seconds()?)
    }

    /// Apply one replay decision at a caller-supplied trusted Unix time.
    ///
    /// Use this with your own trusted clock, or for tests at a fixed time. Other
    /// callers use [`Self::admit`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::admit`], without the clock error.
    pub fn admit_at(
        self,
        decision: ReplayDecision,
        now_unix_s: u64,
    ) -> Result<OpenedRequest, Error> {
        self.replay.check(decision, now_unix_s)?;
        Ok(OpenedRequest {
            request: self.request,
            response: self.response,
        })
    }
}

/// A fully authenticated request and its one-use response capability.
#[must_use]
pub struct OpenedRequest {
    /// Verified request data. The host checks its logical target policy before
    /// dispatch.
    pub request: Request,
    /// One-use capability bound to this request.
    pub response: ResponseCapability,
}

/// A server with one advertised key and other accepted keys.
pub struct Server {
    advertised: ServerPrivate,
    accepted: Vec<ServerPrivate>,
    limits: Limits,
}

impl fmt::Debug for Server {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Server")
            .field("private_key", &"[REDACTED]")
            .field("key_id_len", &self.advertised.key_id.len())
            .field("accepted_key_count", &self.accepted.len())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl Server {
    /// Validate and create a server for one key.
    ///
    /// Both keys are PEM text. `public_key` is the server public key file, or
    /// the signed key record of this key. It gives the key ID.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidConfiguration`] for an invalid key file, for a
    /// public key that does not belong to the private key, or for invalid limits.
    pub fn new(private_key: &str, public_key: &str, limits: Limits) -> Result<Self, Error> {
        Self::with_accepted_keys::<&str>(private_key, public_key, &[], limits)
    }

    /// Create a server that advertises one key and also accepts other keys.
    ///
    /// Each accepted pair holds a private key and then its public key or key record.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Server::new`] for each pair, and
    /// [`Error::InvalidConfiguration`] if two keys have the same ID.
    pub fn with_accepted_keys<T: AsRef<str>>(
        private_key: &str,
        public_key: &str,
        accepted: &[(T, T)],
        limits: Limits,
    ) -> Result<Self, Error> {
        let limits = limits.validate()?;
        let advertised = ServerPrivate::load(private_key, public_key)?;
        let mut keys: Vec<ServerPrivate> = Vec::with_capacity(accepted.len());
        for (private_key, public_key) in accepted {
            let key = ServerPrivate::load(private_key.as_ref(), public_key.as_ref())?;
            if key.key_id == advertised.key_id
                || keys.iter().any(|other| other.key_id == key.key_id)
            {
                return Err(Error::InvalidConfiguration);
            }
            keys.push(key);
        }
        Ok(Self {
            advertised,
            accepted: keys,
            limits,
        })
    }

    fn private_key_for(&self, key_id: &[u8]) -> Result<&hpke::PrivateKey<Active>, Error> {
        std::iter::once(&self.advertised)
            .chain(&self.accepted)
            .find(|key| key.key_id == key_id)
            .map(|key| &key.key)
            .ok_or(Error::UnknownRecipientKey)
    }

    /// Return the raw key record, which is the body of a key GET.
    ///
    /// Returns `None` if the server has only a public key file. Clients then
    /// need a pinned key. The server does not check the signature, because it has no
    /// root, and it does not check the date. Check the live record with
    /// `python -m hpke_http.keys show`.
    #[must_use]
    pub fn key_record(&self) -> Option<&[u8]> {
        self.advertised.record.as_deref()
    }

    /// Return the largest complete request envelope accepted by `preparse`.
    ///
    /// Bindings use this limit before they copy a complete envelope.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitExceeded`] if the size cannot fit in `usize`.
    pub fn max_complete_envelope_len(&self) -> Result<usize, Error> {
        max_complete_envelope_len(self.limits)
    }

    /// Parse bounded public fields from a supplied complete envelope.
    /// An HTTP host first reads the outer body through real EOF; this method
    /// cannot observe transport EOF itself.
    ///
    /// # Errors
    ///
    /// Returns a parse, limit, version, suite, or server key error.
    pub fn preparse(&self, envelope: &[u8]) -> Result<PreparsedRequest, Error> {
        let credential = self.preparse_credential(envelope)?;
        Ok(PreparsedRequest {
            credential,
            token: StartToken {
                envelope: envelope.to_vec(),
            },
        })
    }

    /// Parse an owned envelope without cloning its complete ciphertext.
    ///
    /// Bindings which already own their input can move it into the one-shot
    /// credential-resolution token. The same bounded public checks run before
    /// the token is created. An HTTP host first reads the outer body through
    /// real EOF; this method cannot observe transport EOF itself.
    ///
    /// # Errors
    ///
    /// Returns a parse, limit, version, suite, or server key error.
    pub fn preparse_owned(&self, envelope: Vec<u8>) -> Result<PreparsedRequest, Error> {
        let credential = self.preparse_credential(&envelope)?;
        Ok(PreparsedRequest {
            credential,
            token: StartToken { envelope },
        })
    }

    fn preparse_credential(&self, envelope: &[u8]) -> Result<CredentialRequest, Error> {
        if envelope.len() > self.max_complete_envelope_len()? {
            return Err(Error::LimitExceeded);
        }
        self.credential_for(self.start_of(envelope)?)
    }

    /// The public prefix and START of a complete envelope.
    fn start_of<'a>(&self, envelope: &'a [u8]) -> Result<&'a [u8], Error> {
        self.stream_start_length(envelope)?
            .and_then(|length| envelope.get(..length))
            .ok_or(Error::MalformedEnvelope)
    }

    fn credential_for(&self, first: &[u8]) -> Result<CredentialRequest, Error> {
        let parsed = parse_stream_start(first, max_stream_start_ciphertext(self.limits))?;
        self.private_key_for(parsed.key_id)?;
        Ok(CredentialRequest {
            psk_id: parsed.psk_id.to_vec(),
        })
    }

    /// Authenticate and parse the full request, then pause before replay admission.
    ///
    /// Plaintext stays inside the returned opaque token until admission.
    ///
    /// # Errors
    ///
    /// Returns a credential, server key, parse, limit, authentication, request
    /// time, or clock error.
    pub fn authenticate(
        &self,
        token: StartToken,
        psk: &[u8],
    ) -> Result<AuthenticatedRequest, Error> {
        self.authenticate_at(token, psk, unix_time_seconds()?)
    }

    /// Authenticate at an injected Unix time, then pause before replay admission.
    ///
    /// # Errors
    ///
    /// Returns a credential, server key, parse, limit, authentication, or request
    /// time error.
    pub fn authenticate_at(
        &self,
        token: StartToken,
        psk: &[u8],
        now_unix_s: u64,
    ) -> Result<AuthenticatedRequest, Error> {
        let StartToken { envelope } = token;
        let first = self.start_of(&envelope)?.to_vec();
        let first_len = first.len();
        let AuthenticatedStreamRequest { replay, token } =
            self.authenticate_stream_at(StreamStartToken { first }, psk, now_unix_s)?;
        let StreamReplayToken {
            head, mut reader, ..
        } = token;
        let mut body = Vec::new();
        let mut remaining = &envelope[first_len..];
        while !remaining.is_empty() {
            let (used, record) = reader.feed(remaining)?;
            remaining = &remaining[used..];
            if let Some(StreamRequestRecord::Data(part)) = record {
                if part.len() > self.limits.max_body_len.saturating_sub(body.len()) {
                    return Err(Error::LimitExceeded);
                }
                body.extend_from_slice(&part);
            }
        }
        let response = reader.finish_eof()?;
        let request = Request {
            method: head.method,
            authority: head.authority,
            path: head.path,
            headers: head.headers,
            body,
        };
        Ok(AuthenticatedRequest {
            replay,
            token: ReplayToken {
                replay,
                request,
                response,
            },
        })
    }
}

pub(crate) struct ResponseMaterial {
    pub(crate) secret: Secret<48>,
    pub(crate) enc: [u8; ENC_LEN],
    pub(crate) method: Method,
    pub(crate) limits: Limits,
}

impl fmt::Debug for ResponseMaterial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponseMaterial")
            .field("secret", &"[REDACTED]")
            .field("enc_len", &self.enc.len())
            .field("method", &self.method)
            .field("limits", &self.limits)
            .finish()
    }
}

/// One-use client capability for opening the response to one request.
#[derive(Debug)]
#[must_use]
pub struct ResponseToken(ResponseMaterial);

impl ResponseToken {
    /// Consume this token to check response records as they arrive.
    #[must_use]
    pub fn into_opener(self) -> ResponseOpener {
        ResponseOpener::new(self.0)
    }

    /// Open one complete finite response with the v4 record reader.
    /// An HTTP caller first reads the outer body through real EOF.
    ///
    /// # Errors
    /// Returns [`Error::InvalidConfiguration`] for an SSE reply, or a parse, limit,
    /// or authentication error.
    pub fn open_finite(self, envelope: &[u8]) -> Result<Response, Error> {
        let mut opener = self.into_opener();
        let mut offset = 0;
        while offset < envelope.len() {
            let (used, record) = opener.feed(&envelope[offset..])?;
            offset += used;
            if matches!(record, Some(ResponseRecord::Start(ref head)) if head.mode == ResponseMode::Sse)
            {
                return Err(Error::InvalidConfiguration);
            }
            if used == 0 {
                return Err(Error::MalformedEnvelope);
            }
        }
        opener.finish_eof()?.ok_or(Error::MalformedEnvelope)
    }
}

/// One-use server capability for protecting the response to one opened request.
#[derive(Debug)]
#[must_use]
pub struct ResponseCapability(ResponseMaterial);

impl ResponseCapability {
    /// Start one checked response. The returned bytes hold the prefix and START.
    /// The header `content-type: text/event-stream` selects SSE: use
    /// [`ResponseSealer::seal_sse_block`]. For other types use
    /// [`ResponseSealer::seal_finite_body`].
    ///
    /// # Errors
    /// Returns a validation, limit, entropy, or cryptographic error.
    pub fn into_sealer(
        self,
        status: u16,
        headers: Vec<HeaderField>,
    ) -> Result<(ResponseSealer, Vec<u8>), Error> {
        let nonce = random::<RESPONSE_NONCE_LEN>()?;
        self.into_sealer_with_nonce(status, headers, &nonce)
    }

    /// The nonce must be random and new for each reply. Only frozen vectors choose it.
    pub(crate) fn into_sealer_with_nonce(
        self,
        status: u16,
        headers: Vec<HeaderField>,
        nonce: &[u8; RESPONSE_NONCE_LEN],
    ) -> Result<(ResponseSealer, Vec<u8>), Error> {
        ResponseSealer::new(&self.0, status, headers, nonce)
    }

    /// Protect one complete finite response with the v4 record writer.
    ///
    /// # Errors
    /// Returns a validation, limit, entropy, or cryptographic error.
    pub fn protect_finite(self, response: &Response) -> Result<Vec<u8>, Error> {
        self.protect_finite_parts(response.status, response.headers.clone(), &response.body)
    }

    /// Protect a finite response from a borrowed body without copying it first.
    ///
    /// # Errors
    /// Returns a validation, limit, entropy, or cryptographic error.
    pub fn protect_finite_parts(
        self,
        status: u16,
        headers: Vec<HeaderField>,
        body: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let (mut sealer, mut output) = self.into_sealer(status, headers)?;
        if sealer.head_mode() != ResponseMode::Finite {
            return Err(Error::InvalidConfiguration);
        }
        let data = sealer.seal_finite_body(body)?;
        let end = sealer.finish()?;
        output.reserve(data.as_ref().map_or(0, Vec::len) + end.len());
        if let Some(data) = data {
            output.extend_from_slice(&data);
        }
        output.extend_from_slice(&end);
        Ok(output)
    }
}

fn validate_id(identifier: &[u8]) -> Result<(), Error> {
    if identifier.is_empty() || identifier.len() > HARD_MAX_ID_LEN {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

fn validate_credential(psk: &[u8], psk_id: &[u8]) -> Result<(), Error> {
    validate_id(psk_id)?;
    if psk.len() < hpke::MIN_PSK_LEN || psk == psk_id {
        return Err(Error::InvalidConfiguration);
    }
    Ok(())
}

pub(crate) fn unix_time_seconds() -> Result<u64, Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::ClockUnavailable)
        .map(|duration| duration.as_secs())
}

fn replay_retention_deadline(issued_at_unix_s: u64, now_unix_s: u64) -> Result<u64, Error> {
    let latest_issued_at = now_unix_s
        .checked_add(CLOCK_SKEW_SECS)
        .ok_or(Error::InvalidRequestTime)?;
    let retain_until_exclusive = issued_at_unix_s
        .checked_add(REQUEST_LIFETIME_SECS)
        .and_then(|value| value.checked_add(CLOCK_SKEW_SECS))
        .ok_or(Error::InvalidRequestTime)?;
    if issued_at_unix_s > latest_issued_at || now_unix_s >= retain_until_exclusive {
        return Err(Error::InvalidRequestTime);
    }
    Ok(retain_until_exclusive)
}

fn export_response_material(
    exporter: &Exporter,
    enc: &[u8],
    method: Method,
    limits: Limits,
) -> Result<ResponseMaterial, Error> {
    let enc: [u8; ENC_LEN] = enc.try_into().map_err(|_| Error::CryptoFailure)?;
    let mut secret = Zeroizing::new([0; 48]);
    exporter.export(RESPONSE_EXPORT_LABEL, secret.as_mut())?;
    Ok(ResponseMaterial {
        secret,
        enc,
        method,
        limits,
    })
}

pub(crate) fn derive_response_key_nonce(
    material: &ResponseMaterial,
    response_nonce: &[u8; RESPONSE_NONCE_LEN],
) -> Result<(Secret<32>, Secret<12>), Error> {
    let salt = [&material.enc[..], response_nonce].concat();
    let prk = Active::hkdf_extract(&salt, &[material.secret.as_ref()])?;
    let mut key = Zeroizing::new([0; 32]);
    Active::hkdf_expand(&prk, &[RESPONSE_KEY_INFO], key.as_mut())?;
    let mut nonce = Zeroizing::new([0; 12]);
    Active::hkdf_expand(&prk, &[RESPONSE_NONCE_INFO], nonce.as_mut())?;
    Ok((key, nonce))
}

/// Each field has two lengths of at most 8 bytes. The 256 bytes hold the kind, the
/// method, and the other lengths.
fn max_stream_start_ciphertext(limits: Limits) -> usize {
    limits.max_header_bytes + limits.max_target_len + limits.max_header_count * 16 + 256 + TAG_LEN
}

/// The worst case has one clear byte in each DATA record. This bound also counts the coded bytes of
/// a record as at most its clear bytes. A peer that sends zstd frames longer than their content can go
/// over the bound, and `preparse` then refuses the envelope with `LimitExceeded`.
fn max_complete_envelope_len(limits: Limits) -> Result<usize, Error> {
    let records = limits
        .max_body_len
        .min(usize::try_from(STREAM_MAX_DATA_RECORDS).map_err(|_| Error::LimitExceeded)?);
    let data_overhead = records
        .checked_mul(4 + 2 + TAG_LEN)
        .ok_or(Error::LimitExceeded)?;
    REQUEST_FIXED_LEN
        .checked_add(2 * HARD_MAX_ID_LEN)
        .and_then(|length| length.checked_add(ENC_LEN + 4))
        .and_then(|length| length.checked_add(max_stream_start_ciphertext(limits)))
        .and_then(|length| length.checked_add(limits.max_body_len))
        .and_then(|length| length.checked_add(data_overhead))
        .and_then(|length| length.checked_add(4 + 1 + TAG_LEN))
        .ok_or(Error::LimitExceeded)
}

fn stream_request_info(header: &[u8]) -> Vec<u8> {
    [STREAM_REQUEST_INFO_LABEL, header].concat()
}

/// One request writer. A failed call closes it and prevents a valid END.
pub struct StreamRequestSealer {
    /// `None` after an error.
    live: Option<(RecordSealer, ResponseToken)>,
    total_bytes: u64,
    content_length: Option<u64>,
    max_upload_bytes: u64,
    pending: Vec<u8>,
}

impl fmt::Debug for StreamRequestSealer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sealed_bytes = self.total_bytes - self.pending.len() as u64;
        formatter
            .debug_struct("StreamRequestSealer")
            .field("data_records", &(sealed_bytes / STREAM_DATA_LEN as u64))
            .field("total_bytes", &self.total_bytes)
            .finish_non_exhaustive()
    }
}

impl StreamRequestSealer {
    /// Add clear bytes. A full 64 KiB DATA record is returned when ready.
    /// The returned count can be less than `part.len()`. Pass `&part[used..]`
    /// to the next call until all input bytes are used.
    ///
    /// # Errors
    /// Returns a state, length, count, or cryptographic error and closes the writer.
    pub fn push(&mut self, part: &[u8]) -> Result<(usize, Option<Vec<u8>>), Error> {
        let result = self.push_inner(part);
        if result.is_err() {
            self.live = None;
        }
        result
    }

    fn push_inner(&mut self, part: &[u8]) -> Result<(usize, Option<Vec<u8>>), Error> {
        let (records, _) = self.live.as_mut().ok_or(Error::InvalidConfiguration)?;
        let part = &part[..part.len().min(STREAM_DATA_LEN - self.pending.len())];
        let total_bytes = self.total_bytes + part.len() as u64;
        if total_bytes > self.content_length.unwrap_or(self.max_upload_bytes) {
            return Err(Error::LimitExceeded);
        }
        self.pending.extend_from_slice(part);
        self.total_bytes = total_bytes;
        if self.pending.len() < STREAM_DATA_LEN {
            return Ok((part.len(), None));
        }
        let frame = seal_data(records, &self.pending)?;
        self.pending.clear();
        Ok((part.len(), Some(frame)))
    }

    /// Protect final DATA, if any, then END, and release the one-use response right.
    /// Send all returned bytes before ending the outer HTTP body.
    ///
    /// # Errors
    /// Returns a state, logical length, or cryptographic error.
    pub fn finish(self) -> Result<(Vec<u8>, ResponseToken), Error> {
        let (mut records, token) = self.live.ok_or(Error::InvalidConfiguration)?;
        if self
            .content_length
            .is_some_and(|length| self.total_bytes != length)
        {
            return Err(Error::InvalidConfiguration);
        }
        let mut frame = if self.pending.is_empty() {
            Vec::new()
        } else {
            seal_data(&mut records, &self.pending)?
        };
        frame.extend_from_slice(&records.seal(STREAM_END, None, &[])?);
        Ok((frame, token))
    }
}

fn seal_data(records: &mut RecordSealer, clear: &[u8]) -> Result<Vec<u8>, Error> {
    let (coding, coded) = compression::encode(clear);
    records.seal(STREAM_DATA, Some(coding), &coded)
}

impl Client {
    /// Start a protected request and return its bounded prefix and checked START.
    ///
    /// # Errors
    /// Returns a validation, limit, key time, clock, entropy, or cryptographic
    /// error before source bytes are read.
    pub fn begin_stream(
        &self,
        head: &RequestHead,
    ) -> Result<(StreamRequestSealer, Vec<u8>), Error> {
        self.begin_stream_at(head, unix_time_seconds()?)
    }

    /// Start a stream at a caller-supplied trusted Unix time.
    ///
    /// # Errors
    /// Returns a validation, limit, key time, entropy, or cryptographic error.
    pub fn begin_stream_at(
        &self,
        head: &RequestHead,
        now_unix_s: u64,
    ) -> Result<(StreamRequestSealer, Vec<u8>), Error> {
        self.server_key.check_time(now_unix_s)?;
        let max_upload_bytes = self.limits.max_request_bytes;
        let content_length = message::content_length(&head.headers)?;
        if content_length.is_some_and(|length| length > max_upload_bytes) {
            return Err(Error::LimitExceeded);
        }
        let clear_head = message::encode_stream_head(head, self.limits)?;
        let header = encode_request_header(&self.server_key.key_id, &self.psk_id, now_unix_s)?;
        let (enc, sealer, exporter) = hpke::sender(
            &self.server_key.key,
            &stream_request_info(&header),
            (self.psk.as_slice(), &self.psk_id),
        )?;
        let response_material =
            export_response_material(&exporter, &enc, head.method, self.limits)?;
        let mut records = RecordSealer::new(sealer, STREAM_REQUEST_AAD_LABEL, &header);
        let start = records.seal(STREAM_START, None, &clear_head)?;
        let first = [header, enc, start].concat();
        Ok((
            StreamRequestSealer {
                live: Some((records, ResponseToken(response_material))),
                total_bytes: 0,
                content_length,
                max_upload_bytes,
                pending: Vec::with_capacity(STREAM_DATA_LEN),
            },
            first,
        ))
    }
}

/// Public credential ID and a one-use bounded START token.
#[must_use]
pub struct PreparsedStreamRequest {
    /// Input for the host credential resolver.
    pub credential: CredentialRequest,
    /// One-use input for START authentication.
    pub token: StreamStartToken,
}

/// Opaque START bytes before credential resolution.
#[must_use]
pub struct StreamStartToken {
    first: Vec<u8>,
}

/// Authenticated START, with plaintext withheld until replay admission.
#[must_use]
pub struct AuthenticatedStreamRequest {
    /// Input for an atomic replay-admission provider.
    pub replay: ReplayRequest,
    /// One-use input for replay admission.
    pub token: StreamReplayToken,
}

/// One-use continuation after START authentication.
#[must_use]
pub struct StreamReplayToken {
    replay: ReplayRequest,
    head: RequestHead,
    reader: StreamRequestOpener,
}

impl StreamReplayToken {
    /// Apply the replay result before plaintext or DATA is released.
    ///
    /// # Errors
    /// Returns the errors of [`ReplayToken::admit`].
    pub fn admit(self, decision: ReplayDecision) -> Result<OpenedStreamRequest, Error> {
        self.admit_at(decision, unix_time_seconds()?)
    }

    /// Apply the replay result at a caller-supplied trusted Unix time.
    ///
    /// # Errors
    /// Returns the errors of [`ReplayToken::admit_at`].
    pub fn admit_at(
        self,
        decision: ReplayDecision,
        now_unix_s: u64,
    ) -> Result<OpenedStreamRequest, Error> {
        self.replay.check(decision, now_unix_s)?;
        Ok(OpenedStreamRequest {
            head: self.head,
            reader: self.reader,
        })
    }
}

/// Checked request head and a live body reader. The host checks its logical
/// target policy and holds DATA from the app until END and real outer EOF.
#[must_use]
pub struct OpenedStreamRequest {
    /// Authenticated request fields; the host still checks its target policy.
    pub head: RequestHead,
    /// Checks each DATA part before it is released.
    pub reader: StreamRequestOpener,
}

/// One checked upload record.
#[derive(Debug, Eq, PartialEq)]
pub enum StreamRequestRecord {
    /// One checked nonempty clear DATA part.
    Data(Vec<u8>),
    /// Checked END. True outer EOF must still follow.
    End,
}

/// Incremental request reader with bounded frame storage.
pub struct StreamRequestOpener {
    /// `None` after an error.
    live: Option<(RecordOpener, ResponseMaterial)>,
    data_records: u64,
    total_bytes: u64,
    content_length: Option<u64>,
    max_upload_bytes: u64,
    frame: Vec<u8>,
    ended: bool,
}

impl fmt::Debug for StreamRequestOpener {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamRequestOpener")
            .field("data_records", &self.data_records)
            .field("total_bytes", &self.total_bytes)
            .field("ended", &self.ended)
            .finish_non_exhaustive()
    }
}

impl StreamRequestOpener {
    /// Read at most one record from any byte cut.
    /// The returned count is the number of input bytes used. Pass the unread
    /// suffix to the next call.
    ///
    /// # Errors
    /// Returns a parse, order, limit, or authentication error and closes the reader.
    pub fn feed(&mut self, input: &[u8]) -> Result<(usize, Option<StreamRequestRecord>), Error> {
        let result = self.feed_inner(input);
        if result.is_err() {
            self.live = None;
            self.frame.clear();
        }
        result
    }

    fn feed_inner(&mut self, input: &[u8]) -> Result<(usize, Option<StreamRequestRecord>), Error> {
        let (records, _) = self.live.as_mut().ok_or(Error::MalformedEnvelope)?;
        if self.ended && !input.is_empty() {
            return Err(Error::MalformedEnvelope);
        }
        let mut rest = input;
        let max_ciphertext = STREAM_DATA_LEN + 2 + TAG_LEN;
        let Some(clear) = records.feed(&mut self.frame, &mut rest, max_ciphertext)? else {
            return Ok((input.len(), None));
        };
        let record = match clear {
            [STREAM_DATA, coding, coded @ ..] if !coded.is_empty() => {
                if self.data_records >= STREAM_MAX_DATA_RECORDS {
                    return Err(Error::LimitExceeded);
                }
                let part = compression::decode(*coding, coded, STREAM_DATA_LEN)?;
                let total_bytes = self.total_bytes + part.len() as u64;
                if total_bytes > self.content_length.unwrap_or(self.max_upload_bytes) {
                    return Err(Error::LimitExceeded);
                }
                self.total_bytes = total_bytes;
                self.data_records += 1;
                StreamRequestRecord::Data(part)
            }
            [STREAM_END]
                if self
                    .content_length
                    .is_none_or(|length| self.total_bytes == length) =>
            {
                self.ended = true;
                StreamRequestRecord::End
            }
            _ => return Err(Error::MalformedEnvelope),
        };
        self.frame.clear();
        Ok((input.len() - rest.len(), Some(record)))
    }

    /// Call after the host observes real outer EOF. Check END and release the
    /// response right. This method cannot observe transport EOF itself.
    ///
    /// # Errors
    /// Returns an error for a missing END or partial frame.
    pub fn finish_eof(self) -> Result<ResponseCapability, Error> {
        let (_, material) = self
            .live
            .filter(|_| self.ended)
            .ok_or(Error::MalformedEnvelope)?;
        Ok(ResponseCapability(material))
    }
}

impl Server {
    /// Return the size in bytes of the public prefix and the START frame together.
    /// Returns `None` if `input` is too short to know it.
    ///
    /// # Errors
    /// Returns a parse, version, suite, or size error.
    pub fn stream_start_length(&self, input: &[u8]) -> Result<Option<usize>, Error> {
        stream_start_length(input, max_stream_start_ciphertext(self.limits))
    }

    /// Read the public prefix and START before credential lookup. `first` has
    /// exactly the size from [`Self::stream_start_length`].
    ///
    /// # Errors
    /// Returns a parse, version, suite, limit, or server key error.
    pub fn preparse_stream(&self, first: &[u8]) -> Result<PreparsedStreamRequest, Error> {
        Ok(PreparsedStreamRequest {
            credential: self.credential_for(first)?,
            token: StreamStartToken {
                first: first.to_vec(),
            },
        })
    }

    /// Authenticate START, then pause before replay admission.
    ///
    /// # Errors
    /// Returns the errors of [`Server::authenticate`].
    pub fn authenticate_stream(
        &self,
        token: StreamStartToken,
        psk: &[u8],
    ) -> Result<AuthenticatedStreamRequest, Error> {
        self.authenticate_stream_at(token, psk, unix_time_seconds()?)
    }

    /// Authenticate START at a caller-supplied trusted Unix time.
    ///
    /// # Errors
    /// Returns the errors of [`Server::authenticate_at`].
    pub fn authenticate_stream_at(
        &self,
        token: StreamStartToken,
        psk: &[u8],
        now_unix_s: u64,
    ) -> Result<AuthenticatedStreamRequest, Error> {
        let StreamStartToken { first } = token;
        let max_upload_bytes = self.limits.max_request_bytes;
        let parsed = parse_stream_start(&first, max_stream_start_ciphertext(self.limits))?;
        let private_key = self.private_key_for(parsed.key_id)?;
        validate_credential(psk, parsed.psk_id).map_err(|_| Error::InvalidCredential)?;
        // First, because this check costs little. The tag of START then proves the time.
        let retain_until_exclusive =
            replay_retention_deadline(parsed.issued_at_unix_s, now_unix_s)?;
        // One error for a bad point, a wrong key and a wrong PSK.
        let (opener, exporter) = hpke::receiver(
            private_key,
            parsed.enc,
            &stream_request_info(parsed.header),
            (psk, parsed.psk_id),
        )
        .map_err(|_| Error::AuthenticationFailed)?;
        let mut records = RecordOpener::new(opener, STREAM_REQUEST_AAD_LABEL, parsed.header);
        let mut start = parsed.ciphertext.to_vec();
        let clear = records
            .open(&mut start)?
            .strip_prefix(&[STREAM_START])
            .ok_or(Error::MalformedEnvelope)?;
        let (head, content_length) = message::decode_stream_head(clear, self.limits)?;
        if content_length.is_some_and(|length| length > max_upload_bytes) {
            return Err(Error::LimitExceeded);
        }
        let replay = ReplayRequest {
            id: Active::sha256(&[REPLAY_LABEL, parsed.header, parsed.enc]),
            retain_until_exclusive,
        };
        let response_material =
            export_response_material(&exporter, parsed.enc, head.method, self.limits)?;
        Ok(AuthenticatedStreamRequest {
            replay,
            token: StreamReplayToken {
                replay,
                head,
                reader: StreamRequestOpener {
                    live: Some((records, response_material)),
                    data_records: 0,
                    total_bytes: 0,
                    content_length,
                    max_upload_bytes,
                    frame: Vec::new(),
                    ended: false,
                },
            },
        })
    }
}

#[cfg(test)]
mod stream_tests {
    use super::{
        STREAM_DATA, STREAM_DATA_LEN, STREAM_END, STREAM_MAX_DATA_RECORDS,
        STREAM_REQUEST_AAD_LABEL, STREAM_START, stream_request_info, unix_time_seconds,
    };
    use crate::{
        Client, Error, HeaderField, Limits, Method, Request, RequestHead, Server, ServerKey,
        codec::{ENC_LEN, REQUEST_FIXED_LEN, TAG_LEN, encode_request_header},
        compression::{RAW, ZSTD},
        generate_key_pair, hpke, message,
        record::RecordSealer,
    };

    const PSK: &[u8] = b"a 32-byte minimum upload credential";

    fn pair(limits: Limits) -> Result<(Client, Server), Error> {
        let (private_key, public_key) = generate_key_pair(b"key")?.into_parts();
        let key = ServerKey::pinned(&public_key)?;
        Ok((
            Client::new(key, PSK.to_vec(), b"psk".to_vec(), limits)?,
            Server::new(&private_key, &public_key, limits)?,
        ))
    }

    fn upload(content_length: Option<&[u8]>) -> RequestHead {
        RequestHead {
            method: Method::Post,
            authority: b"api.example.test".to_vec(),
            path: b"/upload".to_vec(),
            headers: content_length
                .map(|value| HeaderField {
                    name: b"content-length".to_vec(),
                    value: value.to_vec(),
                })
                .into_iter()
                .collect(),
        }
    }

    /// A client with a valid credential can seal any record, so the reader checks order and length.
    #[test]
    fn reader_refuses_sealed_records_that_break_a_rule() -> Result<(), Error> {
        type Record = (u8, Option<u8>, &'static [u8]);
        const END: Record = (STREAM_END, None, b"");
        const ONE: Record = (STREAM_DATA, Some(RAW), b"x");
        let (client, server) = pair(Limits::default())?;
        let read = |length: Option<&[u8]>, clear: &[Record]| -> Result<(), Error> {
            let (mut writer, first) = client.begin_stream(&upload(length))?;
            let (records, _) = writer.live.as_mut().ok_or(Error::InvalidConfiguration)?;
            let mut wire = Vec::new();
            for &(kind, coding, body) in clear {
                wire.extend(records.seal(kind, coding, body)?);
            }
            let parsed = server.preparse_stream(&first)?;
            let checked = server.authenticate_stream(parsed.token, PSK)?;
            let mut reader = checked.token.admit(checked.replay.decision(true))?.reader;
            let mut rest = &wire[..];
            while !rest.is_empty() {
                rest = &rest[reader.feed(rest)?.0..];
            }
            reader.finish_eof().map(drop)
        };
        assert_eq!(read(Some(b"1"), &[ONE, END]), Ok(()));
        // A zstd frame with no size and a 2 MiB window, which a 64 KiB part does not allow.
        let wide: &[u8] = &[
            0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x58, 0x4d, 0x00, 0x00, 0x10, 0x61, 0x61, 0x01, 0x00,
            0xfb, 0xf7, 0x01, 0x16,
        ];
        // Single segment, a 4-byte size of 64 KiB, and one RLE block of 'A': the largest request part.
        let full: &[u8] = &[
            0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0x00, 0x00, 0x01, 0x00, 0x03, 0x00, 0x08, b'A',
        ];
        // The same frame with a size and a block of 64 KiB + 1.
        let long: &[u8] = &[
            0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0x01, 0x00, 0x01, 0x00, 0x0b, 0x00, 0x08, b'A',
        ];
        assert_eq!(read(None, &[(STREAM_DATA, Some(ZSTD), full), END]), Ok(()));
        assert_eq!(
            read(None, &[(STREAM_DATA, Some(ZSTD), wide), END]),
            Err(Error::MalformedEnvelope)
        );
        assert_eq!(
            read(None, &[(STREAM_DATA, Some(ZSTD), long), END]),
            Err(Error::LimitExceeded)
        );
        for (name, length, clear, error) in [
            (
                "DATA after END",
                None,
                &[END, ONE][..],
                Error::MalformedEnvelope,
            ),
            (
                "a second START",
                None,
                &[(STREAM_START, None, b"x"), END],
                Error::MalformedEnvelope,
            ),
            (
                "DATA with no byte",
                None,
                &[(STREAM_DATA, Some(RAW), b""), END],
                Error::MalformedEnvelope,
            ),
            (
                "END with a byte",
                None,
                &[(STREAM_END, None, b"x")],
                Error::MalformedEnvelope,
            ),
            (
                "less DATA than Content-Length",
                Some(&b"2"[..]),
                &[ONE, END],
                Error::MalformedEnvelope,
            ),
            (
                "more DATA than Content-Length",
                Some(b"1"),
                &[ONE, ONE, END],
                Error::LimitExceeded,
            ),
        ] {
            assert_eq!(read(length, clear), Err(error), "{name}");
        }
        Ok(())
    }

    #[test]
    fn the_first_request_record_must_be_a_start() -> Result<(), Error> {
        let (client, server) = pair(Limits::default())?;
        let head = message::encode_stream_head(&upload(None), Limits::default())?;
        for (kind, error) in [
            (STREAM_START, None),
            (STREAM_DATA, Some(Error::MalformedEnvelope)),
        ] {
            let mut first =
                encode_request_header(&client.server_key.key_id, b"psk", unix_time_seconds()?)?;
            let (enc, sealer, _) = hpke::sender(
                &client.server_key.key,
                &stream_request_info(&first),
                (PSK, b"psk"),
            )?;
            let mut records = RecordSealer::new(sealer, STREAM_REQUEST_AAD_LABEL, &first);
            first.extend(enc);
            first.extend(records.seal(kind, None, &head)?);
            let token = server.preparse_stream(&first)?.token;
            assert_eq!(server.authenticate_stream(token, PSK).err(), error);
        }
        Ok(())
    }

    /// The server refuses a long START or DATA from its length, before it keeps a byte of it.
    #[test]
    fn server_limits_the_length_of_a_record() -> Result<(), Error> {
        let (client, server) = pair(Limits::default())?;
        let (_, first) = client.begin_stream(&upload(None))?;
        let prefix = &first[..REQUEST_FIXED_LEN + b"key".len() + b"psk".len() + ENC_LEN];
        let start = 16_384 + 8_192 + 64 * 16 + 256 + TAG_LEN;
        let data = STREAM_DATA_LEN + 2 + TAG_LEN;
        for (extra, error) in [(0, None), (1, Some(Error::LimitExceeded))] {
            let length = |size: usize| {
                u32::try_from(size + extra)
                    .map(u32::to_be_bytes)
                    .map_err(|_| Error::LimitExceeded)
            };
            let start = [prefix, &length(start)?].concat();
            assert_eq!(server.stream_start_length(&start).err(), error);
            let checked = server.authenticate_stream(server.preparse_stream(&first)?.token, PSK)?;
            let mut reader = checked.token.admit(checked.replay.decision(true))?.reader;
            assert_eq!(reader.feed(&length(data)?).err(), error);
        }
        Ok(())
    }

    /// The smallest records give the largest request for one body size.
    #[test]
    fn the_envelope_limit_has_room_for_one_record_per_byte() -> Result<(), Error> {
        let size = 10_000;
        let (client, server) = pair(Limits {
            max_body_len: size,
            max_request_bytes: size as u64,
            ..Limits::default()
        })?;
        let (mut writer, mut wire) = client.begin_stream(&upload(None))?;
        let (records, _) = writer.live.as_mut().ok_or(Error::InvalidConfiguration)?;
        for _ in 0..size {
            wire.extend(records.seal(STREAM_DATA, Some(RAW), b"x")?);
        }
        wire.extend(records.seal(STREAM_END, None, b"")?);
        let parsed = server.preparse(&wire)?;
        let checked = server.authenticate(parsed.token, PSK)?;
        let opened = checked.token.admit(checked.replay.decision(true))?;
        assert_eq!(opened.request.body, vec![b'x'; size]);
        Ok(())
    }

    #[test]
    fn server_accepts_old_key_during_rotation() -> Result<(), Error> {
        let (old_private, old_public) = generate_key_pair(b"old")?.into_parts();
        let (new_private, new_public) = generate_key_pair(b"new")?.into_parts();
        let psk = b"a 32-byte minimum rotation credential";
        let server = Server::with_accepted_keys(
            &new_private,
            &new_public,
            &[(old_private.as_str(), old_public.as_str())],
            Limits::default(),
        )?;
        let request = Request {
            method: Method::Get,
            authority: b"api.example.test".to_vec(),
            path: b"/status".to_vec(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        let client = |public_key: &str| {
            Client::new(
                ServerKey::pinned(public_key)?,
                psk.to_vec(),
                b"token-id".to_vec(),
                Limits::default(),
            )
        };
        for public_key in [&old_public, &new_public] {
            let protected = client(public_key)?.protect(&request)?;
            let preparsed = server.preparse(protected.envelope())?;
            let _authenticated = server.authenticate(preparsed.token, psk)?;
        }
        let unknown = generate_key_pair(b"unknown")?;
        let protected = client(unknown.public_key())?.protect(&request)?;
        assert_eq!(
            server.preparse(protected.envelope()).err(),
            Some(Error::UnknownRecipientKey)
        );
        // The same ID twice, in both positions.
        let other = generate_key_pair(b"new")?.into_parts();
        let old = (old_private, old_public);
        for accepted in [vec![&other], vec![&old, &old]] {
            let accepted: Vec<_> = accepted
                .into_iter()
                .map(|(private, public)| (private.as_str(), public.as_str()))
                .collect();
            assert_eq!(
                Server::with_accepted_keys(&new_private, &new_public, &accepted, Limits::default())
                    .err(),
                Some(Error::InvalidConfiguration),
            );
        }
        Ok(())
    }

    #[test]
    fn reader_limits_the_number_of_data_records() -> Result<(), Error> {
        let (client, server) = pair(Limits::default())?;
        let head = upload(None);
        let (mut writer, first) = client.begin_stream(&head)?;
        let (used, record) = writer.push(b"x")?;
        assert_eq!(used, 1);
        assert!(record.is_none());
        let (data, _) = writer.finish()?;
        let preparsed = server.preparse_stream(&first)?;
        let authenticated = server.authenticate_stream(preparsed.token, PSK)?;
        let mut reader = authenticated
            .token
            .admit(authenticated.replay.decision(true))?
            .reader;
        reader.data_records = STREAM_MAX_DATA_RECORDS;
        assert_eq!(reader.feed(&data).err(), Some(Error::LimitExceeded));
        assert!(reader.live.is_none());
        assert!(reader.finish_eof().is_err());
        Ok(())
    }
}
