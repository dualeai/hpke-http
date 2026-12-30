"""ASGI middleware with checked live SSE response records. It runs on asyncio only, not on trio."""

from __future__ import annotations

import asyncio
import inspect
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from urllib.parse import unquote

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http.middleware._discovery import (
    KEY_MEDIA_TYPE,
    https_origin,
)
from hpke_http.middleware._native_async import INLINE_LEN, run_native
from hpke_http.protocol import (
    Limits,
    OpenedStreamRequest,
    ProtocolError,
    RequestHead,
    Response,
    ResponseSealer,
    Server,
    SseSplitter,
    StreamResponseRight,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
    max_body_len,
)
from hpke_http.transport import (
    REQUEST_MEDIA_TYPE,
    RESPONSE_MEDIA_TYPE,
    TransportError,
    filter_request_headers,
    filter_response_headers,
    media_type,
)

# Resolve one public PSK ID without receiving authenticated plaintext.
PSKResolver = Callable[[bytes, Scope], bytes | Awaitable[bytes]]
# Atomically reserve one replay ID until its exclusive Unix deadline.
ReplayAdmitter = Callable[[bytes, int, Scope], bool | Awaitable[bool]]

_DEFAULT_LIMITS = Limits()
_OK_STATUS = 200
_METHOD_NOT_ALLOWED_STATUS = 405
# The fixed START header (21), enc (1665), and the START size (4). Two IDs come after the fixed header.
_START_LEN_WITHOUT_IDS = 21 + 1665 + 4
# A request body up to this size stays in memory.
_SPOOL_MEMORY_LEN = 256 * 1024


def _seal_next_sse_block(
    splitter: SseSplitter,
    sealer: ResponseSealer,
    chunk: bytes,
    offset: int,
) -> tuple[int, bytes | None]:
    used, block = splitter.feed(chunk, offset, 64 * 1024)
    return used, None if block is None else sealer.seal_sse_block(block)


def _store_checked_records(
    opened: OpenedStreamRequest,
    source: bytes,
    offset: int,
    spool: tempfile.SpooledTemporaryFile[bytes],
) -> int:
    # Small records can hold much clear data. Stop after 1 MiB, so that a cancel does not wait long.
    stored = 0
    while offset < len(source) and stored < 1024 * 1024:
        used, record = opened.feed(source, offset)
        offset += used
        if record is not None and record[0] == "data":
            spool.write(record[1])
            stored += len(record[1])
    return offset


class HPKEMiddleware:
    """Authenticate protected requests before invoking an ASGI application.

    ``replay_admitter`` must atomically reserve a replay ID if absent, retain it
    until the supplied exclusive Unix deadline, and return ``True`` only for
    that first reservation. Errors and uncertain results fail closed. The
    middleware never releases plaintext before this callback accepts the
    request.

    ``psk_resolver`` receives an untrusted public ID before START
    authentication. It raises ``LookupError`` for an unknown ID. Other
    resolver exceptions indicate an unavailable credential source.

    ``transport_path`` must match the full ASGI ``scope["path"]``, including any
    mount prefix. It serves the signed key record through GET and accepts a
    protected request through POST. Other paths go to the host application.

    ``private_key`` and ``key_record`` are PEM text. The operator signs the
    record with ``python -m hpke_http.keys sign``; it holds the key ID, the
    lease, and the end date. Two files that do not belong together raise
    ``ProtocolError``. A public key file in place of the record raises
    ``ValueError``. An expired or badly signed record raises nothing: check the
    live record with ``python -m hpke_http.keys show``.

    ``accepted_keys`` holds other pairs of a private key and its key record or
    public key. For a key switch, first make all workers advertise A and accept
    B, then advertise B and accept A. Keep A accepted for its last lease, POST
    START delivery bound, and clock margin before making all workers advertise
    B alone.

    ``expected_authority`` fixes the authenticated authority accepted by this
    endpoint. Without it, the middleware compares the inner authority with the
    outer ASGI ``Host`` field.

    The middleware closes its native server after the application handled the ASGI
    ``lifespan.shutdown`` event. With a host or an application that has no
    lifespan support, construct this wrapper directly so the application can
    retain it and call :meth:`close` during host shutdown. Rust checks each DATA tag before it
    decodes raw or zstd bytes. This is not HTTP representation coding.

    A protected request is checked through END and outer EOF before the app
    starts. A body above 256 KiB moves to a temporary file, which holds clear
    bytes, and then reaches the app through normal ASGI request events.

    A cancel of the call cancels the application task and waits until it ends. A
    task that the application starts must not use ``send`` or ``receive`` after
    the call. A ``send`` that starts after the call raises ``OSError``, and a
    ``receive`` gives ``http.disconnect``. A call that runs when the call ends can
    fail with another error.
    """

    def __init__(
        self,
        app: ASGIApp,
        private_key: str,
        key_record: str,
        psk_resolver: PSKResolver,
        replay_admitter: ReplayAdmitter,
        *,
        transport_path: str,
        accepted_keys: Sequence[tuple[str, str]] = (),
        limits: Limits = _DEFAULT_LIMITS,
        expected_authority: str | None = None,
    ) -> None:
        if not transport_path.startswith("/") or "?" in transport_path or "#" in transport_path:
            raise ValueError("transport_path must be one local path")
        server = Server(private_key, key_record, limits=limits, accepted_keys=accepted_keys)
        signed_record = server.key_record
        if signed_record is None:
            server.close()
            raise ValueError("key_record must be the signed key record, not the server public key")
        self.app = app
        self._server = server
        self._key_record = signed_record
        self._psk_resolver = psk_resolver
        self._replay_admitter = replay_admitter
        self._transport_path = transport_path
        self._expected_authority = expected_authority
        self._max_response_body_len = max_body_len(limits)

    def close(self) -> None:
        """Release the native recipient-key configuration."""
        self._server.close()

    @property
    def closed(self) -> bool:
        """Return whether the native recipient-key configuration is closed."""
        return self._server.closed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._run_lifespan(scope, receive, send)
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if scope.get("path") != self._transport_path:
            await self.app(scope, receive, send)
            return
        try:
            if scope.get("query_string"):
                raise _HTTPBoundaryError(400, b"key endpoint does not accept a query")
            method = scope.get("method")
            if method not in ("GET", "POST"):
                raise _HTTPBoundaryError(405, b"key endpoint accepts GET and POST")
            if self.closed:
                raise _HTTPBoundaryError(503, b"key endpoint is closed")
            if method == "GET":
                await _send_reply(send, 200, KEY_MEDIA_TYPE, self._key_record)
                return
            _validated_outer_headers(scope)
            await self._run_request(scope, receive, send)
        except _HTTPBoundaryError as failure:
            await _send_reply(send, failure.status, "text/plain; charset=utf-8", failure.body)
            return

    async def _run_lifespan(self, scope: Scope, receive: Receive, send: Send) -> None:
        # An app with no lifespan support raises or returns here, and the host continues to send requests.
        # So only a shutdown event ends the middleware.
        # Source: https://asgi.readthedocs.io/en/latest/specs/lifespan.html#scope
        stopping = False

        async def watched_receive() -> Message:
            nonlocal stopping
            message = await receive()
            stopping = stopping or message["type"] == "lifespan.shutdown"
            return message

        try:
            await self.app(scope, watched_receive, send)
        finally:
            if stopping:
                self.close()

    async def _run_request(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            pending, pending_offset, more = await _read_stream_start(self._server, receive)
            preparsed = self._server.preparse_stream(pending[:pending_offset])
        except (ProtocolError, ValueError) as error:
            raise _HTTPBoundaryError(400, b"invalid protected request") from error
        try:
            try:
                psk_result = self._psk_resolver(preparsed.psk_id, scope)
                psk = await psk_result if inspect.isawaitable(psk_result) else psk_result
            except LookupError as error:
                raise _HTTPBoundaryError(400, b"invalid protected request") from error
            except Exception as error:
                raise _HTTPBoundaryError(503, b"credential resolution unavailable") from error
            try:
                authenticated = await run_native(preparsed.authenticate, psk)
            except ProtocolError as error:
                raise _authentication_failure(error) from error
        finally:
            preparsed.close()
        try:
            try:
                admission_result = self._replay_admitter(
                    authenticated.replay_id, authenticated.retain_until_exclusive, scope
                )
                accepted = await admission_result if inspect.isawaitable(admission_result) else admission_result
            except Exception as error:
                raise _HTTPBoundaryError(503, b"replay admission unavailable") from error
            if accepted is not True:
                raise _HTTPBoundaryError(409, b"protected request replay rejected")
            try:
                opened = authenticated.admit(accepted=True)
            except ProtocolError as error:
                # A slow replay store can let the replay deadline pass. The engine then refuses the request time.
                raise _authentication_failure(error) from error
        finally:
            authenticated.close()
        try:
            await self._run_checked_application(opened, pending, pending_offset, scope, receive, send, more=more)
        finally:
            opened.close()

    async def _run_checked_application(
        self,
        opened: OpenedStreamRequest,
        pending: bytes,
        pending_offset: int,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        more: bool,
    ) -> None:
        try:
            allowed = _target_is_allowed(scope, opened.head.authority, self._expected_authority)
        except (UnicodeError, ValueError, TransportError):
            allowed = False
        if not allowed:
            raise _HTTPBoundaryError(421, b"authenticated target does not match this endpoint")
        try:
            with tempfile.SpooledTemporaryFile(max_size=_SPOOL_MEMORY_LEN, mode="w+b") as spool:
                response_right = await _copy_checked_request(
                    opened, receive, pending, pending_offset, more=more, spool=spool
                )
                try:
                    # Only a file on disk needs a worker thread.
                    in_memory = spool.tell() <= _SPOOL_MEMORY_LEN
                    if in_memory:
                        spool.seek(0)
                    else:
                        await run_native(spool.seek, 0)
                    await self._run_application(
                        opened.head, response_right, scope, receive, send, spooled_body=spool, in_memory=in_memory
                    )
                finally:
                    response_right.close()
        except (ProtocolError, ValueError) as error:
            raise _HTTPBoundaryError(400, b"invalid protected request") from error
        except OSError as error:
            raise _HTTPBoundaryError(503, b"request storage unavailable") from error

    async def _run_application(
        self,
        request: RequestHead,
        opened: StreamResponseRight,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        spooled_body: tempfile.SpooledTemporaryFile[bytes],
        in_memory: bool,
    ) -> None:
        # The outer peer left, or the reply is complete.
        ended = asyncio.Event()
        sink = _ResponseSink(opened, send, self._max_response_body_len, request.method.value, ended)
        try:
            inner_scope = _inner_scope(scope, request)
        except TransportError as error:
            raise _HTTPBoundaryError(400, b"unsupported authenticated request content coding") from error
        watcher = asyncio.create_task(_watch_disconnect(receive, ended))
        app = asyncio.ensure_future(
            self.app(inner_scope, _spooled_receive(spooled_body, ended, in_memory=in_memory), sink.send)
        )
        cancel_in_flight = False
        try:
            await _await_application(app, watcher, sink, ended)
        except asyncio.CancelledError:
            # NOTE: sys.exc_info() in the finally can also show a cancel that a caller handles, so keep a flag.
            cancel_in_flight = True
            raise
        finally:
            # Cancel the app task and wait until it ends, so that it does not continue to run after the call. Close
            # the sink only after that, so that the close does not stop a seal of the app task. A cancel of this call
            # does not cancel the app task: if wait() is cancelled, the futures that it waits for continue to run.
            # Source: https://docs.python.org/3/library/asyncio-task.html#asyncio.wait
            ended.set()
            try:
                cancel = await _cancel_and_wait(app, watcher)
            finally:
                sink.close()
            # Keep a cancel that came during the wait. A cancel in flight keeps its own message.
            if cancel is not None and not cancel_in_flight:
                raise cancel


async def _await_application(
    app: asyncio.Future[None], watcher: asyncio.Future[None], sink: _ResponseSink, ended: asyncio.Event
) -> None:
    try:
        await asyncio.wait((app, watcher), return_when=asyncio.FIRST_COMPLETED)
        if ended.is_set() and not sink.complete:
            cancel = await _cancel_and_wait(app)
            # A cancel of this call during the wait stays a cancel.
            if cancel is not None:
                raise cancel
            # The peer left, for example at the end of an SSE read. This is no fault, and nobody reads a reply.
            return
        await app
        # A cancelled last send can still have reached the host, so the app that handles the cancel ends the call.
        if not sink.end_attempted:
            raise _ResponseCaptureError("application did not send a final body part")
    except Exception as error:
        if sink.outer_start_attempted:
            await sink.abort()
            raise RuntimeError("protected response ended without END") from error
        if isinstance(error, TransportError) and error.code == "inner_content_encoding":
            raise _HTTPBoundaryError(500, b"application returned unsupported content coding") from error
        if isinstance(error, _ResponseCaptureError) and str(error) == "application returned a forbidden response body":
            raise _HTTPBoundaryError(500, b"application returned a forbidden response body") from error
        raise _HTTPBoundaryError(500, b"application returned an invalid ASGI response") from error


class _ResponseSink:
    def __init__(
        self, opened: StreamResponseRight, outer_send: Send, maximum: int, method: str, ended: asyncio.Event
    ) -> None:
        self._opened = opened
        self._outer_send = outer_send
        self._maximum = maximum
        self._method = method
        self._ended = ended
        self._status: int | None = None
        self._headers: list[tuple[str, str]] = []
        self._body = bytearray()
        self._sse: tuple[SseSplitter, ResponseSealer] | None = None
        # Bytes that the splitter holds for the next SSE block.
        self._sse_held = 0
        self._lock = asyncio.Lock()
        self._closed = False
        self._broken = False
        # False from the start of a seal until its frame reached the host. Only then can a cancel lose a record.
        self._resumable = False
        self.complete = False
        self.outer_start_attempted = False
        self.end_attempted = False

    async def send(self, message: Message) -> None:
        async with self._lock:
            self._check_open()
            if self._broken:
                raise _ResponseClosedError("protected response is closed")
            self._resumable = False
            try:
                await self._send(message)
            except asyncio.CancelledError:
                # A cancel can stop a send after the sealer used a record number, and that record never goes out.
                # A later record would not open at the client, so this reply cannot continue. It ends without END.
                # A cancel in the host send also ends it: the host can stop before or after it writes the frame.
                if not self._resumable:
                    self._broken = True
                raise

    def _check_open(self) -> None:
        # The app task ends before the close. A task that the app started can still call send.
        # ASGI 2.4: send() on a closed connection raises a subclass of OSError.
        # Source: https://asgi.readthedocs.io/en/latest/specs/www.html#disconnected-client-send-exception
        if self._closed:
            raise _ResponseClosedError("protected response is closed")

    async def _send(self, message: Message) -> None:
        message_type = message["type"]
        if message_type == "http.response.start":
            await self._start_response(message)
            return
        if message_type != "http.response.body" or self._status is None or self.complete:
            raise _ResponseCaptureError("application emitted an invalid ASGI response sequence")
        chunk = _as_bytes(message.get("body", b""))
        more_body = bool(message.get("more_body", False))
        if self._sse is not None:
            await self._send_sse_body(*self._sse, chunk, more_body=more_body)
        else:
            await self._send_finite_body(self._status, chunk, more_body=more_body)

    async def _start_response(self, message: Message) -> None:
        if self._status is not None:
            raise _ResponseCaptureError("application sent response start more than once")
        if message.get("trailers", False):
            raise _ResponseCaptureError("application response trailers are unsupported")
        self._status = int(message["status"])
        try:
            self._headers = _decode_headers(message.get("headers", []))
        except UnicodeError as error:
            raise _ResponseCaptureError("application emitted non-ASCII response headers") from error
        filtered = filter_response_headers(self._headers)
        content_types = [field.value for field in filtered if field.name == "content-type"]
        if len(content_types) > 1:
            raise _ResponseCaptureError("duplicate content type")
        if content_types and media_type(content_types[0]) == "text/event-stream":
            if self._method == "HEAD" or self._status != _OK_STATUS:
                raise _ResponseCaptureError("SSE requires a body and status 200")
            filtered = tuple(field for field in filtered if field.name not in {"content-length", "content-encoding"})
            sealer, first = await run_native(self._opened.into_sealer, self._status, filtered)
            # The call ended during the worker call. Nobody else gets this sealer, so close it. Then _send_outer raises.
            if self._closed:
                sealer.close()
            self._sse = SseSplitter(self._maximum), sealer
            await self._send_outer(first, more_body=True)

    async def _send_sse_body(
        self, splitter: SseSplitter, sealer: ResponseSealer, chunk: bytes, *, more_body: bool
    ) -> None:
        offset = 0
        while offset < len(chunk):
            # Nothing of this message went to the host yet, and the next seal has not started. After the first block, a
            # cancel would lose the rest of the message, or join its held part to the next message.
            self._resumable = offset == 0
            if self._sse_held + len(chunk) - offset <= INLINE_LEN:
                # Let other tasks run between blocks, as the wait for a worker thread did.
                await asyncio.sleep(0)
                used, frame = self._seal_block(splitter, sealer, chunk, offset)
            else:
                # A job that has not started when a cancel comes never runs, so the reply can go on.
                used, frame = await run_native(self._seal_block, splitter, sealer, chunk, offset)
            offset += used
            self._sse_held = 0 if frame is not None else self._sse_held + used
            if frame is not None:
                await self._send_outer(frame, more_body=True)
        if not more_body:
            self._resumable = False
            splitter.finish()
            await self._send_outer(await run_native(sealer.finish), more_body=False)
            self.complete = True
            self._ended.set()

    def _seal_block(
        self, splitter: SseSplitter, sealer: ResponseSealer, chunk: bytes, offset: int
    ) -> tuple[int, bytes | None]:
        # This runs in the task or in a worker thread. run_native waits for a worker that started, so the task reads
        # the flag only after the worker wrote it.
        self._resumable = False
        return _seal_next_sse_block(splitter, sealer, chunk, offset)

    async def _send_finite_body(self, status: int, chunk: bytes, *, more_body: bool) -> None:
        if len(self._body) + len(chunk) > self._maximum:
            raise _ResponseCaptureError("application response exceeds the configured body limit")
        self._body.extend(chunk)
        if not more_body:
            if self._method != "HEAD" and status in {204, 205, 304} and self._body:
                raise _ResponseCaptureError("application returned a forbidden response body")
            if self._method == "HEAD":
                body = b""
            elif len(chunk) == len(self._body):
                # The body came in one message, so it needs no second copy.
                body = chunk
            else:
                body = bytes(self._body)
            self._body = bytearray()
            response = Response(status=status, headers=filter_response_headers(self._headers), body=body)
            if len(body) <= INLINE_LEN:
                envelope = self._opened.protect_response(response)
            else:
                envelope = await run_native(self._opened.protect_response, response)
            await self._send_outer(envelope, more_body=False)
            self.complete = True
            self._ended.set()

    async def _send_outer(self, body: bytes, *, more_body: bool) -> None:
        # A worker call or an outer send can suspend, and the call can end in that time. Nothing goes out after it.
        if not self.outer_start_attempted:
            self.outer_start_attempted = True
            headers = [
                (b"content-type", RESPONSE_MEDIA_TYPE.encode()),
                (b"cache-control", b"no-store, no-transform"),
            ]
            self._check_open()
            await self._outer_send({"type": "http.response.start", "status": 200, "headers": headers})
        self._check_open()
        # After this attempt, the host can hold the last body part even if the send raises. Never send a second one.
        self.end_attempted = not more_body
        await self._outer_send({"type": "http.response.body", "body": body, "more_body": more_body})

    async def abort(self) -> None:
        if self.outer_start_attempted and not self.end_attempted:
            with suppress(Exception):
                await self._send_outer(b"", more_body=False)

    def close(self) -> None:
        self._closed = True
        if self._sse is not None:
            splitter, sealer = self._sse
            sealer.close()
            splitter.close()


async def _read_stream_start(server: Server, receive: Receive) -> tuple[bytes, int, bool]:
    """Return the first received bytes, the length of the prefix and START in them, and whether more bytes come."""
    data = bytearray()
    length: int | None = None
    more = True
    while length is None or len(data) < length:
        if not more:
            raise ValueError("protected START is incomplete")
        message = await receive()
        if message["type"] != "http.request":
            raise ValueError("client disconnected before START")
        data += bytes(message.get("body", b""))
        more = bool(message.get("more_body", False))
        # Bytes 5 and 6 hold the ID lengths.
        if length is None and len(data) >= _START_LEN_WITHOUT_IDS + sum(data[5:7]):
            length = server.stream_start_length(bytes(data))
    return bytes(data), length, more


async def _copy_checked_request(
    opened: OpenedStreamRequest,
    receive: Receive,
    pending: bytes,
    offset: int,
    *,
    more: bool,
    spool: tempfile.SpooledTemporaryFile[bytes],
) -> StreamResponseRight:
    while True:
        while offset < len(pending):
            offset = await run_native(_store_checked_records, opened, pending, offset, spool)
        if not more:
            return opened.finish_eof()
        message = await receive()
        if message["type"] != "http.request":
            raise ValueError("client disconnected during upload")
        pending = bytes(message.get("body", b""))
        offset = 0
        more = bool(message.get("more_body", False))


class _ResponseCaptureError(RuntimeError):
    """The downstream application violated the bounded ASGI response contract."""


class _ResponseClosedError(OSError):
    """A task that the application started called send() after the protected response closed."""


class _HTTPBoundaryError(RuntimeError):
    def __init__(self, status: int, body: bytes) -> None:
        super().__init__(body.decode("ascii"))
        self.status = status
        self.body = body


def _authentication_failure(error: ProtocolError) -> _HTTPBoundaryError:
    if error.code == "clock_unavailable":
        return _HTTPBoundaryError(503, b"trusted clock unavailable")
    if error.code == "invalid_request_time":
        return _HTTPBoundaryError(409, b"protected request time rejected")
    return _HTTPBoundaryError(400, b"invalid protected request")


def _scope_headers(scope: Scope) -> list[tuple[str, str]]:
    return _decode_headers(scope.get("headers", []))


def _validated_outer_headers(scope: Scope) -> list[tuple[str, str]]:
    try:
        headers = _scope_headers(scope)
        content_type = _single_header(headers, "content-type")
        content_encoding = _single_header(headers, "content-encoding")
    except (UnicodeError, ValueError) as error:
        raise _HTTPBoundaryError(400, b"ambiguous protected request headers") from error
    if media_type(content_type) != REQUEST_MEDIA_TYPE:
        raise _HTTPBoundaryError(415, b"unsupported protected request media type")
    if (content_encoding or "identity").lower() != "identity":
        raise _HTTPBoundaryError(415, b"protected envelope must not use content encoding")
    return headers


def _decode_headers(fields: Iterable[tuple[bytes, bytes]]) -> list[tuple[str, str]]:
    return [(name.decode("ascii").lower(), value.decode("ascii")) for name, value in fields]


def _single_header(fields: Iterable[tuple[str, str]], name: str) -> str | None:
    values = [value for field_name, value in fields if field_name == name]
    if len(values) > 1:
        raise ValueError(f"duplicate {name} header")
    return values[0] if values else None


def _target_is_allowed(
    scope: Scope,
    authority: str,
    expected_authority: str | None,
) -> bool:
    expected = expected_authority or _single_header(_scope_headers(scope), "host")
    return expected is not None and https_origin(f"https://{authority}/") == https_origin(f"https://{expected}/")


def _inner_scope(scope: Scope, request: RequestHead) -> Scope:
    raw_path, separator, query = request.path.partition("?")
    logical_fields = filter_request_headers((field.name, field.value) for field in request.headers)
    fields = [(field.name.encode("ascii"), field.value.encode("ascii")) for field in logical_fields]
    fields.append((b"host", request.authority.encode("ascii")))
    inner = dict(scope)
    inner.update(
        {
            "method": request.method.value,
            "scheme": "https",
            "path": unquote(raw_path, errors="strict"),
            "raw_path": raw_path.encode("ascii"),
            "query_string": query.encode("ascii") if separator else b"",
            "headers": fields,
        }
    )
    return inner


def _spooled_receive(spool: tempfile.SpooledTemporaryFile[bytes], ended: asyncio.Event, *, in_memory: bool) -> Receive:
    delivered = False

    async def receive() -> Message:
        nonlocal delivered
        if spool.closed:
            # The call ended and closed the spool. ASGI: receive() after the response gives http.disconnect.
            # Source: https://asgi.readthedocs.io/en/latest/specs/www.html#disconnect-receive-event
            return {"type": "http.disconnect"}
        if delivered:
            await ended.wait()
            return {"type": "http.disconnect"}
        # NOTE: For a body in memory, receive() does not suspend. A read from memory is fast, and only a file on disk
        # needs a worker thread. A cancel of the app takes effect at its next await that suspends, not here.
        # Source: https://docs.python.org/3/library/asyncio-task.html#task-cancellation
        part = spool.read(64 * 1024) if in_memory else await run_native(spool.read, 64 * 1024)
        if part:
            return {"type": "http.request", "body": part, "more_body": True}
        delivered = True
        return {"type": "http.request", "body": b"", "more_body": False}

    return receive


async def _cancel_and_wait(*tasks: asyncio.Future[None]) -> asyncio.CancelledError | None:
    """Cancel the tasks and wait until all end, also when this task gets more cancels.

    Return the first cancel of this task during the wait, or None. An anyio cancel scope sends a cancel on each loop
    turn, so one plain wait would end before the tasks end.
    Source: https://anyio.readthedocs.io/en/stable/cancellation.html#differences-between-asyncio-and-anyio-cancellation-semantics
    """
    for task in tasks:
        task.cancel()
    cancel: asyncio.CancelledError | None = None
    while not all(task.done() for task in tasks):
        try:
            await asyncio.wait(tasks)
        except asyncio.CancelledError as error:
            cancel = cancel or error
    for task in tasks:
        if not task.cancelled():
            # The call reports its own error. Mark this one as read, so that asyncio does not log it.
            task.exception()
    return cancel


async def _watch_disconnect(outer_receive: Receive, ended: asyncio.Event) -> None:
    while (await outer_receive())["type"] != "http.disconnect":
        pass
    ended.set()


async def _send_reply(send: Send, status: int, content_type: str, body: bytes) -> None:
    headers = [
        (b"content-type", content_type.encode()),
        (b"cache-control", b"no-store"),
        (b"content-length", str(len(body)).encode()),
    ]
    if status == _METHOD_NOT_ALLOWED_STATUS:
        headers.append((b"allow", b"GET, POST"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


__all__ = ["HPKEMiddleware", "PSKResolver", "ReplayAdmitter"]
