"""ASGI middleware for protected requests, live SSE replies, and sockets. It runs on asyncio only, not on trio."""

from __future__ import annotations

import asyncio
import inspect
import logging
import tempfile
import threading
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from typing import Protocol, TypeVar
from urllib.parse import unquote

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hpke_http import _native
from hpke_http.middleware._asgi_socket import AppSocket, HostSocket
from hpke_http.middleware._discovery import (
    KEY_MEDIA_TYPE,
    https_origin,
)
from hpke_http.middleware._native_async import INLINE_LEN, Turn, cancel_and_wait, run_native
from hpke_http.middleware._socket import OUTER_FAILED, OUTER_OK, OUTER_TIMEOUT
from hpke_http.protocol import (
    DEFAULT_LIMITS,
    Admitted,
    AdmittedSocket,
    Limits,
    ProtocolError,
    RefusalError,
    RequestHead,
    RequestReader,
    RequestStart,
    ResponseRight,
    ResponseWriter,
    Server,
    SocketHead,
    SseSplitter,
    StartReader,
    StateError,
    _as_bytes,  # pyright: ignore[reportPrivateUsage]
)
from hpke_http.transport import (
    REQUEST_MEDIA_TYPE,
    RESPONSE_MEDIA_TYPE,
    TransportError,
    decode_headers,
    filter_request_headers,
    filter_response_headers,
    media_type,
)

# Return the PSK of a public ID. No check proved the ID yet.
PSKResolver = Callable[[bytes, Scope], bytes | Awaitable[bytes]]
# Reserve a replay ID in one atomic step, until a Unix second plus the largest clock difference between the workers and
# the store. Return True only if the store had no entry for it.
ReplayAdmitter = Callable[[bytes, int, Scope], bool | Awaitable[bool]]

# What a callback gives: a PSK, or whether the replay ID is new.
_AnswerT = TypeVar("_AnswerT", bytes, bool)
_AdmittedT_co = TypeVar("_AdmittedT_co", covariant=True)

_LOGGER = logging.getLogger(__name__)


class _Authentic(Protocol[_AdmittedT_co]):
    """A good start of a request or of a socket."""

    @property
    def replay_id(self) -> bytes: ...
    @property
    def retain_until(self) -> int: ...
    def admit(self, *, accepted: bool) -> _AdmittedT_co: ...
    def refuse(self, status: int) -> bytes: ...
    def close(self) -> None: ...


_METHOD_NOT_ALLOWED_STATUS = 405
_SERVER_FAULT_STATUS = 500
_CLOSED = "the middleware is closed"
_OTHER_AUTHORITY = "the app URL has another host or port"
_NO_STORE = (b"cache-control", b"no-store")
_KEY_HEADERS = [(b"content-type", KEY_MEDIA_TYPE.encode()), _NO_STORE]
# Incremental asks a proxy to pass each part on at once. Source: https://www.rfc-editor.org/rfc/rfc10036.html
_PROTECTED_HEADERS = [
    (b"content-type", RESPONSE_MEDIA_TYPE.encode()),
    (b"cache-control", b"no-store, no-transform"),
    (b"incremental", b"?1"),
]
# A request body up to this size stays in memory.
_SPOOL_MEMORY_LEN = 256 * 1024
# The upload bytes that one worker job takes, and the clear bytes that the app gets in one message. A move to a worker
# thread costs more than the work on a few KiB, and a client can send parts of any size.
_UPLOAD_LEN = 256 * 1024
# The clear bytes that one worker job takes. A few body bytes can hold much clear data, and a cancel waits for the job.
_JOB_LEN = 1024 * 1024
# What an SSE event costs in a job, next to its bytes.
_EVENT_COST = 256


async def _answer_of(answer: _AnswerT | Awaitable[_AnswerT]) -> _AnswerT:
    """Return what a callback gave. If it gave a coroutine, a task, or a future, wait for the result."""
    try:
        return await answer if inspect.isawaitable(answer) else answer
    finally:
        # A task that failed holds its error, and the error holds this frame. Without this line, all stays until the
        # garbage collector runs: see run_native.
        del answer


async def _store_parts(parts: Iterator[bytes], size: int, spool: tempfile.SpooledTemporaryFile[bytes]) -> None:
    """Store the clear parts of ``size`` body bytes."""
    # One part has at most 128 KiB, so the write in the task cannot move the file to the disk.
    in_task = size <= INLINE_LEN and spool.tell() < _SPOOL_MEMORY_LEN // 4
    if in_task and not _store_some(parts, spool, INLINE_LEN):
        return
    while await run_native(_store_some, parts, spool, _JOB_LEN):
        pass


def _store_some(parts: Iterator[bytes], spool: tempfile.SpooledTemporaryFile[bytes], limit: int) -> bool:
    """Store about ``limit`` bytes. Return whether more parts can come."""
    stored = 0
    for part in parts:
        spool.write(part)
        stored += len(part)
        if stored >= limit:
            return True
    return False


class HPKEMiddleware:
    """Check protected requests and sockets before the ASGI app gets them.

    ``private_key`` and ``key_record`` are PEM text. The operator signs the
    record with ``python -m hpke_http.keys sign``; it holds the key ID, the
    lease, and the end date. Two files that do not belong together raise
    ``ProtocolError``. A public key file in place of the record raises
    ``ValueError``. An expired or badly signed record raises nothing: check the
    live record with ``python -m hpke_http.keys show``.

    ``psk_resolver`` receives a public ID that no check proved yet. It raises
    ``LookupError`` for an unknown ID, which gives 422 and no error in the log. A
    ``KeyError`` or an ``IndexError`` is one too. Another exception says that the
    source of the PSKs is not available, and gives 503.

    ``replay_admitter`` must reserve a replay ID in one atomic step if the store
    has no entry for it, and keep it until the given Unix second plus the largest
    clock difference between the workers and the store. It returns ``True`` only
    for this first reservation. An error gives 503, and each other result gives
    409. The app gets nothing of a protected request before this callback accepts it.

    ``transport_path`` must match the full ASGI ``scope["path"]``, including any
    mount prefix. It serves the signed key record through GET and accepts a
    protected request through POST. Calls and WebSockets on other paths go to the
    app without HPKE.

    ``accepted_keys`` holds other pairs of a private key and its key record or
    public key. To change the key, follow the steps in
    https://github.com/dualeai/hpke-http/blob/main/README.md#new-server-key.

    ``expected_authority`` is the host and port that the app URLs of your clients
    must have, with no scheme or path, such as ``api.example.test:8443``. Without
    it, they must have those of the outer ``Host`` field.

    ``limits`` are those of this server: give your clients the same. A clear request
    body over ``max_request_bytes`` gives 400. A whole reply of the app over
    ``max_body_len`` gives 500, and an SSE event over it cuts the reply.

    The middleware closes itself after the app handled the ``lifespan.shutdown``
    event, also if the app fails there. If the workers of the server are threads that
    share this object, it closes after the last one stops. If your ASGI server or your
    app does not use lifespan events, or if you mount this object in another app, call
    :meth:`close` after the last call.

    A protected request is checked to its last chunk and the end of the outer body
    before the app starts. A body above 256 KiB moves to a temporary file, which
    holds clear bytes, and then reaches the app through normal ASGI request events.
    If the clear body is not empty, the app gets its size in ``content-length``, also
    if the client sent none.

    If the app cancels a ``send``, or a ``send`` raises an error, its message can be
    lost, so the reply cannot continue: each later ``send`` raises ``OSError``. When
    the app ends, the client gets an error, or a 500 if no part of the reply is out.

    A WebSocket on ``transport_path`` with the subprotocol ``hpke-http-6`` carries
    a protected socket. The app gets the normal ASGI WebSocket events and can
    refuse it with a whole reply. A client message over ``limits.max_body_len``
    ends the socket with code 1009. The middleware ends a socket with code 1001
    before it is one hour old. The app gets code 1006 for a lost socket, and if the
    client does not read, so that no Close can go out. When the app ends, the
    socket ends with code 1000, or with 1011 after an error. If the app gave no
    answer yet, the client gets a reply with status 500. The resolver and the
    admitter get the WebSocket scope.

    Each status of a refusal, with its cause, is in
    https://github.com/dualeai/hpke-http/blob/main/README.md#refusals-of-the-server.
    An encrypted refusal has the outer status 200, so the logger ``hpke_http`` gets a
    record of it, and also of a plain one. The levels, and the cases with no record,
    are in https://github.com/dualeai/hpke-http/blob/main/README.md#log-of-the-refusals.

    A refusal can go out before the end of the upload. Only the ASGI server can then
    read the rest and drop it, and some servers set no limit: see "Resources" in
    https://github.com/dualeai/hpke-http/blob/main/README.md#server-duties.

    If the ASGI server cancels the outer request, the middleware cancels the task
    of the app and waits until it ends. A task that the app starts must not use
    ``send`` or ``receive`` after the outer request ends. A ``send`` that starts
    later raises ``OSError``, and a ``receive`` gives ``http.disconnect``. One that
    runs at the end can fail with another error.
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
        limits: Limits = DEFAULT_LIMITS,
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
        self._max_response_body_len = limits.max_body_len
        # The lifespans that run now, one for each worker. Workers that are threads share it: see _run_lifespan.
        self._lifespans = 0
        self._lifespans_lock = threading.Lock()

    def close(self) -> None:
        """Close the middleware and release its private keys.

        Each later key GET and protected request gets status 503, and the middleware
        refuses each later socket. It also refuses an open call whose PSK it did not
        check yet. The other open calls, replies, and sockets go on.
        """
        self._server.close()

    @property
    def closed(self) -> bool:
        """Whether this middleware is closed."""
        return self._server.closed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._run_lifespan(scope, receive, send)
            return
        if scope["type"] not in ("http", "websocket") or scope.get("path") != self._transport_path:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await self._run_socket(scope, receive, send)
            return
        try:
            if scope.get("query_string"):
                raise _RefusedError(400, "the endpoint URL has a query")
            method = scope.get("method")
            if method not in ("GET", "POST"):
                raise _RefusedError(_METHOD_NOT_ALLOWED_STATUS, "the method is not GET or POST")
            if self.closed:
                raise _RefusedError(503, _CLOSED)
            if method == "GET":
                await _send_reply(send, 200, _KEY_HEADERS, self._key_record)
                return
            _check_outer_headers(scope)
            await self._run_request(scope, receive, send)
        except (_RefusedError, RefusalError) as refusal:
            _log_refusal(refusal)
            # TODO: Send the reply after this except block. If a send in it raises, Python attaches the refusal to that
            # error as its context, and the ASGI server gets both. After a wrong or a short PSK, the frames of the
            # refusal (_authenticate, run_native, Server.authenticate) hold the PSK that the callback gave. A tool that
            # stores the local variables of each frame, as Sentry does by default, then stores this PSK.
            # It is still open because it is rare: the server must fail in this one send. ASGI asks for an OSError if
            # the client left, but uvicorn 0.58.0 returns with no error. A WebSocket does not have this fault, because
            # HostSocket.refuse drops the error.
            # We tried the repair: the error then has no context. Test it with a send that fails, next to
            # test_no_frame_of_a_logged_error_holds_the_psk.
            # Sources: https://docs.python.org/3/reference/simple_stmts.html#the-raise-statement
            # https://asgi.readthedocs.io/en/latest/specs/www.html#disconnected-client-send-exception
            # https://docs.sentry.io/platforms/python/configuration/options/#include_local_variables

            # NOTE: This reply can go out before the end of the body, and only the ASGI server can then drop the rest.
            # Hypercorn up to 0.19.2 can wait for a read of the app instead, which blocks the connection, and over
            # HTTP/3 all clients. Do not add this read: on Python 3.14, 0.19.2 then closes the connection after each
            # refusal that comes before the first receive, such as a 405.
            # Source: https://github.com/pgjones/hypercorn/issues/431
            if refusal.reply is not None:
                # The same outer fields as a reply of the app. A content-length would show a proxy the refusal.
                await send({"type": "http.response.start", "status": 200, "headers": _PROTECTED_HEADERS})
                await send({"type": "http.response.body", "body": refusal.reply, "more_body": False})
            else:
                allow = [(b"allow", b"GET, POST")] if refusal.status == _METHOD_NOT_ALLOWED_STATUS else []
                await _send_reply(send, refusal.status, [_NO_STORE, *allow], b"")

    async def _run_lifespan(self, scope: Scope, receive: Receive, send: Send) -> None:
        # An app with no lifespan support raises or returns here, and the host continues to send requests.
        # So only a shutdown event ends the middleware.
        # Source: https://asgi.readthedocs.io/en/latest/specs/lifespan.html#scope
        # NOTE: On free-threaded Python, the workers of Granian are threads that share this object, and each runs its
        # own lifespan. A reload stops an old worker after the start of a new one. So only the last shutdown closes.
        # Source: https://github.com/emmett-framework/granian#free-threaded-python
        stopping = False

        async def watched_receive() -> Message:
            nonlocal stopping
            message = await receive()
            stopping = stopping or message["type"] == "lifespan.shutdown"
            return message

        with self._lifespans_lock:
            self._lifespans += 1
        try:
            await self.app(scope, watched_receive, send)
        finally:
            with self._lifespans_lock:
                self._lifespans -= 1
                last = self._lifespans == 0
            if stopping and last:
                self.close()

    async def _run_request(self, scope: Scope, receive: Receive, send: Send) -> None:
        start, rest, more = await _read_start(receive)
        admitted = await self._admit(start, scope, self._server.authenticate)
        try:
            await self._run_admitted(admitted, rest, scope, receive, send, more=more)
        except _RefusedError as refusal:
            # The start opened, so the client gets the refusal inside. But a task that the app started and did not
            # wait for can use the right. Then the plain status is all that is left.
            with suppress(StateError):
                refusal.reply = admitted.right.protect(refusal.status)
            raise
        finally:
            admitted.reader.close()
            admitted.right.close()

    async def _run_socket(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (await receive())["type"] != "websocket.connect":
            return
        asked = _native.SOCKET_PROTOCOL in scope.get("subprotocols", ())
        if self.closed or not asked or scope.get("query_string"):
            reason = _CLOSED if self.closed else "the WebSocket has a query or not our subprotocol"
            refusal = _RefusedError(503 if self.closed else 400, reason)
            _log_refusal(refusal)
            if "websocket.http.response" in (scope.get("extensions") or {}):
                await _send_reply(send, refusal.status, [_NO_STORE], b"", kind="websocket.http.response")
            else:
                # The host replies with 403.
                await send({"type": "websocket.close"})
            return
        await send({"type": "websocket.accept", "subprotocol": _native.SOCKET_PROTOCOL})
        outer = HostSocket(receive, send)
        try:
            if (admitted := await self._open_socket(outer, scope)) is not None:
                await self._run_socket_app(admitted, outer, scope)
        finally:
            await outer.release()

    async def _open_socket(self, outer: HostSocket, scope: Scope) -> AdmittedSocket | None:
        """Read the first message and admit it. If this gives nothing, the outer socket is closed."""
        try:
            async with asyncio.timeout(_native.SOCKET_OPEN_SECS):
                first = await outer.receive()
        except TimeoutError:
            _LOGGER.info("closed a WebSocket: its first message did not come in time")
            await outer.refuse(None, OUTER_TIMEOUT)
            return None
        if first is None:
            return None
        try:
            start = RequestStart.from_message(first)
            admitted = await self._admit(start, scope, self._server.authenticate_socket)
            if not self._allows(scope, admitted.head.authority):
                raise _RefusedError(421, _OTHER_AUTHORITY, admitted.refuse(421))
        except (_RefusedError, RefusalError) as refusal:
            _log_refusal(refusal)
            await outer.refuse(refusal.reply, refusal.close_code)
            return None
        return admitted

    async def _run_socket_app(self, admitted: AdmittedSocket, outer: HostSocket, scope: Scope) -> None:
        inner = AppSocket(admitted, outer)
        app = asyncio.ensure_future(self.app(_inner_scope(scope, admitted.head), inner.receive, inner.send))
        link = asyncio.create_task(inner.run())
        cancel_in_flight = False
        try:
            # The app gets the end of the socket as an event, and can then do its own work. So nothing cancels it here.
            await asyncio.wait((app,))
            inner.finish(failed=app.cancelled() or app.exception() is not None)
            # Not only "await link": that passes each cancel of this call on. The finally cancels the task once.
            if not link.done():
                await asyncio.wait((link,))
            await link
            # The host logs an error of the app.
            await app
        except asyncio.CancelledError:
            cancel_in_flight = True
            raise
        finally:
            cancel = await cancel_and_wait(app, link)
            admitted.close()
            if cancel is not None and not cancel_in_flight:
                raise cancel

    async def _admit(
        self,
        start: RequestStart,
        scope: Scope,
        authenticate: Callable[[RequestStart, bytes | None], _Authentic[_AdmittedT_co]],
    ) -> _AdmittedT_co:
        """Find the PSK, authenticate the start, and reserve its replay ID."""
        # No local variable here holds the PSK. An error of the replay callback goes to the log with its traceback, and
        # some log handlers store the local variables of each frame.
        if self.closed:
            # close() ran while the start arrived. The app can have closed its PSK source too, so do not ask it.
            raise _RefusedError(503, _CLOSED)
        try:
            authenticated = await self._authenticate(start, scope, authenticate)
        except StateError:
            # close() ran during the callback, or just before the worker thread took the server.
            raise _RefusedError(503, _CLOSED) from None
        try:
            try:
                accepted = await _answer_of(
                    self._replay_admitter(authenticated.replay_id, authenticated.retain_until, scope)
                )
            except Exception as error:
                raise _RefusedError(503, "the replay callback failed", authenticated.refuse(503)) from error
            return authenticated.admit(accepted=accepted is True)
        finally:
            authenticated.close()

    async def _authenticate(
        self,
        start: RequestStart,
        scope: Scope,
        authenticate: Callable[[RequestStart, bytes | None], _Authentic[_AdmittedT_co]],
    ) -> _Authentic[_AdmittedT_co]:
        """Find the PSK and authenticate the start.

        This is a method of its own, because ``psk`` must not be in the frame of ``_admit``: see there.
        """
        psk = await self._find_psk(start, scope)
        if psk is None:
            # The engine refuses this start before the key exchange, so it needs no worker thread. Anybody can send one.
            return authenticate(start, None)
        return await run_native(authenticate, start, psk)

    async def _find_psk(self, start: RequestStart, scope: Scope) -> bytes | None:
        """Return the PSK of the start, or ``None`` for an unknown ID."""
        # TODO: Refuse an answer that is not bytes with a 503. A callback can give a str by mistake, for example a PSK
        # from an environment variable, and only the type hint of PSKResolver says no. Server.authenticate then raises
        # a TypeError. It is no refusal, so the ASGI server gets it, also for a WebSocket: the client gets the error
        # reply of that server, and the logger hpke_http gets no record. The frames of this error hold the answer, so a
        # tool that stores local variables stores a PSK as clear text: see the TODO in __call__.
        # It is still open because only a mistake of the app causes it, and each call then fails, from the first one on.
        # We tried the repair: after the callback, check that the answer is bytes-like, as _as_bytes does. If not,
        # delete it and raise a _RefusedError with a fixed text, with no cause and no answer in it. None counts as an
        # unknown ID today and gives a 422.
        try:
            return await _answer_of(self._psk_resolver(start.psk_id, scope))
        except LookupError:
            # The engine refuses a start with no PSK as one that does not open: the reply does not say what failed.
            return None
        except Exception as error:
            raise _RefusedError(503, "the PSK callback failed") from error

    def _allows(self, scope: Scope, authority: str) -> bool:
        try:
            expected = self._expected_authority or _single_header(_scope_headers(scope), "host")
            return expected is not None and https_origin(f"https://{authority}/") == https_origin(
                f"https://{expected}/"
            )
        except (UnicodeError, ValueError, TransportError):
            return False

    async def _run_admitted(
        self, admitted: Admitted, rest: bytes, scope: Scope, receive: Receive, send: Send, *, more: bool
    ) -> None:
        if not self._allows(scope, admitted.head.authority):
            raise _RefusedError(421, _OTHER_AUTHORITY)
        inner_scope = _inner_scope(scope, admitted.head)
        stored = False
        try:
            with tempfile.SpooledTemporaryFile(max_size=_SPOOL_MEMORY_LEN, mode="w+b") as spool:
                await _store_request(admitted.reader, receive, rest, more=more, spool=spool)
                size = spool.tell()
                # The engine gives no content-length for a compressed body, and some clients send none. Without this
                # field, a limit that reads it does nothing, and Flask and Django multipart forms take the body as
                # empty. Only the end of the body gives the size. If the field is there, the engine compared it with the
                # body.
                headers: list[tuple[bytes, bytes]] = inner_scope["headers"]
                if size and all(name != b"content-length" for name, _ in headers):
                    headers.append((b"content-length", str(size).encode()))
                # Only a file on disk needs a worker thread.
                in_memory = size <= _SPOOL_MEMORY_LEN
                if in_memory:
                    spool.seek(0)
                else:
                    await run_native(spool.seek, 0)
                stored = True
                await self._run_application(
                    inner_scope, admitted.right, receive, send, spooled_body=spool, in_memory=in_memory
                )
                if not in_memory:
                    # The close deletes the file, and in the event loop all other calls would wait for it.
                    await run_native(spool.close)
        except ProtocolError as error:
            raise _RefusedError(400, error.code) from error
        except OSError as error:
            if stored:
                # The client can have its reply already, so do not send a second one. The host gets the error.
                raise
            # The temporary file failed, or the receive of the host raised this.
            raise _RefusedError(503, "the request body could not be received or stored") from error

    async def _run_application(
        self,
        inner_scope: Scope,
        right: ResponseRight,
        receive: Receive,
        send: Send,
        *,
        spooled_body: tempfile.SpooledTemporaryFile[bytes],
        in_memory: bool,
    ) -> None:
        # The outer peer left, or the reply is complete.
        ended = asyncio.Event()
        sink = _ResponseSink(right, send, self._max_response_body_len, inner_scope["method"], ended)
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
                cancel = await cancel_and_wait(app, watcher)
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
            cancel = await cancel_and_wait(app)
            # A cancel of this call during the wait stays a cancel.
            if cancel is not None:
                raise cancel
            # The peer left, for example at the end of an SSE read. This is no fault, and nobody reads a reply.
            return
        # The app can still work after its reply, for example in a background task of Starlette. Not only "await app":
        # that passes each cancel of this call on to the app. _run_application cancels it once.
        # NOTE: asyncio.wait suspends also if the app ended, and a cancel in that time would hide the error of the app.
        if not app.done():
            await asyncio.wait((app,))
        await app
        # A cancelled last send can still have reached the host, so the app that handles the cancel ends the call.
        if not sink.end_attempted:
            raise _ResponseCaptureError("application did not send a final body part")
    except Exception as error:
        if sink.end_attempted:
            # Not the error itself: the caller takes a ProtocolError as a bad request, and would send a second reply.
            raise RuntimeError("the app failed at or after the end of its reply") from error
        if sink.outer_start_attempted:
            await sink.abort()
            raise RuntimeError("protected response ended before its last chunk") from error
        raise _RefusedError(500, "the app gave no valid reply") from error


class _ResponseSink:
    def __init__(self, right: ResponseRight, outer_send: Send, maximum: int, method: str, ended: asyncio.Event) -> None:
        self._right = right
        self._outer_send = outer_send
        self._maximum = maximum
        self._method = method
        self._ended = ended
        self._status: int | None = None
        self._headers: list[tuple[str, str]] = []
        self._body = bytearray()
        self._sse: tuple[SseSplitter, ResponseWriter] | None = None
        # Bytes that the splitter holds for the next event.
        self._sse_held = 0
        self._turn = Turn()
        self._lock = asyncio.Lock()
        self._closed = False
        self._sends_started = 0
        self._sends_done = 0
        self.complete = False
        self.outer_start_attempted = False
        self.end_attempted = False

    async def send(self, message: Message) -> None:
        # Each send gets a number, and runs only if each one before it ended well. After a cancel or an error, the
        # message, or a part of it, may not go out. If the reply went on, the client could miss an event, or get two
        # that are joined, and still get a valid end.
        # NOTE: a flag that the cancelled task sets is too late. The send in front of it can end in the same turn of the
        # loop, and its task can then take the lock again before the cancelled task runs.
        number = self._sends_started
        self._sends_started += 1
        async with self._lock:
            self._check_open()
            if self._sends_done != number:
                raise _ResponseClosedError("protected response is closed")
            await self._send(message)
            self._sends_done += 1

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
        if self._method == "HEAD" and self.end_attempted:
            # The reply to HEAD on an event stream is out. An app that waits only here must let the watcher end it.
            await self._turn.used(len(chunk))
            return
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
            self._headers = decode_headers(message.get("headers", []))
        except UnicodeError as error:
            raise _ResponseCaptureError("application emitted non-ASCII response headers") from error
        filtered = filter_response_headers(self._headers)
        if any(field.name == "content-type" and media_type(field.value) == "text/event-stream" for field in filtered):
            if self._method == "HEAD":
                # The stream can have no end, and nobody reads it. So the whole reply goes out now. The host then says
                # that the peer left, and that ends the app as at the end of an SSE read.
                await self._send_outer(self._right.protect(self._status, filtered, b""), more_body=False)
                return
            filtered = tuple(field for field in filtered if field.name != "content-length")
            # This seals only the head, so it needs no worker thread.
            writer, first = self._right.begin(self._status, filtered)
            self._sse = SseSplitter(self._maximum), writer
            await self._send_outer(first, more_body=True)

    async def _send_sse_body(
        self, splitter: SseSplitter, writer: ResponseWriter, chunk: bytes, *, more_body: bool
    ) -> None:
        offset = 0
        while offset < len(chunk):
            left = len(chunk) - offset
            if self._sse_held + left <= INLINE_LEN:
                await self._turn.used(left)
                offset, sealed = self._seal_events(splitter, writer, chunk, offset, INLINE_LEN)
            else:
                offset, sealed = await run_native(self._seal_events, splitter, writer, chunk, offset, _JOB_LEN)
            if sealed:
                await self._send_outer(sealed, more_body=True)
        if not more_body:
            # An event that is not complete goes away, as in each event stream.
            await self._send_outer(writer.finish(), more_body=False)
            self.complete = True
            self._ended.set()

    def _seal_events(
        self, splitter: SseSplitter, writer: ResponseWriter, chunk: bytes, offset: int, limit: int
    ) -> tuple[int, bytes]:
        """Seal the next events of ``chunk``, up to a cost of about ``limit``. Return the new offset and the bytes."""
        # This runs in the task or in a worker thread. run_native waits for a worker that started, so the task reads
        # the field only after the worker wrote it.
        sealed: list[bytes] = []
        cost = 0
        while offset < len(chunk) and cost < limit:
            used, event = splitter.feed(chunk, offset, 64 * 1024)
            offset += used
            cost += used + _EVENT_COST
            if event is None:
                self._sse_held += used
            else:
                self._sse_held = 0
                sealed.append(writer.seal_event(event))
        return offset, b"".join(sealed)

    async def _send_finite_body(self, status: int, chunk: bytes, *, more_body: bool) -> None:
        if len(self._body) + len(chunk) > self._maximum:
            raise _ResponseCaptureError("application response exceeds the configured body limit")
        # A body in one message needs no copy.
        if more_body or self._body:
            self._body.extend(chunk)
        if not more_body:
            body = bytes(self._body) if self._body else chunk
            self._body = bytearray()
            if self._method == "HEAD":
                body = b""
            reply = status, filter_response_headers(self._headers), body
            if len(body) <= INLINE_LEN:
                sealed = self._right.protect(*reply)
            else:
                sealed = await run_native(self._right.protect, *reply)
            await self._send_outer(sealed, more_body=False)
            self.complete = True
            self._ended.set()

    async def _send_outer(self, body: bytes, *, more_body: bool) -> None:
        # A worker call or an outer send can suspend, and the call can end in that time. Nothing goes out after it.
        if not self.outer_start_attempted:
            self.outer_start_attempted = True
            self._check_open()
            await self._outer_send({"type": "http.response.start", "status": 200, "headers": _PROTECTED_HEADERS})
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
            splitter, writer = self._sse
            writer.close()
            splitter.close()


async def _read_start(receive: Receive) -> tuple[RequestStart, bytes, bool]:
    """Return the start of the request, the body bytes after it, and whether more bytes come."""
    reader = StartReader()
    more = True
    while more:
        data, more = await _receive_body(receive)
        used, start = reader.feed(data)
        if start is not None:
            return start, data[used:], more
    return reader.finish(), b"", False


async def _store_request(
    reader: RequestReader, receive: Receive, data: bytes, *, more: bool, spool: tempfile.SpooledTemporaryFile[bytes]
) -> None:
    """Check the whole request and store its clear body."""
    held = bytearray(data)
    while more:
        data, more = await _receive_body(receive)
        held += data
        if len(held) >= _UPLOAD_LEN:
            await _store_parts(reader.feed(bytes(held)), len(held), spool)
            held.clear()
    await _store_parts(reader.feed(bytes(held)), len(held), spool)
    # The reader holds at most one chunk, of 64 KiB.
    await _store_parts(reader.finish(), 0, spool)


async def _receive_body(receive: Receive) -> tuple[bytes, bool]:
    message = await receive()
    if message["type"] != "http.request":
        # The client left. Nobody reads this refusal, and the log does not get it.
        raise _RefusedError(400, None)
    return bytes(message.get("body", b"")), bool(message.get("more_body", False))


class _ResponseCaptureError(RuntimeError):
    """The app gave no whole reply, or one that the middleware cannot protect."""


class _ResponseClosedError(OSError):
    """A task that the application started called send() after the protected response closed."""


class _RefusedError(RuntimeError):
    """The middleware refuses the request: with a plain status, or with a protected reply.

    ``reason`` is for the log. ``None``: the client left, so there is nothing to log.
    """

    def __init__(self, status: int, reason: str | None, reply: bytes | None = None) -> None:
        super().__init__(f"request refused with status {status}")
        self.status = status
        self.reason = reason
        self.reply = reply

    @property
    def close_code(self) -> int:
        """The code that closes an outer socket. With no reply, a fault of the server is the reason."""
        return OUTER_FAILED if self.reply is None else OUTER_OK


def _log_refusal(refusal: _RefusedError | RefusalError) -> None:
    """Log a refusal. The text has no ID, URL, or field of the app, but the cause of a server fault can have one."""
    reason = refusal.code if isinstance(refusal, RefusalError) else refusal.reason
    if reason is None:
        return
    fault = refusal.status >= _SERVER_FAULT_STATUS
    # Anybody can cause a plain refusal with no PSK, and so fill the log. Python does not show INFO by default.
    level = logging.ERROR if fault else logging.INFO if refusal.reply is None else logging.WARNING
    cause = refusal.__cause__ if fault else None
    _LOGGER.log(level, "refused a call with status %d: %s", refusal.status, reason, exc_info=cause)


def _scope_headers(scope: Scope) -> list[tuple[str, str]]:
    return decode_headers(scope.get("headers", []))


def _check_outer_headers(scope: Scope) -> None:
    try:
        headers = _scope_headers(scope)
        content_type = _single_header(headers, "content-type")
        content_encoding = _single_header(headers, "content-encoding")
    except (UnicodeError, ValueError) as error:
        raise _RefusedError(400, "the outer header fields are not valid") from error
    if media_type(content_type) != REQUEST_MEDIA_TYPE or (content_encoding or "identity").lower() != "identity":
        raise _RefusedError(415, "another content type, or a content coding")


def _single_header(fields: Iterable[tuple[str, str]], name: str) -> str | None:
    values = [value for field_name, value in fields if field_name == name]
    if len(values) > 1:
        raise ValueError(f"duplicate {name} header")
    return values[0] if values else None


def _inner_scope(scope: Scope, request: RequestHead | SocketHead) -> Scope:
    raw_path, _, query = request.path.partition("?")
    logical_fields = filter_request_headers((field.name, field.value) for field in request.headers)
    fields = [(field.name.encode("ascii"), field.value.encode("ascii")) for field in logical_fields]
    fields.append((b"host", request.authority.encode("ascii")))
    inner = dict(scope)
    inner.update(
        {
            "path": unquote(raw_path, errors="strict"),  # The engine lets only UTF-8 through.
            "raw_path": raw_path.encode("ascii"),
            "query_string": query.encode("ascii"),
            "headers": fields,
        }
    )
    if isinstance(request, RequestHead):
        inner.update({"method": request.method.value, "scheme": "https"})
    else:
        names = ",".join(field.value for field in logical_fields if field.name == "sec-websocket-protocol")
        subprotocols = [name for part in names.split(",") if (name := part.strip())]
        extensions: dict[str, dict[str, object]] = {"websocket.http.response": {}}
        inner.update({"scheme": "wss", "subprotocols": subprotocols, "extensions": extensions})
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
        part = spool.read(_UPLOAD_LEN) if in_memory else await run_native(spool.read, _UPLOAD_LEN)
        if part:
            return {"type": "http.request", "body": part, "more_body": True}
        delivered = True
        return {"type": "http.request", "body": b"", "more_body": False}

    return receive


async def _watch_disconnect(outer_receive: Receive, ended: asyncio.Event) -> None:
    while (await outer_receive())["type"] != "http.disconnect":
        pass
    ended.set()


async def _send_reply(
    send: Send, status: int, fields: list[tuple[bytes, bytes]], body: bytes, *, kind: str = "http.response"
) -> None:
    headers = [*fields, (b"content-length", str(len(body)).encode())]
    await send({"type": f"{kind}.start", "status": status, "headers": headers})
    await send({"type": f"{kind}.body", "body": body, "more_body": False})


__all__ = ["HPKEMiddleware", "PSKResolver", "ReplayAdmitter"]
