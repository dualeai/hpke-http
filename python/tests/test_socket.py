"""The socket classes of the facade, and the asyncio core that both adapters use."""

from __future__ import annotations

import asyncio
import selectors
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import asynccontextmanager, suppress
from dataclasses import replace
from typing import Any, NamedTuple

import pytest

from hpke_http import (
    AdmittedSocket,
    Client,
    Header,
    Limits,
    OpenSocket,
    ProtocolError,
    RefusalError,
    RequestStart,
    Response,
    Server,
    ServerKey,
    SocketClose,
    SocketFaultError,
    SocketHead,
    SocketOpening,
    SocketPing,
    SocketPong,
    SocketReader,
    SocketWriter,
    StateError,
    _native,
)
from hpke_http.middleware import _native_async
from hpke_http.middleware._socket import SocketCore, SocketEndedError
from hpke_http.testing import make_local_keys

PSK = b"a 32-byte minimum test credential!"
PSK_ID = b"tenant-42"
CHAT = Header("sec-websocket-protocol", "chat")
HEAD = SocketHead("api.example.test", "/live?room=1", (Header("sec-websocket-protocol", "chat, log"),))


def _engines(limits: Limits | None = None) -> tuple[Client, Server]:
    keys = make_local_keys()
    limits = limits or Limits()
    return (
        Client(ServerKey.pinned(keys.server_public_key), PSK, PSK_ID, limits=limits),
        Server(keys.server_private_key, keys.key_record, limits=limits),
    )


def _ask(limits: Limits | None = None) -> tuple[SocketOpening, AdmittedSocket]:
    client, server = _engines(limits)
    opening, first = client.connect(HEAD)
    start = RequestStart.from_message(first)
    assert start.psk_id == PSK_ID
    return opening, server.authenticate_socket(start, PSK).admit(accepted=True)


class _Both(NamedTuple):
    client: tuple[SocketReader, SocketWriter]
    server: tuple[SocketReader, SocketWriter]
    # The first message of the server, which the client read.
    first: bytes


def _open(limits: Limits | None = None) -> _Both:
    opening, asked = _ask(limits)
    reader, writer, first = asked.accept([CHAT])
    answer = opening.read(first)
    assert isinstance(answer, OpenSocket)
    assert answer.headers == (CHAT,)
    return _Both((answer.reader, answer.writer), (reader, writer), first)


# The steps of the facade


def test_each_side_reads_what_the_other_writes() -> None:
    (client_reader, client_writer), (server_reader, server_writer), _ = _open()
    for writer, reader in ((client_writer, server_reader), (server_writer, client_reader)):
        for message in ("", "héllo", b"", b"\x00\xff", "é" * 100_000, bytes(300_000)):
            at: int | None = 0
            got = None
            while at is not None:
                sealed, at = writer.send(message, at)
                got = reader.read(sealed)
                assert (got is None) == (at is not None)
                # A control frame can go between two frames of a message.
                assert reader.read(writer.ping(b"x")) == SocketPing(b"x")
                assert reader.read(writer.pong(b"y")) == SocketPong(b"y")
            assert got == message
        assert not writer.near_limit()
        assert not reader.near_limit()
    assert server_reader.read(client_writer.end(1000, "bye")) == SocketClose(1000, "bye")
    assert client_reader.read(server_writer.end(None)) == SocketClose(None)
    with pytest.raises(ProtocolError):
        client_writer.send("late")


def test_the_server_reads_the_head() -> None:
    _, asked = _ask()
    names = [field.name for field in asked.head.headers]
    assert names == ["date", "sec-websocket-version", "sec-websocket-protocol"]
    assert replace(asked.head, headers=HEAD.headers) == HEAD


def test_a_refusal_is_a_whole_reply() -> None:
    opening, asked = _ask()
    # A bad answer keeps the object.
    with pytest.raises(ProtocolError):
        asked.accept([Header("sec-websocket-protocol", "other")])
    with pytest.raises(ProtocolError):
        asked.refuse(200)
    refusal = asked.refuse(403, [Header("x-why", "policy")], b"no")
    assert opening.read(refusal) == Response(403, (Header("x-why", "policy"),), b"no")
    for again in (asked.accept, lambda: asked.refuse(403), lambda: opening.read(refusal)):
        with pytest.raises(StateError):
            again()


def test_a_refusal_before_the_app() -> None:
    client, server = _engines()
    # A replay, and a store that fails.
    opening, first = client.connect(HEAD)
    with pytest.raises(RefusalError) as replay:
        server.authenticate_socket(RequestStart.from_message(first), PSK).admit(accepted=False)
    assert (replay.value.status, replay.value.close_code) == (409, 1000)
    assert replay.value.reply is not None
    assert opening.read(replay.value.reply) == Response(409)

    opening, first = client.connect(HEAD)
    authenticated = server.authenticate_socket(RequestStart.from_message(first), PSK)
    assert len(authenticated.replay_id) == 32
    assert authenticated.retain_until > 0
    assert opening.read(authenticated.refuse(503)) == Response(503)

    # Nothing opens, so there is no reply.
    _, first = client.connect(HEAD)
    with pytest.raises(RefusalError) as unknown:
        server.authenticate_socket(RequestStart.from_message(first), None)
    assert (unknown.value.reply, unknown.value.close_code) == (None, 4422)
    with pytest.raises(RefusalError) as malformed:
        RequestStart.from_message(b"x")
    assert (malformed.value.reply, malformed.value.close_code) == (None, 4400)


def test_a_bad_message_names_the_close_code() -> None:
    (_, writer), (reader, _), _ = _open()
    sealed, _ = writer.send("text")
    with pytest.raises(SocketFaultError) as captured:
        reader.read(sealed[:-1] + bytes([sealed[-1] ^ 1]))
    assert captured.value.close_code == 1002
    with pytest.raises(ProtocolError):
        reader.read(sealed)


# The engine refuses the first code. The others are no 16-bit number.
@pytest.mark.parametrize("code", [1005, 70_000, -1, True])
def test_a_close_code_that_no_side_can_send(code: int) -> None:
    (_, writer), (reader, _), _ = _open()
    with pytest.raises(ProtocolError) as captured:
        writer.end(code)
    assert captured.value.code == "invalid_configuration"
    assert reader.read(writer.end(4999)) == SocketClose(4999)


# The core


class _Pipe:
    """One side of a WebSocket in memory. Each direction holds a few messages, as a real connection does."""

    def __init__(self) -> None:
        self.messages: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=4)
        self.peer: _Pipe = self
        self.ended = asyncio.Event()
        # The close code that this side saw or sent.
        self.code: int | None = None
        self.sent = 0

    async def receive(self) -> bytes | None:
        if self.messages.empty() and self.ended.is_set():
            return None
        get = asyncio.ensure_future(self.messages.get())
        end = asyncio.ensure_future(self.ended.wait())
        try:
            await asyncio.wait((get, end), return_when=asyncio.FIRST_COMPLETED)
            return get.result() if get.done() else None
        finally:
            get.cancel()
            end.cancel()

    async def send(self, message: bytes) -> None:
        if self.ended.is_set():
            raise ConnectionResetError
        await self.peer.messages.put(message)
        self.sent += 1

    async def close(self, code: int) -> None:
        for pipe in (self, self.peer):
            if not pipe.ended.is_set():
                pipe.code = code
                pipe.ended.set()


def _pipes() -> tuple[_Pipe, _Pipe]:
    client, server = _Pipe(), _Pipe()
    client.peer, server.peer = server, client
    return client, server


class _Sides(NamedTuple):
    client: SocketCore
    server: SocketCore
    client_pipe: _Pipe
    server_pipe: _Pipe
    running: list[asyncio.Task[None]]


@asynccontextmanager
async def _connected(limits: Limits | None = None, *, guard_s: float = 20) -> AsyncGenerator[_Sides]:
    """Run a client and a server. Their run() must end in the block, or this cancels it."""
    both, (client_pipe, server_pipe) = _open(limits), _pipes()
    client = SocketCore(client_pipe, *both.client)
    server = SocketCore(server_pipe, *both.server, first=both.first)
    running = [asyncio.create_task(server.run())]
    try:
        async with asyncio.timeout(guard_s):
            assert await client_pipe.receive() == both.first
            running.append(asyncio.create_task(client.run()))
            yield _Sides(client, server, client_pipe, server_pipe, running)
    finally:
        for task in running:
            task.cancel()
        await asyncio.wait(running)


class _Alone(NamedTuple):
    """A core whose peer is the test."""

    core: SocketCore
    pipe: _Pipe
    reader: SocketReader
    writer: SocketWriter
    running: asyncio.Task[None]


@asynccontextmanager
async def _alone(*, server: bool, limits: Limits | None = None, guard_s: float = 20) -> AsyncGenerator[_Alone]:
    both, (near, far) = _open(limits), _pipes()
    mine, other = (both.server, both.client) if server else (both.client, both.server)
    core = SocketCore(near, *mine, first=both.first if server else None)
    running = asyncio.create_task(core.run())
    try:
        async with asyncio.timeout(guard_s):
            if server:
                assert await far.receive() == both.first
            yield _Alone(core, far, *other, running)
    finally:
        running.cancel()
        await asyncio.wait((running,))


class _Clock(selectors.DefaultSelector):
    """A clock that goes to the next timer when no task can run.

    It is right only for code that has no thread and no real connection: it would not wait for them.
    """

    now = 0.0

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        events = super().select(0)
        if not events:
            assert timeout is not None, "all tasks wait, and no timer runs"
            self.now += max(timeout, 0)
        return events


class _VirtualLoop(asyncio.SelectorEventLoop):
    """A loop on this clock. It starts at 0 seconds."""

    def __init__(self) -> None:
        self._virtual = _Clock()
        super().__init__(self._virtual)

    def time(self) -> float:
        return self._virtual.now


def _in_virtual_time(case: Coroutine[Any, Any, None]) -> None:
    """Run ``case`` with the real time limits of the core, up to an hour, but do not wait for them.

    So a test can compare a limit with the number in PROTOCOL.md, and a slow computer does not change the result.
    """
    with asyncio.Runner(loop_factory=_VirtualLoop) as runner:
        runner.run(case)


@asynccontextmanager
async def _unread(*, server: bool) -> AsyncGenerator[tuple[_Alone, asyncio.Task[SocketClose]]]:
    """A core whose peer sends each second, but does not read. A Close of the core must wait behind its messages.

    The second value is the app of the core. It receives until the end, which must come in the block.
    """
    async with _alone(server=server, limits=Limits(max_body_len=1000), guard_s=2 * 3600) as alone:
        for _ in range(10):
            await alone.core.send("waits")
        await _until(alone.pipe.messages.full)

        async def talk() -> None:
            with suppress(ConnectionResetError):
                while True:
                    await alone.pipe.send(alone.writer.send("x")[0])
                    await asyncio.sleep(1)

        async def app() -> SocketClose:
            while not isinstance(message := await alone.core.receive(), SocketClose):
                assert message == "x"
            return message

        async with asyncio.TaskGroup() as group:
            talking = group.create_task(talk())
            yield alone, group.create_task(app())
            talking.cancel()


async def _is_cut(alone: _Alone, app: asyncio.Task[SocketClose]) -> None:
    """Wait for the end of a socket whose Close could not go out, and check what each side sees."""
    await alone.running
    assert alone.pipe.code == 4408
    assert await app == SocketClose(1006)
    with pytest.raises(SocketEndedError):
        await alone.core.send("late")


async def _until(condition: Callable[[], bool]) -> None:
    while not condition():  # noqa: ASYNC110  # The state has no event.
        await asyncio.sleep(0.001)


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Give short times to the core."""
    monkeypatch.setattr(_native, "SOCKET_CLOSE_SECS", 0.05)
    monkeypatch.setattr(_native, "SOCKET_PING_SECS", 0.05)
    return monkeypatch


@pytest.mark.parametrize("server_closes", [True, False])
async def test_messages_and_a_normal_close(*, server_closes: bool) -> None:
    async with _connected() as (client, server, client_pipe, server_pipe, running):
        for sender, receiver in ((client, server), (server, client)):
            for message in ("one", b"two", "é" * 200_000):
                await sender.send(message)
                assert await receiver.receive() == message
        first, second = (server, client) if server_closes else (client, server)
        await first.send("last")
        first.close(3000, "done")
        assert await second.receive() == "last"
        assert await second.receive() == SocketClose(3000, "done")
        # The end stays the end.
        assert await second.receive() == SocketClose(3000, "done")
        assert await first.receive() == SocketClose(3000)
        await asyncio.gather(*running)
        assert (client_pipe.code, server_pipe.code) == (1000, 1000)
        # The core leaves no task of its own.
        assert asyncio.all_tasks() == {asyncio.current_task()}
        for core in (client, server):
            with pytest.raises(SocketEndedError):
                await core.send("late")


async def test_a_close_with_no_code_gives_1005() -> None:
    async with _connected() as (client, server, *_):
        client.close(None)
        assert await server.receive() == SocketClose(1005)
        assert await client.receive() == SocketClose(1005)


@pytest.mark.parametrize(("code", "reason"), [(1005, ""), (1000, "é" * 62)])
async def test_a_bad_close_is_an_error_of_the_call(code: int, reason: str) -> None:
    async with _connected() as (client, server, *_):
        with pytest.raises(ProtocolError) as captured:
            client.close(code, reason)
        assert captured.value.code == "invalid_configuration"
        await client.send("still open")
        client.close(1000, "é" * 61)
        assert await server.receive() == "still open"
        assert await server.receive() == SocketClose(1000, "é" * 61)


async def test_a_text_with_no_utf_8_form_is_an_error_of_the_call() -> None:
    async with _connected() as (client, server, *_):
        with pytest.raises(UnicodeEncodeError):
            await client.send("a\ud800")
        await client.send("still open")
        assert await server.receive() == "still open"


async def test_two_sides_that_both_send_much_do_not_block() -> None:
    count, message = 40, bytes(100_000)

    async def send(core: SocketCore) -> None:
        for _ in range(count):
            await core.send(message)

    async def receive(core: SocketCore) -> None:
        for _ in range(count):
            assert await core.receive() == message

    async with _connected() as (client, server, *_):
        await asyncio.gather(send(client), send(server), receive(client), receive(server))


async def test_an_app_that_does_not_receive_stops_the_sender() -> None:
    message = bytes(200_000)
    async with _connected() as (client, server, *_):
        sent = 0
        with suppress(TimeoutError):
            async with asyncio.timeout(1):
                while True:
                    await client.send(message)
                    sent += 1
        # Two queues of about 1 MiB, and the pipe between them.
        assert 5 <= sent <= 16
        # A cancelled send sent nothing of its message, and the others are whole.
        client.close(1000)
        for _ in range(sent):
            assert await server.receive() == message
        assert await server.receive() == SocketClose(1000)


async def test_a_cancelled_receive_loses_no_message() -> None:
    count, got, cancelled = 200, list[object](), 0

    async def send(core: SocketCore) -> None:
        for number in range(count):
            await core.send(str(number))
            await asyncio.sleep(0)

    async with _connected() as (client, server, *_):
        sending = asyncio.create_task(send(client))
        while len(got) < count:
            try:
                async with asyncio.timeout(0):
                    got.append(await server.receive())
            except TimeoutError:
                cancelled += 1
        await sending
    assert got == [str(number) for number in range(count)]
    assert cancelled > 0


async def test_a_control_frame_goes_between_the_frames_of_a_message() -> None:
    async with _alone(server=True) as (core, pipe, reader, writer, _):
        await core.send(bytes(600_000))
        # The pipe is full now, and the message is not sent to its end.
        await _until(pipe.messages.full)
        await pipe.send(writer.ping(b"now"))
        got: list[object] = []
        while not got or got[-1] != bytes(600_000):
            message = await pipe.receive()
            assert message is not None
            if (event := reader.read(message)) is not None:
                got.append(event)
        assert got == [SocketPong(b"now"), bytes(600_000)]


@pytest.mark.parametrize("server", [True, False])
async def test_a_bad_message_gives_1002_and_4400(*, server: bool) -> None:
    async with _alone(server=server) as (core, pipe, reader, writer, running):
        await pipe.send(writer.send("good")[0])
        assert await core.receive() == "good"
        await pipe.send(b"")  # An outer text message arrives as this.
        message = await pipe.receive()
        assert message is not None
        assert reader.read(message) == SocketClose(1002)
        await running
        assert pipe.code == 4400
        assert await core.receive() == SocketClose(1006)


async def test_a_message_after_the_close_gives_4400() -> None:
    async with _alone(server=False) as (core, pipe, reader, writer, running):
        await pipe.send(writer.end(1000))
        await pipe.send(b"more")
        message = await pipe.receive()
        assert message is not None
        assert reader.read(message) == SocketClose(1000)
        await running
        assert pipe.code == 4400
        assert await core.receive() == SocketClose(1000)


async def test_a_message_that_is_too_long_gives_1009() -> None:
    async with _connected(Limits(max_body_len=100_000)) as (client, server, client_pipe, _, running):
        await client.send("before")
        await client.send(bytes(100_001))
        assert await client.receive() == SocketClose(1009)
        assert await server.receive() == "before"
        assert await server.receive() == SocketClose(1009)
        await asyncio.gather(*running)
        assert client_pipe.code == 1000


@pytest.mark.parametrize("server", [True, False])
async def test_a_lost_connection_is_a_cut(*, server: bool) -> None:
    async with _alone(server=server) as (core, pipe, _, _, running):
        waiting = asyncio.create_task(core.receive())
        await asyncio.sleep(0)
        await pipe.close(4999)  # The app never sees this code.
        assert await waiting == SocketClose(1006)
        await running
        with pytest.raises(SocketEndedError):
            await core.send("late")


async def test_a_peer_that_does_not_close(quick: pytest.MonkeyPatch) -> None:
    del quick
    async with _alone(server=True) as (core, pipe, reader, _, running):
        core.close(1000)
        message = await pipe.receive()
        assert message is not None
        assert reader.read(message) == SocketClose(1000)
        await running
        assert pipe.code == 4408
        assert await core.receive() == SocketClose(1006)


@pytest.mark.parametrize("server", [True, False])
def test_a_peer_has_80_seconds_to_take_each_message_before_the_close_of_the_app(*, server: bool) -> None:
    async def case() -> None:
        async with _unread(server=server) as (alone, app):
            loop = asyncio.get_running_loop()
            start = loop.time()
            alone.core.close(1000)
            await asyncio.sleep(5)
            await alone.pipe.receive()
            await asyncio.sleep(2)
            alone.core.close(1000)  # A second close() gives no more time.
            await _is_cut(alone, app)
            assert 85 <= loop.time() - start < 85.1

    _in_virtual_time(case())


@pytest.mark.parametrize("server", [True, False])
def test_a_message_that_is_too_long_ends_the_socket_in_10_seconds(*, server: bool) -> None:
    async def case() -> None:
        async with _unread(server=server) as (alone, app):
            loop = asyncio.get_running_loop()
            start = loop.time()
            await alone.pipe.send(alone.writer.send(bytes(1001))[0])
            await asyncio.sleep(5)
            await alone.pipe.receive()  # This gives no more time.
            await _is_cut(alone, app)
            assert 10 <= loop.time() - start < 10.1

    _in_virtual_time(case())


def test_the_end_of_the_hour_replaces_the_80_seconds() -> None:
    async def case() -> None:
        async with _unread(server=True) as (alone, app):
            await asyncio.sleep(3540)
            alone.core.close(1000)
            await _is_cut(alone, app)
            assert 3580 <= asyncio.get_running_loop().time() < 3580.1

    _in_virtual_time(case())


def test_a_second_reason_to_end_gives_no_more_time() -> None:
    async def case() -> None:
        async with _unread(server=True) as (alone, app):
            # The end began at 3570 seconds.
            await asyncio.sleep(3575)
            await alone.pipe.send(alone.writer.send(bytes(1001))[0])
            await _is_cut(alone, app)
            assert 3580 <= asyncio.get_running_loop().time() < 3580.1

    _in_virtual_time(case())


def test_a_socket_is_closed_in_its_hour_also_if_each_wait_is_long(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_end(code: int) -> None:
        del code
        await asyncio.Event().wait()

    async def case() -> None:
        async with _unread(server=True) as (alone, app):
            monkeypatch.setattr(alone.pipe.peer, "close", no_end)
            # The peer reads just before the 10 seconds of the Close end. Then it sends no Close.
            await asyncio.sleep(3579.5)
            got: list[object] = []
            while SocketClose(1001) not in got:
                message = await alone.pipe.receive()
                assert message is not None
                got.append(alone.reader.read(message))
            await alone.running
            assert await app == SocketClose(1006)
            assert 3599 < asyncio.get_running_loop().time() < 3600

    _in_virtual_time(case())


def test_a_close_waits_for_a_peer_whose_app_is_slow() -> None:
    async def case() -> None:
        async with _connected(guard_s=2 * 3600) as (client, server, *_):

            async def app() -> list[object]:
                got: list[object] = []
                while not got or not isinstance(got[-1], SocketClose):
                    await asyncio.sleep(15)
                    got.append(await server.receive())
                return got

            listening = asyncio.create_task(app())
            for number in range(24):
                await client.send(bytes([number]) * 100_000)
            client.close(1000)
            assert await listening == [*(bytes([number]) * 100_000 for number in range(24)), SocketClose(1000)]

    _in_virtual_time(case())


@pytest.mark.parametrize("server", [True, False])
async def test_pings_do_not_hold_back_the_messages_and_the_close(*, server: bool) -> None:
    async with _alone(server=server) as (core, pipe, reader, writer, _):
        for number in range(10):
            await core.send(str(number))
        core.close(1000)
        got: list[object] = []
        # A new ping comes for each message that goes out.
        while len(got) < 100 and SocketClose(1000) not in got:
            await pipe.send(writer.ping(b"p"))
            message = await pipe.receive()
            assert message is not None
            got.append(reader.read(message))
        assert [event for event in got if event != SocketPong(b"p")] == [*map(str, range(10)), SocketClose(1000)]
        assert SocketPong(b"p") in got


@pytest.mark.parametrize("server", [True, False])
async def test_the_last_ping_gets_its_pong_during_a_long_message(*, server: bool) -> None:
    async with _alone(server=server) as (core, pipe, reader, writer, _):
        await core.send(bytes(1_000_000))
        got: list[object] = []
        for number in range(8):
            await pipe.send(writer.ping(str(number).encode()))
            message = await pipe.receive()
            assert message is not None
            got.append(reader.read(message))
        while bytes(1_000_000) not in got:
            message = await pipe.receive()
            assert message is not None
            got.append(reader.read(message))
        assert SocketPong(b"7") in got


@pytest.mark.parametrize("server", [True, False])
def test_the_pings_of_this_side_do_not_hold_back_the_messages_and_the_close(*, server: bool) -> None:
    async def case() -> None:
        async with _alone(server=server, guard_s=2 * 3600) as (core, pipe, reader, writer, _):
            for number in range(12):
                await core.send(str(number))
            core.close(1000)
            got: list[object] = []
            # Each place that gets free after 25 quiet seconds could go to a new ping.
            while len(got) < 100 and SocketClose(1000) not in got:
                await asyncio.sleep(25)
                message = await pipe.receive()
                assert message is not None
                got.append(reader.read(message))
                # The core does not wait for a peer that reads the Close so late.
                with suppress(ConnectionResetError):
                    await pipe.send(writer.send("alive")[0])
            assert [event for event in got if event != SocketPing(b"")] == [*map(str, range(12)), SocketClose(1000)]
            assert SocketPing(b"") in got

    _in_virtual_time(case())


async def test_a_client_closes_if_the_server_leaves_the_outer_socket_open(quick: pytest.MonkeyPatch) -> None:
    del quick
    async with _alone(server=False) as (core, pipe, _, writer, running):
        await pipe.send(writer.end(1000))
        await running
        assert pipe.code == 1000
        assert await core.receive() == SocketClose(1000)


async def test_a_silent_peer_gets_three_pings(quick: pytest.MonkeyPatch) -> None:
    del quick
    async with _alone(server=False) as (core, pipe, reader, _, running):
        await running
        events = [reader.read(pipe.messages.get_nowait() or b"") for _ in range(pipe.messages.qsize())]
        assert events == [SocketPing(b"")] * 3
        assert pipe.code == 4408
        assert await core.receive() == SocketClose(1006)


async def test_a_peer_that_answers_keeps_the_socket(quick: pytest.MonkeyPatch) -> None:
    quick.setattr(_native, "SOCKET_PINGS", 2)
    async with _connected() as (client, server, client_pipe, _, _):
        await _until(lambda: client_pipe.sent >= 8)
        await client.send("still here")
        assert await server.receive() == "still here"


async def test_a_slow_app_is_no_silence_of_the_peer(quick: pytest.MonkeyPatch) -> None:
    del quick
    async with _alone(server=True) as (core, pipe, _, writer, running):
        message = bytes(60_000)
        with suppress(TimeoutError):
            async with asyncio.timeout(1):
                while True:
                    # Each ping of the core stays in the pipe, which holds only a few messages.
                    await pipe.send(writer.send(message)[0])
        assert not running.done()
        assert await core.receive() == message


def test_the_server_ends_a_socket_that_is_old() -> None:
    async def case() -> None:
        async with _connected(guard_s=2 * 3600) as (client, server, client_pipe, _, running):
            assert await client.receive() == SocketClose(1001)
            assert await server.receive() == SocketClose(1001)
            await asyncio.gather(*running)
            assert client_pipe.code == 1000
            # Not much before the hour. The pings kept the quiet socket open.
            assert 3570 <= asyncio.get_running_loop().time() < 3570.1

    _in_virtual_time(case())


async def test_the_server_ends_a_socket_whose_key_is_near_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def near(_: SocketReader) -> bool:
        return True

    async with _connected() as (client, server, *_):
        await client.send("one")
        assert await server.receive() == "one"
        monkeypatch.setattr(SocketReader, "near_limit", near)
        await client.send("two")
        assert await server.receive() == "two"
        assert await client.receive() == SocketClose(1001)


async def test_a_cancel_of_run_ends_the_socket() -> None:
    async with _alone(server=True) as (core, _, _, _, running):
        waiting = asyncio.create_task(core.receive())
        await asyncio.sleep(0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert await waiting == SocketClose(1006)


async def test_a_fault_of_the_library_is_not_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        raise RuntimeError("injected fault")

    async with _alone(server=True) as (core, pipe, _, writer, running):
        monkeypatch.setattr(SocketReader, "read", fail)
        await pipe.send(writer.send("one")[0])
        with pytest.raises(RuntimeError, match="injected fault"):
            await running
        assert pipe.code == 1011
        assert await core.receive() == SocketClose(1006)


async def test_small_messages_let_other_tasks_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_async, "_TURN_LEN", 10_000)
    turns = 0

    async def count() -> None:
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    async with _connected() as (client, server, *_):
        counter = asyncio.create_task(count())
        for _ in range(500):
            await client.send("x")
        for _ in range(500):
            assert await server.receive() == "x"
        counter.cancel()
    assert turns > 20
