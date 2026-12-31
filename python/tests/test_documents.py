"""The documents must agree with the engine and with each other."""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest
from aiohttp import web

from hpke_http import Limits, Server, _native
from hpke_http.middleware._client import DEFAULT_GET_TIMEOUT_S
from hpke_http.middleware._socket import ending_secs, silence_secs
from hpke_http.middleware.aiohttp import (
    _CLEANUP_TIMEOUT_S,  # pyright: ignore[reportPrivateUsage]
    DEFAULT_OPEN_TIMEOUT_S,
)
from hpke_http.testing import make_local_keys

ROOT = Path(__file__).parents[2]
REPOSITORY = "https://github.com/dualeai/hpke-http/blob/main/"
UNITS = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
GUIDES = ("*.md", "python/README.md", "typescript/README.md")
CODE = ("rust/*/src/**/*.rs", "typescript/src/*.ts", "python/src/**/*.py")
SOURCES = [path for pattern in GUIDES + CODE for path in ROOT.glob(pattern)]


def _anchors(path: Path) -> set[str]:
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: str(path.relative_to(ROOT)))
def test_each_link_to_a_document_has_its_target(source: Path) -> None:
    text = source.read_text(encoding="utf-8")
    # Each URL of the repository, and the Markdown links. A call after an index looks like one in Python.
    links = re.findall(re.escape(REPOSITORY) + r"[\w./#-]*[\w-]", text)
    if source.suffix != ".py":
        links += re.findall(r"\]\(([^)\s]+)\)", text)
    for link in links:
        if link.startswith("http") and not link.startswith(REPOSITORY):
            continue
        name, _, anchor = link.removeprefix(REPOSITORY).partition("#")
        target = source if not name else (ROOT if link.startswith(REPOSITORY) else source.parent) / name
        assert target.exists(), link
        assert not anchor or anchor in _anchors(target), link


PYTHON_EXAMPLES = re.findall(
    r"^```python\n(.*?)^```$", (ROOT / "python/README.md").read_text(), re.MULTILINE | re.DOTALL
)


@pytest.mark.parametrize("example", PYTHON_EXAMPLES, ids=range(len(PYTHON_EXAMPLES)))
def test_each_python_example_compiles_and_its_imports_exist(example: str) -> None:
    module = ast.parse(example)
    compile(example, "README.md", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    imports: list[ast.stmt] = [node for node in module.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(imports, []), "README.md", "exec"), {})  # noqa: S102


def test_the_local_round_trip_of_the_readme_runs() -> None:
    demo = next(example for example in PYTHON_EXAMPLES if "asyncio.run(main())" in example)
    result = subprocess.run([sys.executable, "-c", demo], capture_output=True, text=True, timeout=60, check=True)
    assert result.stdout == "201 {'message': 'hello'}\n"


def test_the_limit_table_gives_the_limits_of_the_engine() -> None:
    keys = make_local_keys()
    row = r"^\| [^|]+ \| (max_\w+) \| (\d+)(?: (\w+))? \| (\d+)(?: (\w+))? \|"
    rows = re.findall(row, (ROOT / "PROTOCOL.md").read_text(), re.MULTILINE)
    assert {row[0] for row in rows} == set(Limits.__dataclass_fields__)
    for name, default, unit, maximum, maximum_unit in rows:
        assert getattr(Limits(), name) == int(default) * UNITS.get(unit, 1)
        largest = int(maximum) * UNITS.get(maximum_unit, 1)
        Server(keys.server_private_key, keys.key_record, limits=Limits(**{name: largest})).close()
        with pytest.raises(Exception, match="configuration"):
            Server(keys.server_private_key, keys.key_record, limits=Limits(**{name: largest + 1}))


def test_each_error_code_is_in_the_table() -> None:
    """The codes of the engine and of the adapters, against the one table of the root README."""
    sources = "".join(path.read_text() for path in (ROOT / "python/src").rglob("*.py"))
    engine = set(re.findall(r'=> "(\w+)",', (ROOT / "rust/hpke-http/src/error.rs").read_text()))
    codes = engine | set(re.findall(r'TransportError\(\s*"([a-z_]+)"', sources))
    # tsc checks each code that the TypeScript code raises against this type. The engine codes come as text.
    typescript = (ROOT / "typescript/src/index.ts").read_text().split("export type HpkeErrorCode =")[1].split(";")[0]
    typed = set(re.findall(r'"([a-z_]+)"', typescript))
    script = "".join(path.read_text() for path in (ROOT / "typescript/src").glob("*.ts"))
    raised = set(re.findall(r'HpkeError\(\s*"([a-z_]+)"', script))
    # Both ways: a code that the engine deletes, or that no TypeScript code raises, leaves the type too.
    assert typed == engine | raised
    table = (ROOT / "README.md").read_text().split("## Error codes")[1].split("\n## ")[0]
    listed = set(re.findall(r"^\| ([^|]+) \|", table, re.MULTILINE)[2:])
    named = {code for cell in listed for code in re.findall(r"`([a-z_]+)`", cell)}
    assert (codes | typed) - named == set()
    assert named - (codes | typed) == set()


def test_the_typescript_media_types_are_those_of_the_engine() -> None:
    # TypeScript keeps a copy, so that createHpkeFetch works before initialize().
    fetch = (ROOT / "typescript/src/fetch.ts").read_text()
    copies = dict(re.findall(r'^(?:export )?const (\w+_MEDIA_TYPE) = "([^"]+)";', fetch, re.MULTILINE))
    assert copies == {
        "REQUEST_MEDIA_TYPE": _native.REQUEST_MEDIA_TYPE,
        "RESPONSE_MEDIA_TYPE": _native.RESPONSE_MEDIA_TYPE,
        "KEY_MEDIA_TYPE": _native.KEY_RECORD_MEDIA_TYPE,
    }


def test_each_copy_of_a_socket_value_is_that_of_the_engine() -> None:
    socket = (ROOT / "typescript/src/websocket.ts").read_text()
    assert re.findall(r'^export const SOCKET_PROTOCOL = "([^"]+)";', socket, re.MULTILINE) == [_native.SOCKET_PROTOCOL]
    size = re.findall(r"^export const MAX_CLIENT_MESSAGE = ([\d_]+);", socket, re.MULTILINE)
    assert [int(value) for value in size] == [_native.MAX_CLIENT_MESSAGE]
    guide = (ROOT / "python/README.md").read_text()
    assert re.findall(r"--ws-max-size (\d+)", guide) == [str(_native.MAX_CLIENT_MESSAGE)]


def _constant(path: str, name: str) -> int:
    values = re.findall(rf"\b{name}(?:: \w+ =| \?\?) ([\d_]+)", (ROOT / path).read_text())
    assert len(values) == 1, name
    return int(values[0])


def test_each_number_in_the_text_is_that_of_the_code() -> None:
    """The numbers that an operator, or a person who writes another implementation, uses."""
    skew = _constant("rust/hpke-http/src/lib.rs", "CLOCK_SKEW_SECS")
    late = skew + _constant("rust/hpke-http/src/lib.rs", "REQUEST_LIFETIME_SECS")
    psk = _constant("rust/hpke-http/src/hpke.rs", "MIN_PSK_LEN")
    psk_id = _constant("rust/hpke-http/src/limits.rs", "HARD_MAX_ID_LEN")
    start, end = _native.SOCKET_OPEN_SECS, _native.SOCKET_CLOSE_SECS
    ping, pings = _native.SOCKET_PING_SECS, {3: ("third", "three")}[_native.SOCKET_PINGS]
    record = _native.MAX_KEY_RECORD_LEN
    get, wait = int(DEFAULT_GET_TIMEOUT_S), int(DEFAULT_OPEN_TIMEOUT_S)
    # A default of aiohttp, not of this library: the guide relies on it to end a client that sends without end.
    rest = int(inspect.signature(web.RequestHandler).parameters["lingering_time"].default)
    assert _constant("typescript/src/fetch.ts", "getTimeoutMs") == get * 1000
    assert _constant("typescript/src/websocket.ts", "openTimeoutMs") == wait * 1000
    assert _native.SOCKET_LIFETIME_SECS == 60 * 60
    phrases = {
        "README.md": (
            f"more than {skew} seconds fast or {late} seconds slow",
            f"at least {psk} bytes of entropy",
            f"1 to {psk_id} bytes",
            f"did not come within {start} seconds",
            f"hold an outer WebSocket for {start} seconds",
            f"idle timeout of more than {ping} seconds",
            "lives at most one hour",
            f"it is {Limits().max_request_bytes >> 30} GiB by default",
        ),
        "PROTOCOL.md": (
            f"`t > now + {skew}`, or `now >= t + {late}`",
            f"until `t + {late}` plus",
            f"at or after `t + {late}`",
            f"plus {late} seconds and a clock margin",
            f"at least {psk} bytes of **entropy**",
            f"vec, 1..{psk_id} bytes",
            f"| {psk_id} bytes | {psk_id} bytes |",
            f"| {start} seconds **[own O9]** | The outer opening |",
            f"| {silence_secs()} seconds **[own O9]** | The Close of the app, and then each message",
            f"| {end} seconds **[own O9]** | A Close or a fault of the peer, a message that is too long,",
            f"middleware starts {ending_secs()} seconds before the hour: {end} for its final chunk, {end} for that",
            f"| {end} seconds **[own O9]** | The final chunk that a side sent |",
            f"| {ping} seconds **[own O9]** | The last outer message",
            f"{ping} seconds after the {pings[0]} Ping",
            f"a Ping after each {ping} s and a close after {pings[1]}",
            f"{_native.MAX_CLIENT_MESSAGE:,} bytes at the server",
            f"{_native.MAX_SERVER_MESSAGE:,} bytes at the client",
            f"The complete record is 6326..{record} bytes.",
            f"a body of at most {record} bytes",
        ),
        "python/README.md": (
            f"more than {ping} seconds: each side sends a ping after {ping} quiet seconds",
            f"| {get} seconds |",
            f"waits up to {int(_CLEANUP_TIMEOUT_S)} seconds for the cleanup",
            f"| {wait} seconds, from",
            f"aiohttp.web reads the rest for {rest} seconds after your handler returns",
        ),
        "python/src/hpke_http/middleware/_aiohttp_socket.py": (
            f"takes no message for {silence_secs()} seconds, or sends no Close for {end} seconds",
        ),
        "typescript/README.md": (f"| {get} seconds", f"| {wait} seconds, from"),
    }
    for name, sentences in phrases.items():
        text = " ".join((ROOT / name).read_text().split())
        assert [sentence for sentence in sentences if sentence not in text] == [], name


def test_each_place_of_the_lowest_python_has_the_version_of_requires_python() -> None:
    pyproject = (ROOT / "python/pyproject.toml").read_text()
    lowest = re.findall(r'^requires-python = ">=3\.(\d+)"$', pyproject, re.MULTILINE)
    assert len(lowest) == 1
    minor = lowest[0]
    classifiers = re.findall(r'"Programming Language :: Python :: 3\.(\d+)"', pyproject)
    assert min(classifiers, key=int) == minor
    assert re.findall(r'^pythonVersion = "3\.(\d+)"$', pyproject, re.MULTILINE) == [minor]
    assert re.findall(r'"abi3-py3(\d+)"', (ROOT / "Cargo.toml").read_text()) == [minor]
    for workflow in ("test.yml", "release.yml"):
        text = (ROOT / ".github/workflows" / workflow).read_text()
        assert re.findall(r'^  PYTHON_VERSION: "3\.(\d+)"$', text, re.MULTILINE) == [minor], workflow
    assert f"CPython 3.{minor}\N{EN DASH}" in (ROOT / "README.md").read_text()
    assert f"CPython 3.{minor} through" in (ROOT / "python/README.md").read_text()
