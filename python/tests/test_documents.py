"""The documents must agree with the engine and with each other."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from hpke_http import Limits, Server, _native
from hpke_http.testing import make_local_keys

ROOT = Path(__file__).parents[2]
REPOSITORY = "https://github.com/dualeai/hpke-http/blob/main/"
UNITS = {"KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
SOURCES = [
    path
    for pattern in ("*.md", "python/README.md", "typescript/README.md", "rust/*/src/**/*.rs", "typescript/src/*.ts")
    for path in ROOT.glob(pattern)
]


def _anchors(path: Path) -> set[str]:
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("source", SOURCES, ids=lambda path: str(path.relative_to(ROOT)))
def test_each_link_to_a_document_has_its_target(source: Path) -> None:
    text = source.read_text(encoding="utf-8")
    # Markdown links, and the URL links of TSDoc and rustdoc comments.
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r"\{@link (https?://[^\s|}]+)", text)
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
