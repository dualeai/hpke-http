"""The examples of the Python guide work."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

GUIDE = Path(__file__).parents[1] / "README.md"
PYTHON_EXAMPLES = re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(), re.MULTILINE | re.DOTALL)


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
