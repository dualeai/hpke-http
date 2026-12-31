"""Run the key command the way an operator does."""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hpke_http import ProtocolError, Server, ServerKey, generate_key_pair
from hpke_http.keys import generate_root_key_pair, main, sign_key_record
from hpke_http.testing import make_local_keys
from tests.local_keys import pem_body


@pytest.fixture(autouse=True)
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _values(output: str) -> dict[str, str]:
    """Read ``name  value`` lines."""
    return {match[1]: match[2] for match in re.finditer(r"(?m)^(\S+(?: \S+)?) {2,}(.+)$", output)}


def test_operator_path_from_root_to_accepted_record(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["root", "root-2026"]) == 0
    root = _values(capsys.readouterr().out)["root"]
    assert main(["server", "7"]) == 0
    server = _values(capsys.readouterr().out)["server key"]
    command = ["sign", "--root", "root-2026.private.pem", "--server", "server-7.public.pem", "--expires", "2999-01-31"]
    assert main(command) == 0
    signed = _values(capsys.readouterr().out)
    assert (signed["key ID"], signed["server key"], signed["signed by"]) == ("7", server, root)
    assert signed["expires"].startswith("2999-01-31 00:00:00 UTC")

    if os.name == "posix":
        for name in ("root-2026.private.pem", "server-7.private.pem"):
            assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600
    record = (folder / "server-7.record.pem").read_text()
    with Server((folder / "server-7.private.pem").read_text(), record) as host:
        body = host.key_record
    assert body is not None
    key = ServerKey.from_record(body, [(folder / "root-2026.public.pem").read_text()])
    assert (key.key_id, key.use_for_s) == (7, 3600)

    # A monitor saves the body of a key GET and uses the exit code.
    (folder / "live").write_bytes(body)
    for name in ("live", "server-7.record.pem"):
        assert main(["show", name, "--roots", "root-2026.public.pem"]) == 0
        shown = _values(capsys.readouterr().out)
        assert (shown["clients"], shown["server key"]) == ("accept this record", server)
        assert shown["clients keep"] == "3600 seconds"
    assert main(["show", "server-7.record.pem"]) == 0
    assert "NOT CHECKED" in capsys.readouterr().out


KEY_BODY = "MHECAQAwFAYHKoZIzj0CAQYJKyQDAwIIAQELBFYwVAIB"
KEY_TEXT = f"-----BEGIN PRIVATE KEY-----\n{KEY_BODY}\n-----END PRIVATE KEY-----\n"


def test_key_text_in_place_of_a_path_is_never_printed(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (folder / "record.pem").write_text(make_local_keys().key_record)
    (folder / "root.pem").write_text(generate_root_key_pair().private_key)
    sign = ["sign", "--expires", "2999-01-31"]
    for command, option in (
        (["show", KEY_TEXT], "FILE"),
        (["show", "record.pem", "--roots", KEY_TEXT], "--roots"),
        ([*sign, "--root", KEY_TEXT, "--server", "x.pem"], "--root"),
        ([*sign, "--root", "root.pem", "--server", KEY_TEXT], "--server"),
    ):
        assert main(command) == 1
        captured = capsys.readouterr()
        assert f"error: {option}: cannot read this file" in captured.err
        assert KEY_BODY not in captured.out + captured.err


@pytest.mark.parametrize(
    "command",
    [
        [KEY_BODY],  # invalid choice: '...'
        ["show", "x.pem", *KEY_TEXT.split()],  # unrecognized arguments: ...
        ["show", f"--help={KEY_BODY}"],  # ignored explicit argument '...'
    ],
)
def test_argparse_never_shows_an_argument_value(
    command: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A host program can translate argparse. The rule must not depend on the English text.
    def translated(text: str) -> str:
        return text.replace("unrecognized", "unknown")

    monkeypatch.setattr(argparse, "_", translated)
    with pytest.raises(SystemExit) as stopped:
        main(command)
    assert stopped.value.code == 2
    # A caller that logs the SystemExit with its chain must not get the key either.
    assert stopped.value.__context__ is None
    assert KEY_BODY not in capsys.readouterr().err


def test_show_names_each_file_and_the_reason_of_a_refusal(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = generate_root_key_pair()
    other = generate_root_key_pair()
    pair = generate_key_pair(0)
    old = sign_key_record(root.private_key, pair.public_key, expires_at=1, use_for_s=1)
    files = {
        "root private key": root.private_key,
        "root public key": root.public_key,
        "server private key": pair.private_key,
        "server public key": pair.public_key,
        "key record": old,
    }
    prints: dict[str, str] = {}
    output = ""
    for kind, text in files.items():
        (folder / "file").write_text(text)
        assert main(["show", "file"]) == (1 if kind == "key record" else 0)
        output = capsys.readouterr().out
        assert _values(output)["file"] == f"file: {kind}"
        prints[kind] = _values(output)["root" if "root" in kind else "server key"]
        assert "PRIVATE" not in output
    assert len(set(prints.values())) == 2
    assert "EXPIRED" in output
    assert _values(output)["key ID"] == "0"

    (folder / "record").write_text(old)
    (folder / "root").write_text(root.public_key)
    (folder / "other").write_text(other.public_key)
    (folder / "both").write_text(other.public_key + root.public_key)
    for roots, code in (("root", "expired_key"), ("both", "expired_key"), ("other", "untrusted_key")):
        assert main(["show", "record", "--roots", roots]) == 1
        assert _values(capsys.readouterr().out)["clients"] == f"REFUSE this record: {code}"


def test_command_never_replaces_a_file(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (folder / "server-7.public.pem").write_text("mine")
    assert main(["server", "7"]) == 1
    assert "never replaces" in capsys.readouterr().err
    assert (folder / "server-7.public.pem").read_text() == "mine"
    assert not (folder / "server-7.private.pem").exists()


def test_command_leaves_no_half_pair(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    original = os.open

    def full_disk(path: str, *args: int) -> int:
        if path.endswith(".public.pem"):
            raise OSError(28, "No space left on device")
        return original(path, *args)

    with monkeypatch.context() as patch:
        patch.setattr("hpke_http.keys.os.open", full_disk)
        assert main(["server", "7"]) == 1
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "error: server-7.public.pem: No space left on device\n")
    assert not list(folder.iterdir())
    assert main(["server", "7"]) == 0


def test_show_with_roots_accepts_only_a_key_record(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = generate_root_key_pair()
    pair = generate_key_pair(7)
    record = sign_key_record(root.private_key, pair.public_key, expires_at=1 << 40, use_for_s=1)
    # An editor can add a byte order mark or a name with an accent.
    (folder / "roots").write_bytes(b"\xef\xbb\xbf" + "clé racine\n".encode() + root.public_key.encode())
    for content, code, form in (
        (record.encode(), 0, "PEM text, for the server"),
        (pem_body(record), 0, "raw bytes, as in a key GET"),
        (pem_body(record)[:-1], 1, None),
        (pem_body(record) + b"\n", 1, None),
        (pair.public_key.encode(), 1, None),
        (root.public_key.encode(), 1, None),
    ):
        (folder / "file").write_bytes(content)
        assert main(["show", "file", "--roots", "roots"]) == code
        assert _values(capsys.readouterr().out).get("form") == form


def test_wrong_files_stop_the_command_with_the_file_name(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = generate_root_key_pair()
    pair = generate_key_pair(7)
    body = pem_body(sign_key_record(root.private_key, pair.public_key, expires_at=1, use_for_s=1))
    (folder / "root").write_text(root.private_key)
    (folder / "server").write_text(pair.public_key)
    (folder / "text").write_text("<html>")
    (folder / "bytes").write_bytes(b"\xff")
    (folder / "large").write_bytes(bytes((1 << 20) + 1))
    (folder / "version-3").write_bytes(b"HHKD\x03" + body[5:])
    sign = ["sign", "--expires", "2999-01-01"]
    for command, message in (
        ([*sign, "--root", "server", "--server", "root"], "server: this is a server public key"),
        ([*sign, "--root", "root", "--server", "root"], "root: this is a root private key"),
        ([*sign, "--root", "missing", "--server", "server"], "--root: cannot read this file: No such file"),
        ([*sign, "--root", "bytes", "--server", "server"], "bytes: this is not a PEM file"),
        (["sign", "--expires", "2001-01-01", "--root", "root", "--server", "server"], "--expires is in the past"),
        (["show", "text"], "text: this is not a valid hpke-http key file"),
        (["show", "large"], "large: the file is too large"),
        (["show", "version-3"], "version-3: this key record has another version"),
    ):
        assert main(command) == 1
        assert message in capsys.readouterr().err
    assert {path.name for path in folder.iterdir()} == {"root", "server", "text", "bytes", "large", "version-3"}


@pytest.mark.parametrize(
    "command",
    [
        ["server", "256"],
        ["server", "-1"],
        ["server", "\u0667"],  # str.isdigit() accepts this digit
        ["server", "api"],
        ["server", ""],
        ["root", "../root"],
        ["sign", "--root", "r", "--server", "s", "--expires", "2030-1-1"],
        ["sign", "--root", "r", "--server", "s", "--expires", "2030-02-30"],
        ["sign", "--root", "r", "--server", "s", "--expires", "2030-01-01", "--use-for-s", "0"],
        ["sign", "--root", "r", "--server", "s", "--expires", "2030-01-01", "--use-for-s", "4294967296"],
        [],
    ],
)
def test_wrong_arguments_stop_before_any_file(
    folder: Path, command: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as captured:
        main(command)
    assert captured.value.code == 2
    assert capsys.readouterr().err
    assert not list(folder.iterdir())


def test_root_private_key_can_come_from_a_pipe(folder: Path) -> None:
    root = generate_root_key_pair()
    (folder / "server-7.public.pem").write_text(generate_key_pair(7).public_key)
    command = [sys.executable, "-m", "hpke_http.keys", "sign", "--root", "-", "--server", "server-7.public.pem"]
    result = subprocess.run(
        [*command, "--expires", "2999-01-01"],
        input=root.private_key.encode(),
        capture_output=True,
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, b"")
    key = ServerKey.from_record(pem_body((folder / "server-7.record.pem").read_text()), [root.public_key])
    assert key.key_id == 7


def test_sign_function_refuses_numbers_that_the_record_cannot_hold() -> None:
    root = generate_root_key_pair()
    pair = generate_key_pair(7)
    for expires_at, use_for_s in ((-1, 1), (1 << 64, 1), (1, 0), (1, 1 << 32), (True, 1)):
        with pytest.raises(ProtocolError) as captured:
            sign_key_record(root.private_key, pair.public_key, expires_at=expires_at, use_for_s=use_for_s)
        assert captured.value.code == "invalid_configuration"
