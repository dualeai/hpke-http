"""Make root and server keys, sign server keys, and check key files.

    python -m hpke_http.keys root NAME       make a root key pair (offline computer)
    python -m hpke_http.keys server KEY_ID   make a server key pair (at the secret store)
    python -m hpke_http.keys sign ...        sign a server key (offline computer)
    python -m hpke_http.keys show FILE       say what a file is, and check a key record

The command needs no network and never replaces a file. All dates are UTC.
It writes new files to the current folder: NAME.private.pem and NAME.public.pem
for a key pair. A server key with the ID 7 has the name server-7, and its signed
key is server-7.record.pem. "show" ends with code 1 if the key record expired or
if clients refuse it.
Give each key file as a path. One of them can be '-', to read a pipe.
A root private key must never be on a server or in a client.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn, cast

from hpke_http import _native
from hpke_http.protocol import (
    KeyPair,
    ProtocolError,
    ServerKey,
    _call,  # pyright: ignore[reportPrivateUsage]
    generate_key_pair,
)

_MAX_USE_FOR_S = (1 << 32) - 1
_MAX_UNIX_S = (1 << 64) - 1
_DAY_S = 86_400
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_MAX_KEY_ID = 255
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# The largest file is a key record as PEM text, with 9 KB. This leaves room for a list of roots.
_MAX_FILE = 1 << 20


def generate_root_key_pair() -> KeyPair:
    """Generate a root key pair as standard PKCS#8 and SPKI text.

    Raises:
        ProtocolError: ``entropy_unavailable`` if the platform cannot provide
            secure entropy, or ``crypto_failure`` if the crypto library fails.
    """
    private_key, public_key = _call(_native.native_generate_root_key_pair)
    return KeyPair(private_key=private_key, public_key=public_key)


def sign_key_record(root_private_key: str, server_public_key: str, *, expires_at: int, use_for_s: int) -> str:
    """Sign one server public key file and return its key record as PEM text.

    Clients refuse the key from the Unix second ``expires_at``. They keep it
    for ``use_for_s`` seconds before the next key GET. This function does not
    read the clock, so it also signs a date in the past.

    Raises:
        ProtocolError: ``invalid_configuration`` for a wrong key file, for
            ``expires_at`` outside 0 to 2**64 - 1, or for ``use_for_s``
            outside 1 to 2**32 - 1. ``crypto_failure`` if the crypto library
            cannot sign.
    """
    for value, maximum in ((expires_at, _MAX_UNIX_S), (use_for_s, _MAX_USE_FOR_S)):
        if type(value) is not int or not 0 <= value <= maximum:
            raise ProtocolError("invalid_configuration", "expires_at or use_for_s is outside the supported range")
    return _call(_native.native_sign_key_record, root_private_key, server_public_key, expires_at, use_for_s)


class _Stop(Exception):  # noqa: N818 - this ends the command with a message, it is not an error class of the API
    """A message for the operator."""


@dataclass(frozen=True, slots=True)
class _KeyFile:
    kind: str
    fingerprint: bytes
    key_id: int | None
    expires_at: int | None
    use_for_s: int | None
    record: bytes | None


def _describe(data: bytes, path: str) -> _KeyFile:
    try:
        return _KeyFile(*_call(_native.native_describe_key_file, data))
    except ProtocolError as error:
        if error.code == "unsupported_key_record":
            raise _Stop(
                f"{path}: this key record has another version or key type. "
                "This command reads version 4 with MLKEM1024-P384"
            ) from None
        raise _Stop(f"{path}: this is not a valid hpke-http key file") from None


def _read(path: str, option: str) -> bytes:
    try:
        if path == "-":
            data = sys.stdin.buffer.read(_MAX_FILE + 1)
        else:
            with Path(path).open("rb") as source:
                data = source.read(_MAX_FILE + 1)
    except OSError as error:
        # The value can be key text, so name the option and not the value.
        raise _Stop(f"{option}: cannot read this file: {error.strerror}") from None
    if len(data) > _MAX_FILE:
        raise _Stop(f"{path}: the file is too large for a key file")
    return data


def _read_text(path: str, option: str) -> str:
    try:
        return _read(path, option).decode()
    except UnicodeDecodeError:
        raise _Stop(f"{path}: this is not a PEM file") from None


def _read_kind(path: str, option: str, kind: str) -> str:
    text = _read_text(path, option)
    found = _describe(text.encode(), path).kind
    if found != kind:
        raise _Stop(f"{path}: this is a {found}. This command needs a {kind}")
    return text


def _write(files: list[tuple[str, str, int]]) -> None:
    """Make all the files or none, and never replace a file."""
    for path, _, _ in files:
        if os.path.lexists(path):
            raise _Stop(f"{path} exists. This command never replaces a file. Use a new name, or move the old file")
    made: list[str] = []
    path = ""
    try:
        for path, content, mode in files:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            made.append(path)
            with os.fdopen(descriptor, "w", encoding="ascii") as output:
                output.write(content)
    except OSError as error:
        for done in made:
            Path(done).unlink()
        raise _Stop(f"{path}: {error.strerror}") from None
    for path in made:
        print(f"wrote {path}")


def _date_text(unix_s: int) -> str:
    try:
        return datetime.fromtimestamp(unix_s, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OverflowError, OSError, ValueError):
        return f"Unix second {unix_s}"


def _end_text(unix_s: int) -> str:
    left = unix_s - int(time.time())
    return f"{_date_text(unix_s)} ({f'{left // _DAY_S} days from now' if left > 0 else 'EXPIRED'})"


def _write_pair(name: str, pair: KeyPair, label: str) -> None:
    _write([(f"{name}.private.pem", pair.private_key, 0o600), (f"{name}.public.pem", pair.public_key, 0o644)])
    fingerprint = _describe(pair.public_key.encode(), name).fingerprint
    print(f"{label:<14}sha256:{fingerprint.hex()}")


def _root(args: argparse.Namespace) -> int:
    _write_pair(args.name, generate_root_key_pair(), "root")
    return 0


def _server(args: argparse.Namespace) -> int:
    _write_pair(f"server-{args.key_id}", generate_key_pair(args.key_id), "server key")
    return 0


def _sign(args: argparse.Namespace) -> int:
    now = int(time.time())
    if args.expires <= now:
        raise _Stop(f"--expires is in the past. This computer says that it is {_date_text(now)}")
    root = _read_kind(args.root, "--root", "root private key")
    server = _read_kind(args.server, "--server", "server public key")
    record = sign_key_record(root, server, expires_at=args.expires, use_for_s=args.use_for_s)
    signed = _describe(record.encode(), args.server)
    _write([(f"server-{signed.key_id}.record.pem", record, 0o644)])
    print(f"key ID        {signed.key_id}")
    print(f"server key    sha256:{signed.fingerprint.hex()}")
    print(f"signed by     sha256:{_describe(root.encode(), args.root).fingerprint.hex()}")
    print(f"expires       {_end_text(args.expires)}")
    return 0


def _show(args: argparse.Namespace) -> int:
    """Return 0 if clients accept the key record or, without ``--roots``, if it did not expire.

    A monitor can use this exit code. It does not check the form: clients
    refuse PEM text as the body of a key GET.
    """
    data = _read(args.file, "FILE")
    file = _describe(data, args.file)
    print(f"file          {args.file}: {file.kind}")
    if file.key_id is not None:
        print(f"key ID        {file.key_id}")
    print(f"{'root' if 'root' in file.kind else 'server key':<14}sha256:{file.fingerprint.hex()}")
    if file.record is None or file.expires_at is None:
        if args.roots is not None:
            raise _Stop(f"{args.file}: this is a {file.kind}. --roots checks a key record")
        return 0
    print(f"form          {'raw bytes, as in a key GET' if data == file.record else 'PEM text, for the server'}")
    print(f"expires       {_end_text(file.expires_at)}")
    print(f"clients keep  {file.use_for_s} seconds")
    if args.roots is None:
        print("signature     NOT CHECKED. Add --roots FILE")
        return 0 if time.time() < file.expires_at else 1
    roots = _read_text(args.roots, "--roots")
    try:
        ServerKey.from_record(file.record, [roots])
    except ProtocolError as error:
        if error.code == "invalid_configuration":
            raise _Stop(f"{args.roots}: this is not a list of root public keys") from None
        print(f"clients       REFUSE this record: {error.code}")
        return 1
    print("clients       accept this record")
    return 0


def _name_argument(value: str) -> str:
    if not _NAME.fullmatch(value):
        raise argparse.ArgumentTypeError(
            "use 1 to 64 letters, digits, dots, underscores or hyphens, with a letter or digit first"
        )
    return value


def _key_id_argument(value: str) -> int:
    if not value.isascii() or not value.isdigit() or int(value) > _MAX_KEY_ID:
        raise argparse.ArgumentTypeError(f"use a number from 0 to {_MAX_KEY_ID}")
    return int(value)


def _date_argument(value: str) -> int:
    try:
        if not _DATE.fullmatch(value):
            raise ValueError
        return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())
    except ValueError:
        raise argparse.ArgumentTypeError("write the date as YYYY-MM-DD, for example 2030-01-31 (UTC)") from None


def _seconds_argument(value: str) -> int:
    if not value.isascii() or not value.isdigit() or not 1 <= int(value) <= _MAX_USE_FOR_S:
        raise argparse.ArgumentTypeError(f"use a number of seconds from 1 to {_MAX_USE_FOR_S}")
    return int(value)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse shows an argument value in quotes. The value can be key text, so show the message only up to the
        # first quote. Thus the messages of this file must have no quotes.
        super().error(re.split(r"['\"]", message)[0])


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m hpke_http.keys",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    actions = parser.add_subparsers(required=True)
    root = actions.add_parser("root", allow_abbrev=False)
    root.add_argument("name", type=_name_argument, metavar="NAME", help="name for the two new files")
    root.set_defaults(run=_root)
    server = actions.add_parser("server", allow_abbrev=False)
    server.add_argument(
        "key_id", type=_key_id_argument, metavar="KEY_ID", help=f"public ID of the key, from 0 to {_MAX_KEY_ID}"
    )
    server.set_defaults(run=_server)
    sign = actions.add_parser("sign", allow_abbrev=False)
    sign.add_argument("--root", required=True, metavar="FILE", help="root private key; '-' reads it from a pipe")
    sign.add_argument("--server", required=True, metavar="FILE", help="server public key")
    sign.add_argument(
        "--expires",
        required=True,
        type=_date_argument,
        metavar="YYYY-MM-DD",
        help="clients refuse the key from 00:00:00 UTC of this day",
    )
    sign.add_argument(
        "--use-for-s",
        type=_seconds_argument,
        default=3600,
        metavar="SECONDS",
        help="how long a client keeps the key before the next GET (default 3600)",
    )
    sign.set_defaults(run=_sign)
    show = actions.add_parser("show", allow_abbrev=False)
    show.add_argument("file", metavar="FILE", help="any key file, or the saved body of a key GET; '-' reads a pipe")
    show.add_argument("--roots", metavar="FILE", help="one file with all root public keys of the clients")
    show.set_defaults(run=_show)
    return parser


def main(arguments: list[str] | None = None) -> int:
    """Run the command. Return 0, or 1 for an error. Wrong arguments raise ``SystemExit`` with code 2."""
    parser = _parser()
    try:
        args, unknown = parser.parse_known_args(arguments)
        if unknown:
            # argparse lists them with no quotes, also in a translated message. One can be key text.
            parser.error("unrecognized arguments")
    except SystemExit as stopped:
        # The context is the argparse error, and it holds the argument value.
        stopped.__context__ = None
        raise
    run = cast("Callable[[argparse.Namespace], int]", args.run)
    try:
        return run(args)
    except _Stop as stop:
        print(f"error: {stop}", file=sys.stderr)
        return 1


__all__ = ["generate_root_key_pair", "main", "sign_key_record"]


if __name__ == "__main__":
    sys.exit(main())
