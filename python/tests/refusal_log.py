"""Read what the library logs about a refusal, for the tests of the middleware."""

import logging
import re
from collections.abc import Iterable
from typing import NamedTuple


class LoggedRefusal(NamedTuple):
    """One record of the logger ``hpke_http``."""

    level: str
    # None: the outer WebSocket closed before the server read a request.
    status: int | None
    reason: str
    cause: type[BaseException] | None


def logged_refusals(records: Iterable[logging.LogRecord]) -> list[LoggedRefusal]:
    """Return the records of the library. The records of other loggers do not count."""
    found: list[LoggedRefusal] = []
    for record in records:
        if record.name.split(".")[0] == "hpke_http":
            text = record.getMessage()
            status = re.search(r"status (\d{3})", text)
            cause = record.exc_info[0] if record.exc_info else None
            found.append(LoggedRefusal(record.levelname, int(status[1]) if status else None, text, cause))
    return found
