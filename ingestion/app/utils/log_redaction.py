"""Keep credentials that travel in URLs out of logs and errors."""

from __future__ import annotations

import logging
import re

# `key`/`token` are only treated as credentials inside a query string (`?`/`&`
# prefix): as bare words they are common in unrelated log text such as cache keys.
_QUERY_CREDENTIAL = re.compile(
    r"""(?ix)
    (
        [?&](?:key|token|access_token)
        | \bapi[_-]?key
    )
    =[^&\s"')]+
    """
)
# The password of a ``scheme://user:password@host`` URL. Neither part may hold a
# ``/``, so a port followed by a path with an ``@`` in it is left alone.
_URL_PASSWORD = re.compile(r"(?i)(\b[a-z][a-z0-9+.\-]*://[^\s:/@]*:)[^\s@/]+@")


def redact_secrets(text: str) -> str:
    """Mask credential-bearing query parameters and URL passwords in *text*.

    Providers such as FRED accept their API key only as ``?api_key=``, and
    ``requests``/``urllib3`` embed the full URL in connection errors and debug
    records, so the key would otherwise be echoed to the terminal or a log
    shipper. A database or proxy URL carries its password before the host, and a
    driver or compose error can echo that URL whole.

    Args:
        text: An error message or log line that may contain a URL.

    Returns:
        *text* with each ``api_key``/``key``/``token``/``access_token`` query
        value and each ``user:password@`` password replaced by ``***``; text
        without either is unchanged.
    """
    return _URL_PASSWORD.sub(r"\1***@", _QUERY_CREDENTIAL.sub(r"\1=***", text))


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks credentials in each record's message."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Rewrite *record* in place so its rendered message carries no key.

        Always returns ``True``: this filter redacts, it never drops records.
        A record whose ``%`` arguments do not match its format string is left
        for the logging machinery to report, as it would be without the filter.
        """
        try:
            message = record.getMessage()
        except Exception:
            return True
        redacted = redact_secrets(message)
        if redacted != message:
            record.msg = redacted
            record.args = None
        return True


def install_secret_redaction() -> None:
    """Attach :class:`SecretRedactingFilter` to every root-logger handler.

    The filter sits on handlers, not loggers, because a logger's filters are
    skipped for records propagated from child loggers such as
    ``urllib3.connectionpool``. Call it after ``logging.basicConfig`` has
    created the handlers; calling it again is harmless.
    """
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())
