"""Stop yfinance's login token from turning one refusal into a loop.

yfinance replaces its token after any reply of 400 or more, a plain "not found"
included, and keeps the body of a refused token request as the token itself. A
full sweep therefore asks Yahoo for thousands of tokens an hour, and once Yahoo
refuses, every later request fails and asks again, which keeps the refusal in
place.

The guard wraps private ``YfData`` methods, so its tests run against the real
library and must pass before an upgrade of yfinance.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from typing import Any

from yfinance.data import YfData
from yfinance.exceptions import YFRateLimitError

from app.services.infrastructure.circuit_breaker import CircuitBreaker

from .faults import note_fault

logger = logging.getLogger(__name__)

# The statuses that say the token itself was rejected.
_TOKEN_REJECTED_STATUSES = frozenset({401, 403})
_TOKEN_FETCHERS = ("_get_crumb_basic", "_get_crumb_csrf")
# Yahoo's tokens are about a dozen characters; the room is for a longer format.
_TOKEN_MAX_LENGTH = 64
_GUARD_MARKER = "_portopt_token_guard"

# Only its back-off windows are used: 2 minutes, doubling up to 30.
TOKEN_PAUSE = CircuitBreaker(service_name="Yahoo login token")

_install_lock = threading.Lock()
_local = threading.local()

_Method = Callable[..., Any]


def install_token_guard() -> None:
    """Patch ``YfData`` once per process so a refusal cannot feed itself."""
    with _install_lock:
        if getattr(YfData, _GUARD_MARKER, False):
            return
        _wrap("_make_request", _noting_reply_status)
        _wrap("_set_cookie_strategy", _keeping_token_on_other_errors)
        _wrap("_get_cookie_and_crumb", _pausing_when_no_token_is_given)
        for name in _TOKEN_FETCHERS:
            _wrap(name, _pausing_after_a_refusal)
        setattr(YfData, _GUARD_MARKER, True)


def _wrap(name: str, guard: Callable[[_Method], _Method]) -> None:
    original: _Method = getattr(YfData, name)
    setattr(YfData, name, functools.wraps(original)(guard(original)))


def _noting_reply_status(make_request: _Method) -> _Method:
    def noting_request(
        self: YfData, url: str, request_method: _Method, *args: Any, **kwargs: Any
    ) -> Any:
        def observed(**request_args: Any) -> Any:
            response = request_method(**request_args)
            _local.reply_status = response.status_code
            return response

        _local.reply_status = None
        try:
            return make_request(self, url, observed, *args, **kwargs)
        finally:
            _local.reply_status = None

    return noting_request


def _keeping_token_on_other_errors(set_strategy: _Method) -> _Method:
    def set_strategy_if_rejected(
        self: YfData, strategy: str, have_lock: bool = False
    ) -> None:
        # Switching strategy is how the library drops its token.
        status: int | None = getattr(_local, "reply_status", None)
        if status is None or status in _TOKEN_REJECTED_STATUSES:
            set_strategy(self, strategy, have_lock=have_lock)

    return set_strategy_if_rejected


def _pausing_after_a_refusal(fetch_token: _Method) -> _Method:
    def fetch_unless_paused(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self._crumb is not None:
            return self._crumb
        if TOKEN_PAUSE.is_active:
            refusal = YFRateLimitError()
            note_fault(refusal)
            raise refusal
        try:
            token = fetch_token(self, *args, **kwargs)
        except YFRateLimitError as refusal:
            # The library stores the refusal's body as the token before it
            # checks the status.
            self._crumb = None
            _start_pause(refusal)
            raise
        if token is None or not _is_token(token):
            # The reply is stored before anything checks it. Returning nothing
            # lets the library try its other way of signing in.
            self._crumb = None
            return None
        TOKEN_PAUSE.force_reset()
        return token

    return fetch_unless_paused


def _is_token(reply: str) -> bool:
    """Tell a login token from an error reply that the library let through."""
    return (
        0 < len(reply) <= _TOKEN_MAX_LENGTH
        and not reply.startswith(("{", "<"))
        and not any(character.isspace() for character in reply)
    )


def _pausing_when_no_token_is_given(sign_in: _Method) -> _Method:
    def sign_in_or_pause(self: YfData, *args: Any, **kwargs: Any) -> Any:
        token, strategy = sign_in(self, *args, **kwargs)
        if token is None:
            # Recorded as a rate limit, though not raised, so that the client's
            # breaker pauses the workers.
            _start_pause(YFRateLimitError())
        return token, strategy

    return sign_in_or_pause


def _start_pause(refusal: YFRateLimitError) -> None:
    TOKEN_PAUSE.trigger()
    note_fault(refusal)
    logger.warning(
        "Yahoo gave no login token (%d in a row); not asking again for a while",
        TOKEN_PAUSE.attempt_count,
    )
