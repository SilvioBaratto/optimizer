"""Guards on yfinance's login token, exercised against a fake Yahoo.

The real ``YfData`` runs and only its HTTP session is replaced, so a library
upgrade that changes how the token is fetched or kept fails here.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from yfinance.data import YfData

import app.services.infrastructure.circuit_breaker as breaker_module
from app.services.market_data.yfinance._base import fetch_with_fault_retry
from app.services.market_data.yfinance._facade import YFinanceClient
from app.services.market_data.yfinance.infrastructure import (
    CircuitBreaker,
    install_fault_witness,
)
from app.services.market_data.yfinance.infrastructure.token_guard import TOKEN_PAUSE

DATA_URL = "https://example.invalid/data"
FIRST_PAUSE_SECONDS = 120.0
PROFILE_FIELDS = 20
# What the second way of signing in reads before it asks for its token.
CONSENT_PAGE = (
    '<html><input name="csrfToken" value="c"><input name="sessionId" value="s"></html>'
)
REPLIES_THAT_ARE_NOT_TOKENS = [
    (401, '{"finance":{"error":{"code":"Unauthorized"}}}'),
    (503, "<html>be right back</html>"),
    (503, '<html lang="en">be right back</html>'),
    (502, "Bad Gateway"),
    (200, "x" * 200),
    (200, ""),
]


class _Reply:
    def __init__(self, status: int, text: str = "") -> None:
        self.status_code = status
        self.text = text
        self.content = text.encode()
        self.url = ""


class _FakeYahoo:
    """The slice of Yahoo that the token code talks to."""

    def __init__(self) -> None:
        self.cookies = SimpleNamespace(
            jar=SimpleNamespace(_cookies={}), clear=lambda: None
        )
        self.current_crumb = "crumb-1"
        self.refusing_tokens = False
        # Token replies by host fragment: the two ways of signing in use
        # different hosts.
        self.broken_hosts: dict[str, _Reply] = {}
        self.data_status = 200
        self.token_requests = 0
        self.tokens_sent: list[str | None] = []

    def get(
        self, url: str = "", params: dict[str, Any] | None = None, **_: Any
    ) -> _Reply:
        if url == DATA_URL:
            return self._data_reply((params or {}).get("crumb"))
        if "getcrumb" in url:
            return self._token_reply(url)
        return _Reply(200, CONSENT_PAGE)

    post = get

    def _token_reply(self, url: str) -> _Reply:
        self.token_requests += 1
        if self.refusing_tokens:
            return _Reply(429, "Too Many Requests")
        for host, reply in self.broken_hosts.items():
            if host in url:
                return reply
        return _Reply(200, self.current_crumb)

    def _data_reply(self, token: str | None) -> _Reply:
        self.tokens_sent.append(token)
        return _Reply(self.data_status if token == self.current_crumb else 401)


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class _ProfileTicker:
    """A ticker whose profile is complete although its request may have failed."""

    @property
    def info(self) -> dict[str, int]:
        YfData().get(DATA_URL)
        return {f"field_{number}": number for number in range(PROFILE_FIELDS)}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(
        breaker_module, "time", SimpleNamespace(time=fake.time, sleep=fake.sleep)
    )
    return fake


@pytest.fixture
def yahoo(monkeypatch: pytest.MonkeyPatch, clock: _Clock) -> Iterator[_FakeYahoo]:
    install_fault_witness()
    data = YfData()
    fake = _FakeYahoo()
    monkeypatch.setattr(YfData, "_load_cookie_curlCffi", lambda self: False)
    monkeypatch.setattr(YfData, "_save_cookie_curlCffi", lambda self: False)
    monkeypatch.setattr(data, "_session", fake)
    monkeypatch.setattr(data, "_crumb", None)
    monkeypatch.setattr(data, "_cookie", None)
    monkeypatch.setattr(data, "_cookie_strategy", "basic")
    TOKEN_PAUSE.force_reset()
    with patch("app.services.infrastructure.retry._full_jitter", return_value=0.0):
        yield fake
    TOKEN_PAUSE.force_reset()


def _ask(times: int = 1) -> list[int]:
    return [YfData().get(DATA_URL).status_code for _ in range(times)]


def _watched_call(breaker: CircuitBreaker) -> object:
    return fetch_with_fault_retry(
        lambda: YfData().get(DATA_URL),
        1,
        cache=MagicMock(),
        circuit_breaker=breaker,
        is_valid=lambda reply: reply.status_code == 200,
    )


def _profile_client() -> YFinanceClient:
    cache = MagicMock()
    cache.get.return_value = _ProfileTicker()
    return YFinanceClient(
        cache=cache,
        rate_limiter=MagicMock(),
        circuit_breaker=MagicMock(),
        default_max_retries=2,
    )


@pytest.mark.parametrize("status", [404, 500])
def test_an_error_that_is_not_about_the_token_keeps_it(
    yahoo: _FakeYahoo, status: int
) -> None:
    yahoo.data_status = status

    assert _ask(5) == [status] * 5
    assert yahoo.token_requests == 1


def test_a_token_yahoo_rejects_is_replaced(yahoo: _FakeYahoo) -> None:
    _ask()
    yahoo.current_crumb = "crumb-2"

    assert _ask() == [200]
    assert yahoo.token_requests == 2


def test_a_refusal_is_never_sent_as_the_token(yahoo: _FakeYahoo) -> None:
    yahoo.refusing_tokens = True

    _ask(3)

    assert set(yahoo.tokens_sent) == {None}


@pytest.mark.parametrize(("status", "body"), REPLIES_THAT_ARE_NOT_TOKENS)
def test_a_reply_that_is_not_a_token_is_never_sent(
    yahoo: _FakeYahoo, status: int, body: str
) -> None:
    yahoo.broken_hosts = {"query": _Reply(status, body)}

    _ask(3)

    assert set(yahoo.tokens_sent) == {None}


@pytest.mark.parametrize(("status", "body"), REPLIES_THAT_ARE_NOT_TOKENS)
def test_no_token_is_asked_for_again_once_both_ways_have_failed(
    yahoo: _FakeYahoo, status: int, body: str
) -> None:
    yahoo.broken_hosts = {"query": _Reply(status, body)}

    _ask(20)

    assert yahoo.token_requests == 2


def test_the_second_way_of_signing_in_is_still_tried(yahoo: _FakeYahoo) -> None:
    yahoo.broken_hosts = {"query1": _Reply(200, '<html lang="en">consent</html>')}

    assert _ask() == [200]
    assert not TOKEN_PAUSE.is_active


def test_getting_no_token_at_all_pauses_the_callers_breaker(
    yahoo: _FakeYahoo,
) -> None:
    yahoo.broken_hosts = {"query": _Reply(502, "Bad Gateway")}
    breaker = CircuitBreaker()

    _watched_call(breaker)

    assert breaker.is_active


def test_a_refusal_on_the_second_way_is_discarded_and_pauses(
    yahoo: _FakeYahoo, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(YfData(), "_cookie_strategy", "csrf")
    yahoo.refusing_tokens = True

    _ask(20)

    assert yahoo.token_requests == 1
    assert set(yahoo.tokens_sent) == {None}


def test_no_token_is_asked_for_during_the_pause(yahoo: _FakeYahoo) -> None:
    yahoo.refusing_tokens = True

    _ask(20)

    assert yahoo.token_requests == 1


def test_each_further_refusal_doubles_the_pause(
    yahoo: _FakeYahoo, clock: _Clock
) -> None:
    yahoo.refusing_tokens = True
    _ask()
    clock.now += FIRST_PAUSE_SECONDS + 1
    _ask()
    clock.now += FIRST_PAUSE_SECONDS + 1
    _ask()
    assert yahoo.token_requests == 2

    clock.now += FIRST_PAUSE_SECONDS
    _ask()

    assert yahoo.token_requests == 3


def test_requests_recover_and_the_next_pause_starts_short(
    yahoo: _FakeYahoo, clock: _Clock
) -> None:
    yahoo.refusing_tokens = True
    _ask()
    yahoo.refusing_tokens = False
    clock.now += FIRST_PAUSE_SECONDS + 1

    assert _ask() == [200]
    assert TOKEN_PAUSE.attempt_count == 0


def test_a_token_already_held_is_used_while_new_ones_are_refused(
    yahoo: _FakeYahoo,
) -> None:
    _ask()
    yahoo.refusing_tokens = True

    assert _ask(3) == [200, 200, 200]


def test_a_refused_token_pauses_the_callers_breaker(yahoo: _FakeYahoo) -> None:
    yahoo.refusing_tokens = True
    breaker = CircuitBreaker()

    assert _watched_call(breaker) is None
    assert breaker.is_active


def test_a_call_made_during_the_pause_pauses_the_breaker_without_asking(
    yahoo: _FakeYahoo,
) -> None:
    yahoo.refusing_tokens = True
    _ask()
    breaker = CircuitBreaker()

    _watched_call(breaker)

    assert breaker.is_active
    assert yahoo.token_requests == 1


@pytest.mark.parametrize("status", [401, 500])
def test_a_profile_from_a_failed_request_is_not_returned(
    yahoo: _FakeYahoo, status: int
) -> None:
    yahoo.data_status = status

    assert _profile_client().fetch_info("ZZZZ") is None


@pytest.mark.parametrize("status", [200, 404])
def test_a_profile_is_returned_when_no_request_failed(
    yahoo: _FakeYahoo, status: int
) -> None:
    yahoo.data_status = status

    profile = _profile_client().fetch_info("ZZZZ")

    assert profile is not None
    assert len(profile) == PROFILE_FIELDS
