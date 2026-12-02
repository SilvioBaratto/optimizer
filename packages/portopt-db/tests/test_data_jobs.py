"""The data job table: the 13 commands, their job slots, validation and argv."""

from __future__ import annotations

import pytest

from portopt_db.data_jobs import (
    DATA_JOB_NAMES,
    DATA_JOBS,
    REQUEST_JOB_PREFIX,
    DataJobError,
    build_argv,
    get_job,
    request_job_type,
    slot_for,
    validate_args,
)

_CLI_ORDER = (
    "daily",
    "refetch-all",
    "universe",
    "yfinance",
    "fx",
    "fred",
    "news",
    "market-structure",
    "calendars",
    "market-summary",
    "options",
    "daily-events",
    "add-instrument",
)

_SLOTS = {
    "daily": None,
    "refetch-all": None,
    "universe": "universe_build",
    "yfinance": "yfinance_fetch",
    "fx": "fx_fetch",
    "fred": "fred_fetch",
    "news": "macro_news_fetch",
    "market-structure": "market_structure_fetch",
    "calendars": "calendars_fetch",
    "market-summary": "market_summary_fetch",
    "options": "options_fetch",
    "daily-events": "daily_events",
    "add-instrument": None,
}

_LONG_TICKER = "A" * 21


@pytest.mark.criterion("REQ-ING-047")
def test_the_thirteen_jobs_in_cli_order() -> None:
    """Validates portopt_db.data_jobs.DATA_JOBS: the table lists the 13 data
    commands in the order the CLI defines them."""
    assert DATA_JOB_NAMES == _CLI_ORDER
    assert tuple(job.name for job in DATA_JOBS) == _CLI_ORDER


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(("name", "slot"), list(_SLOTS.items()))
def test_slots_match_the_job_types_the_steps_claim(name: str, slot: str | None) -> None:
    """Validates portopt_db.data_jobs.slot_for: each job reports the job type its
    scheduler step claims, and the composites and add-instrument claim none."""
    assert get_job(name).slot == slot
    assert slot_for(name, {}) == slot


@pytest.mark.criterion("REQ-ING-047")
def test_a_daily_events_backfill_claims_no_slot() -> None:
    """Validates portopt_db.data_jobs.slot_for: a range backfill skips the job slot,
    as the CLI does, while the single-day run keeps its own."""
    assert slot_for("daily-events", {"backfill": "2025-01-01:2025-01-31"}) is None
    assert slot_for("daily-events", {"force": False}) == "daily_events"


@pytest.mark.criterion("REQ-ING-047")
def test_only_add_instrument_is_not_detachable() -> None:
    """Validates portopt_db.data_jobs.DataJob.detachable: add-instrument runs
    inline, every other command may run detached."""
    assert [job.name for job in DATA_JOBS if not job.detachable] == ["add-instrument"]


@pytest.mark.criterion("REQ-ING-047")
def test_request_job_type_carries_the_prefix() -> None:
    """Validates portopt_db.data_jobs.request_job_type: a request row is told apart
    from a scheduler job by the prefix on its job type."""
    assert request_job_type("fx") == REQUEST_JOB_PREFIX + "fx"
    assert REQUEST_JOB_PREFIX == "data_request:"


@pytest.mark.criterion("REQ-ING-047")
def test_validate_normalises_a_good_request() -> None:
    """Validates portopt_db.data_jobs.validate_args: a complete request comes back
    unchanged and a missing key takes its default."""
    request = {"mode": "full", "period": "5y", "workers": 4}

    assert validate_args("yfinance", request) == request
    assert validate_args("yfinance", {}) == {
        "mode": "incremental",
        "period": "5y",
        "workers": 4,
    }
    assert validate_args("fred", {}) == {"incremental": True}
    assert validate_args("daily", {}) == {}


@pytest.mark.criterion("REQ-ING-047")
def test_validate_drops_unset_optional_keys() -> None:
    """Validates portopt_db.data_jobs.validate_args: an optional key left unset, or
    sent as None, is absent from the normalised request."""
    assert validate_args("add-instrument", {"yahoo_ticker": "VWCE.DE"}) == {
        "yahoo_ticker": "VWCE.DE",
        "pin": False,
    }
    assert validate_args(
        "add-instrument", {"yahoo_ticker": "VWCE.DE", "isin": None, "pin": True}
    ) == {"yahoo_ticker": "VWCE.DE", "pin": True}


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    ("name", "raw"),
    [
        pytest.param("nope", {}, id="unknown-job"),
        pytest.param("yfinance", {"turbo": True}, id="unknown-key"),
        pytest.param("daily", {"mode": "full"}, id="key-of-another-job"),
        pytest.param("yfinance", {"workers": 0}, id="workers-zero"),
        pytest.param("yfinance", {"workers": 17}, id="workers-seventeen"),
        pytest.param("yfinance", {"workers": "4"}, id="workers-string"),
        pytest.param("yfinance", {"workers": True}, id="workers-bool"),
        pytest.param("yfinance", {"mode": "sideways"}, id="mode-outside-choices"),
        pytest.param("yfinance", {"mode": 1}, id="mode-not-text"),
        pytest.param("yfinance", {"period": "5 years"}, id="period-words"),
        pytest.param("yfinance", {"period": "5y\n"}, id="period-trailing-newline"),
        pytest.param("yfinance", {"period": 5}, id="period-not-text"),
        pytest.param(
            "daily-events",
            {"backfill": "2025-02-01:2025-01-01"},
            id="backfill-reversed",
        ),
        pytest.param(
            "daily-events",
            {"backfill": "2025-13-01:2025-14-01"},
            id="backfill-impossible-dates",
        ),
        pytest.param(
            "daily-events", {"backfill": "2025-01-01"}, id="backfill-one-date"
        ),
        pytest.param("daily-events", {"force": True}, id="force-without-backfill"),
        pytest.param("daily-events", {"force": "yes"}, id="force-as-yes"),
        pytest.param("fred", {"incremental": "yes"}, id="bool-as-yes"),
        pytest.param("fred", {"incremental": 1}, id="bool-as-int"),
        pytest.param("add-instrument", {}, id="ticker-missing"),
        pytest.param("add-instrument", {"yahoo_ticker": None}, id="ticker-none"),
        pytest.param("add-instrument", {"yahoo_ticker": "--pin"}, id="ticker-flag"),
        pytest.param("add-instrument", {"yahoo_ticker": "AAPL;rm"}, id="ticker-shell"),
        pytest.param("add-instrument", {"yahoo_ticker": ""}, id="ticker-empty"),
        pytest.param("add-instrument", {"yahoo_ticker": "AAPL\n"}, id="ticker-newline"),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": _LONG_TICKER},
            id="ticker-21-characters",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "asset_class": "equity", "fi_subclass": "em"},
            id="fi-subclass-with-equity",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "duration_bucket": "short"},
            id="duration-bucket-without-asset-class",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "isin": "US0378331005x"},
            id="isin-with-suffix",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "asset_class": "crypto"},
            id="asset-class-outside-choices",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "Apple\nInc"},
            id="name-with-newline",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "Apple\x00"},
            id="name-with-nul",
        ),
        pytest.param(
            "add-instrument", {"yahoo_ticker": "AAPL", "name": ""}, id="name-empty"
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "exchange": "X" * 101},
            id="exchange-101-characters",
        ),
        pytest.param(
            "add-instrument", {"yahoo_ticker": "AAPL", "pin": 1}, id="pin-as-int"
        ),
    ],
)
def test_validate_refuses(name: str, raw: dict[str, object]) -> None:
    """Validates portopt_db.data_jobs.validate_args: a request that names no job,
    a key outside the job, a value of the wrong type, range or shape, or a key that
    needs another one raises DataJobError with a message to show the user."""
    with pytest.raises(DataJobError) as refusal:
        validate_args(name, raw)

    assert str(refusal.value)


@pytest.mark.criterion("REQ-ING-047")
def test_a_refusal_is_a_value_error() -> None:
    """Validates portopt_db.data_jobs.DataJobError: callers that catch ValueError
    catch a refused request too."""
    assert issubclass(DataJobError, ValueError)


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    ("name", "raw", "message"),
    [
        pytest.param(
            "yfinance",
            {"workers": 17},
            "Workers must be at least 1 and at most 16.",
            id="range",
        ),
        pytest.param(
            "yfinance",
            {"mode": "sideways"},
            "Mode must be one of: incremental, full.",
            id="choice",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "x" * 101},
            "Name must be at least 1 and at most 100 characters long.",
            id="length",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL;rm"},
            "Yahoo ticker is not in the expected format.",
            id="format-without-echoing-the-value",
        ),
    ],
)
def test_a_refusal_names_the_field_and_the_rule(
    name: str, raw: dict[str, object], message: str
) -> None:
    """Validates portopt_db.data_jobs.validate_args: a refusal starts with the label
    of the field a form shows and states the rule, without repeating the value."""
    with pytest.raises(DataJobError) as refusal:
        validate_args(name, raw)

    assert str(refusal.value) == message


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    ("name", "args", "argv"),
    [
        pytest.param(
            "yfinance",
            {"mode": "full", "period": "5y", "workers": 4},
            ["yfinance", "--mode", "full", "--period", "5y", "--workers", "4"],
            id="yfinance",
        ),
        pytest.param(
            "fred",
            {"incremental": False},
            ["fred", "--no-incremental"],
            id="fred-off",
        ),
        pytest.param(
            "fred",
            {"incremental": True},
            ["fred", "--incremental"],
            id="fred-on",
        ),
        pytest.param(
            "daily-events",
            {"backfill": "2025-01-01:2025-01-31", "force": True},
            ["daily-events", "--backfill", "2025-01-01:2025-01-31", "--force"],
            id="daily-events-backfill",
        ),
        pytest.param("daily-events", {}, ["daily-events"], id="daily-events-today"),
        pytest.param(
            "add-instrument",
            {
                "yahoo_ticker": "VGOV.L",
                "asset_class": "fixed_income",
                "fi_subclass": "government",
                "pin": True,
            },
            [
                "add-instrument",
                "--asset-class",
                "fixed_income",
                "--fi-subclass",
                "government",
                "--pin",
                "--",
                "VGOV.L",
            ],
            id="add-instrument",
        ),
        pytest.param("daily", {}, ["daily"], id="daily"),
    ],
)
def test_build_argv(name: str, args: dict[str, object], argv: list[str]) -> None:
    """Validates portopt_db.data_jobs.build_argv: the tokens that follow
    `python -m app.cli`, with the positional last and after `--`."""
    assert build_argv(name, args) == argv


@pytest.mark.criterion("REQ-ING-047")
def test_build_argv_takes_the_defaults_a_request_leaves_out() -> None:
    """Validates portopt_db.data_jobs.build_argv: a key the request leaves out is
    sent with its default, so the child never falls back to its own."""
    assert build_argv("yfinance", {}) == [
        "yfinance",
        "--mode",
        "incremental",
        "--period",
        "5y",
        "--workers",
        "4",
    ]


@pytest.mark.criterion("REQ-ING-047")
def test_build_argv_refuses_what_validate_refuses() -> None:
    """Validates portopt_db.data_jobs.build_argv: it never builds a command line
    from a request that validation would refuse."""
    with pytest.raises(DataJobError):
        build_argv("add-instrument", {"yahoo_ticker": "--pin"})
    with pytest.raises(DataJobError):
        build_argv("nope", {})


@pytest.mark.criterion("REQ-ING-047")
def test_get_job_names_the_job_it_cannot_find() -> None:
    """Validates portopt_db.data_jobs.get_job: a name outside the table raises
    DataJobError and the message carries the name."""
    with pytest.raises(DataJobError, match="rm -rf"):
        get_job("rm -rf")
