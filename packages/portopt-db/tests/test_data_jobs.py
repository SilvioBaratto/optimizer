"""The data job table: the 13 commands, their job slots, validation and argv."""

from __future__ import annotations

import pytest

from portopt_db.data_jobs import (
    DATA_JOB_NAMES,
    DATA_JOBS,
    REQUEST_JOB_PREFIX,
    TEXT_MAX_LENGTH,
    DataJobError,
    build_argv,
    get_job,
    is_hidden_character,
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
_PERIOD_AT_LIMIT = "9" * 15 + "y"
_PERIOD_OVER_LIMIT = "9" * 16 + "y"
_HIDDEN_CHARACTERS_REFUSAL = "must not contain control or invisible characters"
_FORMAT_REFUSAL = "is not in the expected format"
_ECHO_LIMIT = 40

# Built with chr(): an escape in the source can be silently turned into the raw,
# invisible character, and a lone surrogate cannot be written to a file at all.
_HIDDEN_CHARACTERS = {
    "next-line": chr(0x85),
    "line-separator": chr(0x2028),
    "paragraph-separator": chr(0x2029),
    "bidi-override": chr(0x202E),
    "zero-width-space": chr(0x200B),
    "lone-surrogate": chr(0xD800),
}


def _in_digits_of_another_script(digits: str, zero: int) -> str:
    return "".join(chr(zero + int(digit)) for digit in digits)


_ARABIC_INDIC_FIVE = _in_digits_of_another_script("5", 0x0660)
_FULLWIDTH_2025 = _in_digits_of_another_script("2025", 0xFF10)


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
    assert validate_args("fred", {}) == {"incremental": True}
    assert validate_args("daily", {}) == {}


@pytest.mark.criterion("REQ-ING-047")
def test_workers_has_no_default() -> None:
    """Validates portopt_db.data_jobs.validate_args: a request without workers, or
    with workers None, leaves it out, so the child keeps the daemon's own setting."""
    expected = {"mode": "incremental", "period": "5y"}

    assert validate_args("yfinance", {}) == expected
    assert validate_args("yfinance", {"workers": None}) == expected
    assert validate_args("yfinance", {"workers": 8}) == {**expected, "workers": 8}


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
    ("name", "raw", "expected"),
    [
        pytest.param("nope", {}, "is not a data job", id="unknown-job"),
        pytest.param(
            "yfinance", {"turbo": True}, "takes no argument 'turbo'", id="unknown-key"
        ),
        pytest.param(
            "daily",
            {"mode": "full"},
            "takes no argument 'mode'",
            id="key-of-another-job",
        ),
        pytest.param(
            "yfinance",
            {"workers": 0},
            "Workers must be at least 1 and at most 16",
            id="workers-zero",
        ),
        pytest.param(
            "yfinance",
            {"workers": 17},
            "Workers must be at least 1 and at most 16",
            id="workers-seventeen",
        ),
        pytest.param(
            "yfinance",
            {"workers": "4"},
            "Workers must be a whole number",
            id="workers-string",
        ),
        pytest.param(
            "yfinance",
            {"workers": True},
            "Workers must be a whole number",
            id="workers-bool",
        ),
        pytest.param(
            "yfinance",
            {"mode": "sideways"},
            "Mode must be one of",
            id="mode-outside-choices",
        ),
        pytest.param(
            "yfinance", {"mode": 1}, "Mode must be one of", id="mode-not-text"
        ),
        pytest.param(
            "yfinance",
            {"period": "5 years"},
            f"Period {_FORMAT_REFUSAL}",
            id="period-words",
        ),
        pytest.param(
            "yfinance",
            {"period": "5y\n"},
            f"Period {_HIDDEN_CHARACTERS_REFUSAL}",
            id="period-trailing-newline",
        ),
        pytest.param(
            "yfinance", {"period": 5}, "Period must be text", id="period-not-text"
        ),
        pytest.param(
            "yfinance",
            {"period": _PERIOD_OVER_LIMIT},
            "Period must be at most 16 characters long",
            id="period-17-characters",
        ),
        pytest.param(
            "yfinance",
            {"period": "5" + _ARABIC_INDIC_FIVE + "y"},
            f"Period {_FORMAT_REFUSAL}",
            id="period-with-an-arabic-indic-digit",
        ),
        pytest.param(
            "daily-events",
            {"backfill": "2025-02-01:2025-01-01"},
            "Date range must start on or before its end",
            id="backfill-reversed",
        ),
        pytest.param(
            "daily-events",
            {"backfill": "2025-13-01:2025-14-01"},
            "Date range must hold two real dates",
            id="backfill-impossible-dates",
        ),
        pytest.param(
            "daily-events",
            {"backfill": "2025-01-01"},
            f"Date range {_FORMAT_REFUSAL}",
            id="backfill-one-date",
        ),
        pytest.param(
            "daily-events",
            {"backfill": _FULLWIDTH_2025 + "-01-01:2025-01-31"},
            f"Date range {_FORMAT_REFUSAL}",
            id="backfill-with-fullwidth-digits",
        ),
        pytest.param(
            "daily-events",
            {"force": True},
            "Allow a wide range applies only to a date range",
            id="force-without-backfill",
        ),
        pytest.param(
            "daily-events",
            {"force": "yes"},
            "Allow a wide range must be true or false",
            id="force-as-yes",
        ),
        pytest.param(
            "fred",
            {"incremental": "yes"},
            "Incremental must be true or false",
            id="bool-as-yes",
        ),
        pytest.param(
            "fred",
            {"incremental": 1},
            "Incremental must be true or false",
            id="bool-as-int",
        ),
        pytest.param(
            "add-instrument", {}, "Yahoo ticker is required", id="ticker-missing"
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": None},
            "Yahoo ticker is required",
            id="ticker-none",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "--pin"},
            f"Yahoo ticker {_FORMAT_REFUSAL}",
            id="ticker-flag",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL;rm"},
            f"Yahoo ticker {_FORMAT_REFUSAL}",
            id="ticker-shell",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": ""},
            f"Yahoo ticker {_FORMAT_REFUSAL}",
            id="ticker-empty",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL\n"},
            f"Yahoo ticker {_HIDDEN_CHARACTERS_REFUSAL}",
            id="ticker-newline",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": _LONG_TICKER},
            f"Yahoo ticker {_FORMAT_REFUSAL}",
            id="ticker-21-characters",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "asset_class": "equity", "fi_subclass": "em"},
            "Fixed-income subclass applies only to asset class fixed_income",
            id="fi-subclass-with-equity",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VGOV.L", "duration_bucket": "short"},
            "Duration bucket applies only to asset class fixed_income",
            id="duration-bucket-without-asset-class",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "isin": "US0378331005x"},
            f"ISIN {_FORMAT_REFUSAL}",
            id="isin-with-suffix",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "asset_class": "crypto"},
            "Asset class must be one of",
            id="asset-class-outside-choices",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "Apple\nInc"},
            f"Name {_HIDDEN_CHARACTERS_REFUSAL}",
            id="name-with-newline",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "Apple\x00"},
            f"Name {_HIDDEN_CHARACTERS_REFUSAL}",
            id="name-with-nul",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": ""},
            "Name must be at least 1 and at most 100 characters long",
            id="name-empty",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "exchange": "X" * 101},
            "Exchange must be at least 1 and at most 100 characters long",
            id="exchange-101-characters",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "pin": 1},
            "Pin must be true or false",
            id="pin-as-int",
        ),
    ],
)
def test_validate_refuses(name: str, raw: dict[str, object], expected: str) -> None:
    """Validates portopt_db.data_jobs.validate_args: a request that names no job,
    a key outside the job, a value of the wrong type, range or shape, or a key that
    needs another one raises DataJobError, and the message names the rule it broke."""
    with pytest.raises(DataJobError) as refusal:
        validate_args(name, raw)

    assert expected in str(refusal.value)


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize("key", ["name", "exchange"])
@pytest.mark.parametrize(
    "character", list(_HIDDEN_CHARACTERS.values()), ids=list(_HIDDEN_CHARACTERS)
)
def test_validate_refuses_hidden_characters_in_free_text(
    key: str, character: str
) -> None:
    """Validates portopt_db.data_jobs.validate_args: free text holding a control,
    format, surrogate, line-separator or paragraph-separator character is refused,
    not cleaned, so none reaches a log line, the terminal or the spawn call."""
    raw = {"yahoo_ticker": "AAPL", key: "Apple" + character + "Inc"}

    with pytest.raises(DataJobError, match=_HIDDEN_CHARACTERS_REFUSAL):
        validate_args("add-instrument", raw)


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    "character", list(_HIDDEN_CHARACTERS.values()), ids=list(_HIDDEN_CHARACTERS)
)
def test_is_hidden_character_names_what_validate_refuses(character: str) -> None:
    """Validates portopt_db.data_jobs.is_hidden_character: the one rule that the
    validator and the request repository share says a control, format, surrogate,
    line-separator or paragraph-separator character is hidden."""
    assert is_hidden_character(character)


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    "character", ["a", "7", " ", chr(0xE9), chr(0x4E2D), chr(0x00A0), "-"]
)
def test_is_hidden_character_lets_visible_text_and_spaces_through(
    character: str,
) -> None:
    """Validates portopt_db.data_jobs.is_hidden_character: letters, digits, accented
    and non-Latin text, the space and the no-break space (a space separator, not a
    line or paragraph one) are not hidden."""
    assert not is_hidden_character(character)


@pytest.mark.criterion("REQ-ING-047")
def test_the_text_limit_is_the_one_the_free_text_arguments_have() -> None:
    """Validates portopt_db.data_jobs.TEXT_MAX_LENGTH: ``name`` and ``exchange`` stop
    at it, so the request repository can cut its requester label at the same length."""
    assert TEXT_MAX_LENGTH == 100
    request = {"yahoo_ticker": "AAPL", "name": "x" * TEXT_MAX_LENGTH}
    assert validate_args("add-instrument", request)["name"] == "x" * TEXT_MAX_LENGTH
    with pytest.raises(DataJobError, match="characters long"):
        validate_args(
            "add-instrument",
            {"yahoo_ticker": "AAPL", "name": "x" * (TEXT_MAX_LENGTH + 1)},
        )


@pytest.mark.criterion("REQ-ING-047")
def test_validate_accepts_visible_text_and_the_length_limits() -> None:
    """Validates portopt_db.data_jobs.validate_args: accented and non-Latin names, an
    exchange of exactly 100 characters and a period of exactly 16 are accepted."""
    cafe = "Caf" + chr(0xE9) + " " + chr(0x4E2D) + chr(0x6587)
    request = {"yahoo_ticker": "AAPL", "name": cafe, "exchange": "X" * 100}

    assert validate_args("add-instrument", request) == {**request, "pin": False}
    assert validate_args("yfinance", {"period": _PERIOD_AT_LIMIT})["period"] == (
        _PERIOD_AT_LIMIT
    )


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="empty-list"),
        pytest.param(["mode", "full"], id="list"),
        pytest.param("mode", id="str"),
        pytest.param(3, id="int"),
    ],
)
def test_a_request_that_is_not_a_mapping_is_refused(raw: object) -> None:
    """Validates portopt_db.data_jobs.validate_args, slot_for and build_argv: a value
    read back from the database that is not a mapping raises DataJobError, never a
    TypeError or AttributeError, and never passes as an empty request."""
    with pytest.raises(DataJobError, match="mapping"):
        validate_args("daily", raw)
    with pytest.raises(DataJobError, match="mapping"):
        validate_args("yfinance", raw)
    with pytest.raises(DataJobError, match="mapping"):
        slot_for("daily-events", raw)
    with pytest.raises(DataJobError, match="mapping"):
        build_argv("daily", raw)


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize("name", [None, 3, ["daily"]])
def test_a_job_name_that_is_not_text_is_refused(name: object) -> None:
    """Validates portopt_db.data_jobs.get_job: a name that is not text raises
    DataJobError, so an unhashable value read from a row is not a TypeError."""
    with pytest.raises(DataJobError):
        get_job(name)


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
def test_a_refusal_cuts_the_caller_text_it_echoes() -> None:
    """Validates portopt_db.data_jobs.get_job and validate_args: an unknown job name
    or key is quoted in the message cut to 40 characters with an ellipsis, so a huge
    value cannot flood a status line or a log."""
    huge = "x" * 1_000_000
    short = "y" * 10

    with pytest.raises(DataJobError) as unknown_job:
        get_job(huge)
    with pytest.raises(DataJobError) as unknown_key:
        validate_args("yfinance", {huge: 1})
    with pytest.raises(DataJobError) as short_key:
        validate_args("yfinance", {short: 1})

    for refusal in (unknown_job, unknown_key):
        assert len(str(refusal.value)) < 100
        assert "x" * _ECHO_LIMIT + "..." in str(refusal.value)
        assert "x" * (_ECHO_LIMIT + 1) not in str(refusal.value)
    assert repr(short) in str(short_key.value)
    assert "..." not in str(short_key.value)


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
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VWCE.DE", "isin": "US0378331005"},
            ["add-instrument", "--isin", "US0378331005", "--", "VWCE.DE"],
            id="add-instrument-isin",
        ),
        pytest.param(
            "add-instrument",
            {
                "yahoo_ticker": "VGOV.L",
                "asset_class": "fixed_income",
                "duration_bucket": "long",
            },
            [
                "add-instrument",
                "--asset-class",
                "fixed_income",
                "--duration-bucket",
                "long",
                "--",
                "VGOV.L",
            ],
            id="add-instrument-duration-bucket",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VWCE.DE", "exchange": "XETRA"},
            ["add-instrument", "--exchange=XETRA", "--", "VWCE.DE"],
            id="add-instrument-exchange",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VWCE.DE", "name": "Vanguard A=B"},
            ["add-instrument", "--name=Vanguard A=B", "--", "VWCE.DE"],
            id="add-instrument-name",
        ),
        pytest.param(
            "add-instrument",
            {"yahoo_ticker": "VWCE.DE", "name": "-x --asset-class equity"},
            ["add-instrument", "--name=-x --asset-class equity", "--", "VWCE.DE"],
            id="add-instrument-name-that-looks-like-options",
        ),
        pytest.param("daily", {}, ["daily"], id="daily"),
    ],
)
def test_build_argv(name: str, args: dict[str, object], argv: list[str]) -> None:
    """Validates portopt_db.data_jobs.build_argv: the tokens that follow
    `python -m app.cli`, with the positional last and after `--`, and a free-text
    option tied to its value in one `--flag=value` token."""
    assert build_argv(name, args) == argv


@pytest.mark.criterion("REQ-ING-047")
def test_build_argv_leaves_out_what_has_no_default() -> None:
    """Validates portopt_db.data_jobs.build_argv: a key with a default is sent with
    it, and workers, which has none, is left out so the child's own setting applies."""
    assert build_argv("yfinance", {}) == [
        "yfinance",
        "--mode",
        "incremental",
        "--period",
        "5y",
    ]
    assert build_argv("yfinance", {"workers": None}) == build_argv("yfinance", {})
    assert build_argv("yfinance", {"workers": 8})[-2:] == ["--workers", "8"]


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
