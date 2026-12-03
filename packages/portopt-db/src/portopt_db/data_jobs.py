"""The data jobs a person may start from the cockpit, and the command each builds.

Each :class:`DataJob` mirrors one ``Data`` command of the ingestion CLI
(``python -m app.cli <name>``): the job slot its scheduler step claims, the
arguments it takes and whether it takes ``--detach``. The cockpit renders its forms
from this table, the scheduler's request poller validates a stored request against
it, and both build the child's command line with :func:`build_argv`, so a request is
checked once, by the same code, on each side of the database.

The module imports only the standard library: ``portopt_db`` must not import
``app`` or ``optimizer``, so the table repeats what the CLI defines.
``tests/test_data_jobs_in_step.py`` pins the command names, the option keys and
flags, the fetch modes, the three classification choice lists, the yfinance period
pattern and the job slot strings to their sources. It does not pin the defaults, the
bounds of ``workers``, or the ticker, ISIN and date-range patterns and text lengths,
which are this module's own limits on what a request may carry.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

REQUEST_JOB_PREFIX = "data_request:"

FETCH_MODES = ("incremental", "full")
ASSET_CLASSES = ("equity", "fixed_income", "multi_asset", "commodity")
FI_SUBCLASSES = (
    "government",
    "corporate",
    "aggregate",
    "em",
    "inflation_linked",
    "high_yield",
)
DURATION_BUCKETS = ("short", "intermediate", "long")

PERIOD_PATTERN = r"^([1-9]\d*(d|wk|mo|y)|ytd|max)$"
TICKER_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9.^=_-]{0,19}$"
ISIN_PATTERN = r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$"
BACKFILL_PATTERN = r"^\d{4}-\d{2}-\d{2}:\d{4}-\d{2}-\d{2}$"

_FIXED_INCOME = "fixed_income"
_DAILY_EVENTS = "daily-events"
_ADD_INSTRUMENT = "add-instrument"
_TEXT_MIN_LENGTH = 1
# Public because the request repository cuts its requester label at the same length.
TEXT_MAX_LENGTH = 100
_WORKERS_MIN = 1
_WORKERS_MAX = 16
_DEFAULT_PERIOD = "5y"
_PERIOD_MAX_LENGTH = 16
_NEGATED_PREFIX = "--no-"
_END_OF_OPTIONS = "--"
_ECHO_LIMIT = 40

# Control, format (bidi overrides, zero-width), surrogate, line-separator and
# paragraph-separator characters: invisible in a status line or a log, they can
# reorder or split what a person reads, and a lone surrogate cannot be encoded for
# the spawn call.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})

ArgKind = Literal["choice", "int", "bool", "text"]


def is_hidden_character(char: str) -> bool:
    """Say whether a character is invisible or reorders what a person reads.

    The one rule for request text: the validator refuses such a character in free
    text, and the request repository replaces it with a space in the labels it stores.

    Args:
        char: A single character.

    Returns:
        ``True`` for a control, format (bidi override, zero-width), surrogate, line
        separator or paragraph separator character. A space, including the no-break
        space (a space separator), is not hidden.
    """
    return unicodedata.category(char) in _HIDDEN_CATEGORIES


class DataJobError(ValueError):
    """A data job request was refused; the message is fit to show the person."""


@dataclass(frozen=True)
class ArgSpec:
    """One argument of a data job: how it is validated and how it reaches the CLI.

    Attributes:
        key: The name the argument has in a request mapping.
        flag: The CLI option that carries it, such as ``--period``, or ``""`` for the
            positional argument.
        kind: ``choice`` (one of ``choices``), ``int``, ``bool`` or ``text``.
        label: What a form calls the field; refusals start with it.
        choices: The allowed values of a ``choice``.
        default: The value a request that leaves the key out takes, or ``None`` for
            an argument that is simply not passed.
        minimum: Lower bound of an ``int``, or of a ``text`` length in characters.
        maximum: Upper bound of an ``int``, or of a ``text`` length in characters.
        pattern: Regular expression a ``text`` value must match in full, or ``""``
            for none; a ``text`` option without one is sent as one ``--flag=value``
            token.
        negatable: For a ``bool``, whether the CLI also has a ``--no-`` form, so
            ``False`` is sent as that form instead of being left out.
        required: Whether a request must carry a value, default or not.
    """

    key: str
    flag: str
    kind: ArgKind
    label: str
    choices: tuple[str, ...] = ()
    default: object = None
    minimum: int | None = None
    maximum: int | None = None
    pattern: str = ""
    negatable: bool = False
    required: bool = False


@dataclass(frozen=True)
class DataJob:
    """One ``Data`` command of the ingestion CLI.

    Attributes:
        name: The CLI command name.
        slot: The ``background_jobs`` job type its scheduler step claims, or ``None``
            for a command that claims none of its own.
        description: One line saying what the command does, for a form.
        args: The arguments it takes, in the order the CLI documents them.
        detachable: Whether the CLI command takes the ``--detach`` option. Nothing
            reads it at run time; ``tests/test_data_jobs_in_step.py`` holds it to the
            options the command declares. ``add-instrument`` has none, though the
            cockpit starts it in the background all the same.
    """

    name: str
    slot: str | None
    description: str
    args: tuple[ArgSpec, ...]
    detachable: bool


_MODE = ArgSpec(
    key="mode",
    flag="--mode",
    kind="choice",
    label="Mode",
    choices=FETCH_MODES,
    default="incremental",
)
_PERIOD = ArgSpec(
    key="period",
    flag="--period",
    kind="text",
    label="Period",
    default=_DEFAULT_PERIOD,
    maximum=_PERIOD_MAX_LENGTH,
    pattern=PERIOD_PATTERN,
)
# No default: the CLI's own is the daemon setting YFINANCE_FETCH_WORKERS, and a
# value sent here would override the operator's.
_WORKERS = ArgSpec(
    key="workers",
    flag="--workers",
    kind="int",
    label="Workers",
    minimum=_WORKERS_MIN,
    maximum=_WORKERS_MAX,
)
_INCREMENTAL = ArgSpec(
    key="incremental",
    flag="--incremental",
    kind="bool",
    label="Incremental",
    default=True,
    negatable=True,
)
_BACKFILL = ArgSpec(
    key="backfill",
    flag="--backfill",
    kind="text",
    label="Date range",
    pattern=BACKFILL_PATTERN,
)
_FORCE = ArgSpec(
    key="force", flag="--force", kind="bool", label="Allow a wide range", default=False
)
_YAHOO_TICKER = ArgSpec(
    key="yahoo_ticker",
    flag="",
    kind="text",
    label="Yahoo ticker",
    pattern=TICKER_PATTERN,
    required=True,
)
_ASSET_CLASS = ArgSpec(
    key="asset_class",
    flag="--asset-class",
    kind="choice",
    label="Asset class",
    choices=ASSET_CLASSES,
)
_ISIN = ArgSpec(
    key="isin", flag="--isin", kind="text", label="ISIN", pattern=ISIN_PATTERN
)
_FI_SUBCLASS = ArgSpec(
    key="fi_subclass",
    flag="--fi-subclass",
    kind="choice",
    label="Fixed-income subclass",
    choices=FI_SUBCLASSES,
)
_DURATION_BUCKET = ArgSpec(
    key="duration_bucket",
    flag="--duration-bucket",
    kind="choice",
    label="Duration bucket",
    choices=DURATION_BUCKETS,
)
_EXCHANGE = ArgSpec(
    key="exchange",
    flag="--exchange",
    kind="text",
    label="Exchange",
    minimum=_TEXT_MIN_LENGTH,
    maximum=TEXT_MAX_LENGTH,
)
_NAME = ArgSpec(
    key="name",
    flag="--name",
    kind="text",
    label="Name",
    minimum=_TEXT_MIN_LENGTH,
    maximum=TEXT_MAX_LENGTH,
)
_PIN = ArgSpec(key="pin", flag="--pin", kind="bool", label="Pin", default=False)

DATA_JOBS: tuple[DataJob, ...] = (
    DataJob(
        name="daily",
        slot=None,
        description="Run the full daily pipeline: fx, yfinance, fred, news, digest.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="refetch-all",
        slot=None,
        description="Full rebuild: universe, then yfinance (5y), then FRED.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="universe",
        slot="universe_build",
        description="Rebuild the instrument universe from the yfinance Screener.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="yfinance",
        slot="yfinance_fetch",
        description="Fetch prices, fundamentals, holders and news for every instrument.",
        args=(_MODE, _PERIOD, _WORKERS),
        detachable=True,
    ),
    DataJob(
        name="fx",
        slot="fx_fetch",
        description="Fetch daily FX rates for the universe's currencies.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="fred",
        slot="fred_fetch",
        description="Fetch FRED economic series.",
        args=(_INCREMENTAL,),
        detachable=True,
    ),
    DataJob(
        name="news",
        slot="macro_news_fetch",
        description="Fetch macro news articles.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="market-structure",
        slot="market_structure_fetch",
        description="Fetch sector and industry rollups across regions.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="calendars",
        slot="calendars_fetch",
        description="Fetch market-wide earnings, IPO, split and economic calendars.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="market-summary",
        slot="market_summary_fetch",
        description="Fetch regional market summaries.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name="options",
        slot="options_fetch",
        description="Fetch full option chains.",
        args=(),
        detachable=True,
    ),
    DataJob(
        name=_DAILY_EVENTS,
        slot="daily_events",
        description="Build the global daily digest for today, or for a date range.",
        args=(_BACKFILL, _FORCE),
        detachable=True,
    ),
    DataJob(
        name=_ADD_INSTRUMENT,
        slot=None,
        description=(
            "Add one instrument by hand, fetch 5 years of its prices and ETF data, "
            "and optionally pin it."
        ),
        args=(
            _YAHOO_TICKER,
            _ASSET_CLASS,
            _ISIN,
            _FI_SUBCLASS,
            _DURATION_BUCKET,
            _EXCHANGE,
            _NAME,
            _PIN,
        ),
        detachable=False,
    ),
)

DATA_JOB_NAMES: tuple[str, ...] = tuple(job.name for job in DATA_JOBS)

_JOBS_BY_NAME = {job.name: job for job in DATA_JOBS}


def request_job_type(name: str) -> str:
    """Return the ``background_jobs.job_type`` of a request row for a data job.

    The prefix keeps a request row apart from the scheduler's own rows, which use the
    bare slot names, so the two never claim each other's job slot.

    Args:
        name: The data job's CLI name.

    Returns:
        ``REQUEST_JOB_PREFIX`` followed by ``name``.
    """
    return f"{REQUEST_JOB_PREFIX}{name}"


def _shown(value: object) -> str:
    """Quote caller text for a message, cut so a huge value cannot flood a log."""
    text = str(value)
    if len(text) > _ECHO_LIMIT:
        text = text[:_ECHO_LIMIT] + "..."
    return repr(text)


def _require_mapping(args: object) -> Mapping[str, object]:
    # A row read back from the database is not guaranteed to hold an object.
    if not isinstance(args, Mapping):
        raise DataJobError(
            "The request arguments must be a mapping of names to values."
        )
    return args


def get_job(name: str) -> DataJob:
    """Return the data job called ``name``.

    Args:
        name: A CLI command name from ``DATA_JOB_NAMES``.

    Returns:
        The matching table entry.

    Raises:
        DataJobError: If ``name`` is not text or not one of the 13 data commands. The
            message quotes at most 40 characters of ``name``.
    """
    if not isinstance(name, str) or name not in _JOBS_BY_NAME:
        raise DataJobError(f"{_shown(name)} is not a data job.")
    return _JOBS_BY_NAME[name]


def slot_for(name: str, args: Mapping[str, object]) -> str | None:
    """Return the job slot a run of ``name`` with ``args`` claims.

    Args:
        name: A CLI command name from ``DATA_JOB_NAMES``.
        args: The request's arguments; only ``backfill`` is read, so the mapping may
            be raw or validated.

    Returns:
        The ``background_jobs`` job type, or ``None`` for the composite commands,
        ``add-instrument`` and a ``daily-events`` run with ``backfill``.

    Raises:
        DataJobError: If ``name`` is not one of the 13 data commands, or ``args`` is
            not a mapping.
    """
    job = get_job(name)
    arguments = _require_mapping(args)
    # A backfill spans hundreds of sessions, so the CLI skips the single-day run's
    # slot and heartbeat for it.
    if job.name == _DAILY_EVENTS and arguments.get(_BACKFILL.key):
        return None
    return job.slot


def _refusal(spec: ArgSpec, problem: str) -> DataJobError:
    return DataJobError(f"{spec.label} {problem}")


def _within_bounds(spec: ArgSpec, number: int) -> bool:
    if spec.minimum is not None and number < spec.minimum:
        return False
    return spec.maximum is None or number <= spec.maximum


def _bounds_text(spec: ArgSpec) -> str:
    limits: list[str] = []
    if spec.minimum is not None:
        limits.append(f"at least {spec.minimum}")
    if spec.maximum is not None:
        limits.append(f"at most {spec.maximum}")
    return " and ".join(limits)


def _check_choice(spec: ArgSpec, value: object) -> str:
    if not isinstance(value, str) or value not in spec.choices:
        raise _refusal(spec, f"must be one of: {', '.join(spec.choices)}.")
    return value


def _check_int(spec: ArgSpec, value: object) -> int:
    # bool is an int subclass, and a True sent as a count is a client bug to refuse.
    if isinstance(value, bool) or not isinstance(value, int):
        raise _refusal(spec, "must be a whole number.")
    if not _within_bounds(spec, value):
        raise _refusal(spec, f"must be {_bounds_text(spec)}.")
    return value


def _check_bool(spec: ArgSpec, value: object) -> bool:
    if not isinstance(value, bool):
        raise _refusal(spec, "must be true or false.")
    return value


def _check_text(spec: ArgSpec, value: object) -> str:
    if not isinstance(value, str):
        raise _refusal(spec, "must be text.")
    if not _within_bounds(spec, len(value)):
        raise _refusal(spec, f"must be {_bounds_text(spec)} characters long.")
    if any(is_hidden_character(char) for char in value):
        raise _refusal(spec, "must not contain control or invisible characters.")
    # ASCII mode keeps \d to 0-9: a command line never carries other digits.
    if spec.pattern and not re.fullmatch(spec.pattern, value, re.ASCII):
        raise _refusal(spec, "is not in the expected format.")
    return value


_CHECKS: Mapping[ArgKind, Callable[[ArgSpec, object], object]] = {
    "choice": _check_choice,
    "int": _check_int,
    "bool": _check_bool,
    "text": _check_text,
}


def _checked_value(spec: ArgSpec, raw: Mapping[str, object]) -> object | None:
    value = raw.get(spec.key)
    if value is None:
        value = spec.default
    if value is None:
        if spec.required:
            raise _refusal(spec, "is required.")
        return None
    return _CHECKS[spec.kind](spec, value)


def _fixed_income_only(args: Mapping[str, object]) -> None:
    if args.get(_ASSET_CLASS.key) == _FIXED_INCOME:
        return
    for spec in (_FI_SUBCLASS, _DURATION_BUCKET):
        if spec.key in args:
            raise _refusal(spec, f"applies only to asset class {_FIXED_INCOME}.")


def _force_needs_backfill(args: Mapping[str, object]) -> None:
    if args.get(_FORCE.key) and _BACKFILL.key not in args:
        raise _refusal(_FORCE, "applies only to a date range.")


def _backfill_is_a_real_range(args: Mapping[str, object]) -> None:
    span = args.get(_BACKFILL.key)
    if span is None:
        return
    start_text, end_text = str(span).split(":")
    try:
        start = dt.date.fromisoformat(start_text)
        end = dt.date.fromisoformat(end_text)
    except ValueError:
        raise _refusal(_BACKFILL, "must hold two real dates, START:END.") from None
    if start > end:
        raise _refusal(_BACKFILL, "must start on or before its end.")


_CROSS_RULES: Mapping[str, tuple[Callable[[Mapping[str, object]], None], ...]] = {
    _DAILY_EVENTS: (_backfill_is_a_real_range, _force_needs_backfill),
    _ADD_INSTRUMENT: (_fixed_income_only,),
}


def validate_args(name: str, raw: Mapping[str, object]) -> dict[str, object]:
    """Check a request against the job's table entry and normalise it.

    A key that is missing or ``None`` takes the argument's default; one that has
    neither (``workers``, the optional ``add-instrument`` fields) is left out. Text
    is never cleaned: a value with a control, format, surrogate, line-separator or
    paragraph-separator character is refused (a space is allowed). Booleans and
    integers are told apart, so ``True`` is not a count.

    Args:
        name: A CLI command name from ``DATA_JOB_NAMES``.
        raw: The request's arguments, as parsed from JSON or a form.

    Returns:
        The arguments in the job's order, holding only ``str``, ``int`` and ``bool``
        values, safe to store as JSON and to hand to :func:`build_argv`.

    Raises:
        DataJobError: If ``name`` is not a data job, ``raw`` is not a mapping or has
            a key the job does not take, a value has the wrong type, range or shape,
            a required argument is missing, or an argument is set without the one it
            needs. A message quotes at most 40 characters of caller text.
    """
    job = get_job(name)
    arguments = _require_mapping(raw)
    allowed = {spec.key for spec in job.args}
    unknown = sorted(str(key) for key in arguments if key not in allowed)
    if unknown:
        raise DataJobError(f"{job.name} takes no argument {_shown(unknown[0])}.")
    args: dict[str, object] = {}
    for spec in job.args:
        value = _checked_value(spec, arguments)
        if value is not None:
            args[spec.key] = value
    for rule in _CROSS_RULES.get(job.name, ()):
        rule(args)
    return args


def _option_tokens(spec: ArgSpec, value: object) -> list[str]:
    if spec.kind == "bool":
        if spec.negatable:
            negated = _NEGATED_PREFIX + spec.flag.removeprefix("--")
            return [spec.flag if value else negated]
        return [spec.flag] if value else []
    # Free text has no pattern to keep a leading dash out, so one token ties the value
    # to its option and no value can be read as another option.
    if spec.kind == "text" and not spec.pattern:
        return [f"{spec.flag}={value}"]
    return [spec.flag, str(value)]


def build_argv(name: str, args: Mapping[str, object]) -> list[str]:
    """Build the command line that follows ``python -m app.cli`` for a request.

    The request is validated first, so a mapping that validation refuses never
    reaches a command line. A key that is left out is sent with its default, and one
    with no default (``workers``) is not sent, so the child's own setting applies. A
    free-text option is one ``--flag=value`` token and the positional argument goes
    last, after ``--``, so no value can be read as an option.

    Args:
        name: A CLI command name from ``DATA_JOB_NAMES``.
        args: The request's arguments, raw or already validated.

    Returns:
        The tokens, starting with the command name; no shell is involved, so none is
        quoted.

    Raises:
        DataJobError: As :func:`validate_args`.
    """
    job = get_job(name)
    checked = validate_args(name, args)
    argv = [job.name]
    positional: list[str] = []
    for spec in job.args:
        if spec.key not in checked:
            continue
        if spec.flag:
            argv.extend(_option_tokens(spec, checked[spec.key]))
        else:
            positional.append(str(checked[spec.key]))
    if positional:
        argv.append(_END_OF_OPTIONS)
        argv.extend(positional)
    return argv
