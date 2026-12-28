"""Screener-backed universe source (SPEC D1/D9/D14).

Implements the ``UniverseSourceClient`` seam (``get_exchanges`` /
``get_instruments``) the ``UniverseBuilder`` reads its exchanges and instruments from.
Instruments come from ``yf.screen`` — no seed lists, no ISIN at build time (an
operator sets one with ``add-instrument --isin``). Venues without a Yahoo-code →
config-name mapping are dropped and logged, so nothing is silently truncated.

Pipeline (why this matters): ``yf.screen`` exposes ~68k equities + ~49k ETFs, ~90%
of which are cross-listings of the same entity (``NVDA`` / ``NVD.DE`` / ``1NVDA.MI`` /
``NVDA.SW``) or microcap/OTC junk. This source (1) enumerates **per exchange code**
(stocks, market-cap desc) and **per region** (ETFs, net-assets desc), paging to the
screener's ~10k window with no artificial size cap; (2) **collapses cross-listings**
to one canonical listing per entity — group by normalized ``longName`` guarded by
``financialCurrency``, keep the max USD-ADDV (primary) line (see ``canonical.py``);
(3) applies a loose USD-normalized **anti-junk floor** (drops shells/dead/unpriced,
not small caps). Dedup + floor are the only reducers, so the result is the full
deduplicated investable cross-section rather than an alphabetical slice.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import yfinance as yf

from app.services.infrastructure.retry import (
    is_transient_network_error,
    retry_with_backoff,
)
from app.services.market_data.yfinance.protocols import (
    CircuitBreakerProtocol,
    RateLimiterProtocol,
)
from app.services.market_data.yfinance.screener.screener_client import (
    ScreenerClient,
    ScreenerError,
)
from app.services.universe.builder.config import UniverseBuilderConfig
from app.services.universe.canonical import (
    IngestionFloorConfig,
    Listing,
    dedup_canonical,
    derive_metrics,
    is_real_security_line,
    passes_floor,
    split_currency,
)

logger = logging.getLogger(__name__)


class UniverseSourceError(RuntimeError):
    """The screener could not deliver a complete universe snapshot.

    Raised instead of returning a partial universe: the builder treats every
    previously active ticker missing from the snapshot as delisted, so a
    truncated snapshot would mass-delist live instruments.
    """


_PAGE_SIZE = 250
# The screener returns at most a ~10k-row window per query; page to that ceiling
# and let dedup + the floor be the reducer (no artificial per-venue size cap).
_MAX_PER_QUERY = 10_000

# Rank by size, descending — pull the investable head of each venue, not the
# alphabetical (microcap) tail. Stocks rank on market cap; ETFs have no market cap
# so they rank on net assets (the field yf.screen accepts for ETFQuery).
_STOCK_SORT_FIELD = "intradaymarketcap"
_ETF_SORT_FIELD = "fundnetassets"

# Yahoo exchange code -> config exchange name (must be a key of
# UniverseBuilderConfig.yahoo_suffix_map, since the builder filters on that set).
# Codes are Yahoo's exchange abbreviations; verify against live screener output
# and extend as coverage grows.
_CODE_TO_CONFIG_NAME: dict[str, str] = {
    # US
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NCM": "NASDAQ",
    "NYQ": "NYSE",
    "PCX": "NYSE",
    "ASE": "NYSE",
    # iShares moved many ETFs (factor, international) to Cboe BZX; Yahoo codes it BTS.
    "BTS": "Cboe BZX",
    # UK
    "LSE": "London Stock Exchange",
    "IOB": "London Stock Exchange",
    # Euronext
    "PAR": "Euronext Paris",
    "AMS": "Euronext Amsterdam",
    "BRU": "Euronext Brussels",
    "LIS": "Euronext Lisbon",
    # Germany / Austria / Switzerland
    "GER": "Deutsche Börse Xetra",
    "MUN": "Gettex",
    "EBS": "SIX Swiss Exchange",
    "VIE": "Wiener Börse",
    # Italy / Spain
    "MIL": "Borsa Italiana",
    "MCE": "Bolsa de Madrid",
    "MAD": "Bolsa de Madrid",
    # Canada
    "TOR": "Toronto Stock Exchange",
    "NEO": "Cboe Canada",
    # Asia-Pacific
    "JPX": "Tokyo Stock Exchange",
    "ASX": "Australian Securities Exchange",
    "HKG": "Hong Kong Stock Exchange",
    "SHH": "Shanghai Stock Exchange",
    "SHZ": "Shenzhen Stock Exchange",
    "TAI": "Taiwan Stock Exchange",
    "TWO": "Taipei Exchange",
    "KSC": "Korea Exchange",
    "KOE": "KOSDAQ",
    "SES": "Singapore Exchange",
    # Latin America / Israel
    "MEX": "Bolsa Mexicana de Valores",
    "SAO": "B3 Brasil Bolsa Balcão",
    "TLV": "Tel Aviv Stock Exchange",
    # Nordics
    "CPH": "Nasdaq Copenhagen",
    "STO": "Nasdaq Stockholm",
    "HEL": "Nasdaq Helsinki",
    "OSL": "Oslo Børs",
    # US over-the-counter (foreign ordinaries and ADRs)
    "PNK": "OTC Markets",
    "OQB": "OTC Markets",
    "OQX": "OTC Markets",
}


# The venues the universe covered before the allowlist was widened. Every other
# code in ``_CODE_TO_CONFIG_NAME`` is a newcomer: a line there never displaces an
# incumbent canonical listing on a venue from this set by liquidity alone, so the
# widening adds entities without re-pointing the ones already in the universe (the
# ADR of a Japanese issuer would otherwise lose its row to the more liquid home
# line). A venue added later is a newcomer by default; add it here only if it was
# part of the original universe.
_ORIGINAL_VENUES: frozenset[str] = frozenset(
    {
        "NMS",
        "NGM",
        "NCM",
        "NYQ",
        "PCX",
        "ASE",
        "LSE",
        "IOB",
        "PAR",
        "AMS",
        "BRU",
        "LIS",
        "GER",
        "MUN",
        "EBS",
        "VIE",
        "MIL",
        "MCE",
        "MAD",
        "TOR",
    }
)
_NEWCOMER_VENUES: frozenset[str] = frozenset(_CODE_TO_CONFIG_NAME) - _ORIGINAL_VENUES


def resolve_exchange_name(code: str) -> str | None:
    """Map a Yahoo exchange code to the ``exchanges.name`` the universe build uses.

    Shares the screener build's own table so a hand-added instrument lands on
    the same exchange row the Screener would give it.

    Args:
        code: Yahoo exchange abbreviation such as ``GER`` or ``AMS``; surrounding
            whitespace and case are ignored.

    Returns:
        The configured exchange name, or ``None`` when the venue is not covered
        (for example ``BTS``).
    """
    return _CODE_TO_CONFIG_NAME.get(code.strip().upper())


def supported_exchange_names() -> list[str]:
    """Return the distinct exchange names Yahoo codes can resolve to, sorted.

    Intended for error messages that tell an operator which venues are covered.
    """
    return sorted(set(_CODE_TO_CONFIG_NAME.values()))


# ETFs are not filterable by exchange code on yf.screen (``eq exchange NMS`` returns
# nothing for funds); they are queried by region. Map each in-scope exchange code to
# its Yahoo region so ETF coverage tracks the same venue set. Returned ETF quotes are
# still bucketed by their own exchange code via _CODE_TO_CONFIG_NAME, so a fund on a
# venue missing from that table is dropped exactly as a stock is. Fund venues need
# their own entries: Cboe BZX (BTS) hosts a large share of iShares' US ETFs.
_CODE_TO_REGION: dict[str, str] = {
    "NMS": "us",
    "NGM": "us",
    "NCM": "us",
    "NYQ": "us",
    "PCX": "us",
    "ASE": "us",
    "BTS": "us",
    "LSE": "gb",
    "IOB": "gb",
    "PAR": "fr",
    "AMS": "nl",
    "BRU": "be",
    "LIS": "pt",
    "GER": "de",
    "MUN": "de",
    "EBS": "ch",
    "VIE": "at",
    "MIL": "it",
    "MCE": "es",
    "MAD": "es",
    "TOR": "ca",
    "NEO": "ca",
    "JPX": "jp",
    "ASX": "au",
    "HKG": "hk",
    "SHH": "cn",
    "SHZ": "cn",
    "TAI": "tw",
    "TWO": "tw",
    "KSC": "kr",
    "KOE": "kr",
    "SES": "sg",
    "MEX": "mx",
    "SAO": "br",
    "TLV": "il",
    "CPH": "dk",
    "STO": "se",
    "HEL": "fi",
    "OSL": "no",
    "PNK": "us",
    "OQB": "us",
    "OQX": "us",
}


# Deterministic venue tiebreak for canonical selection (US primaries first, then
# the main European home venues). ADDV + home-currency dominate; this only breaks
# exact ties. Values are Yahoo exchange codes.
_EXCHANGE_PREF: tuple[str, ...] = (
    "NMS",
    "NYQ",
    "NGM",
    "NCM",
    "PCX",
    "ASE",  # US
    "LSE",
    "GER",
    "PAR",
    "AMS",
    "MIL",
    "MCE",
    "EBS",
    "TOR",
    "VIE",
    "BRU",
    "LIS",
    "IOB",
    "MUN",
    "MAD",
    # Added venues rank after the original ones, so a tie on liquidity never
    # moves an incumbent line; OTC comes last because a depositary line is the
    # secondary listing of its home-venue entity.
    "BTS",
    "JPX",
    "HKG",
    "ASX",
    "SHH",
    "SHZ",
    "TAI",
    "KSC",
    "SES",
    "TWO",
    "KOE",
    "CPH",
    "STO",
    "HEL",
    "OSL",
    "MEX",
    "SAO",
    "TLV",
    "NEO",
    "PNK",
    "OQX",
    "OQB",
)


_FX_ATTEMPTS = 3


def _live_usd_per_major(
    majors: set[str],
    *,
    rate_limiter: RateLimiterProtocol | None = None,
    circuit_breaker: CircuitBreakerProtocol | None = None,
) -> dict[str, float]:
    """USD per 1 major unit via yfinance ``{MAJOR}USD=X`` spot (last close over a
    short window). ``USD`` is 1.0. Each pair is retried like a screener page and,
    when given, shares the screener's rate limiter and circuit breaker so the FX
    calls that follow ~1,300 screener requests respect the same throttle. A
    currency that still fails to resolve is omitted from the result; the caller
    decides what to do about it. Network — injected so tests don't hit it.
    """
    rates: dict[str, float] = {"USD": 1.0}
    for major in majors:
        if not major or major == "USD":
            continue
        rate = _fetch_usd_per_major(
            major, rate_limiter=rate_limiter, circuit_breaker=circuit_breaker
        )
        if rate is None:
            logger.warning("FX resolve failed for %s after retries", major)
        else:
            rates[major] = rate
    return rates


def _fetch_usd_per_major(
    major: str,
    *,
    rate_limiter: RateLimiterProtocol | None,
    circuit_breaker: CircuitBreakerProtocol | None,
) -> float | None:
    def _action() -> float | None:
        if circuit_breaker is not None:
            circuit_breaker.check()
        if rate_limiter is not None:
            rate_limiter.acquire("screener")
        close = yf.Ticker(f"{major}USD=X").history(period="5d")["Close"].dropna()
        return float(close.iloc[-1]) if not close.empty else None

    return retry_with_backoff(
        _action,
        _FX_ATTEMPTS,
        is_valid=lambda rate: rate is not None and rate > 0,
        is_rate_limit_error=is_transient_network_error,
        on_rate_limit=circuit_breaker.trigger if circuit_breaker else None,
        on_success=(lambda _: circuit_breaker.reset()) if circuit_breaker else None,
    )


def _quote_to_listing(quote: dict[str, Any]) -> Listing:
    """Map a screener quote onto the dedup/floor :class:`Listing`. ``exchange`` is
    kept as the Yahoo CODE (NMS/GER/…) for cross-venue grouping + bucketing."""
    return Listing(
        symbol=quote["symbol"],
        exchange=quote.get("exchange"),
        long_name=quote.get("longName"),
        short_name=quote.get("shortName"),
        currency=quote.get("currency"),
        financial_currency=quote.get("financialCurrency"),
        price=quote.get("regularMarketPrice"),
        avg_volume=(
            quote.get("averageDailyVolume3Month")
            or quote.get("averageDailyVolume10Day")
            or quote.get("regularMarketVolume")
        ),
        market_cap=quote.get("marketCap"),
        shares_outstanding=quote.get("sharesOutstanding"),
        net_assets=quote.get("netAssets"),
    )


def _split_gapped(
    listings: list[Listing], fx: dict[str, float]
) -> tuple[list[Listing], list[Listing]]:
    """Separate the lines that pass the existence gate from those with a data gap."""
    real_lines: list[Listing] = []
    gapped: list[Listing] = []
    for lst in listings:
        real = is_real_security_line(derive_metrics(lst, fx))
        (real_lines if real else gapped).append(lst)
    return real_lines, gapped


@dataclass
class PassThroughTickerMapper:
    """Yahoo symbols are already resolved tickers — ``discover`` echoes the symbol."""

    def discover(self, symbol: str, exchange_name: str | None = None) -> str | None:
        return symbol or None


@dataclass
class YFinanceUniverseSource:
    """Builds the ``UniverseBuilder`` exchange/instrument shape from ``yf.screen``.

    There is no artificial per-venue size cap — each query pages to the screener's
    ~10k window (market-cap / net-asset ranked) and dedup + the coarse floor are the
    only reducers. Cross-listings collapse to one canonical listing per entity
    (``dedup=True``); the loose USD floor drops non-instruments only.
    """

    screener: ScreenerClient
    config: UniverseBuilderConfig = field(default_factory=UniverseBuilderConfig)
    max_stocks_per_exchange: int = _MAX_PER_QUERY
    max_etfs_per_region: int = _MAX_PER_QUERY
    dedup: bool = True
    floor_config: IngestionFloorConfig = field(default_factory=IngestionFloorConfig)
    # Injected so tests don't hit the network; ``None`` resolves live FX spot
    # through the screener's shared rate limiter and circuit breaker.
    fx_resolver: Callable[[set[str]], dict[str, float]] | None = None
    # ``(symbol, exchange name)`` of the instruments already active in the
    # universe. They are held to the floor's lower exit band so a name hovering
    # around the entry threshold does not flip between delisted and re-activated.
    member_lookup: Callable[[], set[tuple[str, str]]] | None = None
    _loaded: bool = field(default=False, init=False)
    _exchanges: list[dict[str, Any]] = field(default_factory=list, init=False)
    _instruments: list[dict[str, Any]] = field(default_factory=list, init=False)
    _live_symbols: set[str] = field(default_factory=set, init=False)
    _unjudged_symbols: set[str] = field(default_factory=set, init=False)

    def get_exchanges(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        return self._exchanges

    def get_instruments(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        return self._instruments

    def get_live_symbols(self) -> set[str]:
        """Symbols the screener reported as trading, admitted or not.

        Dedup, the floor and the venue allowlist all drop listings that are still
        live. The builder uses this set to tell those apart from tickers Yahoo no
        longer returns at all, so it does not stamp a delisting return on a line
        that merely left the universe.
        """
        self._ensure_loaded()
        return self._live_symbols

    def get_unjudged_symbols(self) -> set[str]:
        """Symbols the screener returned without a price or company data.

        Nothing can be decided about such a line, so the builder does not count
        it as answered when it looks for a cut-off source answer.
        """
        self._ensure_loaded()
        return self._unjudged_symbols

    def _build_queries(self) -> list[tuple[Any, str, str, int]]:
        """``(query, instrument_type, sort_field, cap)`` tuples.

        Stocks: one query per exchange code, market-cap descending. ETFs: one query
        per unique region, net-assets descending. Scope is enforced downstream by the
        exchange-code allowlist in :meth:`_build_shape`, so a per-region ETF query is
        fine — its out-of-scope results drop there.
        """
        queries: list[tuple[Any, str, str, int]] = []
        for code in _CODE_TO_CONFIG_NAME:
            queries.append(
                (
                    yf.EquityQuery("eq", ["exchange", code]),
                    "STOCK",
                    _STOCK_SORT_FIELD,
                    self.max_stocks_per_exchange,
                )
            )
        for region in dict.fromkeys(_CODE_TO_REGION.values()):
            queries.append(
                (
                    yf.ETFQuery("eq", ["region", region]),
                    "ETF",
                    _ETF_SORT_FIELD,
                    self.max_etfs_per_region,
                )
            )
        return queries

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        quotes: list[dict[str, Any]] = []
        # A failed query aborts the load: skipping it would leave its venue
        # partially populated, and the builder would then delist every active
        # ticker of that venue that the snapshot no longer contains.
        for query, kind, sort_field, cap in self._build_queries():
            quotes.extend(self._paginate(query, kind, sort_field, cap))
        # Every venue holds thousands of listings, so an all-empty answer means
        # Yahoo returned nothing usable, not that the market emptied; reporting
        # it as a completed build would silently freeze the universe.
        if not quotes:
            msg = "screener returned no quotes for any query"
            raise UniverseSourceError(msg)
        self._build_shape(quotes)
        self._loaded = True

    def _paginate(
        self, query: Any, kind: str, sort_field: str, cap: int
    ) -> list[dict[str, Any]]:
        """Page one ranked query with ``offset`` until ``cap`` rows or exhaustion.

        A stable, meaningful ``sort_field`` (size descending) makes offset paging
        deterministic — Yahoo's default order can duplicate or skip rows across pages.

        Raises:
            UniverseSourceError: when a page fails (``screen`` raised
                :class:`ScreenerError`, or a test double returned ``None``). A failed
                page is not the end of the results, so the rows collected so far
                are discarded.
        """
        collected: list[dict[str, Any]] = []
        seen_syms: set[Any] = set()
        offset = 0
        while len(collected) < cap:
            failure: ScreenerError | None = None
            result: dict[str, Any] | None
            try:
                result = self.screener.screen(
                    query,
                    size=_PAGE_SIZE,
                    offset=offset,
                    sort_field=sort_field,
                    sort_asc=False,
                )
            except ScreenerError as exc:
                result, failure = None, exc
            if result is None:
                msg = (
                    f"screener page failed after retries (kind={kind}, "
                    f"sort_field={sort_field}, offset={offset}, "
                    f"rows_collected={len(collected)})"
                )
                raise UniverseSourceError(msg) from failure
            page_quotes = result.get("quotes") or []
            if not page_quotes:
                break
            # Past the ~10k window the screener clamps offset and re-returns the last
            # page; a page with no new symbols means we've hit that wall — stop.
            fresh = [q for q in page_quotes if q.get("symbol") not in seen_syms]
            if not fresh:
                break
            for quote in fresh:
                quote["_kind"] = kind
                seen_syms.add(quote.get("symbol"))
            collected.extend(fresh)
            if len(page_quotes) < _PAGE_SIZE:
                break
            offset += _PAGE_SIZE
        return collected[:cap]

    def _resolve_fx(self, majors: set[str]) -> dict[str, float]:
        """USD rates for every major in ``majors``.

        Raises:
            UniverseSourceError: when a currency present in the data has no rate.
                A listing without a rate has no USD ADDV, which would make it lose
                every canonical-listing comparison and skip the floor, silently
                swapping an entity's primary line for a thin cross-listing.
        """
        if self.fx_resolver is not None:
            fx = self.fx_resolver(majors)
        else:
            fx = _live_usd_per_major(
                majors,
                rate_limiter=self.screener.rate_limiter,
                circuit_breaker=self.screener.circuit_breaker,
            )
        fx.setdefault("USD", 1.0)
        missing = sorted(m for m in majors if not fx.get(m, 0.0) > 0.0)
        if missing:
            msg = f"no USD FX rate for {', '.join(missing)}"
            raise UniverseSourceError(msg)
        return fx

    def _build_shape(self, quotes: list[dict[str, Any]]) -> None:
        # Same ticker can appear in both stock and ETF queries; deduplicate by
        # (symbol, exchange code) before the canonical pass.
        self._live_symbols = {sym for q in quotes if (sym := q.get("symbol"))}
        parsed: list[Listing] = []
        kind_by_key: dict[tuple[str, str | None], str] = {}
        seen_raw: set[tuple[str, str | None]] = set()
        dropped = 0
        for quote in quotes:
            symbol = quote.get("symbol")
            code = quote.get("exchange")
            if not symbol or code not in _CODE_TO_CONFIG_NAME:
                dropped += 1
                continue
            raw_key = (symbol, code)
            if raw_key in seen_raw:
                continue
            seen_raw.add(raw_key)
            parsed.append(_quote_to_listing(quote))
            kind_by_key[raw_key] = quote.get("_kind", "STOCK")

        # USD rates are needed for the anti-junk floor normalization.
        majors = {m for m in (split_currency(lst.currency)[0] for lst in parsed) if m}
        fx = self._resolve_fx(majors) if majors else {"USD": 1.0}

        members = self.member_lookup() if self.member_lookup is not None else set()
        # The previous build's symbols hold their canonical place through a near-tie
        # between venues, so the stored ticker does not flip on 3-month-ADDV noise.
        incumbents = frozenset(symbol for symbol, _ in members)
        # Existence is checked per line BEFORE canonical selection: a data gap on
        # the most liquid venue must not delete an entity a sibling line can carry.
        candidates, gapped = _split_gapped(parsed, fx)
        self._unjudged_symbols = {lst.symbol for lst in gapped}
        survivors = (
            dedup_canonical(
                candidates,
                fx,
                config=self.floor_config,
                exchange_pref=_EXCHANGE_PREF,
                incumbents=incumbents,
                newcomer_venues=_NEWCOMER_VENUES,
            )
            if self.dedup
            else candidates
        )

        schedule_ids: dict[str, int] = {}
        by_exchange: dict[str, list[dict[str, Any]]] = defaultdict(list)
        floored = len(gapped)
        for lst in survivors:
            name = _CODE_TO_CONFIG_NAME.get(lst.exchange or "")
            if name is None:
                continue
            is_member = (lst.symbol, name) in members
            if not passes_floor(
                derive_metrics(lst, fx), self.floor_config, is_member=is_member
            ):
                floored += 1
                continue
            sched_id = schedule_ids.setdefault(name, len(schedule_ids) + 1)
            by_exchange[name].append(
                {
                    "ticker": lst.symbol,
                    "type": kind_by_key.get((lst.symbol, lst.exchange), "STOCK"),
                    "isin": None,
                    "currencyCode": lst.currency,
                    "name": lst.long_name or lst.short_name or lst.symbol,
                    "shortName": lst.symbol,
                    "workingScheduleId": sched_id,
                }
            )

        if dropped or floored:
            logger.info(
                "universe: dropped %d out-of-scope, %d below floor", dropped, floored
            )
        self._exchanges = [
            {"name": name, "workingSchedules": [{"id": schedule_ids[name]}]}
            for name in by_exchange
        ]
        self._instruments = [inst for insts in by_exchange.values() for inst in insts]
        logger.info(
            "yfinance universe source: %d canonical instruments across %d exchanges",
            len(self._instruments),
            len(self._exchanges),
        )
