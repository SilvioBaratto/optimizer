"""yfinance market-data integration: facade, sub-clients, and resilience primitives."""

from ._base import BaseClient, RequestLostError
from ._config import configure_yfinance
from ._facade import YFinanceClient, get_yfinance_client
from .infrastructure import (
    CircuitBreaker,
    LRUCache,
    RateLimiter,
    RequestOutcomes,
    is_no_data_error,
    is_rate_limit_error,
    is_symbol_not_found,
    is_transport_error,
    record_failure,
    retry_with_backoff,
    track_request_outcomes,
)
from .infrastructure.dividend_guard import install_dividend_guard
from .infrastructure.token_guard import install_token_guard
from .market import SearchClient
from .news import (
    ArticleResult,
    ArticleScraper,
    CountryNewsFetcher,
    MacroNewsFetcher,
    MacroTheme,
    NewsClient,
    fetch_ticker_news,
    fetch_yahoo_news,
)
from .protocols import (
    AnalysisClientProtocol,
    ArticleScraperProtocol,
    CacheProtocol,
    CircuitBreakerProtocol,
    CorporateActionsClientProtocol,
    FinancialsClientProtocol,
    HoldersClientProtocol,
    MetadataClientProtocol,
    RateLimiterProtocol,
    ScreenerClientProtocol,
    SearchClientProtocol,
    YFinanceClientProtocol,
)
from .screener import ScreenerClient
from .ticker import (
    AnalysisClient,
    CorporateActionsClient,
    FinancialsClient,
    HoldersClient,
    MetadataClient,
)

# Installed on import so that code reaching Yahoo without building a client is
# covered too.
install_token_guard()
install_dividend_guard()

__all__ = [
    "AnalysisClient",
    "AnalysisClientProtocol",
    "ArticleResult",
    "ArticleScraper",
    "ArticleScraperProtocol",
    "BaseClient",
    "CacheProtocol",
    "CircuitBreaker",
    "CircuitBreakerProtocol",
    "CorporateActionsClient",
    "CorporateActionsClientProtocol",
    "CountryNewsFetcher",
    "FinancialsClient",
    "FinancialsClientProtocol",
    "HoldersClient",
    "HoldersClientProtocol",
    "LRUCache",
    "MacroNewsFetcher",
    "MacroTheme",
    "MetadataClient",
    "MetadataClientProtocol",
    "NewsClient",
    "RateLimiter",
    "RateLimiterProtocol",
    "RequestLostError",
    "RequestOutcomes",
    "ScreenerClient",
    "ScreenerClientProtocol",
    "SearchClient",
    "SearchClientProtocol",
    "YFinanceClient",
    "YFinanceClientProtocol",
    "configure_yfinance",
    "fetch_ticker_news",
    "fetch_yahoo_news",
    "get_yfinance_client",
    "is_no_data_error",
    "is_rate_limit_error",
    "is_symbol_not_found",
    "is_transport_error",
    "record_failure",
    "retry_with_backoff",
    "track_request_outcomes",
]
