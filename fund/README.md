# portopt-fund

The deep-agent bridge between LLM agents and the optimizer. Dist **`portopt-fund`**,
import package **`fund`** (src-layout). Fourth member of the `optimizer` uv workspace, alongside
`portopt-core`, `portopt`, and `portopt-db`.

**Load-bearing principle: the optimizer computes candidate portfolios; you choose;
paper tickets only.** Agents emit only structured inputs and enums (constraint sets,
view sets, allocation records (`AllocDecision`, no weights)) — never portfolio
weights, and never a choice between candidates. Weights come from `optimizer` (skfolio), run deterministically
inside `@tool` functions; orders are simulated paper tickets and nothing is sent to a
broker.

Built on [`deepagents`](https://github.com/langchain-ai/deepagents)
(LangChain/LangGraph): an orchestrator delegates to four subagents (economist,
allocator, risk checker, executor) after a step that records your optimisation
inputs. Nothing here is investment advice or portfolio management: the inputs only
set the limits the optimizer works within. Durable state (checkpointer + store)
lives in a dedicated `langgraph` Postgres schema; Alembic stays the sole owner of
`public`.

## Boundary (guarded, load-bearing)

- `fund` **may** import `optimizer` + `portopt_db` — it is the bridge.
- `fund` **must not** import `app` (the ingestion daemon) —
  `tests/unit/hygiene/test_no_ingestion_import.py`.
- `ingestion` / `portopt-db` **must not** import `fund` / `deepagents` —
  held by the existing optimizer-import guards on those packages.
- `deepagents` / `langgraph` live **only** here.

## Commands

```bash
# installs fund editable into the shared venv
uv sync --all-packages --all-extras

cd fund && uv run pytest tests/ -v

fund          # human CLI      -> fund.cli:app
fund-tui      # watch terminal -> fund.tui.app:main
fund-worker   # daemon         -> fund.worker:main
```

These three are the fund container's own entry points; a machine that installed `portopt`
alone (the tool install) has `portopt` and `optimizer` instead. `portopt fund <command>` runs
`fund <command>` in the container and `optimizer [<portfolio-uuid>]` opens `fund-tui` there,
so the commands in this file are typed as `portopt fund ...` on the host.

## Eligible universe

`PortfolioMandate.eligible_tickers` is a hard per-portfolio allowlist; empty means
unrestricted. `fund.tools.eligibility` resolves it once per run (on run, resume and a
weight edit you make, from the current settings) into `Eligibility(allowed, barred)` on
`RunContext.eligible`, and the weighting tools enforce it: `list_universe` returns only
the allowed set, `universe_filter` / `estimate_moments` / `compute_candidates` refuse an
outside ticker, `risk_check` records a `not_eligible` violation and `place_orders` and
a weight edit refuse it. `get_prices` and `get_regime_stats` stay unrestricted. The
benchmark is not automatically eligible.

Set it with `portopt fund mandate set <portfolio_id> --eligible T [--eligible T ...]`
(`--clear-eligible` to lift it) or the Constraints view's "eligible tickers" field. Saving
goes through `apply_action`, which warns once about tickers without a priced instrument
and syncs the portfolio's `mandate:<id>` pins in `pinned_instruments`, so the weekly
universe build keeps the instruments. Add an instrument the Screener never returns with
`portopt add-instrument` (see the ingestion README).

A name is barred with one reason: `no_instrument`, `delisted`, `not_priced`,
`esg:<gics sector>` or `esg_unclassified`. Under ESG exclusions a stock is judged by its
stored sector and an ETF by look-through of its latest `etf_sector_weights` snapshot
against your `look_through_tolerance` (strict 0 by default): commodity and
government / inflation-linked bond ETFs pass, any other fund needs a snapshot no older
than `FUND_ESG_SECTOR_WEIGHTS_MAX_AGE_DAYS` (180) that sums to one within 0.05, or it is
barred `esg_unclassified`. Most corporate and aggregate bond ETFs stay barred, because
their sector data is sparse.

## TUI (`fund-tui`)

A read-first oversight cockpit (Textual): a menu bar and a command bar (`/`) over a
workspace of one to four panels, each with its actions as buttons under its title (the
same actions as the keys, with the same confirmations). From the host, `optimizer` starts the stack and opens
it in the fund container, fund-wide or on one portfolio (`optimizer <portfolio-uuid>`).
Inside the container it is launched directly:

```bash
fund-tui                 # fund-wide landing (Posture)
fund-tui <portfolio-id>  # focus one portfolio
fund-tui --view audit    # open on a view: posture, deliberation, decisions, mandate,
                         # audit, performance, ask, brief, data or stack
```

**Ten views** (menu order): **Posture** (roster + fund strip + focused detail,
incl. the real NAV tile) · **Deliberation** (run replay + live stream) · **Decisions**
(cross-portfolio HITL inbox; a rebalance gate lists its four candidates in id order,
and `a` approves the feasible row you selected behind a confirm naming it) ·
**Constraints** (run settings + risk limits + saved instructions) · **Audit**
(filterable decision timeline, CSV export) · **Performance** (metrics strip + NAV and
drawdown chart + holdings table + drill-down; the chart needs 24 rows and two NAV marks,
else one line of text stands in) · **Ask** (NL Q&A) · **Daily brief** (per-day recap,
markdown export) · **Data** (one row per ingestion job with its last run, progress and
newest start request; `l` launches the selected job and `d` adds an instrument, each
behind a confirm that names the command, and a job with options opens a form first; the
job runs in the scheduler while the cockpit stays open, the keys are write actions that
are disabled while the database breaker is open, and Ask has no data-job action) ·
**Stack** (the database state and how the cockpit was launched; `s`
start, `h` stop, `m` migrate, `c` setup, `i` status, each behind a confirm: the cockpit
closes, `optimizer` runs the matching `portopt` command in the same terminal and
reopens it (not after a stop), and a cockpit opened any other way says which `portopt`
command to run).

**GP** (price chart) is an eleventh function, in the menu's Markets group. Type `GP NVDA`
in the command bar, or link an instrument first: the chart follows the workspace's
linked ticker (the Yahoo symbol of the listing you picked) and shows one panel at a time.
It draws the stored daily bars, split and dividend adjusted, as candles over a volume
pane or as a line or an area, with a log scale and a comparison with the portfolio's
benchmark, both rebased to 100. It reads five years, opens on `1Y`, and `MAX` reads
every stored bar. Charts, GP's and the Performance NAV chart alike: the wheel zooms about
the pointer, a drag pans, a click pins the crosshair and its readout, `←`/`→` move it,
`+`/`-` zoom, `0` shows everything, and the buttons above the plot set the range
(`1M 3M 6M 1Y 5Y MAX`); the charts of FA, ECO, FX, TABLE, RISK and PORT take the same. A chart smaller
than 24 columns by 6 rows is replaced by one line of text. Charts only read and draw.

**SEC, DES, FA and ANR** are the twelfth to fifteenth functions, in the menu's Markets
group, one panel each. Like GP they follow the workspace's linked ticker (type `FA NVDA`,
or link an instrument first) and show what is stored for that listing. They only read:
every query runs in a `READ ONLY` transaction with a 5-second limit, and nothing is
converted between currencies (a `GBp` quote reads `pence`). A header gives how long ago the
data was stored and flags it `stale` after 4 days (profile, analysts) or 10 days
(statements, valuation, estimates, surprises). An unknown symbol, a listing with nothing
stored and a delisted listing each get a sentence, and a failed read says so and waits for
`r`, which reads again on all four. **SEC** is the hub: a row each for GP, DES, FA, ANR,
HDS, INS, OMON, FIL, N and EVT, and for an ETF also HOLD and MIX, with what is stored and
the age of its data (`none stored` for an empty domain); `↑`/`↓` move and `enter` or a
click opens that function on the same symbol. **DES** is the profile (identity, quote and
valuation, ownership and risk, the business summary), scrolled with the arrow, page, `Home`
and `End` keys; a fund also gets an `ETF facts` block (family, category, expense ratio,
assets, net asset value and turnover, stale after 10 days). **FA** is the
financials: `1` to `6` choose the income statement, balance sheet, cash flow, valuation
panels, estimates or surprises, `y` shows annual and `m` quarterly periods, and `g` charts
the selected line item over its periods (the panel needs 24 rows; `Escape` closes it). Each
line item is spelled in its own unit (money scaled `K`/`M`/`B`/`T`, per share, count, ratio,
percent); one the catalogue does not know prints raw with `unit not known`. **ANR** is the
analysts: the rating distribution of each stored snapshot, the price target against the
current price and the rating changes, 25 a page (`n` and `p`) from the newest 200.

**HDS, INS, OMON, FIL, N and EVT** are the sixteenth to twenty-first functions, in the
menu's Markets group, one panel each. They read on the same
terms as SEC to ANR (a sentence for an unknown symbol, a listing with nothing stored and a
delisted listing; `r` reads again; a missing figure prints `-`) and flag data `stale` after
4 days (holders, insiders, news judged on the last fetch, events) or 10 days (options,
filings). **HDS** is the holders: the ownership summary and the institutional
and fund holders, 100 of each, largest first. **INS** is the insiders: the six-month
summary, the roster and the newest 200 transactions, 25 a page (`n` and `p`); a
transaction's value is in US dollars whatever the listing's currency, a holder's value in
the listing's quote unit. **OMON** is the options: the newest stored snapshot as a strike
ladder, calls left and puts right, one expiry at a time (`1` to `8`, `n` and `p`). **FIL**
is the filings: the newest 200, 25 a page, and `1` to `7` limit the table to one form.
**N** is the news: the newest 100 headlines, and `enter` or a click reads one article as
plain text with chips for up to 24 other instruments that carried it. **EVT** is the
earnings dates, dividends and splits.

**HOLD and MIX** are the twenty-second and twenty-third functions, in the menu's Markets
group, one panel each. They follow the linked ticker and read stored ETF data only, flagged
`stale` after 10 days. **HOLD** lists the newest stored holdings of the ETF (rank, symbol,
name and weight). **MIX** shows its asset classes, sectors, valuation ratios and the
duration, maturity and credit ratings of its bonds, each section under its own date. While a
share is linked, both stay on the last ETF and say so. `enter` or a click on a holding that
is in the universe opens `DES` on it; any other says it is not in the universe.

**TICKETS** is the twenty-fourth function, in the menu's Fund group. It follows the
portfolio picked in the header and shows its paper tickets, newest first (at most 100), and
for the open one its lines, the sold-out names, the drift and the narrative. `↑`/`↓` move,
`enter` or a click opens a ticket or a ticker's `DES` (a ticker no listing carries says it
is not in the universe) and `r` reads again. It only reads.

**ECO, FX, MKTS, TOP and CAL** are the twenty-fifth to twenty-ninth functions, in the
menu's Macro group, between Markets and Research. They are market-wide: none follows a
ticker, and each shows one panel at a time. Their titles are Economy, Currencies, Market
summary, Macro news and Calendars. They read on the same terms as the screens of the
Markets group (`READ ONLY`, a 5-second limit, no currency conversion); `r` or `Reload`
reads again, and old data is flagged `stale` with its age.

**ECO** lists 18 stored economic series in groups (rates, credit and volatility, leading
indicators, recession, growth, dollar), each with its latest value, unit, observation date
and the change since the previous observation and since a year earlier, in the series' own
unit; a series with nothing stored prints `-`. **FX** lists the stored currency pairs (at
most 100) as `1 GBP = 1.1545 EUR`, with the change in percent since the previous rate, a
month and a year earlier; no rate is inverted. On both, `↑`/`↓` move and `enter` or a
click opens the row's history as a chart under the list, on five years at first and from at
most the newest 5,000 observations; `escape` or `Close chart` closes it. Data is `stale`
after 4 days, a monthly series after 40.

**MKTS** has two chips, `Quotes` and `Sectors`. Quotes are the newest stored index,
rate, commodity, currency and crypto quotes, grouped by market, with price, change, change
percent and market state; their currency is not stored, and the header says so.
Sectors show one region at a time (`US GB DE FR IT ES SE CA`), with market weight and
company count only where stored. `enter` or a click on a sector opens its industries and
largest companies below, and `↑`/`↓` and `enter` then act on the companies: one that is in
the universe opens `DES`, any other says it is not. `escape` or `Close detail` closes the
sector. Data is `stale` after 10 days.

**TOP** lists the newest 200 stored macro news items, 25 a page (`n` and `p`, or `Previous`
and `Next`), with time (UTC), publisher, themes and title. Click a chip to narrow the list:
`All`, monetary policy, growth, credit, yield curve, sector rotation, volatility,
commodity inflation, geography or business cycle. `enter` or a click on a headline shows
the article below: its full text, else its snippet, cut at 20,000 characters, with the
link written as text and never opened; `PageUp`, `PageDown`, `Home` and `End` scroll it.
`r` also returns to the first page. News last fetched more than 4 days ago is `stale`.

**CAL** shows one calendar at a time (earnings, IPOs, splits or economic events, `1` to
`4`) for the next 7 days, the next 30 or the past 7 (`w`), 25 rows a page, flagged `stale`
after 10 days; a click or `enter` on a row with a ticker links the workspace to it when
the ticker is a stored listing.

**RISK and PORT** are the thirtieth and thirty-first functions, in the menu's Analytics
group, one panel each, and read well side by side. They take no instrument: both follow the
portfolio picked in the header and analyse the same thing. The source chips (or `s`) choose
what you hold, one of the four candidates of the latest run that stores them or `From OPT`
(see below), and `1Y 3Y 5Y MAX` (or `w`) how far back to look. The figures apply today's weights, held
constant, to stored prices: a simulated history, not what the portfolio did (that is
**Performance**), and the header says so. Holdings are weighted at market value with cash,
which earns nothing; a book that cannot be marked uses the weights it was bought at, and
says so. Prices are converted to the portfolio's base currency, and a holding with no
usable price or exchange rate is left out and named. The history is the one every holding
shares: when a young holding cuts it short the header names it, `x` leaves it out (the
others are scaled up, cash unchanged) and `X` puts all back. Under 20 shared days there are
no figures, and prices older than 4 days are flagged `stale`. **RISK** shows one-day value
at risk and expected shortfall at 95% and 99% (the 99% ones from 100 days), with amounts
for your holdings, volatility, maximum drawdown, each holding's share of the risk (`m`
switches between volatility and expected shortfall) and a drawdown chart. **PORT** shows
the return a year, volatility, Sharpe and Sortino (zero risk-free rate), drawdown, best and
worst day, beta and tracking error against the portfolio's benchmark, the growth of 100, a
rolling 6-month chart of volatility, Sharpe or beta (`m`, from more than 126 days), what the
portfolio is made of (`c`: asset class, sector, currency) and which holdings or sectors
earned the average yearly return (`h`). A benchmark with a shorter history is compared from
its first day, where the growth chart then starts both lines. The arrow, page, `Home` and
`End` keys scroll, `r` or `Reload` reads again, and the screens only read.

**LIST, CORR, EST and VIEWS** are the thirty-second to thirty-fifth functions, in the menu's
Analytics group, one panel each. They take no instrument: all four work on one source, a saved
list, what you hold or a candidate of the latest run that stores them (the source chips or
`s`; `l` or the `List:` chip picks a list), over `1Y 3Y 5Y MAX` (`w`). They share that choice,
which is separate from that of RISK and PORT. A list needs no portfolio: prices are in the header
portfolio's base currency, else EUR, and are flagged `stale` after 4 days. On opening, the
screens take your holdings, else the first candidate, else the list used last in this
session, else the first list by name. `r` or `Reload` reads the lists and prices again.

**LIST** shows one row for each name: ticker, name, currency, first and last price date, days
without a price, and average return and volatility a year. Each name's figures use its own
history, so a young listing shortens no other; they need 20 daily returns, and another
market's holiday counts as a day without a price. A name without prices stays listed with
the reason. `↑`/`↓` move, and `enter` or a click opens the instrument (a ticker no listing
carries says it is not in the universe). Lists are made and changed here, each key also a
button: `c` new, `m` rename, `d` delete (behind a confirm), `+` add by name or ticker, `i`
add the linked instrument, `-` remove the row under the cursor. With your holdings or a
candidate shown, only `c` applies. List names are unique and at most 40 characters, and a
list holds at most 200 names. Lists are kept in the LangGraph store, belong to no portfolio
and are not audited; the screen says when they cannot be saved.

**CORR** shows a heatmap of correlation or, on `v`, covariance a year over the days the names
share, beside the grouping tree that orders them. `m` takes the next similarity (Pearson,
Kendall, Spearman, Gerber covariance, distance correlation, mutual information) and `h` the
next grouping (Ward, single, complete, average, weighted, centroid, median); the cells are
always the sample figure, whatever ordered the names. The arrows or a click choose a cell,
which is read out with both names and its sign; a negative cell carries a minus sign as well
as its colour. With more names than the screen has rows, each row is a group and its cells
are averages; `enter` or a click on a group's label opens it and `Backspace` returns. `x`
leaves out the names that cut the shared history short and `X` puts all back. A name whose
price never moves is left out and named, and under 20 shared days there are no figures.
Distance correlation is slow, so it is greyed above 50 names and Pearson is used instead; it
and mutual information ignore the sign, so opposite movements look alike. Figures are
computed off the interface, and again only when an input changes.

**EST** sets estimation methods side by side over the days the names share: a table of
volatility a year under each risk method, with the average correlation, then one of return a
year under each return method, each with a portfolio row for your holdings or a candidate.
The risk methods are sample, Ledoit-Wolf, OAS, shrunk, exponentially weighted (EW), regime
EW, Gerber, graphical lasso, denoised and detoned; the return methods are sample, shrunk, EW
and equilibrium. It opens with the sample return and with sample, Ledoit-Wolf and EW risk; a
click on a method's chip, or the chooser on `m`, switches methods on and off. `*` marks the
methods behind the run's candidates, or the default ones, and the screen says which. A method
that cannot run says so in its column (the EW ones need 40 shared days), graphical lasso is
greyed above 300 names, equilibrium returns use equal weights for a list, and the screen says
when the shrunk return spreads the names further apart than the sample one. `x`, `X` and the
20-day floor work as on CORR.

**VIEWS** applies views you type to the names and shows each name's return and volatility a
year before and after, with a portfolio row for your holdings or a candidate. `c` opens a
form that offers only what the kind of figure allows: return, volatility, correlation, skew,
kurtosis, value at risk or expected shortfall (the last two for one day, at 95%). A return
view is about a name or a sector, alone or against another; a correlation takes two names. A
shortfall can only say `is`, the others `is`, `at least` or `at most`, and the figure may be a
multiple of the one before, except when two returns are compared. `↑`/`↓` move among the views
(past the first and last they scroll) and `d` removes one. `m` switches between two methods.
Entropy pooling re-weights the days of history until the views hold, and says how many days
still count. Black-Litterman moves an estimate part of the way towards them: it takes only
return views that say `is` (it is greyed, with the reason, otherwise) and starts from the
candidates' estimates or from equilibrium returns (`z`). When the views cannot be met the
screen names them and shows no "after": a figure beyond anything in the history, views that
cannot hold with it, or one Black-Litterman does not take. A view on a name the source lacks
or has left out is dimmed with the reason. The views of a saved list are saved with it; those
on holdings or a candidate last until the cockpit closes and are never written.

**OPT** (Optimisers) is the thirty-sixth function, in the menu's Analytics group, one panel.
It takes no instrument and shares the source, window and left-out names of LIST, CORR, EST and
VIEWS. On a candidate its rows choose among every name the run's candidates were chosen from,
and the header says how many. A row is an optimiser with its own settings; the screen starts
with the four behind the run's candidates (HRP, Mean-risk, Min variance, Risk parity),
computed with the run's own settings and solve over your window, so their weights can differ
from a run's. `c` adds a row (mean-risk, robust mean-risk, risk budgeting, max
diversification, robust CVaR, benchmark tracker, HRP, HERC, Schur, nested clusters, stacking,
inverse volatility, equal weight or random), `m` or `enter` edits it, `d` removes it behind a
confirm and `h` puts the fund's four back; at most 12 rows, one set for every source. A
setting that would not act on a row is greyed with the reason. With a profile a row starts
from its floor, cap, most names and share to invest, where its optimiser takes them, and the
four also from what their candidate takes; without one a row is long only, fully invested and
uncapped, its estimates sample returns with Ledoit-Wolf risk. Sector limits are typed on the
row (a fund counts by its sector weights), a cost or a turnover limit is measured from the
source's weights (a list has none), and a row can use the views typed on VIEWS as its
estimates.

Each row shows return, volatility and Sharpe over all the shared days and held out (fitted on
the first three quarters, measured on the last; the header says how long), the largest weight
and `● n` when it breaks n limits of the profile; a source with weights has a first line
`now`. `↑`/`↓` or a click choose a row, whose settings, broken limits, worst drawdown, CVaR
95%, names held (from 0.1%), effective names and weights are under the table (`PageUp`,
`PageDown`, `Home` and `End` scroll them). A row that cannot be computed says why: too short a
shared history (under 20 returns, under twice as many returns as names, or under half the
names' median history), a limit no weights can meet, views the source cannot give, no
benchmark for the tracker, or too many names (robust CVaR above 30,000 names × days, Gini mean
difference above 25 names, a most-names limit on more than 100 names). `x`, `X`, `s`, `l` and
`w` work as on CORR, and `r` reads and computes everything again. The rows are kept in the
LangGraph store, are not audited and are the only thing the screen writes; nothing on it
reaches a run, a candidate or a mandate.

**FRONT** (Frontier) is the thirty-seventh function, in the menu's Analytics group, one panel.
It takes no instrument and shares the source, window and left-out names of LIST, CORR, EST,
VIEWS and OPT. It draws the efficient frontier of those names on a risk measure (`z`; Gini
mean difference is not offered): portfolios from the least risk to the most return within
limits that start from the profile (`c`), without limits (`j`), held out (`h`: fitted on the
first three quarters, measured on the last) and by estimate (`m`: sample, Ledoit-Wolf,
exponentially weighted), each curve marked by a letter. Each OPT row is a numbered point, the
source's own weights are `N` and each name is a dot, all measured the same way on history
(average return a year against the chosen risk). Marks that would cover each other are left
out, and the list under the chart has every row. `←`/`→` or a click walk the main curve, and
the point's weights are listed under the chart. Curves are computed one at a time; a
most-names limit makes them slow, so held out then starts off, and a curve too slow to try says
why. The only thing it writes is its risk measure and limits, saved with the OPT rows.

**Open on RISK**: `v` on OPT (the row under the cursor) or on FRONT (the point under the
cursor) shows those weights on RISK, and PORT offers them as **From OPT**. It is a copy made at
that moment with the names and period it was fitted on, so it opens on the same history even
when a young name got no weight, and both screens say the weights were fitted on the history
shown. One copy is held, only while the cockpit is open, and another header portfolio drops it.
Without a portfolio it is in EUR with no benchmark; it never shows amounts.

**TABLE** (database browser) is the thirty-eighth function, in the menu's Research group, one
panel at a time. It lists the 71 tables of the `public` and `langgraph` schemas under their domain
group, each with the planner's estimated row count (`~33.0M`; a table never analysed shows
its exact count while small and `unknown` otherwise), its size and a one-line description,
with a search box; a click or Enter opens the table in a grid in the same panel. The grid
reads 50 rows a page by key, never by offset (`n` and `p` page), sorts on a header click,
filters (`f`, one chip per filter, removed by a click), chooses its columns (`c`) and shows
the columns hidden by default (`h`: every JSON and binary column and a few free-text ones,
which are never exported). A cell that holds an instrument shows its ticker and a click
loads it into the workspace; `This instrument` filters the table to the linked one. `g`
charts one numeric column against the table's date column once the filters leave one value
per date, and `e` exports the view to `FUND_EXPORT_DIR` as CSV (at most 100,000 rows; a
cell that a spreadsheet would read as a formula is written as text). The header gives the
table's latest date and marks a daily table as stale when it trails the newest price bar by
more than five days. `Escape` goes back to the list. TABLE only reads: every query runs in
a `READ ONLY` transaction with a 5-second limit, and on a table of over a million rows only
a column that leads an index can be filtered or sorted, behind a plan check that refuses a
full scan; it adds no index.

**Ask** classifies each turn `query | action`. A query is answered from `fund.observe`
reads summarized by a **lazily-built** model on a worker thread (no model ⇒ a status
line, never a crash). An action (decision verbs only — approve / reject / killswitch /
freeze / re-arm / run / steer) routes through the shared `apply_action` **confirm +
audit** path; an ambiguous target asks a disambiguation follow-up first — **never silent
execution, never on a guess**. Approving a rebalance gate is refused in Ask, which points
to Decisions: choosing a candidate happens there. `e` exports the conversation to
markdown.

**Help** opens on `?` and `F1` (F1 fires even while the Ask input holds focus). Status is
always **dot + label**, never colour alone.

Every data surface reads through the agent-stack-free `fund.observe` seam; the model and
the `optimizer`/`skfolio` performance tracker are lazy-imported inside workers / method
bodies, so `import fund.tui.*` stays agent-stack-light (guarded in `test_tui.py`). The
reads behind `ECO`, `FX`, `MKTS` and `TOP` are in `fund/observe_macro.py`; behind them are
the result types of `portopt_db/macro_views.py` and the read-only repositories of
`portopt_db/repositories/macro_views/`, which write nothing and never hand on a non-finite
figure.
