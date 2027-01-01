# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This section covers the dependency refresh of 2026-11 (`feature/dependency-refresh-2026-11`),
the second pass over the packages that no `pyproject.toml` declares (`feature/bump-transitive-refresh`)
and the dependency updates merged since 0.2.0. Versions are given as they were in 0.2.0 and
as they are now; the 0.2.0 section below keeps the pins as they were when it was written.
The entries under Security affect privacy or configuration and come first.

### Security

- **ingestion**: the log redaction (`redact_secrets` and the `SecretRedactingFilter` on
  every ingestion log handler) now also masks the password of a `scheme://user:password@`
  URL, which a driver or compose error can quote whole. Query-string keys were already
  masked.
- **fund**: the daemon log no longer shows the `HTTP Request: <method> <url>` lines of
  the SDKs that use the `httpx2` stack (`openai`, which also serves OpenRouter and Azure
  OpenAI, `anthropic`, `langsmith` and, from 2.0, `huggingface-hub`). The line carries the
  full URL, so a query string or credentials in a base URL reached the log on every
  model call. `silence_http_request_logs` now also covers `httpx2` and `httpcore2`.
  Log files written before this fix may already contain such lines: review them and
  rotate or delete the ones that do.
- **fund**: `build_chat_model` now refuses to build a chat model for any provider while the
  environment variable `LANGSMITH_GATEWAY` is set to anything but `false`, `0`, `no` or empty.
  The LangChain packages read that variable and, when a model has no explicit endpoint, send
  its prompts and the provider API key to the LangSmith gateway instead of the provider's own
  host. That applies to `openai` (without `OPENAI_BASE_URL`), `anthropic`, `google` and
  `aws`, and, from `langchain-groq` 1.2, to `groq`. `openai` with a base URL, `openrouter`,
  `microsoft`, `ollama`, `nvidia` and `huggingface` do not use it. The variable is unset
  unless somebody sets it, and this repository never sets it, but the check fails closed:
  if you set it on purpose for other tools, unset it for the fund process. The error does not
  repeat the value, because a gateway URL can carry credentials (REQ-FUND-027;
  `docs/integrations.md`, `.env.example`).
- **fund**: usage telemetry to NVIDIA is switched off. `langchain-nvidia-ai-endpoints` 1.5.0
  sends hourly, content-free usage totals (request, token and error counts, latency buckets,
  connector and model family) to NVIDIA by default when it talks to the hosted API; a
  self-hosted NIM sends nothing. The `nvidia` builder now passes
  `usage_telemetry_enabled=False`, which also wins over the SDK's own
  `NVIDIA_USAGE_TELEMETRY_ENABLED` variable (REQ-FUND-026).
- **deps**: `certifi` 2026.10.23 -> 2026.11.20 removes five root certificates from the bundle
  (Buypass Class 2 and Class 3, QuoVadis Root CA 1 G3 and 3 G3, Certigna Root CA). A host
  whose chain ends in one of them fails TLS verification until it moves to a root that is
  still included. `portopt setup --corp-ca` still adds the operating-system roots on top of
  certifi. `pydantic-settings` 2.16.3 no longer follows symlinks that leave a `secrets_dir`
  (this project sets none), and the `psycopg2-binary` 2.9.13 wheel bundles libpq 17.11 and
  OpenSSL 3.5.8 and rejects over-long int64 array elements instead of overflowing a buffer.
- **fund**: no new telemetry reaches the daemon from the SDK moves, and tests now pin that.
  `anthropic` 2.x can emit OpenTelemetry spans and trace headers, but only through a tracer
  provider the process registers; the fund registers none and the lock holds only
  `opentelemetry-api`, so nothing is recorded or sent (`ANTHROPIC_OPEN_TELEMETRY=false`
  switches it off if one is ever added; REQ-FUND-029). `groq` 1.3 reads `GROQ_CUSTOM_HEADERS`
  and adds those headers to every Groq request; nothing here sets it, and a test pins the exact
  headers a Groq request may carry (REQ-FUND-030). The `google` provider never asks Google's
  auth library for Application Default Credentials (REQ-FUND-032). `hf-xet` 1.7 and later
  report each Hugging Face transfer to the Hub, but the chat path never loads it
  (REQ-FUND-037). A new guard keeps the network-capable development tools (`virtualenv`,
  `nodeenv`, `pip-audit`, `pre-commit`, `pyright`) out of everything that ships
  (`tests/test_lockfile_dev_tooling_isolated.py`).
- **fund**: the portfolio-manager, profiler and Ask agents can no longer write, edit or delete
  a file whose path has a dot-prefixed part (`/.git/config`, `/docs/.x.md`,
  `/code/fund/.hidden.py`). Their one permission rule denies writes to `/**`, and `deepagents`
  matches globs without the dotfile flag, so the rule never matched such a path; in a scripted
  run the Ask agent wrote, edited and deleted them. The writes landed in the virtual backend
  (the staged copies and scratch), never in the checkout. A glob cannot cover a path of any
  depth, so the backend now refuses the three mutating calls itself (REQ-FUND-038). The
  offloaded history and tool results use plain names and are unaffected.
- **fund**: the `huggingface` provider switches the Hugging Face hub's telemetry off. With it
  on, `huggingface-hub` 2.x put the name of the AI agent harness it runs under and the installed
  torch version into the user agent of every request, and fetched the harness list from
  huggingface.co (REQ-FUND-039).
- **fund**: `GROQ_LOG`, `OPENAI_LOG` and `ANTHROPIC_LOG` set to `info` or `debug` no longer
  bring the `HTTP Request: <method> <url>` line back after `silence_http_request_logs` ran.
  Each SDK sets its own logger and the `httpx` logger of its stack when it is first imported,
  which happens after the entry point silenced the loggers, and at DEBUG the SDK logger
  writes the URL, the response headers and the whole request body, which is the prompt.
  `build_chat_model` now undoes that once the model is built (REQ-FUND-028).
- **fund**: the `google` provider is always the Gemini Developer API. An ambient
  `GOOGLE_GENAI_USE_VERTEXAI=true` (or `GOOGLE_GENAI_USE_ENTERPRISE=true`) used to turn the
  model into a Vertex AI client even though an API key was passed, which put Application
  Default Credentials and the metadata server on the request path (REQ-FUND-041).
- **deps**: security fixes in packages that the lock pulls in: `websockets` 17.4 rejects a
  message split into more than 4096 frames (a memory-exhaustion attack; this repository opens
  no WebSocket itself, and `WEBSOCKETS_MAX_FRAGMENTS` tunes the limit), `lxml` 6.1.3 no longer
  resolves external parameter entities by default (reached through yfinance's `read_html`),
  `ormsgpack` 1.13.1 no longer spends memory and time on truncated MessagePack arrays (the
  LangGraph checkpoints), `botocore` 1.44 refuses bearer-token authentication on a plain-HTTP
  endpoint, `markdown-it-py` 4.3.0 and `mdit-py-plugins` 0.7.0 carry security releases (unused
  here), and `wcmatch` 13.0.2 keeps the fix for the ReDoS in 11.x.
- **deps**: `wcmatch` 12.0.4 → 13.0.2 (with `bracex` 3.2.4 → 3.4) fixes CVE-2026-141598: a
  pattern with several `**` could take very long to reject a long path. `deepagents` matches
  the agents' filesystem rules with it. Over 314,874 pattern and path cases under the flags
  it uses, nothing stopped matching, and only `*` and `***` newly match the empty path, which
  no file has.
- **CI**: the `lint` job's `pip-audit --strict` ignores PYSEC-2026-4403 to PYSEC-2026-4406,
  four advisories published on 2026-12-12 against `orjson` 3.13.0. No fixed release exists
  (3.13.0 is the newest and the advisories list no fixed version), and `langgraph`,
  `langgraph-checkpoint-postgres` and `langsmith`, all in the fund container, require
  `orjson`, so the audit could not pass otherwise; it reports nothing else. The exposure is
  that container's serialisation: `dumps()` can write past its buffer for crafted lists,
  tuples and nested arrays (4404, 4406), `loads()` can reuse a cached key for two keys with
  the same hash (4403) and can read a released `memoryview` (4405, which needs code that
  passes one). `tests/test_pip_audit_advisory_ignores.py` pins the four ids and fails as
  soon as `uv.lock` pins another `orjson`, so the ignores are re-audited with the next
  release instead of staying for good.

### Fixed

- **fund**: the cockpit no longer lets a library's own printing reach its screen. SciPy's
  mixed-integer solver, which an `OPT` row with a most-names limit uses, could write a
  line of its own over the cockpit. While the cockpit is open, what native code writes to
  standard output is dropped.
- **fund**: the list of tables on the `TABLE` screen no longer scrolls sideways after the
  panel narrows, or after it was filled while another screen was on show. The Description
  column now shrinks to the width the panel has.
- **tests (fund)**: the test of the job heartbeat now waits for the second pulse. It slept for
  0.15 s and expected two pulses by then, so a busy CI runner could fail it.
- **fund**: Ask is now told to calculate straight from figures and terms you write in your
  message, and to say that the result rests on your message. It could refuse a simple total,
  because the records you quoted were not in the application and it treated using them as
  inventing a figure. Where the question also concerns data the application holds, it is told
  to say where that data differs.
- **fund**: Ask is told to write its working before a total, and to take any count from the
  items it names. With the default model it often wrote a total first and then made the
  working agree with it, so sums of figures you typed came out wrong. This makes wrong totals
  rarer but does not rule them out, so check a total before you use it.
- **fund**: Ask now tries to answer when it reaches its step limit. A search for something
  the application does not hold, or a long question about how it works, could use every step,
  and everything Ask had read was then thrown away for "I ran out of steps". On the last step
  the model is now told to answer from what it has read; if it searches anyway, you still get
  that message. An answer that arrives on that step is no longer discarded.
- **fund**: After a question was cut off in the middle of a search, for example by the time
  limit, the next one no longer replays the earlier steps as if they were new, or hands back a
  previous answer when it has none of its own.
- **ingestion**: the universe build no longer reports a cut-off Yahoo answer when it has
  dropped listings itself. The check that stops a mass delisting counted every ticker its
  own steps left out (a second listing of a company, a listing under the size floor, a fund
  now listed as a fund rather than a stock), so it could skip a venue on every run and keep
  stale and duplicate listings active for good. It now counts only tickers Yahoo did not
  return, or returned without a price or company data. The next build may mark a backlog of
  such listings as delisted, with no delisting return, so their price history is unchanged.
- **ingestion**: price bars keep the dividends that `yfinance`'s price repair took for double
  listings. The repair removed one of any two payments of near-equal size up to 17 days apart,
  and its price adjustment with it, so daily and weekly payers, and funds with a second December
  distribution, lost the dividend on the bar and showed the ex-date drop as a loss. A payment
  within 3 days of its twin is still removed as a double listing, unless such close pairs
  recur. Bars already stored are corrected by the next full fetch.
- **ingestion**: one refusal of Yahoo's login token no longer keeps itself going. `yfinance`
  fetched a new token after any reply of 400 or more, a plain "not found" included, and kept
  the text of a refused token request as the token; a long sweep was refused and then asked
  again on every request, so profiles, holders, options and the screener failed for hours.
  The token is now replaced only when Yahoo rejects it (401, 403), and a reply that is not
  a token (a refusal, an error body or a web page) is discarded. When neither of the
  library's two ways of signing in gets a token, none is asked for during a pause of
  2 minutes doubling up to 30, and the client's circuit breaker pauses the workers.
- **ingestion**: a profile built while one of its requests failed is no longer stored, so a
  half-answered `info` cannot blank the stored market figures. It is fetched again by the
  next run.
- **fund**: closing the cockpit while a background repaint was still reading no longer
  ends it with an error. The read's result is now dropped, as a late timer tick already
  was.
- **fund**: the executor now reads the run's candidate weights itself with a read-only
  `get_candidates` tool, instead of receiving them retyped in the orchestrator's brief. A
  garbled copy made the executor report transcription defects and the orchestrator send the
  allocator back for a re-report that could not recover the original universe; the re-run
  replaced a 32-name candidate set with a 12-name one and the run ended incomplete at its
  step limit. The tool takes no argument, so the model can name neither another run nor a
  weight, and it records nothing and picks nothing. What a paper ticket places is unchanged:
  only the candidate the user names at the gate reaches it, with the weights of the stored set.
- The folded menu of a short terminal now scrolls inside the screen instead of running past
  its bottom edge.
- The `SEC` summary read now counts the stored holders, insiders, options, filings, news
  and events as well as the profile, statements, estimates and analyst data, so a listing
  that stores only some of them (only filings, say) is no longer reported as having
  nothing stored.

### Added

- **fund**: `v` (`Open on RISK`) on `OPT` and `FRONT` shows the row, or the point of the main
  curve, under the cursor on `RISK`, and `PORT` offers the same source as `From OPT`; both say
  `From OPT: <row or frontier point>. Fitted on the history shown.` It is a copy of the weights
  with the names and period they were fitted on, so a young name that got no weight still sets
  the history, and it opens over the whole of that period. With a header portfolio its base
  currency and benchmark apply; without one it is shown in EUR with no benchmark. No money
  amounts are shown either way. One copy is held at a time, in memory only: nothing is saved,
  and another header portfolio drops it. The own weights of a source (`now`) are not opened.
- **fund**: `FRONT` (`Frontier`), a new screen in the Analytics menu, thirty-eight functions in
  all; it takes no instrument. It draws the efficient frontier of the source, window and
  left-out names of the list screens, on a risk measure chosen with `z` (Gini mean difference
  is not offered). The curves are the one within your limits, the one without limits (`j`),
  the weights of the first three quarters of the period measured on the last (`h`) and, with
  `m`, the frontier on sample, Ledoit-Wolf and exponentially weighted estimates. Each drawn
  curve carries a letter at its right end, named under the chart. Each `OPT` row is a
  numbered point, the source's own weights, where it has some, are `N` and each name is a
  dot. Where marks would cover each other only one is drawn, so every row is also listed
  under the chart with its risk and return, or why it has none. `←`/`→` walk the main curve
  and a click picks its point nearest in risk; the point's risk, return and weights are listed
  under the chart, with one line when a row lies above the curve. The limits (`c`) are floor,
  cap, most names and sector limits; they start from the profile and are saved with the risk
  measure in the same record as the `OPT` rows. By estimate starts off, and so does held out
  when a most-names limit applies. Curves are computed one at a time, the main one first. One
  that cannot be computed says why; sizes too slow to try are above 400 names for variance and
  standard deviation, above 50 for the tail measures and under a most-names limit, and above
  100 for the others. The screen approves nothing and ranks nothing.
- **fund**: behind `FRONT`: `fund.lab_frontier` computes a curve of at most 20 portfolios from
  the least risk up, and places a row's weights on the same axes; the chart engine of
  `fund.tui.charts` draws a line in its own order with point marks.
- **fund**: `OPT` (`Optimisers`), a new screen in the Analytics menu, thirty-seven functions in
  all; it takes no instrument. It sets optimiser rows side by side on the source, window and
  left-out names of the list screens; on a candidate the rows choose among every name of its
  run, and the header says how many. A row shows return, volatility and Sharpe on every shared
  day and held out (fitted on the first three quarters of the period, measured on the last; the
  header says how long that is), the largest weight and `● n` when it breaks n limits. A source
  with weights has a first line `now` with their figures. Under the table, for the row chosen
  with `↑`/`↓` or a click: the settings that act on it in words and why a changed one does not,
  the limits broken, worst drawdown, CVaR 95%, names held, effective names and the weights,
  barred names marked. Rows fill in one at a time, only what a change touched is computed
  again, and `r` computes everything again. The screen approves nothing and ranks nothing.
- **fund**: the rows of `OPT`, at most 12 and one set for every source. They start as the four
  behind the run's candidates, which go through the settings and the solve of their candidate,
  so on the same returns they give the same weights; rows of fourteen optimisers can be added.
  Each key is also a button: `c` adds a row (the optimiser first, then its settings), `m` or
  `enter` edits the one under the cursor, `d` removes it behind a confirm and `h` puts the
  fund's four back; the `now` line cannot be changed. The form greys with its reason a setting
  that does not act on the row, takes percentages as percentages and `name share` lists for
  sector limits and risk budgets, and stores only what differs from the profile and the
  defaults. A stacking row takes copies of two or more of the other rows. The rows are one
  record in the LangGraph store, read and written off the event loop, with no table, no
  migration and no `fund.actions` path, and the only thing the screen writes. A record that
  cannot be read (edited by hand, or written by a newer version) is reported and never written
  over.
- **fund**: what an `OPT` row is computed with. It starts from the profile's floor, cap, most
  names and share to invest, where its optimiser takes them, and a starting row also from what
  its run candidate takes; without a profile it is long only and fully invested, on sample
  returns with Ledoit-Wolf risk, and `Mean-risk` is maximum ratio on variance. The settings are
  each optimiser's own, among them sector caps and floors (a fund counts in each sector by its
  share), a one-off cost over a holding period, the most change per name, a tracking-error
  limit, the most names, the most risk, the least return and typed risk budgets. A setting that
  would not change a row's weights, or would change its meaning, is greyed with the reason and
  not applied. A row can take the views typed on `VIEWS` as its estimates, by entropy pooling
  or Black-Litterman, with the figures `VIEWS` shows; a name whose price never moves then gets
  no weight and is named. A stacking row solves each member with that member's own limits. Its
  combining optimiser, and the two of nested clusters, put the risk aversion of a
  maximum-utility objective on the scale of their risk measure, as the other mean-risk rows do.
- **fund**: an `OPT` row that cannot be computed says why in one line: too short a shared
  history (with the name that has least and the key that leaves it out), views the source
  cannot give (none typed, one that cannot hold, or one Black-Litterman cannot take), limits no
  weights can meet, a typed budget for a name the source does not hold, a 0% sector cap on risk
  budgeting, no benchmark for the tracker, or a source too large for it (robust CVaR above
  30,000 names × days, Gini mean difference above 25 names, a most-names limit on more than 100
  names). A failed solve names the row's limits, with the cause in the log. A most-names limit
  that cannot be applied is left out and noted, and a sector limit names the holdings it cannot
  count.
- **fund**: the figures of an `OPT` row. Return, volatility and Sharpe are computed as `PORT`
  computes them. A row breaks a limit when it breaks the profile's floor, cap or most names, or
  holds a name the mandate bars (one its eligible list does not allow; without a list, one the
  profile's exclusions or restrictions bar, a fund judged by its sector weights). Under a
  most-names limit the floor is judged on the names held. A name counts as held, and can break
  a limit, from 0.1% up: a solver leaves smaller traces, shown as `<0.1%`.
- **fund**: behind `OPT` (no table and no migration): `fund.observe_optimise` reads a source's
  names, prices and weights, the portfolio's profile and benchmark and each name's sector
  shares, and writes nothing; a saved profile that cannot be read is said and not applied, and
  a benchmark that does not cover the window is left out. `fund.opt_types` and `fund.opt_rules`
  describe the rows and which settings act on them, `fund.lab_optimise` and
  `fund.lab_opt_figures` compute them and `fund.tui.row_store` keeps them.
- **fund**: four new screens in the Analytics menu, `LIST`, `CORR`, `EST` and `VIEWS`, for
  thirty-six functions in all; none takes an instrument. They work on a saved list, the
  holdings or a candidate of the latest run, and share that choice, the window and the names
  left out: `s` goes to the next source, `l` (or the `List:` chip) picks a list, `w` changes
  the window and `r` reads the lists and prices again. A list needs no portfolio; prices are
  in the header portfolio's base currency, else EUR. On opening they take the holdings, else
  the first candidate, else the list used last in this session, else the first list by name.
- **fund**: `LIST` shows one row for each name: ticker, name, currency, first and last price
  date, days without a price, and average return and volatility a year. Each name's figures
  use its own history, so a young listing shortens no other; they need 20 daily returns, and
  another market's holiday counts as a day without a price, as the screen says. A name
  without prices stays listed with the reason, and `enter` or a click opens the instrument.
- **fund**: named instrument lists, made and changed on `LIST`, each key also a button: `c`
  new, `m` rename, `d` delete (behind a confirm), `plus` add by name or ticker, `i` add the
  instrument linked in the cockpit, `minus` remove the row under the cursor. With the holdings
  or a candidate shown, only `c` applies. Names are unique and a list holds at most 200. The
  lists are kept in the LangGraph store (no table and no migration), belong to no portfolio
  and are not audited. The screen says when the store cannot be reached, and a notification
  says when a change could not be saved.
- **fund**: `CORR` shows a heatmap of correlation or, on `v`, covariance a year over the days
  the names share, ordered by a grouping tree. `m` takes the next similarity (Pearson at
  first, then Kendall, Spearman, Gerber covariance, distance correlation, mutual
  information) and `h` the next linkage (Ward at first, then single, complete, average,
  weighted, centroid, median); the cells are always the sample figure. The arrows or a click
  choose a cell, read out with both names and its sign, and a negative cell carries a minus
  sign as well as its colour. With more names than the panel has rows for, counted from the
  room the lines above the heatmap leave, each row is a group, its cells the average over
  pairs; `enter` or a click on a group's label opens it and `backspace` returns. A name whose
  price never moves is left out and named. Under 20 shared days the screen says what limits
  them and offers to leave it out (`x`, and `X` puts all back).
- **fund**: on `CORR`, distance correlation is greyed above 50 names and Pearson is used
  instead: it needed 9 s for 50 names over 1,250 days, 36 s for 100 and 145 s for 200, while
  every other similarity stayed under 10 s for 200 names (measured on the host, not in the
  container). The screen also says that distance correlation and mutual information ignore
  the sign. Figures are computed off the interface and only when an input changes.
- **fund**: `EST` shows, over the days the names share, each name's volatility a year under
  each risk method, with the average correlation, and its return a year under each return
  method, side by side, with the portfolio under each for the holdings or a candidate. The
  risk methods are the library's covariance estimators but implied, the return methods
  sample, shrunk, exponentially weighted and equilibrium. It opens with the sample return and
  with sample, Ledoit-Wolf and exponentially weighted risk; a click on a method's chip, or
  the chooser on `m`, switches methods on and off. `*` marks the methods the candidate's run
  used, or the default ones, said as such. Nothing is ranked or recommended.
- **fund**: on `EST`, a method that cannot run says so in its column (the exponentially
  weighted ones need 40 shared days), and equilibrium returns use equal weights for a list, as
  the screen says. The shrunk return is shown as the library computes it, and the screen says
  so when it spreads the names further apart than the sample average does. Graphical lasso is
  greyed above 300 names: it needed 3 s for 200 names over 1,250 made-up days, 7 to 8 s for
  300 and 12 to 15 s for 400 (measured on the host).
- **fund**: `VIEWS` applies typed views to the names and shows each name's return and
  volatility a year before and after. `c` opens a form that offers only what the kind of
  figure allows (return, volatility, correlation, skew, kurtosis, value at risk or expected
  shortfall; only a return takes a sector, a shortfall can only say "is", and a comparison of
  returns takes no multiple of "before"), and `d` removes the view under the cursor. `m`
  switches between entropy pooling, which re-weights the days of history until the views
  hold, and Black-Litterman, which takes return views that say "is" and moves an estimate
  part of the way; `z` chooses what it starts from (the candidates' estimates or equilibrium
  returns). Figures are computed off the interface and only when an input or a view changes.
- **fund**: on `VIEWS`, when the views cannot be met the screen names them and shows no
  "after"; entropy pooling measures each view on its result, within a tolerance for the
  view's kind. A view on a name the source lacks is dimmed with the reason. The views of a saved list are saved with it;
  those of holdings or a candidate last until the cockpit closes and are never written. The
  library's default solver gives up on, or misses, some views that can hold, so its second
  solver is then tried; with three shortfall views on 200 names it took up to 23 s (measured
  on the host).
- **fund**: behind the four screens, `fund.tui.list_store.ListStore` saves, loads, renames and
  deletes lists, with their views (types in `fund.lab_types`; a record that cannot be read is
  not listed), `fund.observe_lab.lab_book` reads the prices and stored facts of a source, and
  `fund.lab_measures.list_rows`, `fund.lab_correlation.correlation_view`,
  `fund.lab_estimates.estimates` and `fund.lab_views.apply_views` compute the figures. A
  method or a solver that gives none is logged: a solver that a later one makes up for at
  INFO, everything else at WARNING.
- **fund**: the cockpit registers two functions, `RISK` (risk) and `PORT` (portfolio
  analytics), in a new Analytics menu; neither takes an
  instrument. They analyse the header portfolio's holdings or a candidate of its latest run
  (chips, or `s`) over 1, 3, 5 years or all stored prices (`w`), and share that choice. The header says the history is
  simulated from these weights, names the holding that cuts it short, which `x` leaves out
  (`X` puts it back), names what is left out and why (beside those, your own are marked
  `(left out)`), and flags prices more than 4 days old. They read when shown, on a new portfolio or source and on `r`, never on the poll
  tick; a new window or left-out holding is computed again from what was read. To keep the
  command bar usable beside the extra menu, the menu titles drop their arrows on terminals
  narrower than 92 columns. When a price cannot be converted to the base currency (the
  book, its market weights or the benchmark), the cause is logged as a warning; the screen
  still says it in words only.
- **fund**: `RISK` shows one-day value at risk and expected shortfall at 95%
  and 99% (the 99% ones read `—` under 100 days), with the amount in the base currency
  for holdings that could be marked and have a stored value (taken on that whole value,
  also while holdings are left out; never for a candidate); volatility a year, maximum
  drawdown and the number of daily returns behind them; each holding's weight and share
  of the risk with a bar, largest first (a holding that offsets the others shows its
  negative share and no bar), by volatility or, on `m`, by expected shortfall at 95%; and
  a drawdown chart, which gives way to one line on a short screen.
- **fund**: `PORT` shows compounded return a year, volatility, Sharpe,
  Sortino (zero risk-free rate), maximum drawdown, best and worst day; beta and tracking
  error against the mandate's benchmark, saying from when or to when it is compared if
  that is not the whole history, or why there is none; a growth-of-100 chart of the
  simulated portfolio and the benchmark, both starting on the benchmark's first day where
  that is later than the portfolio's, which the heading then names; a rolling 6-month
  chart of volatility, Sharpe or beta (`m`), or a line saying why there is none; the
  weight by asset class, sector or currency (`c`); and each holding's or sector's part of
  the average (arithmetic) yearly return (`h`), which is labelled as such. Sector tables
  that use a fund's reported weights say they are estimates. On a short screen the charts
  give way to one line each.
- **fund**: on `RISK` and `PORT` the arrow, page, Home and End keys scroll the tables that
  run below the fold.
- **fund**: the price read behind `RISK` and `PORT` (no table and no migration).
  `fund.tools.prices.load_analysis_panel` returns the closes of the
  asked tickers in the base currency, the date of the newest one, and each ticker it left out
  with its reason (`fund.analysis_left_out.LeftOutReason`): `no_prices`, `delisted`, `stale`
  (more than 10 days behind the newest close among them) or `no_fx`. Unlike the read behind
  the candidate portfolios it never keeps a listing in its own currency: one with no rate, or
  with no stored currency, is left out. A listing whose bars change unit (pence to pounds) is
  read in one unit. `load_price_frame` behaves as before.
- **fund**: the computation behind `RISK` and `PORT` (nothing is read or stored).
  `fund.analysis_period.shared_period` finds the days every
  analysed holding has a price, names the holding that cuts the history short (only one
  that starts more than 7 days late, so differing exchange holidays name nothing) and returns
  the daily returns: a missing day inside it is a zero return, and it ends at the earliest
  last price, so a lagging listing adds no flat days. `reweight` shares the invested weight
  among the holdings that stay, leaving cash as it was. `fund.analysis_measures` computes,
  for constant weights with cash earning nothing and a zero risk-free rate, the one-day
  value at risk and expected shortfall (95%, and 99% from 100 days), volatility, drawdown,
  each holding's share of the risk, the compounded yearly return, Sharpe, Sortino (downside
  below zero), best and worst day, beta and tracking error against the benchmark over the
  shared days (from 20), and 126-day rolling figures. `fund.analysis_breakdown` splits the
  weight by asset class, sector or currency and the average yearly return by holding or
  sector. The limits, result types and choices are in `fund.analysis_types`.
- **fund**: the reads behind `RISK` and `PORT` (read-only, no table and no migration).
  `fund.observe_analysis.analysis_sources` lists what can be
  analysed: the holdings and the four candidates of the newest run that stores a set, each
  with why it cannot be or that it breaks a limit. `analysis_book` reads one of them: the
  holdings at market weights with cash (as bought when the book cannot be marked) and the
  latest NAV as their value, the closes in the base currency, the mandate's benchmark and
  each holding's asset class, sectors and currency. `analysis_figures` computes every figure
  and breakdown from that without reading again, and gives none under 20 shared days.
  `fund.tools.universe.yahoo_sector_name` spells a fund's sector as a company profile does.
- **portopt-db**: the read port behind the ETF screens of part 3d of the terminal
  workspace (no table and no migration). `portopt_db.etf_views` holds the result types of
  one fund's holdings, asset, sector, valuation and bond mix, and facts (fee, size,
  turnover); `portopt_db.ports.EtfReader` is the port and `EtfReadRepository` reads it,
  each table at its own newest snapshot, at most 100 holdings and 20 sectors or ratings,
  in a `READ ONLY` transaction with a 5-second limit. Weights and the expense ratio stay
  fractions and money stays in the fund's reporting currency.
- **fund**: the reads the ETF screens call. `fund.observe` gains `instrument_holdings`,
  `instrument_mix` and `instrument_facts`, each answering an `EtfRead` (the listing's
  type and what is stored for the fund) through the new `fund.readers.etf_reader`; a
  listing that is not an ETF has nothing read about it.
- **fund**: `DES` shows an "ETF facts" block for a fund: family, category, legal type,
  expense ratio (% a year), assets and net asset value in the fund's reporting currency
  (`currency not stored` when there is none), yearly turnover and the date of the data,
  flagged stale after 10 days. A fund with nothing stored says so, and the fund's own
  description stands in for a missing business summary. A share is unchanged.
- **fund**: the cockpit registers three more functions, `HOLD` (holdings) and `MIX`
  (exposure) in the Markets group and `TICKETS` in the Fund group; the help overlay names
  them. A screen can ask for a listed instrument to be opened: the workspace links it and
  shows `DES` beside that screen, or in its place when one panel is shown.
- **fund**: `HOLD` shows its screen. For the linked ETF it shows the newest stored
  holdings (rank, symbol, name and weight) under the snapshot's date, flagged stale after
  10 days, and what the weights add up to; a weight above 100% is shown as stored with a
  note. `enter` or a click opens `DES` for a holding that is in the universe, and any
  other says so. While a share is linked, the screen stays on the last ETF and says so. A
  `DES` panel that does not follow the linked instrument is still shown the chosen
  holding, and stays unlinked.
- **fund**: `MIX` shows its screen. For the linked ETF it shows the newest stored
  asset classes, sectors (largest first, each with a bar), valuation ratios, and the
  duration, maturity and credit ratings of its bonds, each section under its own date and
  flagged stale after 10 days; a section that holds only zeros is left out, and a weight
  above 100% is shown as stored with a note. It stays on the last ETF while a share is
  linked, as `HOLD` does. `FA` on a fund now points at `HOLD` and `MIX`.
- **fund**: when `HOLD` or `MIX` stays on a delisted ETF while a share is linked, its note
  still says that the ETF is delisted, and since when.
- **fund**: the `SEC` hub has a `HOLD` and a `MIX` row for an ETF (how many holdings are
  stored and when the holdings and the mix were last fetched, flagged stale after 10
  days); a share has neither row and reads no fund table. An ETF that stores only fund
  data now opens the hub instead of reading as empty. `SecuritySummary` gains
  `instrument_type`, `holdings_count`, `holdings_updated_at` and `mix_updated_at`.
- **fund**: the read behind the `TICKETS` screen. `fund.observe.ticket_book` returns a
  portfolio's paper tickets, last stored first (at most 100, with the count of all), in
  the mandate's base currency: each name held after a ticket with what it traded, an
  `exited` row for each name of the previous ticket that was sold out, and the drift and
  narrative of the bar's journal entry when that entry records the ticket. A line stored
  without a base-currency price has no share count. It writes nothing.
- **fund**: `TICKETS` replaces its placeholder. For the portfolio picked in the header it
  lists the paper tickets (bar, fill date, status, lines, notional, commission and
  slippage cost), the newest open, and below it that ticket's lines, the sold-out names,
  the drift and the narrative; a narrow panel leaves whole columns out. The arrows move
  from the tickets into the open ticket's tickers, `enter` or a click opens a ticket or a
  ticker's `DES`, and `r` or `Reload` reads again. Nothing on it changes a ticket.
- **fund**: on `TICKETS`, choosing a ticker that no listing of the universe carries says it
  is not in the universe instead of opening `DES`; a delisted listing still opens.
  `TicketBook` gains `unlisted`, those tickers, read in one query.
- **fund**: the cockpit has a Macro menu, between Markets and Research, with the screens
  that follow no instrument: `ECO` (economy), `FX` (currencies), `MKTS` (market summary),
  `TOP` (macro news) and `CAL`, which moved there from Markets; thirty functions in all.
  The menu titles sit closer together, so the command bar keeps its room at 80 columns,
  and the help overlay names the new codes.
- **portopt-db**, **fund**: the reads behind `ECO` and `FX` (no table and no migration).
  `fund.observe` gains `economic_levels`, `economic_history`, `fx_pairs` and
  `fx_history`, over the new `portopt_db.ports.EconomicReader` and `FxBoardReader`; their
  result types are in `portopt_db.macro_views`. A series or a pair comes with its latest
  figure, the one before it and the one a year back (a pair also a month back), and a
  history is at most the newest 5,000 observations. Every read runs in a `READ ONLY`
  transaction with a 5-second limit, and a rate stays in base units per one quote unit.
- **fund**: the `ECO` and `FX` screens. `ECO` lists the 18 stored economic
  series in groups, each with its latest value, unit, observation date and the change
  since the previous observation and since a year earlier; `FX` lists every stored pair
  as `1 GBP = 1.1545 EUR` with its change over a day, a month and a year. Enter or a
  click opens the history as a chart under the list, on five years, and `escape` closes
  it. A series or pair fetched more than 4 days ago (40 for a monthly series) says it is
  stale, with its age. The chart engine gains two opt-ins, `decimals` and `draw_flat`,
  so a rate such as 0.000581 keeps its digits in the readout and a flag that stayed at
  zero is drawn as a line; other charts are unchanged. A history read that fails is
  logged under the series or pair it was for, also when another row was chosen or the
  chart was closed before it answered.
- **portopt-db**, **fund**: the reads behind `MKTS` (no table and no migration).
  `fund.observe` gains `market_quotes`, `market_sectors` and `market_sector_detail`, over
  the new `portopt_db.ports.MarketBoardReader`; their result types are in
  `portopt_db.macro_views`. Each market, and each sector of a region, is read at its own
  newest snapshot, a sector's industries and companies are those of that snapshot, and a
  figure that is not finite reads as not stored. At most 500 quotes, 50 sectors, 100
  industries and 100 companies, each read in a `READ ONLY` transaction with a 5-second
  limit.
- **fund**: the `MKTS` screen. Chips switch between quotes and sectors. Quotes are grouped
  by market with price, change, change percent and market state, and the header says that
  the currency is not stored. Sectors have region chips (US first) and show the market
  weight and company count only where they are stored; enter or a click on a sector shows
  its industries and largest companies below, `escape` closes them, and choosing a
  company of the universe opens its `DES`. A market or sector fetched more than 10 days
  ago says it is stale, with its age.
- **portopt-db**, **fund**: the reads behind `TOP` (no table and no migration).
  `fund.observe` gains `macro_headlines` and `macro_article_body`, over the new
  `portopt_db.ports.MacroNewsReader`; their result types are in `portopt_db.macro_views`.
  The newest 200 macro news items, of one theme or of all, with at most 20 themes each;
  an article's text is its full content, else its summary. Each read runs in a
  `READ ONLY` transaction with a 5-second limit.
- **fund**: the `TOP` screen. The newest macro news, 25 a page with `n`/`p`, each with its
  time, publisher, themes and title, under a chip for each of the nine themes and `All`;
  enter or a click shows the article below, cut at 20,000 characters, with the link as
  text; `PageUp`, `PageDown`, `Home` and `End` scroll the article. News fetched more than
  4 days ago says it is stale, with its age.
- Part 3c of the terminal workspace: seven stored-data functions (read-only, stored data,
  no table and no migration). `HDS` (holders), `INS` (insiders), `OMON` (options), `FIL`
  (filings), `N` (news) and `EVT` (events) follow the linked ticker and are in the Markets
  group, and the `SEC` hub has a row for each of the six; `CAL` (calendars) follows no
  ticker and is in the Macro menu. The entries below describe each screen.
  They read through `fund.observe` and `fund.readers` from seven new readers in
  `portopt_db` (the stdlib-only `portopt_db.stored_views` holds their result types and
  limits, `portopt_db.ports` their Protocols), every read bounded and run in a `READ ONLY`
  transaction with a 5-second limit. A figure keeps the unit of the table it came from and
  nothing is converted (a holder's value in the listing's quote unit, an insider's in US
  dollars); data older than 4 days (holders, insiders, news, events) or 10 days (options,
  filings, calendars) is flagged stale, always with its age. The instrument view gains a
  detail read for a choice made inside a screen (the content stays on screen while it
  runs, and a failure is one line without its cause), `fund.tui._views.list_paging` holds
  the 25-row paging the list screens share, and the help overlay names the screens in
  family lines to stay within its 21 lines. Stored text, the quote currency included, is
  drawn without its control characters.
- `HDS` (holders), the first stored-data screen of part 3c, replaces its placeholder. For
  the linked ticker it shows the stored ownership summary (insiders, institutions, the
  institutions' share of the float, in percent, and the institution count) and the
  institutional and fund holders (holder, date reported, shares, value, percent held; at
  most 100 of each, largest first), under a header with the age of the data and a stale
  flag after four days. A holder's value is labelled with the listing's quote currency
  (pence for a `GBp` listing) and nothing is converted; a percentage above 100 that the
  source stores is shown as stored, marked `*`, with the footnote `* over 100% as stored`
  under the table. Holder names are text, not links, and a missing figure prints `-`.
  The screen is read-only and adds no table or migration. Its header, rule and table
  layout live in the shared `fund.tui._views.stored_text`, which the other stored-data
  screens use.
- `INS` (insiders) replaces its placeholder. For the linked ticker it shows the six-month
  summary (bought, sold, net and total insider shares), the roster (name, position, last
  transaction and its date, shares held directly) and the insider transactions (date,
  insider, position, type, shares, value, ownership), 25 to a page with `n`, `p` or the
  `Previous` and `Next` buttons through the newest 200, with the status `showing 1-25
  (first 200 of 895)` when the table holds more. A transaction's value is in US dollars
  whatever currency the listing is quoted in, so it is labelled `USD`; shares are counts
  and a missing figure prints `-`. The position and ownership columns are dropped on a
  narrow panel instead of wrapping. Insider names are text, not links. The screen is
  read-only. A count above 999 now carries a thousands separator in the paging status of
  the stored-data list screens.
- `FIL` (SEC filings) replaces its placeholder. For the linked ticker it shows the newest
  stored filings (date, form, title), 25 to a page with `n`, `p` or the `Previous` and
  `Next` buttons through the newest 200, under a header with the age of the data and a
  stale flag after ten days. Seven chips, `All` and the six most frequent forms, carry
  the filing counts of the whole table and limit the table to one form (keys `1` to `7`
  or a click); the filter applies to the 200 filings that were loaded, and the status
  line says so when the table holds more. The up and down arrows or a click select a
  row, whose link is shown under the table as plain wrapped text that is never opened.
  A form type from the data is drawn on its chip as literal text, so a form such as
  `[/b]` shows as it is stored instead of raising an error or styling the chip.
  The screen is read-only and adds no table or migration. `fund.tui._views.pick_list`
  and the cursor and wrapping helpers of `stored_text` are shared by the screens after
  it.
- `N` (news) replaces its placeholder. For the linked ticker it lists the newest 100 stored
  headlines (time in UTC, publisher, title, and whether a body is stored), 25 to a page,
  under a header whose stale flag is judged on when the news was last fetched, not on the
  newest article's date, so a quiet stock fetched today is current. `enter` or a click
  chooses a headline and reads its article only then; the list stays on screen while it
  loads and an answer for a headline left behind is dropped. The article pane shows the
  title, source, time, body (plain wrapped text, cut at 20,000 characters) and link (never
  opened), and chips for up to 24 other instruments that carried the same article; a
  click on a chip links the workspace to that instrument. The screen is read-only and adds
  no table or migration.
- `OMON` (options) replaces its placeholder. For the linked ticker it shows the newest
  stored options snapshot under a header with the snapshot date, its age and a stale flag
  after ten days; the unit of the prices (pence for a `GBp` listing, `no currency` when
  none is stored) is named over the strike column of the ladder. Up to eight
  chips name the nearest expiries (keys `1` to `8` or a click) and `+N more` counts the
  rest; `n`, `p` or the `Previous` and `Next` buttons move through all of them. For the
  expiry on screen it shows the contract count, the volume and open interest of the
  calls and the puts and their put to call ratios, and a strike ladder with the calls on
  the left and the puts on the right (bid, ask, volume, open interest, implied
  volatility, last price and an in-the-money mark; a narrow panel drops columns from the
  right). The snapshot brings only the nearest expiry; every other expiry is read when
  it is chosen, at most 1,000 contracts, while the ladder stays on screen, an answer for
  an expiry left behind is dropped and a failure is one line without its cause. A
  missing figure prints `-`, a total over no stored figure and a ratio over a call total
  of zero are not given, and implied volatility, which is stored as a fraction, prints
  as a percent (13.875 is `1387.5%`). The screen is read-only and adds no table or
  migration.
- `EVT` (events) replaces its placeholder. For the linked ticker it shows the stored
  earnings dates, dividends and splits under a header with the update date, its age and
  a stale flag after four days. Earnings dates (the newest 12 reported and the next 8)
  list the estimate, actual and surprise, the surprise in percent points, with the
  nearest date after today marked `next` and `EPS currency not stored` in the title; a
  date of today counts as reported, as the reader counts it. Dividends (the newest 40)
  list the amount per share in the unit the listing is quoted in (pence for a `GBp`
  listing) with every stored decimal, the sum of those dated within the last 12 months
  (`at least` when the cut list or a missing amount can hide some) and, when the list is
  cut, a count such as `showing 40 of 93 (newest 40)`. Splits list the stored factor,
  called a forward split `N:1` above one and a reverse split below it. A missing figure
  prints `-`, and a block with no row says so in one sentence. The screen is read-only
  and adds no table or migration.
- `CAL` (calendars) replaces its placeholder and follows no ticker. It shows one
  market-wide calendar at a time, earnings, IPOs, splits or economic events (chips or keys
  `1` to `4`), for the next 7 days, the next 30 days or
  the past 7 days (`w` cycles; never over 30 days, the reader's limit), 25 rows to a page
  with `n`, `p` or the `Previous` and `Next` buttons. The header carries the calendar,
  the window and the age of the newest stored row with a stale flag after ten days, or
  `no rows`; a window with no row says `no <calendar> between <date> and <date>`, and a
  window with more than 2,000 rows says `first 2,000 of N; narrow window` before the
  page's rows, on one line (the advice is dropped from a later page of a narrow panel,
  where it would wrap). A click or `enter` on a row with a ticker links the workspace to it only when
  the ticker is a stored listing (one lookup on a worker per click, never one per row);
  otherwise the screen says `<ticker> is not in the universe`. An economic row has no
  ticker and does nothing. A failed read is one line without its cause and keeps the
  rows on screen. The screen is read-only and adds no table or migration.
- The `SEC` hub gains a row for each stored-data screen, `HDS`, `INS`, `OMON`, `FIL`, `N`
  and `EVT`, after `GP`, `DES`, `FA` and `ANR` (ten rows). Each row is built from the one
  summary read, with no new query, and says what is stored: `HDS` the update date, `INS`
  the transaction count and update date, `OMON` the expiry count and snapshot date, `FIL`
  the filing count and newest filing date, `N` the article count, the fetch date and the
  newest article's date (UTC), `EVT` the dividend count and the next earnings date. A row
  shows its age and, after four days for holders, insiders, news and events or ten for the
  options snapshot, a `stale` flag; the `N` flag is judged on the fetch, as on the `N`
  screen, so a quiet stock fetched today is current. `FIL` shows no age, because the
  summary dates the newest filing, not the last fetch, and the `FIL` screen carries its
  own flag. A missing date prints `-`, a count above 999 has a thousands separator and a
  row with nothing stored reads `none stored`, the `DES`, `FA` and `ANR` rows too (an ETF's
  `FA` row stays `no statements (fund)`). `enter` or a click opens the screen with
  the linked ticker. The rows sit in the screen's scrolling body, so a terminal too short
  for them scrolls under the cursor (`home`, `end` and the page keys scroll it too), and
  the code column is as wide as `OMON`. `EvtView` is now listed in `fund.tui.views.__all__`.
- Part 3b of the terminal workspace: the instrument screens `SEC`, `DES`, `FA` and `ANR`
  (read-only, stored data, no migration). They read the stored profile, statements,
  estimates and analyst data of the workspace's linked ticker; the entries below describe
  each part.
- **portopt-db**: four read-only readers for the cockpit's instrument screens (`DES`, `FA`,
  `ANR` and `SEC`, all four registered in the cockpit). It adds no table and no migration.
  - `portopt_db.instrument_views` holds the result types (profile, statement tables and
    summaries, estimates, earnings surprises, analyst ratings, price target and actions,
    and a one-line summary of what is stored) and the limits that bound each read; it
    imports only the standard library. `portopt_db.ports` gains the four Protocols
    `ProfileReader`, `FundamentalsReader`, `AnalystReader` and `SecuritySummaryReader`.
  - The readers (`ProfileReadRepository`, `FundamentalsReadRepository`,
    `AnalystReadRepository`, `SecuritySummaryReadRepository`) make the session's
    transaction `READ ONLY` with a 5-second limit through the shared
    `portopt_db.repositories.read_only` helper, which the table browser now uses too.
    Money stays in the currency the data carries (no conversion); the valuation table
    returns the newest weekly panel and up to eight calendar quarter-end panels.
- **fund**: `fund.observe` gains seven reads for the instrument screens
  (`security_summary`, `instrument_profile`, `statement_overview`, `instrument_statement`,
  `instrument_estimates`, `instrument_surprises`, `instrument_analysts`). Each resolves a
  Yahoo symbol and answers with a status (`OK`, `NO_INSTRUMENT`, `DELISTED` or `NO_DATA`)
  next to the data, so a screen can say why it has nothing to draw. `fund.readers` gains
  the four matching factories.
- **fund**: four small modules under `fund.tui._views` that the instrument screens share
  (none imports Textual or the database layer).
  - `instrument_format` spells a figure with its unit: money in K, M, B or T with the
    currency it is stored in (no conversion), per-share values, counts, ratios and
    percentages. A price quoted in minor units such as `GBp` is spelled `pence`, and a
    missing or non-finite value is `-`.
  - `statement_catalogue` is the curated list of statement lines in reading order for the
    income statement, balance sheet, cash flow and valuation multiples (47, 70, 52 and 9
    lines, taken from what Yahoo actually stores). A line outside it is shown after the
    catalogued ones with its unit marked as not known, never guessed.
  - `instrument_fresh` marks a read as stale after 4 days for daily data and 10 days for
    weekly data, and always shows the age.
  - `instrument_text` holds the plain sentences of the screens (no instrument linked,
    unknown symbol, delisted, nothing stored) and `safe`, which strips terminal escapes
    from stored text and cuts it to length.
- **fund**: four instrument functions join the Markets group of the cockpit, between `GP`
  and `TABLE`: `SEC` (a security hub), `DES` (description), `FA` (financials) and `ANR`
  (analysts). Each follows the workspace's linked ticker through one shared base view:
  it reads only while it is visible, drops an answer that arrives for an older symbol,
  says in plain words when no instrument is linked, the symbol is unknown or the listing
  is delisted, and on a failed read says so in one plain sentence (`could not read AAA;
  press Reload (r)`) with no cause in it, because a driver message can carry a host and a
  port; the error class and SQLSTATE go to the log, never a bound value. A hidden `r` and
  a `Reload` button read again. `DES` and
  `FA` are now command words in the command bar. The screens themselves come with the
  entries that follow.
- **fund**: `DES` shows a listing's stored profile: a header (symbol, name, exchange,
  currency, when it was stored and its age, flagged `stale` after 4 days) and four blocks
  (identity, quote and valuation, ownership and risk, and the business summary). Market
  capitalisation and enterprise value are labelled with the major currency unit while a
  price quoted in minor units reads `pence`; an ISIN that is not stored says `not stored`
  and any other missing field prints `-`. Text that came from the database is drawn
  literally, never as markup. At 80 by 24 the body scrolls under a pinned header; a
  listing with no stored currency says `currency not stored` in the header and the quote
  block, and a company name that does not fit the first header line takes a second one.
- **fund**: `ANR` shows the analyst view of a listing: the rating distribution for each
  stored snapshot (strong buy to strong sell, a bar per bucket and the change against
  the oldest snapshot; a count that is not stored prints `-`, never `0`), the price
  target (low, mean, median and high on a range bar with the current price marked, the
  upside to the mean, in the listing's quote currency or `currency not stored`) and the
  rating actions (date, firm, grades and what happened: upgrade, downgrade, initiated,
  maintained, reiterated), 25 to a page with `n` and `p` through the newest 200 and the
  stored total shown beside them. A snapshot older than 4 days is flagged `stale`.
- **fund**: `FA` shows a listing's stored financials in a grid of line items by period:
  income statement, balance sheet, cash flow (annual or quarterly, `y` and `m`) and the
  valuation panels (`Current <date>` first, then the quarter-ends). Modes are chosen by
  chip or by the keys `1` to `6` (the six modes: income statement, balance sheet, cash
  flow, valuation, estimates and surprises); a mode the listing stores nothing for is greyed with its
  reason, and a fund says it has no statements. Each row gets its unit from a catalogue of
  Yahoo's line items (money scaled `K`/`M`/`B`/`T` with the table's currency, per-share
  values with two decimals, counts and ratios with no currency), a line the catalogue
  does not know comes last as `unit not known` with its raw value, and a missing value
  prints `-`. The grid shows the periods that fit the panel (4 at 80 columns) and never
  scrolls sideways; the header carries the newest period, `showing 4 of 8 periods` when
  older ones are stored, how long ago it was fetched and a `stale` flag after 10 days. A choice is read at once, not on the next 2 s tick,
  and `q` and `a` stay the cockpit's quit and approve keys.
- **fund**: `FA` also shows the forward-looking modes. Estimates draws the earnings and
  revenue consensus for the current and next quarter and year (average, low, high,
  analysts, year-ago and growth), the growth estimates, the EPS trend over 7 to 90 days
  and the revisions, with the 7 and 30 day windows kept apart because they overlap.
  Surprises draws the last 12 quarters (estimate, actual, difference and the surprise in
  percent points, as stored) and the earnings dates, marking the upcoming ones; both say
  `currency not stored` where the table carries none. `g` on a row of a statement or the
  valuation panels charts that line item over every loaded period (oldest to newest) when
  the panel has at least 24 rows, `escape` closes the chart, and a row with fewer than two
  values says so instead.
- **fund**: `SEC` is the hub for one listing: a row each for `GP` (the price chart), `DES`
  (when the profile was stored), `FA` (the statement groups stored, with the newest annual
  and quarterly period and the valuation date, or `no statements (fund)` for an ETF) and
  `ANR` (analyst count, last rating change and when the targets were stored), each with its
  age and a `stale` flag. `up` and `down` move the `▸` marker, and `enter` or a click opens
  that function with the linked symbol already set: beside the hub when two or more panels
  are showing (the slot after the hub's, wrapping), in its place when there is one panel,
  and only activating it when it is already open.
- **fund**: DES, ANR, FA and SEC now read their listing as soon as the symbol is linked, the
  function is opened or `Reload` is pressed, instead of at the next two second tick.
- **fund**: `TABLE`, a browser of the database's own tables, joins the ten views, the
  `GP` price chart and the four instrument functions above (the entries below describe
  each part).
  It lists all 71 tables (65 in `public`, 6 in `langgraph`) by domain, pages each one by
  key and sorts, filters, charts and exports it to CSV. It only reads: every query runs in
  a `READ ONLY` transaction with a 5-second limit. On a table of over a million rows a
  filter or a sort is offered only on a column that leads an index, behind a plan check
  that refuses a full scan, and the browser adds no index. Columns hidden by default
  (payloads and free text) are never exported. The help overlay (`?`) lists the `TABLE`
  keys.
- **portopt-db**: a read-only reader of the database's own tables, for the cockpit's
  `TABLE` function (see the **fund** entries). It adds no table and no migration.
  - `portopt_db.table_browser` is the public read port and imports only the standard
    library. It holds the value types a view needs (`TableRef`, `TableInfo`,
    `TableDetail`, `ColumnInfo`, `PageRequest`, `TablePage`, `ColumnFilter`, `Refusal`
    and the enums behind them), the limits (`PAGE_SIZE` 50, `CHART_ROW_LIMIT` 5,000,
    `EXPORT_ROW_CAP` 100,000, `STATEMENT_TIMEOUT_MS` 5,000, and the size of a large table:
    `LARGE_TABLE_ROWS` 1,000,000 estimated rows, or 50 MB on disk for a table the planner
    never analysed), `operators_for` (the filter operators a column kind may be given,
    fewer on a large table) and the `TableBrowserReader` protocol, so a view or a test can
    name the types and fake the reader without importing SQLAlchemy.
  - `portopt_db.table_notes` is the curated map `"<schema>.<name>"` to a group, a one-line
    description, the date column, the instrument column, whether the table gains a row on
    every trading day, and the columns hidden by default. It covers all 71 tables, in 15
    groups, and `tests/test_table_notes.py` fails when a model gains a table without a
    note. Every `bytea`, `json` and `jsonb` column is hidden by default, plus the
    free-text columns the notes name.
  - `TableBrowserRepository` (`portopt_db.repositories.catalog`) implements the port over
    one session for the `public` and `langgraph` schemas, and never writes. Every method
    first makes the transaction `READ ONLY` and sets a 5-second `statement_timeout` local
    to the transaction; a read the server cancels comes back as a page with
    `Refusal.TIMED_OUT`, not as an exception. Pages are read by key, never by offset, and
    a cursor holds the sort value and the primary key, so a composite key or tied values
    skip and repeat no row. On a large table only a column that leads a valid, non-partial
    btree index can be filtered or sorted, and a plain `EXPLAIN` must show no sequential
    scan and a total cost under 100,000 before the page runs, else the page is refused
    with `Refusal.WOULD_SCAN`. A nullable column cannot be sorted (`Refusal.NOT_SORTABLE`).
    Table and column names reach SQL only after they match the catalog description, every
    value is a bound parameter, and a value of the wrong type is refused as
    `Refusal.BAD_VALUE`. `read_page`, `latest_value` and `exact_row_count` take a
    description the caller already holds, so they check only that its schema is browsable
    and raise `UnknownTableError` for another, such as `pg_catalog`, before any statement
    runs. The two refusals the user sees without an exception, a read the statement limit
    cancelled and a plan the gate cannot read, are also logged as warnings with the table
    and the cause (the SQLSTATE, the malformed-plan reason), never a bound value or a
    filter text.
- **fund**: the cockpit has a `TABLE` function (title `Tables`, a new group `Research`
  in the menu bar, one panel at a time) that lists every table of the database under a
  heading for its domain group, in the order of the table notes. Each row gives the
  table's qualified name, its row count, its size on disk with binary units (`64 kB`,
  `812 MB`, `10 GB`) and a one-line description. The count is the planner's estimate and
  always starts with `~` (`~33.0M`, `~756k`, `~412`); a table never analysed shows its
  exact count while it is small and `unknown` otherwise, never `-1`. A search box above
  the list filters by name or description as you type and reads nothing. One click, or
  Enter, on a table opens it in a grid; a table that is not browsable or not described yet
  says why on the line under the box instead. The list is read when the function is first
  shown and again on `Reload` or `r`; a failed read leaves the list on screen with a
  message that names only the class of the error, and an answer that arrives after a
  newer read was started is dropped.
- **fund**: opening a table in the `TABLE` function shows its rows in a grid in the same
  panel, fifty to a page, read by key and never by offset. A line above the grid gives the
  table, its size, `page N` (the total is not known) and its order; the date of the newest
  row goes on a second line when the first has no room for it. `Previous` and `Next`
  walk the pages and are greyed out on the first and the last one, and `← Tables` returns
  to the list with its search and cursor as they were. A table with an indexed, non-empty
  date column opens newest first; any other opens in key order, and a table whose
  reader refuses the date order is shown in key order with the reason on the status line.
  Clicking a column header sorts ascending, then descending, then back to the opening
  order, from page 1. A column that can hold empty values (any nullable column, whatever
  its data, because paging by key over empty values is ambiguous), has no order (JSON,
  binary), or has no index on a table of over a million rows says why it cannot be
  sorted. Columns
  hidden by default (payloads and free text) read `(hidden)` and are not fetched until
  `Show hidden` is on. A cell is cut at 40 characters, shows `NULL` for an empty value,
  and draws markup or terminal escapes literally. A page the reader refuses keeps the last
  page on screen with the reason; a failed read keeps it too and names only the class of
  the error, and `Reload` reads the page again. Closing the grid drops an answer still on
  its way.
- **fund**: the `TABLE` grid filters, chooses its columns and follows instruments. `Filter`
  opens a dialog with a column, an operator (`equals`, `is less than`, `is at most`,
  `is greater than`, `is at least`, `starts with`, `contains`, `is empty`, as the column's
  type allows) and a value, and the filters in force show under the toolbar as chips, three
  to a line, each of which removes its filter when clicked. On a table of over a million
  rows only a column that leads an index is offered, and the dialog says why for any other
  column; a column hidden by default or of a type that cannot be filtered (JSON, binary)
  is not offered either, and a value is cut at 200 characters. A filter the reader
  refuses (a value the column cannot hold, a plan that would scan the table, a read the
  limit cancelled) is dropped, the last page stays on screen and the reason is on the
  status line. Adding or removing a filter reads page 1 again; filters stay while paging
  and clear when another table opens. `Columns` opens a checklist of the columns that are not hidden by default
  (at least one stays checked). On a table with an instrument column, a cell shows the
  instrument's ticker instead of its id, underlined when it can be followed, and a click
  on it loads that instrument's Yahoo symbol into the whole workspace; `This instrument`
  filters the table to the instrument the workspace is linked to. Keys: `n` and `p` page,
  `h` shows or hides the hidden columns, `f` filters, `c` chooses the columns and `Escape`
  returns to the list. A table, column or reason that comes from the catalog is drawn
  without terminal escapes, and a table that fails to read is logged once for each cause.
- **fund**: the `TABLE` grid charts a column, exports the view and says how current a table
  is. `Chart` (key `g`) draws one numeric column against the table's date column, newest
  5,000 rows, in place of the grid with a picker for the column and `Back to grid` (also
  `Escape`); it is offered once the filters pin the series to one row per date (an
  instrument for a price table, the type, period and line item for statements, the
  contract for an options chain) and the date column cannot be empty. Until then the
  button is dimmed, and a click or its tooltip says what to filter first. `Export CSV`
  (key `e`) writes the visible columns of the view, with its filters and order, from the
  first row to `FUND_EXPORT_DIR` as `table-<schema>.<table>-<date>-<time>.csv`, 5,000 rows
  a read, on a worker and not on the screen's thread; at 100,000 rows it stops and says
  `wrote 100,000 rows (cut at 100,000)`. A cell that a spreadsheet would read as a formula
  is written as text, the instrument column holds the real id, the file appears under its
  name only once it is whole, and a failed export leaves no file and reports the kind of
  error, never the path or the values. The header gains `latest <date>`, and a table that
  gains a row every trading day and trails the newest price bar by more than five days is
  marked `stale (<n> days behind the newest price bar)`. An empty table reads `This table
  has no rows.` and a filter that matches nothing reads `No rows match the filters.`
- **fund**: a terminal chart engine in `fund.tui.charts` for the cockpit, and a `ChartView`
  widget that draws it. A chart is a `ChartSpec` of panes holding series (line, step,
  area, bars, candles, scatter, heatmap), with a linear or log scale, a rebase to 100, a
  window with range buttons, zoom and pan on the wheel and the keyboard, a hover and pinned
  crosshair with a readout, and series toggles. Lines and areas draw as braille dots,
  bars and candles as block glyphs, heatmaps as coloured cells; all colours come from one
  theme, and long series are reduced to what the width can show. In a window where every
  candle has at least four columns to itself, a one-month range for instance, a candle is
  three cells wide with its wick in the middle one; a denser window draws one-cell
  candles. The side labels of a rebased pane carry no unit, because they count index
  points, and the readout keeps the unit of each series' own figure. The package stays
  import-light (standard library, Rich, Textual and `fund.text_safety` only; guard
  `test_import_fund_tui_charts_is_light`). The cockpit now has a `GP` price chart
  function (group Markets, opened on an instrument, one panel at a time): candles, line
  or area over a volume pane, a log scale, a comparison with the portfolio's benchmark
  rebased to 100, and the range buttons, drawn from the stored daily bars, which are
  split and dividend adjusted. It follows the linked instrument, which is the Yahoo
  symbol of the listing picked, reads five years of bars and opens on the `1Y` range;
  `MAX` reads every stored bar. One header line above the chart gives the name and
  symbol, the price unit, the date of the newest bar and the adjustment (worded
  "split+div adjusted" when the full note would not fit the width); in the comparison it
  leaves the unit out and names the benchmark.
- **fund**: the cockpit can read the stored daily bars of one listing, oldest first, and
  the benchmark symbol of a portfolio's mandate, through `fund.observe.price_series` and
  `fund.observe.benchmark_symbol`. A bar that lacks an open, high, low or close keeps
  `None` there, never zero, and a minor price unit such as `GBp` is kept as stored. The
  `GP` price chart draws the series.
- **fund**: the NAV and drawdown chart in the Performance view. Under the return and risk
  strip it draws the stored NAV and the mandate's benchmark, both rebased to 100 at the
  first visible mark, over a drawdown pane; the readout beside the crosshair keeps the NAV
  in the mandate's base currency, while the side labels of the rebased pane carry no unit.
  A legend above the chart names each line with a dot in the line's colour and says the
  chart is rebased to 100, and the drawdown axis and readout are in percent like the
  strip's `max-dd`; a short chart drops the drawdown pane first. The chart shows when the
  view has at least 24 rows and
  takes about 40 percent of its height, and the holdings table keeps the rest. Below 24
  rows, or with fewer than two NAV marks, one line of text takes its place: the last NAV,
  the change over the window and the as-of date, or how many marks exist, since the daily
  mark adds one a day. A failed NAV read says so on that line and leaves the strip and the
  table working. The marks come from the new `fund.observe.nav_series`, which reads the
  rows `performance_summary` measures, drops a benchmark level taken from another
  benchmark and fills a hole between two benchmark levels with the one before it.
- **fund**: building blocks of a cockpit workspace of up to four panels, in
  `fund.tui.workspace`: a registry of functions, the ten existing views and the `GP`
  price chart (above), each with a code, a title and a group; a layout model that fits a requested arrangement (one panel, two
  side by side, two stacked, four) to the terminal size and repairs a stored layout on
  load instead of trusting it; a layout store that keeps the last and the named
  layouts in the LangGraph store, as the Ask history does; a panel widget with a title
  bar, a link toggle, a close button and a row of action buttons (below); and a grid
  host that shows one to four panels and keeps the hidden views mounted so their state
  survives. The cockpit now shows its
  ten views through the workspace, with no change in what the views do: the menu bar and
  the command bar (below) open a view, and each view keeps its state while another is
  shown. The cockpit can show one to four panels at once, chosen from a layout selector in the
  header or from the menu bar's Layout menu (one panel, two side by side, two stacked,
  four panels; the selector follows a choice made in the menu) and refitted to the
  terminal size: a window too small for the request shows fewer panels and a wider one
  brings the rest back. Every visible panel is repainted on each tick, a slow read in
  one view does not hold up the others, and the keys (approve, reject, killswitch,
  save and the rest) act only on the active panel. The workspace can also carry one
  instrument ticker, shown in the header as `ticker: <SYMBOL>` or `ticker: -` on a
  terminal at least 100 columns wide (a narrower one has no room for it), that every
  panel whose link toggle is on hands to its view, hidden panels included; a view opts in
  by defining `set_ticker`, so none of the ten existing views changes. Unlinking a panel
  stops its updates and linking it again brings it to the current ticker. The command
  bar (below) sets the ticker today, and later screens will set it too. The cockpit
  reopens the way it was left: it
  restores the last layout (panels, link toggles and ticker) when it starts, saves it in
  the LangGraph store, as the Ask history is kept, each time the panels change, and
  saves it again before it hands over to `optimizer` for a stack command and when it
  is quit normally, so the reopened cockpit shows the same panels. The store is read
  and written on a background thread: until the saved layout has been read the default
  layout shows, and a layout chosen in that time is kept. Leaving waits at most two
  seconds for the queued writes, so a store that stalls cannot hold the exit. The wait
  ends when the store has answered, not when the cockpit has handled the answer, so a
  quit or handoff while the saved layout or a named layout is still being read or
  written no longer costs the whole wait, and the layout chosen is the one saved. A
  store that is down, or a saved layout that cannot be read, leaves the cockpit on its
  default layout (one panel, Posture), with nothing on the status line; a layout that
  cannot be saved is not retried until the next change.
  `fund-tui --view <key>`, which `optimizer` passes on each reopening, now only picks
  which panel is active: a view already shown is made active, and any other takes the
  active panel's place in the restored layout. Without `--view` the cockpit no longer
  opens on Posture when a layout was saved. The handoff still names one of the ten view
  keys. A clickable menu bar sits under the header, on one row with the command bar
  (below). The Daily brief's `Esc` returns focus to the menu bar's first button (the
  `Menu` button below 80 columns). The menu bar has a button for each group that has
  functions (Markets, Macro, Research, Fund and Admin) and a `Layout` button, each with a
  `▾`. A click, or
  `Enter` on a button reached with `Tab`, opens one list under the button: the group's
  functions as `CODE  Title`, which open in the active panel and take focus, or the
  four arrangements, `Save layout...` and `Open layout...`. `Esc`, a second click on the
  button, a click elsewhere or leaving the list closes it with no choice. `Save layout...`
  asks for a name (cleaned and cut to 40 characters; an empty one is refused in the
  dialog) and keeps the panels on screen under it, 20 at most, with the outcome on the
  status line (`layout "x" saved`, `layout not saved: 20 named layouts is the limit`,
  `layout not saved`). `Open layout...` lists the kept layouts, `Enter` or Open shows
  one, and Delete forgets one after a confirmation; with none kept it says
  `no saved layouts`. Without a layout store both say `layouts are not available here`.
  The store is read and written on the layout thread, never on the event loop, and a
  layout opened by name is also saved as the last one. Under 80 columns the groups fold
  into one `Menu` button that lists every group's functions under group headings, and
  `Layout` stays. The command bar takes the rest of that row and one line: a function
  name or code, an instrument or both (`audit`, `NVDA`, `NVDA decisions`), read as a
  function plus an instrument query (cut to 80 characters, control characters removed).
  `/` focuses it from anywhere except a text field, where it stays a typed slash, and an
  open menu list, which ignores it; `Esc` clears it and
  returns focus to where it was. A list of suggestions floats over the panels, the
  matching functions first and the instruments after, and `Enter` or a click chooses:
  a function opens in the active panel, an instrument sets the workspace ticker, and
  `NVDA decisions` offers `Open Decisions on NVDA` to do both. With nothing to choose
  `Enter` changes nothing and the status line says nothing matched. The instrument
  search reads the active instruments by ticker or name, an exact ticker first, with no
  write (`fund.readers.instrument_search_reader`, over
  `UniverseRepository.search_instruments` and the `InstrumentSearchReader` port in
  `portopt_db.ports`). It runs on a worker thread 150 ms after the last keystroke and
  lists 8 at most; an answer for text that has since changed is dropped, and a search
  that fails shows `instrument search failed` on the status line and leaves the bar
  usable. The bar only reads and changes what is on screen: it records no audit row.
  Every panel shows its function's actions as a row of buttons directly under its title
  bar, one for each key that acts on that function's view and labelled with the key
  (`Approve  a`): Approve, Reject, Edit weights, Steer, Killswitch and Re-arm under
  Decisions; Save constraints, Override limit and Remove instruction under Constraints;
  New portfolio, Inputs, Run now and Daily brief under Posture; Run now, Barge in,
  Follow live and Expand read-out under Deliberation; the three Audit filters and
  Export; Previous day, Next day, Deliberation and Export under the Daily brief; Export
  under Ask; Launch and Add instrument under Data; and the five Stack actions. A
  function with no keys, such as Performance, shows no row. A button makes its panel
  the active one, moves the keyboard into it, and then runs the very action its key
  runs, so every confirm and the rule that an approve needs a selected candidate apply
  unchanged, and a button never acts on another panel's view. The keys all keep
  working. While the database gate is shut a button is greyed out, as its key is, with
  the reason as its tooltip and its label unchanged, and it comes back with the keys. A
  button never takes Tab focus. Where a panel is too narrow for one line (50 columns
  side by side at 100 columns) the buttons wrap onto more lines, so every one stays on
  screen and can be clicked. The help overlay (`?` or `F1`) now mentions the mouse, the
  buttons, the menu bar and the command bar, and fits a 24-row, 80-column terminal with
  its Close button beside the title, where its last lines and the button had been cut
  off.
- **portopt-db**: `portopt_db.data_jobs` is the table of the 13 ingestion data jobs a
  person may start from the cockpit (REQ-ING-047). Each entry names the CLI command, the
  job slot its scheduler step claims, the arguments it takes and whether the CLI command
  takes `--detach` (`DataJob.detachable`; nothing reads it at run time, and
  `tests/test_data_jobs_in_step.py` holds it to the command's options).
  - `validate_args` checks a request against its entry and returns it normalised: types,
    ranges, patterns, choice lists and the cross-argument rules of `daily-events` and
    `add-instrument`. Text with a control, format, surrogate, line-separator or
    paragraph-separator character is refused rather than cleaned (a space is allowed).
    `is_hidden_character` and `TEXT_MAX_LENGTH` are that rule and the 100-character limit
    of free text, which the request repository also uses for the requester label it
    stores. `workers` has no default, so the daemon setting
    `YFINANCE_FETCH_WORKERS` applies unless the requester sets it.
  - `build_argv` turns a validated request into the command line that follows
    `python -m app.cli`, with no shell involved, and `slot_for` names the job slot a run
    claims.
  - The module imports only the standard library, because `portopt_db` must not import
    `app`. `tests/test_data_jobs_in_step.py` reads it and the ingestion CLI with `ast`
    and fails when the command names, option keys and flags, fetch modes, choice lists,
    period pattern or job slots differ between them.
- **portopt-db**: a request to start a data job is one `background_jobs` row of job type
  `data_request:<name>`, kept by `DataJobRequestRepository` in
  `portopt_db.repositories.jobs` (REQ-ING-048). This is the storage layer. A request comes
  from `portopt <job> --detach` (see the **ingestion** entry on `--detach`) or from the
  cockpit's Data view (see the **fund** entries), and the ingestion scheduler claims the
  requests (see the **ingestion** entry for the poller).
  - `submit` validates the request and refuses a second pending or running request for
    the same job with `RequestAlreadyActiveError`, which carries the existing id and
    status. The insert runs in a SAVEPOINT, so losing a race on the active-slot unique
    index leaves the caller's session usable. The row is stamped with a heartbeat when it
    is inserted, because the ingestion orphan reaper fails any pending or running row
    without a fresh one.
  - `claim_next` fails the requests nobody took within a maximum age (message starting
    `expired`), then claims the oldest remaining one with an `UPDATE` guarded on
    `status = 'pending'`, so two claimers never get the same request. `heartbeat` and
    `finish` act only on request rows; `finish` cuts the message at 300 characters,
    replaces each control, format, surrogate, line-separator or paragraph-separator
    character with a space and writes the outcome whatever status the row has.
  - `get` and `latest_by_name` return `RequestRecord`. A damaged row reads back with an
    empty `name` instead of raising, for the poller to refuse.
  - `RequestRecord`, `RequestAlreadyActiveError` and the `DataJobRequestPort` protocol
    live in the stdlib-only `portopt_db.data_job_requests`, so the cockpit can type
    against the queue without importing SQLAlchemy.
    `tests/test_data_job_request_port.py` holds the repository to the port's signatures.
- **ingestion**: the scheduler now serves start requests for the data jobs (REQ-ING-049).
  A new interval job, `data_request_poller`, in `app.services.jobs.data_requests` looks
  for a request every `SCHEDULER_DATA_REQUEST_POLL_SECONDS` seconds (default 5, from 1 to
  60) and starts the job as a child process, `python -m app.cli <job> ...`, so the job
  claims its own slot and writes its own progress as a manual run does. A request comes
  from `portopt <job> --detach` or from the cockpit's Data view.
  - A claimed request is checked again before anything starts, because the row is not
    trusted. A damaged row, a name or argument that `validate_args` refuses and a stored
    request over 4096 bytes are failed with a message that starts `refused`. A job whose
    slot a scheduler run already holds is failed with the slot's own message, `A job is
    already in progress (id=...)`. The argument list comes from `build_argv`, is passed
    without a shell and with no standard input, and a `Popen` that cannot start fails the
    request with `could not start the job; see the scheduler log`.
  - The claim is committed before the child starts, so a crash after the spawn cannot
    leave a request `pending` while its child runs. Every output line of a child reaches
    the daemon log at INFO as `data-request <job>: <line>`. While a child lives its row's
    lease is renewed on every tick; when it exits the row is `completed`, or `failed`.
    A `daily` or `refetch-all` request, which exits 0 whatever its steps did and owns no
    slot row, stores `finished; see the rows of its steps` as its message instead of
    `completed` (its status is still `completed`), so that a reader is pointed at the
    rows of the steps rather than told that everything went well.
    A failed row shows the child's last output line only when it is a message the CLI
    wrote for a person, and `add-instrument` is the one job whose CLI does: a line shaped
    `add-instrument: <text>` (its `AddInstrumentError` texts are written for a reader), at
    most 1000 characters long, with no traceback in the last 20 lines and nothing in it
    that a pattern check takes for an exception name, a URL, a host, a port, an address or
    a path. The check is a pattern match, not a guarantee: the stored text is that CLI's
    own line or a generic status line, and a reader shows it as it is. Any other last line
    (a log record, a library error, a line under another job's name, which could be
    anything the child printed) stays out of the row, which then reads `exited with status
    <N>; see the scheduler log`, and goes into the failure's log record instead, with
    credentials masked.
  - `SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS` (default 120) fails a request that nobody
    picked up in time as `expired`, so a request made while the daemon was down never
    starts long afterwards. Only the poller expires a request: with the scheduler stopped,
    as on a stack brought up with `--profile fund` alone, the row stays `pending`, the Data
    view shows it pending and the job refuses a new request until the scheduler runs again.
    `SCHEDULER_DATA_REQUEST_MAX_CHILDREN` (default 3) caps the
    children alive at once; a further request stays `pending` until a place is free or it
    expires. Keep both well below `SCHEDULER_ORPHAN_HEARTBEAT_TIMEOUT_SECONDS`. The three
    settings are listed in `ingestion/.env.example`.
  - On SIGTERM the daemon sends SIGTERM to the children, kills those still alive after
    `CHILD_STOP_TIMEOUT_SECONDS` and then drains the scheduler as before; it claims no
    further request once it has begun. No tick follows the shutdown, so it also settles the rows of those
    children before it drains: a child it stopped is failed with `stopped: the scheduler
    is shutting down`, and one that had already exited keeps its real outcome. A database
    fault at that moment is logged as a WARNING and leaves the rows to the orphan reaper.
    The stop takes up to `CHILD_STOP_TIMEOUT_SECONDS` plus `_KILL_REAP_SECONDS` for each
    child that has to be killed, ahead of the drain. The `stop_grace_period` of the
    scheduler service in `docker-compose.yml` must stay above the drain timeout plus that
    sum for as many children as `SCHEDULER_DATA_REQUEST_MAX_CHILDREN` allows; the comment
    above it works the sum out for the defaults.
  - Every failed request is logged at WARNING with the job name and the request id (ERROR,
    with the traceback, when the child could not be started) and counted in `jobs_failed_total` under the label `data_request:<job>`,
    or `data_request:unknown` for a row with no valid job name. A fault of the poller
    itself, a tick that failed or rows it could not settle at shutdown, is logged with its
    traceback and counted under `data_request:poller`. Credential query values
    (`api_key`, `token`, `access_token`) and the password of a `scheme://user:password@`
    URL are masked in anything stored or logged from a child's last line, and the child
    runs with `PYTHONUNBUFFERED=1` so that last line is the last thing it wrote.
  - A running request whose lease has run out is failed by the orphan reaper like any
    job. The reaper never re-runs it, under `SCHEDULER_ORPHAN_STRATEGY=reclaim` either,
    the outcome of a child that is still alive replaces that failure, and the reaper no
    longer decrements `jobs_in_progress` for such a row, which never incremented it.
- **ingestion**: the 13 data commands (`daily`, `refetch-all`, `yfinance`, `universe`,
  `fx`, `fred`, `news`, `market-structure`, `calendars`, `market-summary`, `options`,
  `add-instrument` and `daily-events`) now run in the scheduler container when typed as
  `portopt <job>` on the host, the way `portopt fund <command>` runs in the fund
  container (REQ-ING-050). `app.data_passthrough` runs `python -m app.cli <job> ...` there
  with `docker compose exec`, in the foreground, hands the arguments over untouched and
  returns the command's exit status. A terminal is allocated only when both stdin and
  stdout are terminals, so piped output carries no carriage returns.
  - The console entry of `portopt` is now `app.cli:main` instead of the Typer instance
    `app.cli:app`, and only `app.cli:main` forwards. A host install needs a reinstall to
    pick it up (`uv tool install --reinstall-package portopt ...`: the version number is
    unchanged, so uv otherwise reuses its cached build); an install made before keeps its
    old entry script and still runs every job in the host process. `portopt <job> --help`
    is still answered on the host. `-h` also stays on the host, where Typer refuses it as
    an unknown option. Every other command runs as before. `python -m app.cli <job>`,
    which the scheduler's request poller and `scheduler/*.sh` use, calls `app` directly
    and never forwards.
  - A forwarded run takes its environment from the scheduler container, not from the
    host shell: `YFINANCE_FETCH_WORKERS`, `LOG_LEVEL` and the other variables set on the
    host no longer reach the job.
  - `portopt add-instrument` is forwarded too, so it needs the scheduler container, which
    `portopt start` always brings up. A stack started by hand with `docker compose --profile
    fund up -d` has none, and the command exits 1 there with the stopped-scheduler message;
    `PORTOPT_RUN_LOCAL=1` runs it in the host process against `DATABASE_URL` instead.
  - With no checkout to be found, the scheduler stopped or Docker unusable, the command
    prints a short message on stderr and exits 1; for a stopped scheduler the message ends
    with ``Run `portopt start` to start it.`` Ctrl-C exits 130.
  - `PORTOPT_RUN_LOCAL` set to `1`, `true` or `yes` (any case) makes `portopt <job>` run
    the step in the current process instead of forwarding it. The `scheduler` service of
    `docker-compose.yml` sets it to `1`, so the same command typed inside the container
    runs the step itself and does not look for Docker.
- **ingestion**: the 12 job commands, every data command but `add-instrument`, take
  `--detach`: `portopt <job> --detach` asks the scheduler to run the job and returns
  instead of following it (REQ-ING-051). The host writes one start request through
  `DataJobRequestRepository` (`app.data_detach.request_detached`), waits up to 15 seconds
  for the scheduler's poller to take it and prints one line. `add-instrument` has no
  `--detach`: it claims no job slot and takes seconds, so there is nothing to detach.
  - `<job>: started in the scheduler (request <id>)` goes to stdout, with exit status 0,
    once the request is `running` or `completed`. Every other outcome prints one line on
    stderr and exits 1: the job already has a pending or running request (the line names
    its id); the scheduler failed the request, in which case the line is its own message
    (a refused argument, `A job is already in progress (id=...)` when a scheduler run holds
    the job's slot, `expired`, or `exited with status <N>; see the scheduler log` for a
    child that failed, printed once and never with the job name twice); the scheduler did
    not pick the request up within the 15 seconds; or the
    database fails. A failure before the request is written prints `<job>: the database is
    not reachable`; one while its outcome is awaited prints ``<job>: the request was
    written but its outcome could not be read; check `portopt status`.``, since the
    scheduler may still start the job. A dropped or unmigrated database (a driver
    `ProgrammingError` or `InterfaceError`) gets those two lines too, never a traceback.
  - A request that the wait leaves `pending` stays in the table and the poller expires it
    when it is older than `SCHEDULER_DATA_REQUEST_MAX_AGE_SECONDS`, so a scheduler that was
    down never starts it long afterwards. Until then a new request for the same job is
    refused as already pending.
  - `yfinance --detach` sends `--workers` only when it was typed, so the host's own
    `YFINANCE_FETCH_WORKERS` never overrides the scheduler container's. `daily-events
    --detach` sends `--backfill` and `--force` together, and `--force` alone is dropped as
    it is on a local run. The option's own checks (a malformed `--period`, `--workers`
    out of range) still run first, and the request is validated again before it is stored.
  - On the terminal, next to that line, a refusal or failure also shows one WARNING record
    (the CLI logs to stderr) that names the job, and the request id when one exists. The
    command's own records carry no driver text above DEBUG, where the stored message of a
    failed request, the status of a blocking request and the driver's text go.
  - `--detach` boots quietly in all 12 commands (one shared helper, `_detach_or_boot`,
    replaces the 12 copies of the branch): the console logs at WARNING, and the
    `app.database` and `portopt_db.engine` loggers are held at CRITICAL, so the boot's
    INFO notes, the engine's own ERROR record for a fault inside a session (it carries the
    driver's first message line, which can name the host and port) and the failure to
    initialise the database stay off the terminal. A logger's level hides a record
    without swallowing the exception behind it, so the circuit breaker still sees every
    fault. A database that cannot be initialised, in development (which tolerates it) as
    in production (which raises), ends in the one `<job>: the database is not reachable`
    line, with no driver text and no traceback. `LOG_LEVEL=DEBUG` keeps every record. An
    ordinary refusal adds no engine record.
  - The line printed when the job started now points to the cockpit's Data view, not to
    `portopt status`, which reports Docker and service health and never a job's progress.
- **fund**: the cockpit's request to run an ingestion data job, and the read model its
  Data view shows (REQ-ING-052, REQ-ING-053). The Data view's keys call the action, and
  its table is read through `data_jobs_summary` (see the entry on the view below).
  - `apply_action("data_job", target=<job name>, new_value=<arguments>)` checks the
    arguments with `portopt_db.data_jobs.validate_args`, queues one pending
    `data_request:<name>` row through `DataJobRequestRepository`, appends one audit row
    (job name, checked arguments, request id; no portfolio and no run) and returns the
    request id in `ActionResult.detail`. An argument the user left out stays out: a
    `yfinance` run with no `workers` takes the scheduler's own `YFINANCE_FETCH_WORKERS`.
    An unknown job, a refused argument or a request that is already pending or running
    raises `ValueError` and writes neither row. The action never commits, and a repeated
    idempotency key returns the first result without a second request.
  - `fund.observe.data_jobs_summary` returns one `DataJobRow` per data job, in the CLI's
    order: the progress of the job's scheduler slot (status, units done and expected,
    finish time) and the status and stored message of its newest request. The composite
    jobs (`daily`, `refetch-all`, `add-instrument`) claim no slot and carry no progress.
    The slot is read by the new `FundJobRepository.latest_progress`, which gives the
    newest `background_jobs` row of each job type it is asked about and writes nothing.
- **fund**: the cockpit has a Data view that lists the 13 ingestion jobs and starts one in
  the background (REQ-ING-053). It is the ninth of the ten views, between Daily brief and
  Stack, and `fund-tui --view data` opens the cockpit on it.
  - Each row shows the job, its last run (the status of the job's scheduler slot and when
    it ended), its progress (units done over units expected) and the newest start request
    with the message stored on it, left off when it only repeats the status word (a plain
    completed request reads `● completed`, not `● completed: completed`). A finished
    `daily` or `refetch-all` reads `● completed: finished; see the rows of its steps`. A
    status is a dot and a label, never a colour alone. The table is read on a worker
    thread at each poll tick; a failed read keeps the last rows and says why on a line
    above the table.
  - `l` launches the selected job and `d` adds an instrument, both through
    `apply_action("data_job")`. A job with arguments opens a form first: a blank field is
    left out, so the job's own default or the scheduler's setting applies, and a value the
    job refuses keeps the form open with the reason shown under the fields. A confirm
    follows. It names the command, as `portopt <job> ...`, and says that the job runs in
    the background, in the scheduler, while the cockpit stays open; for `daily`,
    `refetch-all` and `yfinance` it adds that a first full run can take many hours. A job
    that already has a request pending or running is refused with that message on the
    status line.
  - Both keys write to the database, so they are write actions: while the database
    breaker is open they are disabled and refuse with the gate's reason, and they refuse
    while another action holds the action lock. They hand nothing to the host and close
    nothing, so they work however the cockpit was started.
  - The Ask agent has no data-job verb, so a start request can only come from these keys
    or from `portopt <job> --detach`.
  - `app.handoff.VIEW_KEYS`, the view keys the host accepts in a cockpit request, lists
    `data`, as `tests/test_handoff_protocol_in_step.py` requires of every view key.
- **docs**: `README.md`, `CLAUDE.md`, `fund/README.md`, `ingestion/README.md` and
  `packages/portopt-db/README.md` describe the data jobs as they run now: `portopt <job>`
  in the scheduler container, `--detach`, the Data view and its keys, the eight scheduled
  jobs with `data_request_poller`, the request channel, `PORTOPT_RUN_LOCAL`, and the
  scheduler container that `portopt add-instrument` now needs.
- **ingestion**: `app.handoff` is the host half of the channel through which the cockpit
  asks `optimizer` to run a stack command (REQ-ING-041). `read_request` reads the
  request file the cockpit writes into the bind-mounted `exports` directory and returns it
  only when it is a regular file (not a symlink) of at most 4096 bytes, a JSON object with
  exactly the keys `version`, `nonce`, `action`, `view` and `portfolio`, version 1, the
  nonce issued for that cockpit launch, an action from a fixed table (each action name maps
  to one fixed `portopt` argument list), a cockpit view key and a canonical lowercase UUID
  or null. Anything else is refused and nothing runs.
  - The file is removed whatever the outcome, and a valid request whose file cannot be
    removed is refused too, so a request never runs twice.
  - Each refusal and each failed removal is logged with a fixed reason. The log never holds
    the nonce or a value from the file, which the container writes.
  - The cockpit half is `fund.tui.handoff` (REQ-ING-042), a stdlib-only module that
    carries the same constants, because the import guards forbid a module shared with
    `app`. `write_request` accepts only the six fixed action names and writes a temporary
    file in the exports directory that it renames onto `.handoff-request.json`, owner-only,
    so the host never reads a partial file and a failed write leaves nothing behind. A
    request over the 4096-byte cap is refused before anything is written. It writes only
    when `PORTOPT_HANDOFF_NONCE` holds 32 lowercase hex digits, which `optimizer` sets
    for the cockpit it launches; a cockpit opened any other way raises
    `HandoffUnavailable`. The request holds no credential: the nonce is a token issued for
    each cockpit launch and is kept out of the logs.
  - `tests/test_handoff_protocol_in_step.py` reads both modules with `ast` and fails when
    the exit status, file name, nonce variable, protocol version, size cap, request keys,
    action names or view keys (the host's `VIEW_KEYS` against the keys of the cockpit's
    `VIEW_SPECS`) differ between them, or when the command a stack dialog names differs
    from the argv the host runs for that action.
  - Only the cockpit's stack actions (below) call `fund.tui.handoff`, and the keys of the
    Stack view call them. The `optimizer` command is the only caller of the host half (see
    below).
- **fund**: `fund-tui` takes `--view <key>` and opens the cockpit on that view instead of
  Posture, with focus inside it (REQ-ING-044). The
  keys are the views' own (`posture`, `deliberation`, `decisions`, `mandate`, `audit`,
  `performance`, `ask`, `brief`, `data`, `stack`) and the match is exact: a key in another case, with a space
  around it or empty is a usage error (exit status 2) that lists the valid keys, raised
  before the database or the shell is touched. `fund-tui [<portfolio>] --view <key>` accepts
  the two in either order.
  - `launch` and `resolve_view` are public functions of `fund.tui.app` (`launch` was local
    to `main`), and `ShellApp` takes `initial_view`, refused with `ValueError` when it is
    not a view key.
- **ingestion**: the `optimizer` command is installed with `portopt` as a second console
  script of the same package (REQ-ING-035). It starts the stack as `portopt start` does,
  run from the checkout so that the checkout's `.env` is read, then opens the cockpit
  (`fund-tui`) in the fund container: `optimizer` for the fund-wide cockpit,
  `optimizer <portfolio-uuid>` for one portfolio (the UUID in its hyphenated or 32-digit
  form). The stack commands (`setup`, `start`, `stop`, `status`, `migrate`) stay under
  `portopt`.
  - Anything that is not one portfolio id is refused before the stack starts and before the
    passphrase is asked for: a word meant for `portopt` (`optimizer status`), an option
    such as `--help`, or a second argument. The command prints the usage and exits 2.
  - The exit status is 0, or the cockpit's own status after a session, and 1 for any
    failure: no checkout found (set `OPTIMIZER_REPO`), `portopt start` failed, a Docker
    error, the fund engine not running (the message names `portopt setup --reconfigure`), or
    a cockpit request that was refused. Ctrl-C while the stack starts ends it with 130 and
    one line, not a traceback.
  - A relative `OPTIMIZER_REPO` works: the command reads it against the directory it was
    typed in and makes it absolute before it moves into the checkout.
- **ingestion**: `optimizer` runs the host command a cockpit asks for and then reopens the
  cockpit (REQ-ING-043). A cockpit that exits with status 75 has recorded a request
  (`app.handoff`); `optimizer` runs the matching `portopt` command in the same terminal,
  with its prompts and output, and opens `fund-tui` again on the view and portfolio the
  request names. In the cockpit only the five keys of the Stack view record a request, so
  any other session still ends with the cockpit's own status.
  - Every cockpit launch is given its own nonce (`docker compose exec -e
    PORTOPT_HANDOFF_NONCE=...`), and the request file is removed before each launch and
    after a cockpit that did not ask for anything. A request that is missing, a symlink,
    over 4096 bytes, written for another launch or for an action outside the fixed table is
    not run: `optimizer` prints its own line and exits 1, and one logged warning names the
    reason (a fixed text, never a value from the file). Only fixed `portopt` argument lists
    run, started without a shell (`app.handoff.run_host_action`): the action's entry of the
    table, or, for a refused stop the person agreed to force, its entry of
    `FORCED_HOST_ACTIONS`. Each command run is logged at debug level with the action key and
    the exit status, so a session that configured logging prints nothing extra before the
    Enter prompt; a forced stop is logged as a warning. Nothing from the request file is
    logged.
  - After a `stop` that succeeded, `optimizer` says the fund engine is stopped and how to
    start the stack again, exits 0 and does not reopen the cockpit.
  - A `stop` that was refused because fund commands are still running is offered again with
    `--force`, on a terminal only. The forced argument list is a fixed table entry, not a
    flag the supervisor adds. Any answer but yes, end of input, a pipe, or a refusal for
    another reason (a failed stop may have stopped part of the stack) runs nothing more and
    carries on as after any other failed command, below.
  - `portopt migrate` stops the scheduler and fund daemons and leaves them stopped. After a
    migrate that succeeded and left the fund engine off, `optimizer` runs the start path
    before it reopens the cockpit, as it does at launch, so it asks for the passphrase
    again; a start that fails ends the session with its status. A migrate that found
    nothing to do leaves the engine running, and a failed migrate is never followed by a
    start.
  - `portopt setup --reconfigure` restarts nothing, so the fund container would keep the
    old provider and secrets. After a setup that succeeded, `optimizer` runs the start path
    whether the engine runs or not, which renders the new configuration and recreates the
    fund container, before it reopens the cockpit; a start that fails ends the session with
    its status. A setup that leaves no LLM backend configured leaves the engine off, and
    `optimizer` prints the fund-off lines and exits 1 instead of reopening. A setup the
    person aborted (non-zero status) starts nothing.
  - After any other command the cockpit reopens while the fund engine runs, once the person
    has pressed Enter on a terminal (end of input carries on). When the engine is not
    running, `optimizer` exits 1 without reopening: after a `setup`, `start` or `migrate`
    that succeeded it prints the fund-off lines (configure a backend with
    `portopt setup --reconfigure`); after a command that failed, or after any other command
    (`stop`, `status`), it says the engine is not running and to run `optimizer` again.
  - Ctrl-C during the command reaches it as well as `optimizer`, which waits for the command
    to finish instead of ending it, so `portopt migrate` can restart the daemons it stopped
    and remove its partial dump; the session then ends with 130 and one line.
- **ingestion**: `optimizer` asks before it starts a stack that is not running
  (REQ-ING-046). With no `db` service running, on a terminal, it prints "The stack is not
  running. Start it now? [Y/n]" and starts only on Enter, `y` or `yes`, in any case. Any other
  answer, or end of input, starts nothing, prints "optimizer: not started." and exits 1.
  - With stdin or stdout piped, nobody can answer, so it starts as before and reads no input.
    A running `db` service means no question, whatever else is stopped, and so does a stack
    that stops during the session (after a migrate): the question is asked once, before the
    first start.
  - If Docker cannot say what runs, the stack counts as stopped and the question is asked;
    the start then reports Docker's own failure. Ctrl-C at the question ends with 130 and one
    line, not a traceback.
- **fund**: the cockpit can ask `optimizer` to run a stack command, from a new Stack view
  (REQ-ING-045). Stack is the last of the ten views (opened by
  `fund-tui --view stack`) and binds `s` start, `h` stop, `m` migrate, `c` setup and `i` status to the
  actions `ShellApp` gains: `action_stack_start`, `action_stack_stop`,
  `action_stack_migrate`, `action_stack_setup` and `action_stack_status`. Each confirms,
  records a host request (`stack.start`, `stack.stop` or `stack.stop_all`, `stack.migrate`,
  `stack.setup`, `stack.status`) through `fund.tui.handoff` and exits with status 75, so
  `optimizer` runs the command in the same terminal and reopens the cockpit on the view and
  portfolio it was on.
  - The view reads out the database (`● Database: reachable`, or `○ Database:` with the
    refusal text of the write gate), the fund engine and the launch mode (`● Launched by
    optimizer`, or `○ Launched directly` with the `portopt` command to use in a terminal),
    and says that the ingestion daemon and the other containers are not visible from the
    cockpit and that `i` runs `portopt status` on the host. The help overlay lists the keys.
    While a stack dialog is open the view's keys do not reach the view, so pressing one
    again opens no second dialog.
  - Every action confirms first, because closing the cockpit ends what it is doing. The
    dialog says the cockpit closes, the command runs in this terminal and the cockpit
    reopens here (not after a stop), and names a run, an inputs save or an Ask question
    in flight. A stop is one dialog that offers the fund engine (`portopt stop`) or the
    whole stack (`portopt stop --all`). While an approval or another gate change is being
    applied, the actions refuse with a status line and open no dialog.
  - A cockpit that `optimizer` did not start (no valid nonce, as with `docker compose exec
    fund fund-tui`) writes nothing, stays open and names the `portopt` command to run in a
    terminal instead. A request that cannot be written also leaves the cockpit open, with a
    status line and a log record that holds only the exception class.
  - The Ask agent has no stack verb: its action table holds only decision verbs.
- **ingestion**: `portopt fund <command>` runs `fund <command>` in the fund container
  (REQ-ING-036), so the eight fund commands (`profile`, `run`, `approve`, `reject`,
  `status`, `report`, `nav-mark` and `mandate`) are reachable from the host, where only
  `portopt` and `optimizer` are installed. `portopt fund --help` lists them, but only
  while the fund engine is running: the `fund` CLI exists only in the container, so with
  the engine stopped the help is the stopped-engine message below, not the list.
  - Everything after `fund` reaches the container as typed: no shell and no splitting, and
    an option such as `--help` or a value after `--` belongs to the fund command, not to
    `portopt`.
  - A terminal is allocated in the container only when both stdin and stdout are terminals.
    With either piped (`portopt fund ... > report.csv`) the command runs without one, so the
    output carries no carriage returns. Under Git Bash (mintty) on Windows stdin is often a
    pipe, so the command runs there without a terminal and its output is plain text.
  - The exit status is the command's own, or 1 with a message and no traceback when no
    checkout is found (set `OPTIMIZER_REPO`), Docker cannot be run, or the fund engine is not
    running. The stopped-engine message has two lines. The first says "portopt fund: the
    fund engine is not running." and the second says that `portopt start` starts it, and
    that it starts only when a model backend is configured (see
    `portopt setup --reconfigure`). Ctrl-C ends the command with 130.
- **ingestion**: `portopt --help` groups the commands in three panels, Stack (`setup`,
  `start`, `stop`, `status`, `migrate`), Data (the ingestion steps and `add-instrument`) and
  Fund (`fund`), and bare `portopt` prints where to start (`portopt setup` the first time,
  `optimizer` to open the app, `portopt --help` for the rest) and exits 0 where it used to
  print a usage error (REQ-ING-037). `portopt --help` ends with the same
  `Open the app: optimizer` line. Every command keeps its name and its own help:
  `python -m app.cli daily` and `portopt daily --help` are unchanged.
- **tests**: a manifest keeps the `portopt` commands and the cockpit in step (REQ-ING-039).
  `tests/command_parity.toml` lists every user action once, with its `portopt` command,
  its cockpit view and key, where it runs, the `ActionKind` it applies and, while one
  side is missing, a gap that names the part of the plan that closes it (or, for barge-in
  on a live round, a permanent exemption). `tests/test_command_parity.py` reads
  `ingestion/app/cli.py`, `fund/src/fund/cli.py`, the cockpit and `ActionKind` with `ast`,
  without importing `app` or `fund`, and fails on:
  - a command or a cockpit view that no entry lists, or an entry that names one that no
    longer exists;
  - an `ActionKind` member that no entry names as its `kind`, or a `kind` that names no
    member;
  - a cockpit key that an entry names and that is not bound in that view;
  - an entry with neither both sides nor a reason, an entry with both sides and still a
    gap or an exemption, a command listed twice, a view that an action places and the
    manifest lists again;
  - a number of gaps different from `MAX_GAPS` (13 today: `portopt fund nav-mark`, which
    only the command line has, and the 8 actions and 4 views that only the cockpit has).
    Closing a gap lowers the constant in the same change; the five Stack commands (`setup`,
    `start`, `stop`, `migrate`, `status`) have their cockpit places, the keys `c`, `s`, `h`,
    `m` and `i` of the Stack view, and the 13 Data commands have the keys `l` and `d` of the
    Data view (`kind = "data_job"`), so none of them counts.

  A contributor who adds a `portopt` command, a `portopt fund` command, a cockpit view or
  an `ActionKind` adds or edits its `[[action]]` or `[[view]]` entry: both the command and
  the cockpit place when the feature exists on both sides, otherwise a gap that says what is
  missing. A new key binding that no entry names, and the view a key acts in, are not
  checked.
- **tests**: the ingestion unit suite can no longer reach the real `~/.local/bin` or the
  shell startup files (REQ-ING-038). An autouse fixture points `path_install`'s default bin
  directory at a throwaway one and makes the `userpath` calls inert, so a setup test that
  forgets to patch them cannot delete the old `optimizer` link or edit a shell `rc` file.
- **ingestion**: `portopt start` shows its progress while it builds the images and waits
  for the services, where it used to print "Rebuilding images..." and then nothing for
  minutes (REQ-ING-034).
  - On a terminal the build is one line that redraws: a bar, the BuildKit step count
    (`6/14 steps`), the elapsed time and the step running now, cut to the terminal's
    width. The wait for health is a spinner with the elapsed time and the services'
    states, read every 2 seconds from `docker compose ps`
    (`db healthy, scheduler starting, fund starting`).
  - In a pipe, a CI log, `TERM=dumb` or with `NO_COLOR` set, it prints one plain line
    per build step as it starts (`[scheduler builder 3/9] RUN uv sync ...`) and one per
    change of the services' states, without escape codes. `FORCE_COLOR` or
    `TTY_COMPATIBLE` do not turn a pipe into a live bar.
  - Each phase ends with a line saying how long it took (`Build finished in 4m12s`,
    `Services up in 41s`); a successful build fills the bar first. The same display
    appears when `portopt setup` starts the stack.
  - The commands, their environment and their exit codes do not change. A failed build
    or start stops with the same message as before, followed by the last 40 lines of
    its output (stdout and stderr together) instead of all of stderr. A status poll
    that fails shows nothing and never fails the start, a closed stdout (output piped
    into `head` that exits early) never fails the start, and a Ctrl-C while the bar
    starts still stops the docker command and shows the cursor again.
- **ingestion**: `portopt migrate`, the way through a start that stopped on pending
  migrations.
  - It brings the db service up and does nothing for an empty or current database.
    Otherwise it lists the revisions that will run and asks `Proceed?` (`--yes` skips it).
  - It stops the scheduler and fund one at a time and takes a `pg_dump --format=custom`
    with the db container's own client tools, streamed to
    `~/.portopt/backups/optimizer_db-YYYYmmdd-HHMMSS-pre-migrate.dump`. The dump counts
    only after `pg_restore --list` shows data for every table and the Alembic stamp and
    a full `pg_restore` read succeeds. Then it runs the Alembic upgrade on the host,
    reads the state back, and prints the dump's path and size.
  - A folder portopt creates is `0700`, and the default one is outside the checkout.
    `--backup-dir` or a `backup_dir` key in `~/.portopt/config.toml` picks another,
    which keeps its own mode, with a warning when other users can read or change it.
    The dump file is `0600`.
  - An existing dump is never deleted. It is never overwritten either, with one
    exception: on a filesystem without hard links (exFAT, some network shares) the final
    name is given by a rename after a check, so two runs started in the same second
    could collide there.
  - It refuses a database with tables but no Alembic stamp. It also refuses, before the
    prompt and again after it, while a `fund` or `fund-tui` command started with
    `docker compose exec` runs in the fund container (a round, an approval, the
    cockpit); the check cannot see other processes and finds nothing when Docker cannot
    be asked. `--no-backup` needs `--yes`.
  - No password appears on a command line: the dump uses the container's local socket
    and Alembic gets the URL through its environment.
  - An error the recovery has to swallow is shown and logged as one line with any URL
    password masked; its traceback is logged only at DEBUG.
  - A failed or interrupted dump or check deletes the partial file it created and leaves
    the database unmigrated. "Interrupted" means Ctrl-C, SIGTERM or SIGHUP (a closed
    terminal or a dropped SSH session), which `portopt migrate` catches while it runs.
  - When anything between the first stop and the end of the upgrade fails or is
    interrupted that way, it reads the state again. It restarts every daemon it had
    begun to stop (an interrupted stop may already have stopped one) if the database is
    still at its earlier revision or the state cannot be read; if the database moved,
    they stay stopped for `portopt start`. An interruption after the upgrade finished
    says so and points to `portopt start`.
  - Once the first signal arrives, further SIGTERM or SIGHUP are only noted, so they
    cannot cut the cleanup or the restart short. A second Ctrl-C can, and the warning
    names the daemons that may still be stopped.
  - Exit status: 0 on success or nothing to do, 1 on a refusal or failure, 128 + the
    signal number on SIGTERM or SIGHUP.
  - A SIGHUP that was ignored when it started stays ignored, so
    `nohup portopt migrate --yes` survives a dropped session. On Windows only SIGTERM is
    handled; closing the console window is not.
  - SIGKILL (`kill -9`) and a power loss cannot be handled. They may leave the
    `.partial` file and the stopped daemons behind, and a `kill -9` during the upgrade
    does not stop the Alembic child, which can still commit. Delete a leftover
    `.partial`, rerun `portopt migrate` (it says when there is nothing left to do), then
    `portopt start`.
- **portopt-db**: `portopt_db.migration_state`. `inspect_migration_state(url, alembic_dir)`
  reads a database's tables and Alembic stamp over a read-only connection and returns
  `EMPTY` (no table in `public`, the schema the tree owns; the fund's `langgraph` tables do
  not count), `AT_HEAD`, `PENDING` with the revisions an upgrade would run, oldest first,
  or `UNSTAMPED` (tables in `public` but no stamp: nothing can tell which revisions ran);
  a stamp the tree does not hold (a newer version migrated it) is an error.
  `start_refusal(status, auto_migrate=...)` is the one policy the entrypoints and
  `portopt` apply: `PENDING` is refused unless `PORTOPT_AUTO_MIGRATE` is on, and
  `UNSTAMPED` is refused even then. Run as `python -m portopt_db.migration_state`, it
  reads the state (also with the opt-out on) and exits 0 (proceed), 3 (refused, with the
  reason on stderr) or 1 (the state could not be read).
- **portopt-db**: `portopt_db.config.pin_postgres_driver(url)`, public and exported. It
  rewrites a URL that starts with `postgresql://` to `postgresql+psycopg2://` and leaves every
  other URL (an explicit driver, SQLite, an empty string) untouched. The engine, Alembic's
  `env.py` and the live-Postgres test fixtures use it, see SQLAlchemy 2.1 below.
- **docs**: requirement REQ-FUND-018 (the API key or token of the OpenAI family, Groq,
  Anthropic, NVIDIA, Google, AWS and Hugging Face models stays out of `repr`, `str` and the
  serialised form), REQ-FUND-026 (NVIDIA telemetry off), REQ-FUND-027 (the gateway check),
  REQ-FUND-028 (no request line in the log), REQ-FUND-029 and
  REQ-FUND-030 (what an `anthropic` and a `groq` request may carry), REQ-FUND-032 (the `google`
  provider never uses Application Default Credentials) and REQ-FUND-037 (the Hugging Face path
  never loads `hf_xet`), each with tests, in `docs/requirements.md` and `docs/test-plan.md`.
  REQ-FUND-038 (no write to a dot-prefixed path), REQ-FUND-039 (Hugging Face hub telemetry
  off), REQ-FUND-040 (a Groq request has a deadline) and REQ-FUND-041 (`google` ignores the
  Vertex switches) follow, and REQ-FUND-028 now also covers the SDK log variables.
- **README**: a `## Notices` section right after the badges. It states that the output is
  research and education material and not investment advice, that the software places no
  orders with any broker (`fund` records paper orders only), that `fund` sends the data
  you give it to the LLM provider you configure, that market data comes from third parties
  under their own terms, and under which licence the code is published.
  `tests/test_legal_notices.py` guards it.
- **ingestion**: an acknowledgement of Yahoo's terms. Market data comes through
  yfinance, an unofficial Yahoo Finance client, and Yahoo's terms restrict automated
  access and commercial use. `portopt setup` now shows the terms first and asks to
  accept them (default No; declining stops setup before any key or setting is stored),
  `--accept-yahoo-terms` (env `PORTOPT_ACCEPT_YAHOO_TERMS`) accepts them without the
  prompt and is required by a first `--non-interactive` setup, and the answer is kept as
  `yahoo_terms_acknowledged` in `~/.portopt/config.toml`, so a re-run does not ask
  again. `portopt start` passes it to the scheduler container as
  `YAHOO_TERMS_ACKNOWLEDGED` (the new `Settings.yahoo_terms_acknowledged`, default
  false, documented in `ingestion/.env.example`), which `docker-compose.yml` hands
  through from the compose environment, and stops with a message naming
  `portopt setup` when neither the stored config nor its own environment acknowledges
  the terms. The CI `docker-images` job sets the variable for its `up --wait` boot. The
  setup wizard's LLM provider prompt now says that the portfolio data you enter
  (holdings, constraints, optimisation inputs) is sent to the provider you choose,
  and `fund profile --help` says the answers go to the configured LLM provider
  (REQ-ING-026, REQ-ING-027, REQ-ING-028, REQ-ING-029, REQ-ING-030).
- **fund**: the building blocks for presenting four neutral candidate portfolios to
  you, which a rebalance run now uses (see the BREAKING entry under Changed). The
  pure tool `fund.tools.candidates.compute_candidates` fits `hrp`, `mean_risk`,
  `min_risk` and `risk_parity` on one returns panel with the same bounds, position cap,
  budget and moment estimators, always in that alphabetical id order, and reports per
  candidate only annualised volatility, CVaR 95%, largest position, number of positions,
  turnover from current holdings and the constraint check; a method that fails or
  breaches a constraint comes back `feasible=False` with its breaches beside the others.
  That tool's `feasible` is the bounds-only verdict; `fund.tools.candidates` also has
  `constraint_check_from`, `apply_constraint_check` and `recheck_candidates`, which
  re-judge a set by another check and keep each method's own breaches. The schemas are
  in `fund.schemas.candidates` (`CandidateSet`, `Candidate`, `CandidateMetrics`,
  `ConstraintCheck`, `CANDIDATE_IDS`), and none of them has a field that ranks or scores
  a candidate. `AgentRunRepository` gains `append_candidate_set`,
  `latest_candidate_set` (it logs a warning and reads as no set when the stored row is
  corrupt), `append_candidate_selection` and `latest_selected_weights`;
  `fund.audit.repository` gains `current_adviser_choice` and the decision kinds
  `SELECT_CANDIDATE_DECISION` and `EDIT_DECISION`, which the weight edit now writes.
  `fund.observe` gains `candidate_set` and `selected_candidate_id`, and the toolset binds
  a `compute_candidates` tool that applies the risk gate's own check to each candidate
  and persists the set as one `allocator` / `compute_candidates` decision.
  `optimize_portfolio` now shares its returns panel and its mean-risk
  fit (`ReturnsPanel`, `load_returns_panel`, `fit_mean_risk` in `fund.tools.optimize`)
  with the new tool; its results and error messages are unchanged, except that its
  practically unreachable no-weights path now reports
  `ValueError: optimizer produced no weights` instead of the bare text
  (REQ-FUND-043, REQ-FUND-044, REQ-FUND-045, REQ-FUND-046).
- **fund**: a guard that only a human resumes a paused run with approve.
  `fund/tests/unit/hygiene/test_no_unattended_approval.py` parses `fund/src` and lists
  every reference on the resume chain whose decision can be an approve, from
  `Command(resume=...)` through `apply_action`'s dispatch table (`ACTION_HANDLERS`) up
  to `fund approve`, the Decisions keys, the candidate confirm,
  the weight editor and a confirmed Ask action, each with its reason; a new reference
  fails it until a reason is written down. The daemon (`fund.scheduler`, `fund.worker`),
  the agent graphs with their toolsets and subagents, the Ask agent and `fund.tools`
  hold none, and the resume code in `fund.agents.graph`, `graph_hitl` and `profiler`
  only forwards the decision it is handed (REQ-FUND-051).

### Changed

Behaviour changes to know about:

- **fund**: the help overlay (`?`) says once what `RISK`, `PORT`, `CORR`, `EST` and `VIEWS`
  share, then each one's own keys, has one line for `LIST`, heads the lines of the Fund
  screens `FUND` (it said `VIEWS`, now the name of a function), and packs its audit,
  menu-bar, command-bar and mouse keys into two lines. A panel button no longer hides its
  key when its cell is narrow.
- **fund**: the frame of `RISK` and `PORT` (chips, reads, computation, painting) moved to
  `fund.tui._views.sourced_view.SourcedView`, which `LIST`, `CORR`, `EST` and `VIEWS` share.
- **fund**: the run's mapping of a profile onto the optimiser and each candidate's
  configuration are now public (`fund.tools.optimize.profile_constraints` and
  `profile_config`, `fund.tools.candidates.candidate_config`), so the cockpit can reuse
  them. A run computes its candidates as before.
- **ingestion, fund (BREAKING for upgrades)**: a start on a database that holds data and
  has pending migrations now stops instead of migrating it. Both container entrypoints
  ask `python -m portopt_db.migration_state` before the Alembic upgrade and exit with
  code 3, printing the current and head revision, how far behind the database is and what
  to run, without applying anything. `portopt start` runs the same check on the host
  before it restarts, builds or starts a container, and `portopt setup` no longer
  migrates such a database either. Run `portopt migrate` (it takes a verified backup
  first), then start again. A fresh install is unchanged: an empty database is still
  migrated on start, and one already at head starts as before.
  `PORTOPT_AUTO_MIGRATE=true` (compose passes it to both containers) restores the old
  migrate-on-every-start behaviour, without a backup, for unattended setups, on a stamped
  database. A database with tables but no Alembic stamp is refused (exit 3) even then, and
  by `portopt migrate` with any flags, because an upgrade would replay every revision from
  the start over its data; the refusal says how to stamp it by hand. Under
  `restart: unless-stopped` Docker retries a refusing container with a growing delay
  (measured at 3, 7, 13, 25 and 52 s, then about once a minute), and it starts by itself
  once the database reaches head.
- **ingestion**: `portopt setup` no longer installs a launcher script (REQ-ING-038).
  `optimizer` is a command shipped with the tool, so the step that used to link
  `scripts/optimizer` (or copy `optimizer.cmd` on Windows) into `~/.local/bin` now records
  the checkout (`repo_path`), removes a leftover launcher and keeps `~/.local/bin` on PATH.
  `repo_path` is recorded as an absolute path, and only when a real checkout is found: a
  tool install with no clone has none, and the fallback path inside the installed package
  is never stored. Setup logs the launcher paths it removed. `--skip-path-install`
  (implied by `--non-interactive`) skips the removal of the leftover launcher and the PATH
  edit, which change `~/.local/bin` and the PATH, but not the recording of the checkout,
  which is a config write: after a `--non-interactive` setup, `optimizer` typed in a new
  terminal still finds the checkout. The note that ends a setup now says to
  open a new terminal and run `optimizer`. The removal takes `~/.local/bin/optimizer` only
  when it is a symlink that points at a `scripts/optimizer` (a dangling one too), and
  `~/.local/bin/optimizer.cmd` only when it runs `scripts\optimizer`; a link that points
  anywhere else, such as the tool's own, is never touched. A failure in any of these steps
  is a warning and does not fail the setup. Re-run the installer to pick up the change:
  `setup.sh`, `setup.ps1` or `setup.cmd` in the checkout, or `install.sh` /
  `install.ps1`. The three setup scripts now pass
  `--force` to `uv tool install`, as the install scripts already did, because uv refuses to
  create `~/.local/bin/optimizer` over the link an older setup made, while the link still
  points at an existing script ("Executable already exists"); the by-hand
  `uv tool install` commands in `README.md` and `ingestion/README.md` carry it too.
- **fund**: `fund-tui` now exits with the status the app returned (0 for a plain quit, any
  other status as it was set), where it used to exit 0 whatever the app returned
  (REQ-ING-044). The persistence pool is still closed first, whatever the app does. Only
  the five keys of the Stack view end the cockpit with status 75, the one status
  `optimizer` reads as a request; any other status, a crash included, is the session's
  own.
- **fund**: the messages that name a fund command now give the host command:
  `portopt fund mandate set`, `portopt fund approve`, `portopt fund reject` and
  `portopt fund profile`. The cockpit's help overlay is titled `optimizer — keymap` where
  it said `fund-tui — keymap`.
- **docs**: `README.md`, `CLAUDE.md` and `fund/README.md` name `portopt` and `optimizer` as
  the two commands. The README has a quick start (`portopt setup`, then `optimizer`), lists
  the commands in the three groups of `portopt --help` (Stack, Data, Fund), writes
  `portopt fund <command>` where it wrote `fund <command>`, and keeps `fund`, `fund-tui` and
  `fund-worker`, which exist only in the fund container, in one section.
  `tests/test_command_names_in_docs.py` holds the README to that.
- **portopt-db (tests)**: the PostgreSQL integration suite fails before connecting when
  `PORTOPT_TEST_DATABASE_URL` names a database not ending in `_test`, port 54320 (the
  compose stack's database) or the same host, port and database as `DATABASE_URL`. It
  reads the host, port and database the psycopg2 driver would get from the URL and its
  query string (`host:port` and comma-separated hosts included), and `PGHOST`,
  `PGHOSTADDR`, `PGPORT` (those three may be comma-separated) and `PGDATABASE` for what
  those leave out; a `service=` entry is not read. A URL or a needed `PGPORT` it cannot
  read is refused, with a reason naming it. A `_test` database on `DATABASE_URL`'s server
  stays allowed, as in CI.

- **fund (BREAKING)**: a rebalance round no longer produces one proposal for you
  to approve. The allocator runs `compute_candidates`, which returns four
  candidate portfolios (`hrp`, `mean_risk`, `min_risk`, `risk_parity`), always listed in
  that id order and never ranked; the agents present and compare them and never choose
  one (their prompts, role descriptions and skills say so, and no longer use
  recommendation language). The `place_orders` gate now carries the whole candidate set
  (its hash, date and universe, every candidate with its label, feasibility, weights,
  metrics, constraint check and breaches, and the `selectable` ids) instead of one
  weight vector and its risk verdict, and a round whose PM reaches the gate with no
  candidate set or no feasible candidate ends `incomplete` (`no_candidate_set` /
  `no_feasible_candidate`) without opening a gate; so does a re-gate after an
  approve, and after a respond, that lands on such a gate. Approving the
  `place_orders` gate now requires naming one candidate: `fund approve <run_id>
  --candidate <id>`, or the `candidate_id` of `fund.actions.apply_action`,
  `resume_run`, `resume_fund` and `FundRun.resume`. There is no default: an approve
  with no id, an unknown id or an infeasible one is refused with a message naming the
  choices and writes nothing, so the gate stays open. Which rule applies depends on
  the gate that is pending, not on the stored set: approving a gate a mandate adds
  ahead of `place_orders` (`compute_candidates`, `risk_check`, `backtest`,
  `get_portfolio_history`) needs no id, records no choice and commits no weights, and
  an id named there is refused. A valid id is re-checked under the mandate in force at
  approve time; that refusal comes after the approve's audit row is appended to the
  caller's session, so nothing is committed and the caller's rollback drops the row.
  On success the passing verdict (`source="candidate_selection"`) and the choice (an
  allocator `optimize_portfolio` row with `hitl_decision.decision="select_candidate"`)
  are recorded, the approve's audit row carries `candidate_id`, `weights`,
  `weights_hash` and `candidate_set_hash`, and paper orders derive only from that
  candidate's weights. `place_orders` places nothing without the user's choice (or a
  weight edit) newer than the run's latest candidate set, so an agent can never place
  a candidate; `reject`, `respond` and `edit` work as before, `edit` approves without a
  candidate id, and an id on any other decision or on a profile gate is refused.
  `risk_check` and `backtest` now take a `candidate_id` and record no verdict, and the
  general-purpose subagent gets an explicit empty tool list, so it can no longer reach
  `place_orders`. `optimize_portfolio` is no longer an agent tool (it leaves
  `fund.tools.__all__`, which gains `compute_candidates`; the function stays in
  `fund.tools.optimize` for the readouts), and `build_gate_weights_middleware` is now
  `build_gate_candidates_middleware`. New public names: the module
  `fund.agents.graph_candidates`, `AgentRunRepository.adviser_choice_in_force`,
  `fund.observe.is_profiler_run` and `fund.agents.toolsets.describe_breaches`. The TUI
  approves a rebalance gate through the Decisions view's candidate table and its
  confirm, and Ask refuses to (see the next entry). **Upgrading**: runs left paused at
  their gate from before this change have no candidate set and cannot be approved;
  reject them and run a fresh round. A mandate whose `hitl_gates` names
  `optimize_portfolio` loses that gate silently, because no agent binds the tool any
  more: name `compute_candidates` instead. When an approve's transaction is lost after
  `place_orders` ran (a consumed gate), the retry must name the candidate again and the
  replacement ticket is placed from the one it names, which may differ from the first
  attempt's; the PM's transcript still shows the first attempt (REQ-FUND-047,
  REQ-FUND-048, REQ-FUND-049, REQ-FUND-050, REQ-FUND-051, REQ-FUND-052).
- **fund**: you choose a candidate in `fund-tui` and see the candidates in
  `fund report`. The Decisions view lists a rebalance gate's four candidates in a table
  (`#decisions-candidates`), in id order and never sorted, each row with the same
  columns (label, feasible or infeasible with its breaches, volatility, CVaR 95%,
  largest position, number of positions, turnover, constraint check, every status a
  dot and a word). Nothing is selected for you and no row is highlighted until
  the cursor moves into the table. `↵` on a feasible row selects it (an infeasible row
  cannot be selected), and `a` then opens a confirm naming the candidate's id, label,
  weights and measures; only Confirm sends the approve, with that id. `a` without a
  selection is refused with a status line, so is an approve of a gate whose stored
  candidate set differs from the one the gate was opened with, and the selection is
  cleared whenever the selected run, the gate id or the candidate set changes. At a
  gate other than `place_orders` (a profile gate, a gate a mandate adds ahead of it)
  `a` approves at once without a candidate, as before. `e` opens the weight editor on
  the selected candidate's weights. Ask now refuses to approve a rebalance gate before
  any confirm and points to Decisions; its agent is told to describe the candidates
  neutrally, in id order, and never to recommend or rank one. `fund report` lists every
  candidate of the run's set in id order with the same columns, then the candidate
  you chose once a choice is in force. The Deliberation view reads out the
  `compute_candidates` step (every candidate with its measures and weights) and shows
  the mean-risk frontier replay only for a `mean_risk` choice, labelled as such; for
  another candidate or an edit it is hidden, and a replay of a choice uses the
  constraint set its candidate set recorded (a run from before candidates existed is
  replayed as before, under the replayed row's own constraint set, none for a
  weight edit). A gate whose detail or candidate set cannot be read shows a one-line
  reason and the error goes to the log. The gate text no longer says an approve
  places the audited proposal (a gate with no candidate set says an approve is
  refused), and `fund.tui.views` no longer exports `_pm_weights_differ` (REQ-FUND-053,
  REQ-FUND-054).
- **fund**: the interface, the agents' prompts and skills and the docs no longer use
  advisory, suitability or mandate wording, so nothing the fund shows you or tells its
  agents presents it as investment advice, a suitability assessment or portfolio
  management: the optimizer computes candidate portfolios, you choose, and orders are paper
  tickets only. The person running the tool is "you" or "the user", never "the adviser"
  or "the client". Visible renames: the onboarding form "MiFID suitability
  questionnaire" is now "Optimisation inputs", and its ESG list is labelled "Sectors to
  exclude (optional)" (none ticked is valid); the TUI view "Mandate" is now
  "Constraints", with the sections RUN SETTINGS, RISK LIMITS (from your
  inputs), HITL GATES and SAVED INSTRUCTIONS, the gate box "Save inputs (always on)"
  and the keys "save constraints", "override risk limit", "remove instruction" and
  "steer the run"; an out-of-band override reads "⚠ outside the risk-limit band";
  `fund report` prints `candidates (listed by id; you choose):`, `chosen by you: <id>`
  (was `chosen by the adviser: <id>`) and `current settings:` (was `current
  mandate:`); `fund mandate set` prints `settings saved for portfolio <id>`, and
  `fund mandate show` and `fund run` say `no settings for portfolio <id>`; the profile
  gate reads "Save the optimisation inputs for portfolio <id> … Approve to save these
  inputs, or reject to discard them."; `place_orders` without a choice is refused with
  "no candidate has been chosen for this run; the user chooses one at the place_orders
  gate". A steer answered at the gate now reaches the orchestrator opening with
  `USER DIRECTIVE` (was `ADVISER DIRECTIVE`), and the run instruction labels the
  portfolio line `Settings:` (was `Mandate:`). The orchestrator, economist, allocator,
  risk and executor prompts describe roles that compute, check and present scenarios
  (the economist's views are "background context", no longer "advisory"), and the
  profiler prompt records inputs instead of conducting a MiFID suitability assessment;
  the numerics, the tools, the procedure and the rule that no agent chooses a candidate
  are unchanged. Identifiers, stored data, JSON keys, enum values, the skill folder
  `mifid-profiling` and the CLI commands and flags (`fund mandate set`, `fund profile`,
  `--candidate`) are unchanged. `fund/tests/unit/test_no_advice_language.py` fails on
  the old phrases and on "adviser" in any user-visible string (REQ-FUND-052).
- **fund**: excluding sectors on ESG grounds is optional, and an empty list is a
  complete answer. Inputs with no sector excluded no longer list `esg.exclusions` or
  `esg.look_through_tolerance` in `MiFIDAnswers.unanswered` (the schema drops them,
  whatever the extraction model or a stored record put there), so the profile gate shows
  no `unanswered_input:esg.exclusions` flag. The extraction prompt and the ESG field
  descriptions no longer call an empty list a conservative value: with no sector
  excluded they tell the model to list neither ESG datum as unanswered. A non-empty
  exclusion list the model marks as unstated is still flagged, and excluding every
  sector still blocks the profile (REQ-FUND-055).
- **fund**: the last regulated-service wording is gone. The `portopt-fund` package
  summary now reads "Bridge between LLM agents and the optimizer: the optimizer computes
  candidate portfolios, you choose; paper tickets only". The docstrings and comments the
  Ask agent reads in `fund` and `portopt_db` no longer describe the profiler, the inputs
  it saves, the risk gate or the audit trail as a regulated, suitability-assessment or
  record-keeping service (identifiers, the `mifid_profiles` table and stored data are
  unchanged), the setup wizard says "optimisation inputs" instead of "questionnaire
  answers", and the README tagline calls `fund` a bridge.
  `fund/tests/unit/test_no_advice_language.py` now also scans every package
  description, the `portopt_db` source and this section of the changelog. Two guards
  are stricter: `fund/tests/unit/hygiene/test_candidate_selection_writers.py` also
  limits who records a risk verdict, who writes the weight-edit kind and who writes a
  raw choice or verdict row (REQ-FUND-051), and the new
  `tests/test_no_ticker_isin_lookup.py` fails on any `.isin` read that is not a method
  call, any `get_isin()` call and any `getattr(..., "isin")` in `ingestion/app` or
  `fund/src`, except an `isin` column read on the instruments model or row it lists, so
  a Ticker from `yf.Ticker(...)` or from the repo's own factories is caught under any
  other name (REQ-OPS-005). The README Notices now say that the news step downloads
  articles from the publishers' sites under their terms, and tests pin the
  LLM-provider, third-party-terms and no-hosted-service statements. The root and
  `portopt-db` READMEs give the CI downgrade window as seven revisions, the root README
  tells upgraders to delete files an earlier version left in `./secrets/`, and the
  project skills warn that `Ticker.isin` is never called and name the current Alembic
  head.
- **ingestion (BREAKING)**: the ingestion daemon (`python -m app.worker`, the
  `scheduler` container) now refuses to start until Yahoo's terms are acknowledged: the
  worker logs why and exits with status 2 before it serves metrics, opens its database
  connection or calls Yahoo, and the container restarts into the same refusal. The
  container's entrypoint still waits for the database and applies the migrations
  first; only then does the worker refuse. `portopt start` checks the acknowledgement
  before it touches Docker and stops with a message naming `portopt setup` when it is
  missing. **Upgrading**: an existing install must re-run `portopt setup` once (it asks
  for the acknowledgement and keeps everything else) and then `portopt start`, or set
  `YAHOO_TERMS_ACKNOWLEDGED=1` for the daemon: in the environment of
  `portopt start`, in the shell or the root `.env` for a plain `docker compose up`, in
  the shell or `ingestion/.env` for a daemon run on the host. A script that runs
  `portopt setup --non-interactive` for a first install must add
  `--accept-yahoo-terms`. Manual one-shot commands (`python -m app.cli daily`,
  `docker compose exec scheduler python -m app.cli ...`) are unaffected.
- **ingestion**: the root `.env.example` now lists `YAHOO_TERMS_ACKNOWLEDGED` (commented
  out, `false`), with the note that a plain `docker compose up` reads it from the root
  `.env`; before, only `ingestion/.env.example` and `docker-compose.yml` named it
  (REQ-ING-028).
- **ingestion**: the universe builder left the `trading212` package it was named after when
  Trading 212 sourced the universe. `UniverseBuilder`, `UniverseBuilderConfig`,
  `classify_instrument`, the asset-class enums, the protocols and the ETF filters now import
  from `app.services.universe.builder`, and `UniverseBuildRequest` from
  `app.schemas.universe.build_request`. The builder's source protocol `Trading212ApiClient`
  is now `UniverseSourceClient`. No behaviour change; code importing the old paths must
  follow.
- **licence**: the README and the packages now call the licence what it is, source-available
  under PolyForm Noncommercial 1.0.0 (not an OSI-approved licence). `ingestion`, `fund` and
  `portopt-db` declare `license` and the `License :: Other/Proprietary License` classifier in
  their `pyproject.toml`, as the library already did, so a built wheel of any of the four
  carries the same terms. No version or dependency changes.
- **pandas 3.0.6 -> 3.1.1** in the library, `portopt-db` and `ingestion` (exact pins). The
  library adds explicit casts where pandas 3.1's inline typing widened a result type. The one
  casualty is the Tel Aviv trading calendar, see "Known / not done".
- **portopt-db, ingestion, fund**: SQLAlchemy 2.1 makes psycopg 3 the default driver for a
  bare `postgresql://` URL. This project declares, tunes and tests against psycopg2 only
  (connection keepalives, the circuit breaker's error classification), so the engine and
  Alembic now keep psycopg2 through `pin_postgres_driver`. Existing `DATABASE_URL` values do
  not need to change. A URL that names its own driver is respected as written.
- **library**: skfolio 1.14: `prices_to_returns(fill_nan=False)` now keeps the rows after a
  delisting as NaN returns where 1.12 dropped them (`ReturnsConfig.fill_nan` is documented
  accordingly); `OnlineGridSearch.best_estimator_` ends on the final weights; views with a
  negative correlation now fit. Seeded optimizer runs were bit-identical on about 75 probes.
- **ingestion**: yfinance 1.8.0 reads `Ticker.news` from Yahoo's GraphQL news API again
  (nested articles). The Yahoo search fallback stays for an empty feed and for yfinance's
  "Yahoo is down" error, and the news readers accept both article shapes. The release may
  send one extra 2-year hourly request while it repairs prices, outside the rate limiter,
  and its level-shift repair can change stored prices for a few tickers. It also caches an
  empty feed answer per `Ticker` object, so a transient feed fault means search-only news
  for that symbol while the object lives. `multitasking` is no longer installed, and
  `curl-cffi` moves to 0.17.0.
- **ingestion**: typer 0.29: `--help` shows a `<bool>` or `<list[str]>` column for each
  option, validation errors are worded differently and typer now depends on pydantic. Exit
  codes are unchanged (2 for a usage error).
- **ingestion**: exchange-calendars 4.13.3 corrects session data: Hong Kong has two fewer
  sessions in 2023 (the weather closures of 1 and 8 September) and Korea one fewer in 2026, so
  the history-length guard expects slightly fewer sessions for those two venues.
- **fund**: Google SDK 2.x -> 3.x (`google-genai` 2.23.0 -> 3.6.1, pulled by
  `langchain-google-genai` 4.5): the SDK's default API version is now `v1`, which
  `langchain-google-genai` pins back to `v1beta` so requests are unchanged. TLS is no longer
  verified with certifi: the SDKs on the `httpx2` stack (`google-genai`, `anthropic`, `openai`
  and `huggingface-hub` 2.x; see the Security entry on request lines) use the operating-system
  trust store on macOS and Windows and, since `httpx2` 2.15, the system CA files on Linux
  (OpenSSL's default location, for example `/etc/ssl/certs`, and the usual bundle paths).
  `SSL_CERT_FILE` or `SSL_CERT_DIR` still wins. A host behind a corporate CA may need
  `SSL_CERT_FILE` at runtime.
- **fund**: the `anthropic` builder no longer sends `temperature=0` to `claude-mythos-5-2` or
  `claude-sonnet-5-5`: `ChatAnthropic` refuses any temperature but 1 for those models, as it
  already did for `claude-fable-5*`. With `langchain-anthropic` 1.7.13, `LLM_PROVIDER=anthropic`
  and `claude-sonnet-5-5` failed every request before this change, and so did the fallback
  model that goes through the same builder.
- **fund**: `anthropic` 1.6.0 -> 2.14.0 (through `langchain-anthropic`) sends the API key as
  `Authorization: Bearer` instead of `X-Api-Key`; the API accepts both. A proxy, gateway or
  log filter that matches on `X-Api-Key` has to read `Authorization`. The request keeps the
  `anthropic-version` of `2023-06-01` that `langchain-anthropic` sets, which is what lets the
  `temperature` setting work; a wire test fails if that changes.
- **fund**: AWS Bedrock calls retry less: `botocore` 1.44 defaults to its standard retry
  mode, so a throttled or failing call is tried 3 times instead of 5, with shorter waits (about
  3 s at most, was about 15 s). `AWS_MAX_ATTEMPTS` and `AWS_RETRY_MODE` change it.
- **fund**: a Groq request now has a 180 second deadline, the same as the other providers
  that set one. `ChatGroq` had none, so a call that hung blocked the run for good.
- **fund**: an SDK error says less. `openai` 3.38 puts only the server's message in
  `str(error)` (the body stays on `error.body`), so an alert that matches the text
  `Error code: 4xx - {...}` now sees `Error code: 4xx - <message>`, and `openai` 3.59 strips the
  `Authorization` header from the request attached to the error.
- **fund**: the Ask agent's `glob` and `grep` listings can only shrink with `wcmatch` 12:
  `*.env` and `*.*` no longer list dotfiles and `**/` no longer lists regular files. Over
  182,546 pattern and path cases nothing started matching, the permission checks decided
  1,416 cases identically, and a scripted Ask run gave the same write, edit and delete
  outcomes.
- **fund**: LangGraph checkpoints written by the earlier versions read back unchanged under
  `ormsgpack` 1.13.1 and `langgraph-checkpoint` 4.3.2, and the reverse also holds, so a
  rollback can read what the new versions wrote (checked on the real Postgres saver and store).
- **library**: the solver stack moved (`cvxpy-base` 1.9.3 with `sparsediffpy` 0.6.1, `joblib`
  1.6.0, `threadpoolctl` 3.8.0, `tzdata` and `pytz` 2026.6) and results did not: 122 seeded
  optimizer problems (mean-risk with 14 risk measures, risk budgeting, distributionally robust
  CVaR, maximum diversification, robust uncertainty sets, the benchmark tracker) gave weights
  identical to the last digit. `joblib` 1.6.0 needs `cloudpickle`, a new package in the lock.
  The time-zone data changes Cuba, Manitoba, Inuvik and some history before 1967; no zone
  that the library, the scheduler or an exchange calendar uses is affected.
- **fund**: langchain-core 1.8.5 is used by every provider package. The `gpt-5.3-chat-latest`
  profile no longer states `max_input_tokens`, and the NVIDIA profile table in
  `langchain-nvidia-ai-endpoints` 1.5 dropped 54 earlier ids, so deepagents' summarization
  falls back to its fixed thresholds (170,000 tokens for the OpenAI model) for models
  without a profile; `FUND_SUMMARY_TOKEN_THRESHOLD` overrides it.
- **dev tools**: mypy 2.4 uses its native parser by default and flagged one duplicate
  `type: ignore` in `ingestion/app/repositories/jobs/background_job_repository.py`, now
  removed. pyyaml 6.0.4 changes the precedence of YAML merge keys; the repository has none.
  `plotly` 7.2.0 embeds plotly.js 4.1.1 in the HTML that `save_figure_html` writes, and its
  wheel is about 0.6 MB larger. `coverage` 7.17.5 measures the same percentages on all four
  suites, `click` 8.5.1 leaves the `--help` screens of both CLIs as they were, `wcwidth` 0.9
  ships an optional compiled extension (`WCWIDTH_PYTHON=1` turns it off) and `virtualenv`
  21.15.9 and later also asks the package indexes in pip's configuration about yanked files
  on its periodic update (`VIRTUALENV_NO_PERIODIC_UPDATE=1` stops all contact).
- **ci (Dependabot)**: every update block of `.github/dependabot.yml` (github-actions, uv,
  docker) now sets `target-branch: "development"`, so dependency pull requests go through
  the usual feature, `development`, `main` flow. Dependabot reads this file from the default
  branch only, so the target takes effect once this reaches `main` at the next release; until
  then its pull requests still open against `main`.
- **ci (Dependabot)**: `setuptools` and `wheel` join the uv `shared-pins` group. They are
  exact `[build-system]` pins repeated in all four members, and bumping one copy alone leaves
  members on different build backends, so they ship as one pull request. The guard
  `tests/test_dependency_automation.py` now counts the `[build-system].requires` pins when it
  looks for repeated exact pins (REQ-OPS-007).
- **ci (Dependabot)**: major updates of `python-dateutil` are ignored, because `botocore`,
  reached through `langchain-aws` (the `aws` and `all-llm` extras), caps it below 3.0 and the
  4.x major cannot resolve. Drop the rule when that cap lifts. Minor and patch updates still
  arrive.
- **ingestion**: `portopt start`, `setup`, `stop` and `status` no longer print Alembic's
  INFO lines (`INFO:alembic.runtime.plugins:setup plugin ...`,
  `INFO:alembic.runtime.migration:Context impl PostgresqlImpl.`, `Will assume
  transactional DDL.`), which the migration-state check printed around the passphrase
  prompt. The `alembic` and `sqlalchemy.engine` loggers stay at WARNING in these
  commands, so their warnings and errors still show; with `LOG_LEVEL=DEBUG` they print
  everything as before. `portopt migrate` and the daemons log as before (REQ-ING-034).
- **fund, portopt-db**: the cockpit command bar's instrument search now lists one line
  per listing, where it listed one per ticker and hid the other venues of a ticker that
  trades on several (`ENI` on Milan and on Frankfurt, say). A line shows the ticker, then
  the Yahoo symbol in dim text when it differs (`IBCI  IBCI.L`), then name, exchange and
  type. Choosing a line links the Yahoo symbol of that listing (`IBCI.L`), not the
  exchange-native ticker, so the workspace points at the listing you picked; a row with
  no Yahoo symbol links its ticker as before. `Open <function> on <symbol>` names the
  symbol it links. A layout saved earlier keeps the ticker it holds. The search stays
  read-only (`InstrumentHit` gains a last field, `yfinance_ticker`, that defaults to
  `None`).
- **ci**: the `fund-test` job timeout goes from 45 to 75 minutes. The suite grew to
  about 4,800 tests and the job took 40 to 61 minutes on the runners, so three of four
  jobs of one pull-request run were cancelled at the 45-minute limit although the tests
  were passing.
- **ci**: the `fund-test` job timeout goes from 75 to 120 minutes. The suite now has
  about 6,040 tests and the job took 54 to 76 minutes on the runners: the 3.12 job of one
  push run was cancelled twice at the 75-minute limit with about 5,950 tests done and none
  failed, which left the pull request blocked on the required check.
- **ci**: the `fund-test` job runs its tests in parallel with `pytest-xdist` (`-n auto`,
  one worker per vCPU of the runner). Run one at a time, a suite of about 8,200 tests ran
  past the 120-minute limit although every test passed; on four workers the same suite
  took 40 and 54 minutes. Tests that passed only while the runner kept up
  (a scroll read before Textual had applied it, a stopwatch around a whole key press,
  typing assumed faster than the command bar's search delay) now wait for what they
  check.

Wording only, no behaviour change:

- **fund**: the comments and docstrings of `fund` (the source the Ask agent stages as
  `/code` and quotes to you) no longer call the person running the tool by the old
  role title: they say "the user", and the `SuitabilityBreachError` docstring says
  "hard limit conflict". Prose only, no identifier or behaviour changes; the guard
  `fund/tests/unit/test_no_advice_language.py` now also scans the comments and
  docstrings of `fund` and `portopt_db` (REQ-FUND-052).

Version moves, from 0.2.0 to now:

| Member | Package | From | To |
|---|---|---|---|
| library (`portopt-core`) | skfolio | 1.12.5 | 1.14.6 |
| library | plotly | 7.0.0 | 7.2.0 |
| library, ingestion | numpy | 2.5.4 | 2.5.5 |
| ingestion, portopt-db | pydantic | 2.14.1 | 2.14.4 |
| ingestion | python-dotenv | 1.2.3 | 1.2.4 |
| ingestion | pydantic-settings | 2.15.0 | 2.16.3 |
| ingestion | yfinance | 1.7.0 | 1.8.0 |
| ingestion | typer | 0.27.1 | 0.29.3 |
| ingestion | certifi | 2026.10.23 | 2026.11.20 |
| ingestion | exchange_calendars | 4.13.2 | 4.13.3 |
| ingestion, portopt-db | SQLAlchemy | 2.0.52 | 2.1.9 |
| portopt-db | alembic | 1.19.1 | 1.20.1 |
| portopt-db | psycopg2-binary | 2.9.12 | 2.9.13 |
| fund | deepagents | 0.7.35 | 0.7.42 |
| fund | langgraph (and langgraph-prebuilt) | 1.2.20 (1.1.0) | 1.2.24 (1.1.3) |
| fund | langgraph-checkpoint-postgres | 3.2.0 | 3.2.1 |
| fund | psycopg (and psycopg-binary) | 3.3.5 | 3.3.9 |
| fund | langchain-ollama (ollama client) | 1.1.0 (0.6.2) | 1.2.0 (0.6.3) |
| fund | langchain-huggingface | 1.2.3 | 1.3.0 |
| fund | huggingface-hub (tokenizers) | 1.33.0 (0.23.2) | 2.4.0 (0.23.3) |
| fund | langchain-anthropic | 1.7.10 | 1.7.13 |
| fund | langchain-groq | 1.1.3 | 1.2.1 |
| fund | langchain-nvidia-ai-endpoints | 1.4.3 | 1.5.0 |
| fund | langchain-openai | 1.6.5 | 1.8.5 |
| fund | langchain-google-genai (google-genai) | 4.4.3 (2.23.0) | 4.5.3 (3.6.1) |
| fund | langchain-aws | 1.9.3 | 1.10.0 |
| fund, ingestion (tests) | pytest-asyncio | 1.4.1 | 1.5.0 |
| dev | ruff (also the pre-commit hook `rev`) | 0.17.3 | 0.17.6 |
| dev | pre-commit | 4.6.2 | 4.7.0 |
| dev | mypy | 2.3.1 | 2.4.1 |
| dev | hypothesis | 6.168.5 | 6.170.17 |
| dev | pyyaml | 6.0.3 | 6.0.4 |
| CI | astral-sh/setup-uv | v10.3.3 | v10.4.0 |
| all four members (build-system) | setuptools | 84.0.0 | 84.2.1 |

The lock also moves, without a declaration of its own: langchain 1.4.9 -> 1.5.2, langchain-core
1.7.7 -> 1.8.5, langchain-protocol 0.0.20 -> 0.0.22, langsmith 0.14.17 -> 0.16.2,
curl-cffi 0.16.2 -> 0.17.0; `greenlet` and `multitasking` are no longer installed.
The comments in `pyproject.toml` and `packages/portopt-db/pyproject.toml` now name
`numpy==2.5.5`. deepagents 0.7.41 and later need langgraph 1.2.24 or newer, which is why
the two move together; the Ask agent, summarization, backend, skills and containment tests
pass unchanged on 0.7.42.

The second pass moved every other package in the lock to its newest release. None has a
declaration of its own, and `uv lock --upgrade` now has nothing left to move:

- Provider SDKs: anthropic 1.6.0 -> 2.14.0 (adds `opentelemetry-api` 1.45.2), groq 0.37.1 -> 1.7.0,
  openai 3.19.2 -> 3.60.0, boto3 and botocore 1.43.101 -> 1.44.12, s3transfer 0.19.2 -> 0.19.3,
  google-auth 2.58.0 -> 2.63.1.
- Other majors: websockets 16.1.1 -> 17.4, multidict 6.9.1 -> 7.2.1, wcmatch 11.2 -> 13.0.2;
  uuid-utils 0.17.1 -> 0.19.0, jsonpatch 1.33 -> 1.48, jsonpointer 3.1.1 -> 3.12.
- HTTP and runtime: httpx2 and httpcore2 2.13.0 -> 2.16.2, anyio 4.14.2 -> 4.16.0, idna 3.19 -> 3.20,
  charset-normalizer 3.5.1 -> 3.5.3, truststore 0.10.4 -> 0.10.5, orjson 3.12.0 -> 3.13.0, ormsgpack
  1.12.2 -> 1.13.1, jiter 0.17.0 -> 0.19.0, lxml 6.1.2 -> 6.1.3, regex 2026.9.10 -> 2026.11.25,
  soupsieve 4.1 -> 4.1.3, hf-xet 1.6.0 -> 1.8.0, huggingface-hub 2.4.0 -> 2.5.0, langgraph-checkpoint
  4.3.0 -> 4.3.2, langgraph-sdk 0.4.11 -> 0.4.14, annotated-doc 0.0.5 -> 0.0.7, typing-inspection
  0.4.4 -> 0.4.5, toolz 1.1.0 -> 1.2.0.
- Numerics and time zones: cvxpy-base 1.9.2 -> 1.9.3, sparsediffpy 0.3.0 -> 0.6.1, joblib 1.5.3 -> 1.6.0
  (adds cloudpickle 3.1.3), threadpoolctl 3.6.0 -> 3.8.0, narwhals 2.25.0 -> 2.29.0, xxhash 4.0.1 -> 4.1.0,
  pycparser 3.0 -> 3.12, pyparsing 3.3.2 -> 3.3.3, protobuf 7.36.0 -> 7.36.2, pytz 2026.3.post1 -> 2026.6,
  tzdata 2026.3 -> 2026.6, tzlocal 5.4.4 -> 5.4.5.
- Tooling and text: coverage 7.15.4 -> 7.17.5, pluggy 1.6.0 -> 1.7.0, iniconfig 2.3.0 -> 2.3.1,
  cyclonedx-python-lib 11.12.0 -> 11.13.0, py-serializable 2.1.0 -> 2.2.0, pip-api 0.0.34 -> 0.0.35,
  pip 26.2.1 -> 26.3, cachecontrol 0.14.4 -> 0.15.0, packaging 26.3 -> 26.4, virtualenv 21.14.13 ->
  21.15.13, filelock 4.2.4 -> 4.3.1, platformdirs 4.11.4 -> 4.14.8, distlib 0.4.3 -> 0.4.4,
  python-discovery 1.6.4 -> 1.9.7, identify 2.6.19 -> 2.6.20, nodeenv 1.10.0 -> 1.12.0, click 8.5.0 ->
  8.5.1, markdown-it-py 4.2.0 -> 4.3.0, mdit-py-plugins 0.6.1 -> 0.7.0, mako 1.4.1 -> 1.4.3,
  markupsafe 3.0.3 -> 3.0.4, tomli 2.4.1 -> 2.5.0, wcwidth 0.8.2 -> 0.9.5, peewee 4.4.0 -> 4.5.3.

### Removed

- **The bash launcher `scripts/optimizer` and its Windows twin `scripts/optimizer.cmd`
  (BREAKING for upgrades)** (REQ-ING-038), with `path_install.install_launcher` that put
  them on PATH. `optimizer` now starts from the Python console script that `portopt`
  installs next to itself. The launcher's `.gitattributes` line and its `shellcheck` step
  in CI went with it. On an existing install `~/.local/bin/optimizer` still links to the
  deleted script (and the Windows `optimizer.cmd` still calls it), so `optimizer` fails
  until the installer is run again: `setup.sh`, `setup.ps1` or `setup.cmd` in the
  checkout, or `install.sh` / `install.ps1`. That reinstalls the tool with `--force`,
  which replaces the link, and the setup that follows removes any leftover.
- **The `docs/` folder is no longer published.** The architecture and decision records
  (`ARCHITECTURE.md`, `DECISIONS.md`, `SPEC-RECONCILIATION.md`, `VALIDATION.md`,
  `WRITE-PATH-AUDIT.md`), the ADRs, `integrations.md`, `nfr.md`, `test-plan.md` and the
  requirements registry `requirements.md` left version control. The maintainer keeps them in a
  git-ignored local folder, and earlier commits still hold them. The operator knobs that
  `integrations.md` listed with their defaults are defined in `ingestion/app/config.py` and
  `fund/src/fund/config.py` and named in this file.
- **The requirement-traceability gate**, which only worked with that registry: the
  `Requirement traceability` step and its `traceability` artifact in the `lint` job,
  `scripts/ci/traceability.py` (also the pytest plugin the four suites loaded with
  `-p traceability`, together with their `pythonpath` entries for `scripts/ci`) and the
  guard tests of the removed files (`tests/ci/test_traceability.py`,
  `tests/test_adr_format.py`, `tests/test_integration_docs.py`,
  `tests/test_nfr_and_test_plan_docs.py`). CI no longer fails a test that cites an unknown
  `REQ-` id or a requirement with no test. The `criterion` and `defect` markers stay
  registered, because tests use them, but they are now plain labels that nothing verifies.
  CONTRIBUTING.md loses its "Test traceability" section and its two ADR links.
- **fund**: the Trading 212 broker scope. `PortfolioMandate.tradeable_only`, the
  `fund mandate set --tradeable-only` / `--no-tradeable-only` options, the "tradeable"
  line of `fund mandate show`, the Mandate view's "Tradeable on Trading 212 only" box, the
  `tradeable_only` parameter of `resolve_eligibility` and `list_universe`, the
  `not_t212_tradeable` bar reason, `Eligibility.has_allowlist`, `Eligibility.untradeable`
  and `Eligibility.has_broker_bar`, the mandate-save warnings about names the broker lacks,
  and the broker paragraphs of the PM seed are gone. A mandate stored with a
  `tradeable_only` key still loads and the key has no effect, so a portfolio that used the
  broker scope loses that restriction silently and may now propose names the broker does
  not carry; list the instruments you want in `--eligible` instead. **portopt-db**: the
  `UniverseReader` port no longer declares `get_t212_untradeable_tickers` and
  `get_t212_unevaluated_tickers` (the repository methods go with the columns, below).
- **ingestion**: the Trading 212 integration. The Trading 212 client with its ticker mapper
  and cache, the `t212_annotate` step that followed `universe_build` (and its job type),
  `portopt add-instrument --t212-ticker`, the Trading 212 prompts of `portopt setup` with
  its `--t212-key` / `--t212-secret` options and live key check, the `TRADING_212_API_KEY`,
  `TRADING_212_SECRET_KEY`, `TRADING_212_MODE`, `BREAKER_TRADING_212_MAX_ATTEMPTS`,
  `TRADING_212_REQUEST_ATTEMPTS` and `TRADING_212_REQUEST_TIMEOUT_SECONDS` settings, the
  Trading 212 circuit breaker, the `trading_212_api_key` / `trading_212_secret_key` compose
  secrets, the scheduler's `.env.scheduler` env file (it only carried `TRADING_212_MODE`)
  and `ingestion/scripts/debug_universe_scale.py`. The weekly `universe_build` job now runs
  the universe step alone. Nothing writes `instruments.t212_ticker`,
  `instruments.is_t212_tradeable` or `exchanges.t212_id` any more; the `portopt-db` entry
  below drops the columns. The per-ticker ISIN lookup the annotation step made is gone
  too. **Upgrading**: nothing is needed for the stack to start. A secret store written by
  an older `portopt setup` may still hold the two Trading 212 keys; setup and
  `portopt start` ignore them and render neither. The `./secrets/trading_212_api_key`,
  `./secrets/trading_212_secret_key` and `./.env.scheduler` files an older `portopt start`
  rendered are no longer used, and `portopt stop --all` no longer deletes them: delete them
  at will.
- **portopt-db**: the three Trading 212 columns `exchanges.t212_id`,
  `instruments.t212_ticker` and `instruments.is_t212_tradeable`. The new Alembic revision
  `2266e24c509f` (after `b8d0f2a4c6e1`) drops them, and the ORM attributes and the
  `UniverseRepository` methods `set_t212_ticker`, `set_t212_tradeable`,
  `get_t212_tradeable_tickers`, `get_t212_untradeable_tickers` and
  `get_t212_unevaluated_tickers` are gone with them. `save_exchange` ignores any key but
  `name`. **Upgrading**: the migration deletes the data in the three columns, and the
  scheduler and fund containers run `alembic upgrade head` when they start, so pulling this
  version and restarting the stack applies it. Take the database dump **before** you pull
  the new version and restart. `alembic downgrade -1` re-adds the columns as nullable and
  empty; the dropped values are not restored. A repository test
  (`tests/test_removed_integrations.py`) now fails when a tracked file names the removed
  integration, except this changelog, the Alembic history, the tests of those migrations
  and the three tests that assert the removal itself (the mandate, the setup wizard and
  the universe builder import checks).
- **ingestion**, **portopt-db**: the yfinance ISIN lookup against a third-party site.
  `yf.Ticker.isin` is experimental: it searches Business Insider by company name, a site
  whose terms ban scrapers, and the profile step called it once per ticker. Gone are
  `MetadataClient.fetch_isin` and its protocol entry, the ISIN injection into the profile
  write and the `isin:` error entry it could add to a sweep, the ISIN backfill that ran
  after each bulk yfinance sweep, `UniverseRepository.backfill_isin_from_profiles` and
  `set_isin_if_missing`, and the helpers `is_trusted_isin` and `has_exchange_suffix`.
  `has_valid_checksum` stays, in `app.services.market_data.yfinance.ticker.isin_checksum`.
  A new profile carries no ISIN and the screener supplies none, so an ISIN is now stored
  only when an operator sets it with `portopt add-instrument <TICKER> --isin <ISIN>`; the
  `instruments.isin` and `ticker_profiles.isin` columns stay and keep the values they
  hold. **Upgrading**: nothing is needed; an instrument that never had an ISIN stays
  without one until you set it. `tests/test_removed_integrations.py` now also rejects the
  site's name in a tracked file.
- **portopt-db**: the six tables the removed macro scrapers filled, `economic_indicators`,
  `economic_indicator_observations`, `trading_economics_indicators`,
  `trading_economics_observations`, `bond_yields` and `bond_yield_observations`. The new
  Alembic revision `8ed6504aee6a` (the head, after `2266e24c509f`) drops them. The six ORM
  models, the `MacroRegimeRepository` methods that read or wrote them (the economic
  indicator, Trading Economics and bond-yield `upsert_*` and `get_*` methods, plus
  `get_country_summary` and `get_distinct_countries`), their three entries in `APP_TABLES`
  and the `portopt_db.coerce` module (`parse_reference_date`, which only those methods
  called) are gone with them. The FRED observations, the macro news tables and their
  models and methods are unchanged. **Upgrading**: the migration deletes the stored macro
  and bond-yield history, and the scheduler and fund containers run `alembic upgrade head`
  when they start, so pulling this version and restarting the stack applies it. Take the
  database dump **before** you pull the new version and restart. `alembic downgrade -1`
  recreates the six tables empty, with their columns, constraints and indexes; the deleted
  rows are not restored. The deliberate data loss is a recorded deviation from the
  reversible-migration rule, with the reason and the backup step, under "Destructive
  migrations" in `packages/portopt-db/README.md`.
- **fund**: `Eligibility.notes`. The field carried the caveat a removed broker overlay
  raised about a resolution, and nothing sets it any more. The run seed no longer renders
  a `Note: ...` sentence after the eligible-universe block; no seed changes, because the
  sentence only appeared when a note was set. `Eligibility(...)` no longer accepts a
  `notes=` argument (REQ-FUND-005, REQ-FUND-052).
- **fund**: the cockpit's side list of views, with its narrow two-letter rail and
  `fund.tui.views.RAIL_LABELS`. The menu bar and the command bar replace it: each of the
  ten views opens from either, and the Daily brief's `Esc` returns focus to the menu bar.

### Removed (BREAKING — ingestion CLI, scheduler and settings)

- **ingestion**: the Il Sole 24 Ore and Trading Economics macro scrapers. Gone are the two
  scrapers and `ParseStructureError`, the Il Sole and Trading Economics parts of
  `MacroRegimeService` (`fetch_fred_series` and `fetch_macro_news` stay), the
  `run_bulk_macro_fetch` function, the `run_macro_step` scheduler step with its `macro_fetch`
  job type, the `python -m app.cli macro` command, the `MacroFetchRequest`,
  `EconomicIndicatorResponse`, `TradingEconomicsIndicatorResponse`, `BondYieldResponse`
  and `CountryMacroSummary` schemas, the two circuit breakers, and the
  `BREAKER_TRADINGECONOMICS_MAX_ATTEMPTS`, `BREAKER_ILSOLE_MAX_ATTEMPTS`,
  `TRADINGECONOMICS_REQUEST_ATTEMPTS`, `ILSOLE_REQUEST_ATTEMPTS`,
  `TRADINGECONOMICS_REQUEST_TIMEOUT_SECONDS` and `ILSOLE_REQUEST_TIMEOUT_SECONDS`
  settings. `daily_pipeline` and `weekly_refetch` run no macro step any more, so macro
  series now come from FRED only; the FRED steps and the macro news fetch are unchanged.
  **Upgrading**: a script or cron entry that runs `python -m app.cli macro` now fails with
  an unknown-command error and must drop the call. A removed setting left in `.env` is
  ignored. The tables the scrapers filled are dropped by the **portopt-db** entry under
  "Removed" above. A `macro_fetch` job row left by a worker that died is no longer
  re-dispatched by the orphan reaper.
  `tests/test_removed_integrations.py` now also rejects both names in a tracked file.

### Known / not done

- **The Tel Aviv (`XTAE`) trading calendar does not build on pandas 3.1.**
  `exchange_calendars` 4.13.3 raises while building it, so for Tel Aviv listings the
  history-length check is skipped (the daemon logs a warning per instrument) until a release
  contains upstream pull request 633. The two tests that cover that venue are strict expected
  failures in `ingestion/tests/_fixtures/upstream_gaps.py`; once `exchange_calendars` is
  fixed they pass, which fails the run, and the entry is deleted there.
- **python-dateutil 4.0.0** is not adopted: `botocore`, reached through `langchain-aws` (the
  `aws` and `all-llm` extras), caps it below 3.0.
- **Releases that another package's cap holds back**: `uuid-utils` 1.x (`langsmith` requires
  below 1.0, and `langchain-core` and `langsmith` still call the 0.x signature),
  `sparsediffpy` 0.7 to 0.9 (`cvxpy-base` 1.9.3 requires below 0.7) and `soupsieve` 4.1.4 (on
  GitHub, not on PyPI).
- **At DEBUG, `botocore` and `websockets` log URLs, headers and credential ids.** The daemon
  logs at INFO and has no DEBUG switch, so that is not reachable today.
- **Test isolation in `portopt-db`**: running its unit tests and `tests/integration` in one
  process with `PORTOPT_TEST_DATABASE_URL` set fails two log-capture tests, because Alembic's
  `env.py` disables the existing loggers. CI runs them separately and passes.
- What only a live provider can confirm was not exercised, because the tests use fakes and
  local stubs: the Anthropic API accepting the key as `Authorization: Bearer` with the
  `2023-06-01` version header, Gemini, Bedrock, Groq and NVIDIA NIM structured output and tool calls, the
  extra yfinance repair request and its effect on stored prices, and the news feed's article
  ids against search ids (a story may appear twice per ticker).

## [0.2.0] - 2026-11-18

> **Upgrading from 0.1.0.**
>
> - **Library users:** the distribution is now `portopt-core` (it was `portopt` in 0.1.0;
>   the import name `optimizer` is unchanged, so uninstall the old `portopt` before you
>   install it). It needs Python 3.12 or newer, pins exact dependency versions, and is
>   licensed under PolyForm Noncommercial 1.0.0 instead of BSD-3-Clause. The `optimizer`
>   console command and `optimizer.pipeline` are gone (compose runs from the primitives;
>   `build_portfolio_pipeline` now lives in `optimizer.pre_selection`), and so are the HMM
>   and DMM moment blending and several other names the subpackages used to export.
>   Several `optimizer.factors` configs validate at construction, and `CPCVConfig` purges
>   and embargoes by default. The two BREAKING sections below list the main breaks: the
>   removed names, the packaging and dependency changes and some behaviour changes. They are
>   not complete. The configs and builders that are still exported also lost or renamed
>   fields, presets and parameters and changed some defaults, and most of those are not
>   itemised: for example `MomentEstimationConfig` takes `ew_mu_half_life` and
>   `ew_cov_half_life` where it took `ew_mu_alpha` and `ew_cov_alpha`, `RiskBudgetingConfig`
>   no longer has `risk_measure`, `DistanceConfig` has `estimator` where it had
>   `distance_type`, and `WalkForwardConfig.purged_size` defaults to 5 where it was 0. Check
>   the signatures you call against the 0.1.0 source and run your code against this
>   release before you rely on it.
> - **Docker users:** dump the database first, because four migrations cannot be
>   downgraded (`d1e2f3a4b5c6`, which drops 17 tables, and three later ones,
>   `a5ac0fa9b0ec`, `a6f1c8d3e2b7` and `b9c8d7e6f5a4`) and `a5ac0fa9b0ec` deletes rows
>   from `trading_economics_indicators` and `trading_economics_observations`. Every
>   compose service now sits behind a profile, so a bare `docker compose up` starts
>   nothing (use `--profile ingestion` or `--profile fund`). The scheduler reads its API
>   keys from `.env`, `.env.scheduler` or the `./secrets/` files, so a key exported only
>   in the shell no longer reaches it. The database (54320) and Adminer (18081) ports are
>   published on `127.0.0.1` only, so other hosts can no longer reach them.
>   `docker-compose.yml` pins the project name to `optimizer`, so a checkout under
>   another directory name needs the steps in the **Fixed** entry on that pin before it
>   upgrades.

> **Many entries below concern the repository's ingestion service (`ingestion/`,
> formerly `api/`) and its tooling.** The itemised library breaking changes are in
> **Removed (BREAKING — library)** and **Changed (BREAKING — library)** immediately
> below; the `fund` bridge, the shared `portopt-db` layer and CI have entries of
> their own further down. The **Added** entries that cite #36 to #53 were already
> listed as unreleased in the 0.1.0 changelog, and some of what they describe (the
> release workflow, the Makefile, the `NullHandler`) is in the 0.1.0 tag too, so they
> are not new in 0.2.0.

### Removed (BREAKING — library)

- **`optimizer.pipeline` deleted entirely.** The library is now a set of
  composable, DB-agnostic primitives with no fixed end-to-end runner. Removed
  public symbols: `run_full_pipeline`, `run_full_pipeline_with_selection`,
  `optimize`, `backtest`, `tune_and_optimize`, `compute_net_backtest_returns`,
  `PortfolioResult`. `build_portfolio_pipeline` (pre-selection → optimiser
  composition) moved to `optimizer.pre_selection`. Opinionated, DB-connected
  orchestration (FX conversion, delisting correction, universe/factor selection,
  rebalancing decisions, persistence) now belongs to the `fund/` bridge,
  keeping `optimizer` DB-agnostic. Compose runs from primitives:
  `build_portfolio_pipeline(optimizer)` + `optimizer.validation.run_cross_val`.
- **The `optimizer` console command and the `cli` package.** 0.1.0 installed an
  `optimizer` command (`cli:app`) and a top-level `cli` package next to the
  `optimizer` import package. The library distribution now installs neither; the
  `portopt` command belongs to the separate ingestion distribution. The `portopt setup`
  wizard puts a launcher that is also named `optimizer` on your `PATH` by default (it
  brings the fund stack up and opens its terminal shell); it is not the removed command.
- **HMM and DMM moment blending.** `optimizer.moments` no longer exports `HMMConfig`,
  `HMMResult`, `HMMBlendedCovariance`, `HMMBlendedMu`, `fit_hmm`, `select_hmm_n_states`,
  `blend_moments_by_regime`, `DMMConfig`, `DMMResult`, `fit_dmm` or `blend_moments_dmm`.
  The `hmmlearn` dependency and the `dmm` extra (`torch`, `pyro-ppl`) went with them.
- **Names `optimizer.optimization` no longer exports:** `RegimeRiskConfig`,
  `build_regime_risk_budgeting`, `compute_regime_budget`, `compute_blended_risk_measure`,
  `build_regime_blended_optimizer`, `RobustConfig`, `bootstrap_covariance_uncertainty`,
  `CovarianceUncertaintyResult`, `ClusteringConfig`, `build_clustering_estimator`,
  `build_distance_estimator`, `DistanceType` and `ExtraRiskMeasureType`. `DistanceConfig`
  and `LinkageMethodType` are importable from `optimizer.distance` and `optimizer.cluster`
  instead (`DistanceConfig` changed shape on the way: `estimator` replaces `distance_type`,
  and `threshold` defaults to `None` instead of 0.5). Where the capability remains it has
  new entry points, not drop-in
  replacements, so read their signatures: `build_regime_blended_mean_risk` and
  `RobustMeanRiskConfig` in `optimizer.optimization`, `build_covariance_uncertainty_set`
  and `build_mu_uncertainty_set` in `optimizer.uncertainty_set`,
  `HierarchicalClusteringConfig` and `build_hierarchical_clustering` in `optimizer.cluster`,
  and `build_distance` in `optimizer.distance`.
- **The `docs` extra** (MkDocs) and the `Documentation` project URL, with the `examples/`
  directory and the MkDocs site they served (see the entry further down).
- **`optimizer.factors` config knobs that no code path reads any more.** Setting
  them implied a protection or a switch, so they are removed and passing them now
  raises `TypeError` (or `ImportError` for the names).
  - `FactorIntegrationConfig.max_weight` — never applied; cap positions with
    `MeanRiskConfig.max_weights`.
  - `FactorConstructionConfig.publication_lag` — nothing reads it, so it gives no
    point-in-time protection. In 0.1.0 its only reader was the removed
    `run_full_pipeline_with_selection`, which used `macro_days` (default 63) to lag
    macro data before regime classification, so lag the macro data yourself before
    `classify_regime`. Shift fundamentals with `align_to_pit(lag_days=...)`, taking
    the lag from the matching `PublicationLagConfig` field, before computing factors.
  - `FactorValidationConfig.fmp_top_pct` / `fmp_bottom_pct` — mimicking-portfolio
    legs are set through the builder's `quantile` argument.
  - `GroupICAggregationConfig`, `ICWeightingMethod`, `ICNegativeFilterPolicy`,
    `GroupICResult` — no group-IC aggregation by t-stat weight or negative-IC
    filter existed.

  `FactorIntegrationConfig.max_weight` and the four group-IC names did not exist in
  0.1.0 (they were added after it and removed again before this release), so only the
  `publication_lag` and `fmp_*` knobs can affect a 0.1.0 user.

### Changed (BREAKING — library)

Some entries below are about things that did not exist in 0.1.0: the
`SectorRegimeBandsConfig` line of the construction-time validation entry, and the
entries on `resolve_sector_bands`, `RegimeThresholdConfig.for_rolling_percentile` and
`MomentEstimationConfig.for_regime_adjusted_ew`, plus the factor exposure band entry
(nothing in 0.1.0 read the `exposure_*_bound` fields) and the `RobustMeanRiskConfig`
entry (its presets
share their names with the `RobustConfig` presets that 0.1.0 had and this release
removes, see above). They were added after 0.1.0 and changed again before this
release, so they record later changes and ask nothing of a 0.1.0 user. Other entries
mix older and newer names, and only the newer ones are later additions:
`PreSelectionConfig.zero_variance_threshold`, `CleaningConfig` and `for_low_volatility`,
`CompositeScoringConfig.ic_decay_halflife`, `implied_annualization_factor`,
`apply_no_trade_band`, `min_sector_weights`, `to_returns`, the `optimizer.online`
searches, `market_weights` and `AvailableAssetViewsPrior` did not exist in 0.1.0, while
`winsorize_threshold`, `ICIR`, `CovEstimatorType.IMPLIED`, `compute_drifted_weights` and
`SyntheticDataConfig` did, so read those entries in full.

- **The library distribution is renamed from `portopt` to `portopt-core`.** The import
  name `optimizer` is unchanged. In this repository the name `portopt` now belongs to
  the ingestion daemon's distribution (`ingestion/`), which the release workflow does
  not publish. Switch a dependency on the library to `portopt-core`; `portopt` gets no
  further library releases. The 0.1.0 `portopt` distribution and `portopt-core` both
  install the `optimizer` package, so uninstall `portopt` before you install `portopt-core`.
- **The Python floor rises from 3.10 to 3.12** (`requires-python = ">=3.12"`). The
  pinned `numpy` and `scipy` need Python 3.12 or newer; CI runs 3.12 and 3.13.
- **Runtime dependencies are exact pins and fewer.** `numpy==2.5.4`, `pandas==3.0.6`,
  `scipy==1.18.1`, `scikit-learn==1.9.1` and `skfolio==1.12.5` replace the 0.1.0 ranges
  (`numpy>=1.24`, `pandas>=2.0`, `scipy>=1.11`, `scikit-learn>=1.6`, `skfolio>=0.5`), so
  installing the library fixes those versions (pandas 3 in particular) in the
  environment. `skfolio` is pinned to the 1.x release 1.12.5, whose API differs from the
  0.x versions its 0.1.0 range allowed (for example the EW estimators take `half_life`
  where they took `alpha`), and that shows through the estimators the builders return.
  `jinja2==3.1.6` is a new runtime dependency, and `hmmlearn` and `arch` are no longer
  declared.
- **The licence changes from BSD-3-Clause to PolyForm Noncommercial 1.0.0** (see
  `LICENSE`).
- **`optimizer.factors` configs now validate at construction and raise
  `ConfigurationError`** for values that previously failed late or produced
  silently wrong output:
  - `FactorConstructionConfig`: every lookback must be `>= 1` and
    `0 <= momentum_skip < momentum_lookback - 1`.
  - `CompositeScoringConfig`: `ic_lookback >= 1`, tier weights finite and
    non-negative with a positive sum.
  - `SelectionConfig`: `target_count >= 1`, quantiles and `sector_tolerance` in
    `[0, 1]`, `exit_quantile <= target_quantile`, `buffer_fraction >= 0`.
  - `SectorRegimeBandsConfig`: repeated `(regime, sector)` rows are rejected, and
    a regime listing all 11 sectors must have caps summing to at least 1.0.
- **`ICIR` composite weighting now honours `ic_lookback` and
  `ic_decay_halflife`**, as `IC_WEIGHTED` already did. With the default
  `ic_lookback=36`, group IC histories longer than 36 periods are trimmed, so
  existing ICIR-weighted composites change; set a larger `ic_lookback` to keep
  the old whole-history behaviour.
- **Factor exposure band is relative to the selected set.** In 0.1.0 nothing applied
  `FactorIntegrationConfig.exposure_lower_bound` / `exposure_upper_bound`.
  `build_factor_integration`, added after 0.1.0, bounds the exposure within them
  around the equal-weight exposure of the selected tickers, not around the universe
  mean (z-score 0), because absolute bounds were infeasible for any top-N selection; a
  full-universe selection is unchanged. `build_factor_exposure_constraints`, which
  0.1.0 already had, still takes absolute bounds.
- **`resolve_sector_bands` honours `SectorRegimeBandsConfig.enable`.** A disabled
  config (`SectorRegimeBandsConfig.disabled()`) now yields no sector constraints
  instead of an 11-sector, 33%-floor set, and an enabled config with no bands is
  filled with the default regime matrix instead of a flat 3%-16% band.
- **`standardize_factor` honours `neutralize_country` on its own.**
  `neutralize_country=True` with `neutralize_sector=False` now demeans within
  each country instead of returning un-neutralized scores.
- **`RegimeThresholdConfig.for_rolling_percentile` keeps
  `spread_2s10s_inversion` at its default of 0**; only the steep threshold is
  percentile-based, so a normal upward-sloping curve is no longer classified as
  inverted.
- **Pre-selection no longer drops low-volatility funds, and clips real crashes
  less.** `PreSelectionConfig.zero_variance_threshold` now defaults to `0.0`
  (was `1e-8`) and drops only columns that are constant up to float noise, so
  money-market and overnight-rate ETFs stay in the universe. The default
  `winsorize_threshold` (`PreSelectionConfig`, `OutlierTreater`, `CleaningConfig`)
  is now 8 sigma (was 3): a genuine single-name crash is no longer flattened
  before CVaR and drawdown are estimated. The `for_conservative` and
  `for_low_volatility` presets keep 2.5.
- **`RobustMeanRiskConfig.for_conservative`, `for_moderate` and `for_aggressive`
  maximise worst-case mean-variance utility, not the Sharpe ratio.** The ratio
  problem is infeasible whenever the worst-case excess return is non-positive,
  which is the normal case on 1-2 years of daily data.
- **The implied covariance estimator needs `implied_annualization_factor`.** 0.1.0's
  `build_cov_estimator` returned a bare `ImpliedCovariance()` for
  `CovEstimatorType.IMPLIED`; it now raises `ConfigurationError` unless
  `MomentEstimationConfig.implied_annualization_factor` (new since 0.1.0) is positive,
  for example 252 for daily returns. skfolio never inferred it from the index (it uses
  252), so weekly data was de-annualised by the wrong factor.
- **`MomentEstimationConfig.for_regime_adjusted_ew()` uses the EW mean estimator**,
  so it fits a ragged panel like its covariance does.
- **Rebalancing treats weights that sum below 1 as cash.** `apply_no_trade_band`
  works to the target's invested level and `compute_drifted_weights` lets the
  cash sleeve earn 0, so a partly invested book no longer trades its cash away or
  reports drift with no market move.
- **Stricter inputs that used to fail silently.** A positive `min_sector_weights`
  floor for a sector absent from the mapping raises `ValueError`; a benchmark or
  factor `y` whose index differs from `X` (same length) raises `DataError`; the
  online grid and randomized searches raise `OptimizationError` when every
  candidate scores NaN and now apply `risk_free_rate=0.0` to every candidate;
  `to_returns` warns when `prices_to_returns` drops all-NaN columns and raises
  when none or the benchmark is left.
- **A weight cap that cannot reach the budget is reported at fit time.**
  `build_mean_risk` and `build_max_diversification` return estimators that warn
  (`UserWarning`) when `n_assets * max_weights` is below the budget, naming the cap,
  the asset count and the number of assets needed, instead of leaving only the
  solver's generic infeasibility error. The presets that default to
  `max_weights=0.10` need at least ten assets. The returned estimators are the
  subclasses `CapacityCheckedMeanRisk` and `CapacityCheckedMaximumDiversification`
  (0.1.0 returned skfolio's own `MeanRisk` and `MaximumDiversification`); fitting,
  cloning and failure handling are otherwise unchanged.
- **`beta_neutral` factor-mimicking portfolios hedge with a lagged expanding
  beta** (NaN for the first 12 shared dates) instead of a full-sample beta, which
  used later data on earlier dates. `scores` must lead `returns`.
- **`CPCVConfig` purges and embargoes by default.** `purged_size` and
  `embargo_size` default to 5 (they were 0), presets included, so out-of-sample
  scores are no longer inflated by autocorrelated returns at the fold boundaries.
  The sizes count observations of whatever frequency is fed in; pass `1` for a
  monthly panel, or `0` to switch the guard off.
- **Black-Litterman helpers**: `market_weights` also accepts a ticker-indexed
  `pd.Series` (aligned to the fitted columns, so a pre-selection drop no longer
  breaks the shape); `AvailableAssetViewsPrior` subsets `empirical_omega` with
  the views and falls back to the equilibrium prior when no view is left.
  `SyntheticDataConfig()` always builds a vine copula with the log-transform
  guard.

### Added

- **validation**: probabilistic and deflated Sharpe ratio (Bailey and Lopez de Prado,
  2014). `probabilistic_sharpe_ratio` gives the probability that the true Sharpe ratio
  beats a benchmark, given the sample length, skewness and kurtosis;
  `expected_max_sharpe` gives the best Sharpe ratio luck alone produces across a number
  of trials; `minimum_track_record_length` gives the observations needed for a
  confidence level. `run_deflated_sharpe` evaluates one selected return series against
  its search, and `run_deflated_sharpe_from_trials` takes the matrix of every trial
  (a grid search, or the candidates of a cross-validation), keeps the best one and
  takes the number of trials and their dispersion from the columns.
- **Requirement traceability (standard 6.6).** `docs/requirements.md` registers 35
  requirements, `REQ-<AREA>-NNN`, each one statement about one module that the tests
  citing it assert: the critical functions of `docs/test-plan.md`, the secret-hiding
  `repr`s, the irreversible-migration reasons, the first-run universe bootstrap, and the
  traceability check and its wiring. A test cites a requirement with the `criterion(id)`
  marker, now registered in all four suites with one description, and a new
  `defect(issue)` marker links a regression test to its GitHub issue; issue 1125 is
  linked this way. `scripts/ci/traceability.py` is both a pytest plugin and the `check`
  command. Each suite's pytest config puts `scripts/ci` on its `pythonpath` and loads the
  plugin with `-p traceability`, which adds `--traceability-out=PATH`: one CSV row per
  (`criterion` id, collected test), plus one row with an empty id for a test that carries
  a `defect` marker and no `criterion` marker. The `lint` job collects the four suites
  with it and uploads the four files as the `traceability` artifact. The check fails when
  a registered requirement has no test, a test cites a `REQ-` id the registry does not
  list or a test carries a `defect` marker but no `REQ-` id, and when the registry or a
  trace file cannot be read or parsed. The `scope-N` and `global-N` labels that
  ingestion and portopt-db tests already carried in the `criterion` marker stay in the
  CSV; the check does not look them up in the registry, but a `defect` marker on a test
  whose only ids are such labels still fails it. Tests written before the registry were
  tagged only where they assert one of the 35 requirements, so most tests cite no id.
  Running a suite's pytest config now needs `scripts/ci` from the checkout: without it,
  pytest stops because it cannot import `traceability`.
- **risk**: new `optimizer.risk` module with a Value-at-Risk calculator and a backtest
  of its forecasts. `compute_var` returns the VaR and the expected shortfall of a
  return sample, as positive loss fractions, by the historical, parametric (normal),
  Cornish-Fisher or bootstrap Monte Carlo method (`VarMethod`, `VarConfig`), at a
  confidence level and a horizon of your choice; `cornish_fisher_quantile` exposes the
  skewness and kurtosis adjustment on its own. `rolling_var_forecasts` makes one-step
  forecasts from the window before each date, with no look-ahead. `backtest_var` counts
  the days the loss beat the forecast and runs the Kupiec proportion-of-failures test,
  the Christoffersen independence and conditional coverage tests, and the Basel
  traffic-light zones (99% over 250 days). The Cornish-Fisher method raises `DataError`
  when the sample's skewness and kurtosis put it outside the expansion's range.
- **portopt-db: read ports for the repository reads `fund` runs.** `portopt_db.ports`
  defines three `runtime_checkable` protocols and the frozen dataclasses they return:
  `PriceReader` (`instrument_for`, `profile_for` and `price_bars_for`, returning
  `InstrumentSummary`, `ProfileSummary` and `PriceBar`), `FxRateReader` (`rates_for`,
  returning `FxRatePoint`) and `UniverseReader` (`get_t212_untradeable_tickers`,
  returning a list of Yahoo symbols, or `None` when the overlay has evaluated no row,
  and `get_t212_unevaluated_tickers`, returning a list of Yahoo symbols).
  `YFinanceRepository`, `FxRatesRepository` and `UniverseRepository` implement them. The
  four new repository methods call `get_instrument_by_yfinance_ticker`, `get_profile`,
  `get_price_history` and `get_rates` and copy the rows into the dataclasses, with the
  decimal columns as `float`. No existing repository method changed its signature or
  return type. `packages/portopt-db/tests/test_ports.py` checks that each repository
  has its protocol's parameters and type hints and that no protocol method's type hints
  name an ORM model.
- **simulation**: new `optimizer.simulation` package for Monte Carlo scenarios and
  Kelly sizing. `simulate_gbm` takes a `GbmConfig` and draws price paths of one asset
  under geometric Brownian motion with the exact log-normal step and optional
  antithetic variates; `simulate_correlated_gbm` does the same for several assets from
  a covariance matrix (singular matrices are handled); `calibrate_gbm` estimates drift
  and volatility from a price series and returns a `GbmFit`. `simulate_bootstrap`
  takes a `BootstrapConfig` and compounds resampled returns into wealth paths, singly
  or in moving blocks that keep short-range autocorrelation; `summarize_paths` returns
  a `PathSummary` with the terminal distribution, the chance of a loss and the
  drawdowns. `kelly_fraction_gaussian` and `kelly_fraction_empirical` give the
  growth-optimal fraction, and `simulate_kelly_growth` shows growth, median wealth and
  ruin probability over a grid of fractions. Settings raise `ConfigurationError` and
  data arrays raise `DataError`.
- **ingestion: the external-call breakers, attempts and timeouts are settings.** The
  ingestion daemon reads them from its environment; `docs/integrations.md` lists them with
  what they set. The defaults are the values the code used before, except
  `BREAKER_TRADING_212_MAX_ATTEMPTS`: the Trading 212 client had no breaker. They are not
  in `ingestion/.env.example` yet.
  - Breaker `max_attempts`: `BREAKER_YFINANCE_MAX_ATTEMPTS` (10),
    `BREAKER_FRED_MAX_ATTEMPTS` (8), `BREAKER_TRADINGECONOMICS_MAX_ATTEMPTS` (5),
    `BREAKER_ILSOLE_MAX_ATTEMPTS` (5), `BREAKER_TRADING_212_MAX_ATTEMPTS` (5).
  - Attempts per request, the first included: `FRED_REQUEST_ATTEMPTS` (5),
    `TRADINGECONOMICS_REQUEST_ATTEMPTS` (3), `ILSOLE_REQUEST_ATTEMPTS` (3),
    `TRADING_212_REQUEST_ATTEMPTS` (5).
  - Request timeouts in seconds: `FRED_REQUEST_TIMEOUT_SECONDS` (30),
    `TRADINGECONOMICS_REQUEST_TIMEOUT_SECONDS` (20), `ILSOLE_REQUEST_TIMEOUT_SECONDS`
    (10), `TRADING_212_REQUEST_TIMEOUT_SECONDS` (30).
  - Base and cap of FRED's retry backoff for errors `is_transient_network_error` does not
    flag: `FRED_RETRY_BASE_DELAY_SECONDS` (1.0) and `FRED_RETRY_MAX_DELAY_SECONDS` (60.0).

  An attempt count that is not an integer of at least 1, or a duration that is not a
  finite number above 0, fails at startup with an error that names the variable. A
  scraper built with an explicit `timeout` keeps it.
- **strategies**: new `optimizer.strategies` package with moving-average and momentum
  strategies and a cost-aware weight backtest. `moving_average` (simple or exponential)
  and `moving_average_crossover_positions` give a trend position per asset;
  `momentum_scores` is the 12-1 momentum (return from `t-252` to `t-21` by default) and
  `cross_sectional_momentum_weights` holds the top fraction of assets at equal weight,
  optionally dollar neutral, rebalanced every N periods. `backtest_weights` simulates
  holding any weight table: a weight decided at a date earns returns only from
  `execution_lag` periods later (1 by default; 0 leaks the future and is for measuring
  that), costs are `CostConfig.proportional_bps` of the drifted-weight turnover, and the
  result has gross and net returns, held weights, turnover, equity curve, Sharpe
  (risk-free rate 0), drawdown and the yearly return lost to costs.
- **ingestion: metrics for the external HTTP sources.** `external_breaker_open{service}`
  reads 1 while the process-wide breaker of FRED, Trading Economics, Il Sole 24 Ore or
  Trading 212 would refuse a request, and `external_request_seconds{service,outcome}` times
  the HTTP requests those four clients send (`outcome` is `ok` or `error`).
- **A circuit breaker on `DatabaseManager` sessions, so a dead database fails jobs
  fast.** `DatabaseManager.get_session` (portopt-db) now asks a per-manager breaker
  first. The paths that reach the database without it (the APScheduler job stores,
  fund's LangGraph pool, startup checks and migrations) are listed in ADR-0008.
  New portopt-db surface:
  - `DatabaseManager(config, breaker=...)` takes an optional breaker, and
    `DatabaseManager.breaker` exposes it;
  - `DbConfig.breaker_failure_threshold` and `DbConfig.breaker_reset_timeout_s`;
  - `portopt_db.resilience`: the `CircuitBreaker` protocol, `DbCircuitBreaker`,
    `BreakerConfig`, `DatabaseUnavailableError`, `BreakerState`, `ProbeTicket`,
    `is_connectivity_failure`, the defaults, and the validator and environment
    parsers.

  After 5 consecutive connectivity failures the breaker refuses new sessions at once
  with `DatabaseUnavailableError` instead of waiting out a connect timeout per call.
  After 30 s it lets a probe session through, one at a time, which connects before the
  caller's code runs and is settled at that connect. Both values are set
  from the environment, for the ingestion daemon and for fund alike:
  `DATABASE_BREAKER_FAILURE_THRESHOLD` (default 5) and `DATABASE_BREAKER_RESET_TIMEOUT_S`
  (default 30.0). Both processes parse them the same strict way: the threshold is
  plain digits and the timeout digits with an optional fraction. Anything else
  (`5.0` for the threshold, a sign, `inf`, an empty value) fails at startup.
  An error is classified in this order: (1) a `DisconnectionError` counts; (2) a
  `DBAPIError` that SQLAlchemy marked `connection_invalidated` counts, tested before the
  SQLSTATE is read; (3) a `DBAPIError` whose SQLSTATE is in class 08 or equal to 57P01,
  57P02 or 57P03 counts; (4) an `OperationalError` without a SQLSTATE raised outside a
  statement counts; (5) any other `DBAPIError` with a SQLSTATE is recorded as a success,
  because the server answered; (6) anything else is inconclusive and leaves the count
  alone: a `DBAPIError` without a SQLSTATE that steps 2 and 4 do not cover, and any other
  exception.
  The ingestion daemon logs a step the breaker stopped without a traceback (ADR-0008
  lists the exceptions under Known limits), counts it in the new
  `jobs_db_unavailable_total` counter, counts a refused failed-status write in
  `jobs_failed_status_refused_total`, and retries on the next scheduled run unless the
  step's row is still active. When the
  failed-status write of a step the breaker stopped does land, `background_jobs.error`
  starts with the new `db_unavailable:` prefix. When it is refused, the row stays
  `running` or `pending` until the orphan reaper, or the reconciliation at the next
  worker start, fails it as `orphaned`. The daemon also
  exposes the breaker as the `portopt_db_breaker_state` gauge (0 closed, 1 open,
  2 half-open).
  The fund cockpit greys out its write actions, and refuses Ask's decision verbs, while
  the breaker is not closed as of the last poll, and says why on the status bar. The
  running daemons pick this up once their images are rebuilt and restarted. See
  `docs/adr/0008-database-circuit-breaker.md`.
- **regression**: a new `optimizer.regression` module. `ols` is a least squares fit
  with t-statistics, p-values and optional Newey-West standard errors for
  autocorrelated residuals. `capm_regression` reports Jensen's alpha and beta of an
  asset against the market net of a risk-free rate, with the Treynor ratio, tracking
  error and information ratio; `rolling_beta` gives the trailing-window beta without
  look-ahead; `security_market_line` fits the cross-sectional line and each asset's
  distance from it. `multifactor_regression` and `fama_french_regression` regress an
  excess return on factor series the caller supplies (the module loads no data) and
  return the alpha, the loadings and their t-statistics. Missing, infinite or
  misaligned data raises `DataError` instead of being dropped.
- **Decision log, integration docs and a changelog check.** `docs/adr/` starts an
  architecture decision log with seven records (the strip to an ingestion pipeline,
  the four-package workspace, the removal of `optimizer.pipeline`, the heartbeat-lease
  reaper, the LangGraph schema, the provider registry and the branching, review and
  secrets policy), and `tests/test_adr_format.py` keeps their shape. `docs/integrations.md`
  documents every external system (Yahoo Finance, FRED, Trading 212, Trading
  Economics, Il Sole 24 Ore, Business Insider and the LLM providers) with its API,
  authentication, failure impact, risk and mitigation, plus a communication diagram
  and two sequence diagrams, and a test checks that each cited source file exists.
  `docs/nfr.md` records dated scalability, performance and maintainability baselines
  against their targets, `docs/test-plan.md` maps the critical functions to their
  tests, and `docs/requirements.md` holds the (still empty) requirement registry.
  An advisory `changelog` CI job (`scripts/ci/check_changelog.py`, pull requests only)
  fails a pull request that changes shipped code (sources, migrations, Dockerfiles,
  entrypoints, installers, dependency pins, agent prompts) without a `CHANGELOG.md`
  entry; the `skip-changelog` label overrides it and Dependabot is exempt. The `lint`
  job, `make lint` and pre-commit now also cover `scripts/`.
- **plotting**: new `optimizer.plotting` package of plotly charts. `correlation_heatmap`
  draws a correlation matrix (Pearson, Spearman or Kendall, or one you pass in) on a
  diverging scale centred at zero, optionally ordered by hierarchical clustering so
  related assets sit together; `efficient_frontier_figure` plots a frontier with named
  highlighted portfolios, and `frontier_from_weights` turns a table of portfolio weights
  into its risk and expected-return points; `returns_volatility_figure` stacks the
  cumulative return, the rolling annualised volatility and the drawdown;
  `security_market_line_figure` plots assets against the CAPM line; `save_figure_html`
  writes any of them to a standalone HTML page. `ChartTheme` sets the template and
  size and `CorrelationOrder` names the heatmap orderings (plain strings work too).
  The package is imported only by `import optimizer.plotting`, never by
  `import optimizer`. `plotly==7.0.0` is now declared as a runtime dependency of
  `portopt-core`: skfolio already pulled it in, so the lockfile only gains the
  declaration and no installed version changes.
- **portopt-db PostgreSQL integration suite and migration checks in CI.** SQLite
  drops the `ON CONFLICT ON CONSTRAINT` target and never installs the
  `human_audit_log` triggers, so neither had a test. `packages/portopt-db/tests/
  integration` now runs `_upsert` (constraint and index targets, SAVEPOINT
  isolation), the append-only UPDATE/DELETE/TRUNCATE guards and a
  constraint-exists-in-the-migrated-schema check against a real server, keyed on
  `PORTOPT_TEST_DATABASE_URL` (skips without it, refuses a database not named
  `*_test`). A static test checks the 37 `_upsert` conflict names against the
  models, and the `postgres-integration` CI job now also runs `alembic check` and a
  downgrade/upgrade round trip over the five most recent revisions. The six
  revisions whose `downgrade` raises now declare an `IRREVERSIBLE_REASON`, which a
  test requires of any future one-way revision.
- **derivatives**: option pricing and hedging in the new `optimizer.derivatives`
  package. `black_scholes_price` and `black_scholes_greeks` price European calls and
  puts with a continuous dividend yield (Greeks: delta, gamma, vega per 1.00 of
  volatility, theta per year, rho per 1.00 of rate) and accept numpy arrays that
  broadcast, so a strike by volatility grid is one call. `implied_volatility` inverts
  the price with Brent's method and rejects prices outside the no-arbitrage bounds.
  `binomial_price` is a Cox-Ross-Rubinstein tree, European or American, that
  converges to Black-Scholes. `simulate_delta_hedge` sells an option, hedges it with
  the Black-Scholes delta at a chosen number of dates, with proportional trading
  costs and a hedge volatility that may differ from the true one, and returns the
  profit and loss of every simulated path.
- **Ask is a read-only deep agent with a saved conversation.** A question is now
  answered by an agent that reads the fund's data (read-only tools over
  `fund.observe`) and a read-only staged copy of the docs and source, deciding its
  own steps (shown live on the status line), capped by `FUND_ASK_MAX_STEPS` and
  `FUND_ASK_TIMEOUT_SECONDS`. Follow-up questions work: each scope keeps one
  checkpointer thread that deepagents compacts automatically. The exact
  conversation is saved per portfolio (and for the fund-wide view) and shown when
  Ask opens; `/clear`, behind a confirm, deletes the saved messages, the agent's
  memory and its offloaded history files.
- **credit**: new `optimizer.credit` package with the Merton (1974) structural credit
  model. `solve_merton` reads a firm's equity as a call option on its assets and
  inverts the observed equity value and equity volatility into the asset value and
  volatility, then reports the distance to default, the default probability (the
  risk-neutral one, or the real-world one with `MertonConfig.asset_drift`), the
  market value of the debt, its credit spread and the leverage.
  `estimate_equity_volatility` annualises the volatility of an equity price series,
  optionally over the latest `window` returns, and `merton_from_market` solves the
  model from a market capitalisation, a price history and the total debt. A solve
  that cannot reach `solver_tolerance` raises `ConvergenceError` instead of
  returning an approximation.
- **The Daily brief and Ask text is laid out to be read.** The market digest is a
  table (one macro series per line with value, date and signed change, then the
  markets and news themes), and Ask answers render their headings, bold, bullets
  and dividers instead of showing the markdown marks, with a blank line between
  turns.
- Structured logging with `NullHandler` pattern across all modules (#36)
- CI Python version matrix testing (3.10, 3.11, 3.12) (#38); the matrix is now 3.12
  and 3.13 (see **Changed (BREAKING — library)**)
- Test coverage reporting with Codecov integration (#39)
- This CHANGELOG file (#40)
- CI restructure: parallel jobs, concurrency control, format checking (#41)
- Packaging: project URLs, dependency groups, version strategy (#45)
- Community files: CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, CITATION.cff (#46)
- GitHub issue and PR templates (#47)
- Dependabot for dependency and GitHub Actions updates (#48)
- Property-based testing with Hypothesis (#49)
- Developer experience: Makefile (#50)
- Automated release workflow: tag check, CI gate and `portopt-core` build (#52)
- Pyright compatibility configuration (#53)
- **api**: `app/worker.py` — the ingestion daemon entrypoint. Serves Prometheus
  metrics, reaps orphaned jobs, bootstraps benchmarks off-thread, then runs
  APScheduler until SIGTERM
- **api**: `app/cli.py` — manual runs (`python -m app.cli daily`, `yfinance`,
  `macro`, `fred`, `news`, `summarize`, `calibrate`, `universe`,
  `reference-indices`, `refetch-all`). Each goes through the same job-slot and
  heartbeat path the scheduler uses, so a manual run is refused rather than
  double-fetching when the scheduler is mid-step
- **api**: `universe_build` promoted to a scheduled job (Sun 02:00, ahead of
  `weekly_refetch` — every other step iterates the `instruments` table, so a
  stale universe silently caps what yfinance fetches)
- **fund / portopt-db / ingestion**: the **eligible universe**, so a portfolio can
  be restricted to a hand-picked set of instruments (the first real ETF portfolio
  could not run: its ETFs ranked below 7,000 by market cap, had no sector and
  failed every ESG exclusion)
  - `PortfolioMandate.eligible_tickers` — a hard allowlist, empty meaning
    unrestricted; set with `fund mandate set --eligible T ... | --clear-eligible`
    or the TUI Mandate view's "eligible tickers" field. Saving warns once about
    tickers without a priced instrument and syncs the portfolio's pins
  - `fund.tools.eligibility` resolves the allowlist once per run (run, resume and
    the adviser edit) into `RunContext.eligible`; `list_universe` returns only the
    allowed set (with `instrument_type` / `asset_class`), `universe_filter`,
    `estimate_moments` and `optimize_portfolio` refuse an outside ticker,
    `risk_check` records a `not_eligible` violation, and `place_orders` and the
    adviser edit refuse it. The PM seed lists the eligible and barred names
  - ESG look-through for ETFs: a fund is judged by its latest `etf_sector_weights`
    snapshot against the client's new `look_through_tolerance` (strict 0 by
    default); commodity and government / inflation-linked bond ETFs pass, other
    funds with a missing, stale (`FUND_ESG_SECTOR_WEIGHTS_MAX_AGE_DAYS`, 180
    days), partial or unmappable snapshot are barred `esg_unclassified`. Under an
    allowlist the stored-sector screen leaves ETFs to the resolver
  - `pinned_instruments` table (Alembic `e3a5c7d9b1f4`) and
    `PinnedInstrumentRepository`: a pinned ticker is never marked delisted by the
    universe build and keeps its classification and `t212_ticker`
  - `portopt add-instrument <TICKER> [--asset-class ...] [--pin]` validates one
    Yahoo ticker, stores the instrument with 5y of prices and the ETF fund data,
    and takes no job slot; ETF fund data is now fetched for every ETF, and
    `commodity` is a new asset class
  - `ETFMetadataRepository.get_latest_sector_weights` batches the latest sector
    snapshots for a list of tickers
  - `PortfolioMandate.tradeable_only`, an opt-in broker scope on top of the
    allowlist (default off, mandate JSON only, no migration): `fund mandate set
    --tradeable-only | --no-tradeable-only` or the TUI Mandate view's "Tradeable
    on Trading 212 only" box. The resolver bars an instrument whose
    `is_t212_tradeable` is an explicit False as `not_t212_tradeable`; NULL is not
    barred, and when nothing has been evaluated the universe stays whole with a
    note in the PM seed and the mandate-save warning. It also works without an
    allowlist, as a refusal list over the whole universe (`list_universe` drops the
    False rows). `UniverseRepository.get_t212_untradeable_tickers` is the new read
- **Function length and complexity ratchet.** `scripts/ci/check_complexity_ratchet.py`
  (a step of the `lint` job) holds standard 2.8 (at most 30 lines per function,
  cyclomatic complexity below 10) over the four source trees. The 274 functions
  that are already too long and the 50 that are too complex are recorded in
  `scripts/ci/baselines/`; the check fails a new offender and a recorded one that
  grew. `--update` on an existing baseline can only lower a stored value or drop
  an entry, never raise a value or add one, so the recorded debt shrinks as
  functions are split. Deleting a baseline file and running `--update` starts a
  fresh baseline from the current measurement, so a deleted or emptied baseline
  file in a diff deserves a reviewer's attention. A source root that is missing
  fails the check instead of measuring nothing.
- **statarb**: new research package `optimizer.statarb` for pairs trading and PCA
  statistical arbitrage. `engle_granger` runs the two-step cointegration test: an OLS
  hedge ratio, then an Augmented Dickey-Fuller test on the residuals with the lag count
  chosen by the Akaike criterion. It uses the asymptotic MacKinnon critical values with
  no finite-sample correction, so its decision is approximate for short samples.
  `ou_half_life` gives the half-life of mean reversion of any series.
  `kalman_hedge_ratio` tracks a drifting hedge ratio and returns the one-step-ahead
  spread and its z-score, and `zscore_positions` turns a z-score into positions with
  entry, exit and stop bands. `fit_pca_residual_model` and `pca_signals` implement the
  Avellaneda and Lee (2010) eigenportfolio residual model: the Ornstein-Uhlenbeck fit
  of each residual, its s-score and the paper's trading thresholds. These are research
  tools that ignore costs and borrow limits and are not wired to the fund, whose
  mandate is long-only and paper-only. They need numpy and scipy only.
- **fund: execution venues, paper-ticket pricing without a session, and NAV marking
  without a session.** `fund.pricing` (`BPS_PER_UNIT`, `DUST_WEIGHT`, `CostModel`,
  `FillQuote`, `TicketLine`, `PricedTicket`, `held_weights`, `price_ticket`) and
  `fund.execution` (`ExecutionVenue`, `OrderRequest`, `PlacedOrder`,
  `FillQuoteSource`, `PaperVenue`) are new modules. `place_orders` takes an optional
  keyword-only `venue` and `RunContext` has a `venue` field; both default to `None`,
  the paper venue, so a non-paper venue can be passed in without editing the tool.
  `fund.performance` adds `load_nav_inputs`, `compute_nav`, `NavInputs` and
  `NavSeries`.

### Changed

- **docs**: the README, `CLAUDE.md` and the `optimizer` package docstring list the
  eight research tools added to the library (`risk`, `simulation`, `strategies`,
  `regression`, `plotting`, `derivatives`, `credit`, `statarb`), so the library now has
  26 submodules, and `validation` is described with the deflated Sharpe ratio.
  `CLAUDE.md` no longer says `arch` arrives through skfolio: it does not, and neither
  `arch`, `statsmodels`, `hmmlearn` nor `matplotlib` is installed.
- **portopt-db: `newest_close_per_instrument` is renamed `newest_close_dates`** on the
  `PriceReader` port and on `YFinanceRepository`, since it returns bar dates, not
  closes. `fund.observe` calls the new name; a caller of the old name gets an
  `AttributeError`. The statement it runs is the same.
- **fund, ingestion, docs: names, docstrings and tests that say what the code does.**
  `fund.ask_context.short_id` is the one definition of the compact id that
  `fund.tui.ask` and the cockpit views that show one (through `_short` in
  `tui/_views/shell.py`) use, `build_context` no longer takes the `question` it never
  read, `fill_shortfalls` and the paper venue's quote lookup share one helper, and
  `_cost_params_match` names its tolerances (same values). Docstrings now say that a
  re-run of a stored paper ticket with other cost params is refused as far as the
  ticket's stored lines show (the commission of a line whose commission base is 0 is
  not compared), that `fund.performance` reads `nav_history` and `instruments`
  rather than `positions` and that the fund worker runs the daily NAV mark; three
  ingestion docstrings no longer tie a refusal to an open breaker, since a half-open
  one refuses too. `docs/WRITE-PATH-AUDIT.md` describes the `exchanges.name`
  constraint the model and migrations have and points rows 2-10 and 12 at the
  modules that now hold their upserts. Fourteen repository-method tests name the
  method in their docstrings, the two re-stamp tests are one, and the heartbeat test
  waits for its pulses instead of sleeping a fixed 0.4 s.
- **ingestion, ci: messages that say what the code does.** While its failure count is at
  or above its limit inside a back-off window, an external-source breaker refuses with
  `<service> circuit breaker open: failure count N, limit M, inside its back-off
  window.` instead of `<service> rate limit persists after N attempts. ...`, because
  what counts as a failure is up to the code that trips it. The log line for a
  failed-status write the database breaker refused, and the help text of
  `jobs_failed_status_refused_total`, now say that once the row's lease has expired, an
  orphan reap (the periodic one or the one at worker start) that the breaker lets reach
  the database fails it; they used to give "once the database answers" as the
  condition. The description of `FRED_RETRY_BASE_DELAY_SECONDS` says how a wait is
  drawn, and that a flagged error sleeps a short jitter this base does not scale before
  the next attempt goes through the breaker's check. The `--traceability-out` help text
  now also names the row with an empty id that a test with `defect` markers and no
  `criterion` marker gets. `scripts/ci/traceability.py check` exits 1, naming the file,
  when a `defects` cell of a trace CSV holds anything but positive issue numbers in
  plain digits without leading zeros; it used to accept 0, negative numbers and leading
  zeros, and to fail on a non-integer without naming the file. These source changes
  keep behaviour: the rate-limit jitter bounds of
  `retry_with_backoff` are named constants with the same values, and
  `UniverseRepository.get_instrument_by_yfinance_ticker` and `instrument_classes_for`
  share one sort-key tuple that compiles to the same SQL. Renamed private names and
  tests, and reworded docstrings and comments, change no behaviour either.
- **ingestion: the requests `Trading212Client` sends go through `retry_with_backoff` and a
  circuit breaker.** A 408, a 429 or a 5xx answer, and a `requests` failure that is not an
  HTTP error, such as a timeout, are passed to the breaker and retried while attempts
  remain, unless the breaker refuses the attempt; any other 4xx is still raised at once, and
  so is an HTTP error without a response. The wait a 429 reports can lengthen the breaker's
  window, which stays capped at 120 s. The clients that `Trading212Client.from_settings`
  builds share one breaker per process. When it refuses with `CircuitOpenError`,
  `t212_annotate` fails before it reads or writes any instrument, as for any other
  unreachable catalogue. A `Retry-After` of 0 or below used to mean no wait (0) or the
  exponential backoff (below 0); it now sets no floor on the window.
- **ci**: the CI workflow also runs on pushes to `feature/**`, `bugfix/**`,
  `hotfix/**` and `release/**`, so a change merged without a pull request still
  carries the status checks that branch protection on `main` and `development`
  requires; `tests/test_ci_triggers.py` guards the trigger list.
- **api**: the service is now a headless ingestion daemon. APScheduler runs
  in-process; there is no HTTP API. Job state is read from the `background_jobs`
  table, the logs, and Prometheus on `METRICS_PORT` (default 9000, also the
  container healthcheck target)
- **api**: the scheduler is composed of public per-step functions
  (`run_yfinance_step`, `run_macro_step`, …). The cron pipelines and the CLI both
  build on those, instead of maintaining parallel code paths that drift
- **api**: no longer depends on the `optimizer` library. The daemon ingests; it
  does not optimize. The image no longer carries the sklearn/skfolio/scipy stack,
  and CI enforces the split by installing only `api/requirements.txt`
- **api**: `scheduler/fetch.sh` and `refetch_all.sh` are thin wrappers over the
  CLI rather than curl-and-poll drivers against HTTP endpoints
- **docker**: compose service `api` → `scheduler`; the API port is gone and 9000
  (metrics) is published instead
- Type-check target raised to Python 3.12 (see Fixed). The runtime floor is 3.12
  as well (see **Changed (BREAKING — library)**)
- **api**: renamed to **`ingestion/`** — the folder is a schedule-driven worker,
  not an HTTP service, so the name now describes the domain rather than a
  removed transport layer. Docker (`ingestion/Dockerfile`), CI (job renamed
  `api-test` → `ingestion-test`), the `scheduler/*.sh` wrappers, and the docs
  were all updated to match; no code paths changed
- **docs**: the architecture and decision records (`ARCHITECTURE.md`,
  `DECISIONS.md`, `SPEC-RECONCILIATION.md`, `VALIDATION.md`, `WRITE-PATH-AUDIT.md`)
  moved from the git-ignored `todo/` folder to a tracked `docs/`, so they are
  versioned and reviewable. Pointers to `SPEC.md`, `deep_agent.md` and
  `tasks/plan.md`, which were never committed, were dropped from `CLAUDE.md`,
  `fund/README.md`, `ci.yml` and code comments, and
  `tests/test_doc_references_resolve.py` fails on any new one. `CONTRIBUTING.md`
  now describes the uv workspace, the per-member test commands, branching from
  `development` and releasing through a `release/` branch, and the `portopt-db` README
  documents the migration process (validation, rollback, one-way revisions) with an ER
  diagram; new Alembic revisions get a dated file name.
- **ci**: the `fund-test` job timeout goes from 30 to 45 minutes. The job takes 25 to
  29 minutes, and a pull-request run competing with the push run was cancelled at
  30m17s although the same job passed on the same commit.
- **ingestion**: the yfinance sweep decides which categories are due for a fetch
  through a pure, unit-tested `FetchPlan`
  (`app/services/market_data/yfinance/fetch_plan.py`), built once per ticker,
  instead of repeating the incremental-mode check before every category.
  `StalenessThresholds` moved into that module and is still importable from
  `yfinance_data_service`. Behaviour is unchanged.
- **ingestion**: the yfinance sweep refreshes its six financial-statement groups,
  its fundamentals and its corporate-action, analyst and holder categories through
  one `run_category` (`app/services/market_data/yfinance/categories.py`), driven by
  a `CategorySpec` per category, instead of a copy-pasted fetch, store and error
  block for each. The savepoint every repository write runs in moved into that
  module, and `FetchPlan.is_due` no longer takes a `fresh_hours` override, which
  only repeated each event marker's own window. Counts, errors, skips and the
  memory of empty answers are unchanged; the failure warning of a migrated
  category now comes from the `categories` logger and names it by its key (for
  example `price_targets`, `financials.balance_sheet.annual`).
- **ingestion**: the yfinance sweep's `_fetch_and_store` is split into profile,
  price, statement, fundamentals, event and news steps and now only builds the
  sweep's context and plan, in 27 lines instead of about 470. Whether a fetched
  full-period price history may replace the stored series is decided by a pure,
  unit-tested `decide_price_storage`
  (`app/services/market_data/yfinance/price_policy.py`). The pause before each
  scraped news article is the new `YFINANCE_NEWS_SCRAPE_DELAY_SECONDS` setting
  (default 0.5, the value it always had; 0 to 10). The unused
  `FetchPlan.all_fresh` is removed, and the complexity ratchet's baselines no
  longer list `_fetch_and_store`. Behaviour is unchanged.
- **ingestion**: four more long functions are split, each after characterization
  tests pinned its current results. `MacroNewsFetcher.fetch_all` (151 lines) is now
  ticker and search collection, a budget merge and a pure theme pass.
  `MacroRegimeService.fetch_country` (131 lines) runs one step per source.
  `run_t212_annotate` (122 lines) reads the catalogue, snapshots the universe, runs
  the batched annotation loop and reports. The two Trading Economics
  `country-list` getters and their parsers, which were copies, share one
  implementation driven by an entry per page. The four news paths read a Yahoo
  item's link through one `extract_article_link`
  (`app/services/market_data/yfinance/news/_links.py`), each passing its own
  fallback where the old copies disagreed. The complexity ratchet's baselines
  drop those functions: 266 long and 46 complex functions remain. Behaviour is
  unchanged.
- **fund**: three long functions of the agents and actions are split, each after
  characterization tests pinned its current results. The Ask agent's
  `build_ask_tools` (210 lines) builds its eleven data tools from one
  `make_<tool>_tool` factory each, and the read-only session, the portfolio
  resolution and the one-portfolio confinement they share live on a frozen
  `AskToolContext`. `run_fund` and `stream_fund` close a round through one
  `_settle_round` instead of two copies. `apply_action` (130 lines) groups its
  keywords into a frozen `ActionRequest` and dispatches it through
  `ACTION_HANDLERS`, one handler per `ActionKind`; its signature, its replay of a
  repeated idempotency key and its error for an unknown action are unchanged. The
  complexity ratchet's baselines drop `build_ask_tools` and `apply_action` and
  lower `run_fund` and `stream_fund`: 264 long and 44 complex functions remain.
  Behaviour is unchanged.
- **library**: three long functions are split, each after characterization tests
  pinned its current results. `run_regime_validation` (159 lines) aligns the
  regimes, measures the sub-periods and the regimes, and computes the alpha
  shares in one private helper each, and the NaN metrics of a slice under
  `min_regime_obs` come from one shared constant instead of three copies.
  `build_mean_risk` (102 lines) builds its sector caps, floors and regime bands in
  `_compose_sector_constraints`, which returns the `groups` and
  `linear_constraints` keywords; explicit keywords still win. The composite macro
  regime score (`_score_composite`, 63 lines) scores each indicator through one
  `_band_score` instead of four copies. A sector cap without a sector mapping
  still only logs a warning, while floors without one raise and bands raise
  when there is neither a mapping nor an explicit `groups`. The complexity
  ratchet's baselines drop the three functions: 261 long and 41 complex
  functions remain. Behaviour is unchanged.
- **fund**: the three largest modules are split, and every import path still
  works. `fund/tui/views.py` (3,345 lines) keeps the sidebar specs and
  `build_views` and re-exports the views, now one per module in
  `fund/tui/_views/`. `fund/tui/app.py` (3,341 lines) keeps `ShellApp`'s state,
  layout, navigation, `CSS` and `BINDINGS`; its modal screens moved to
  `fund/tui/screens.py` and its sections to plain mixins in `fund/tui/_mixins/`,
  which are type-checked against the type-only `ShellHost` declarations in
  `fund/tui/_mixins/host.py`. `fund/agents/graph.py` (2,736 lines) keeps the run
  drivers, `FundRun`, `build_fund_agent` and every other run-graph function that
  calls a name the tests patch on `fund.agents.graph`, so those patches still
  reach the run graph (the profiler calls its own `build_backend` binding); it
  also keeps the four role builders and their descriptions, because a skills
  test reads `_ALLOCATOR_DESCRIPTION` from its source. The subagent factory, the
  run instruction and the journal, HITL, failed-round and stream helpers moved to
  `graph_assembly`, `graph_prompts`, `graph_journal`, `graph_hitl`,
  `graph_failures` and `graph_stream`. Each definition moved byte-for-byte, the
  old modules re-export every name they defined, the moved code logs under the
  old logger names, and the complexity ratchet's baselines follow the moved
  functions with unchanged values. Behaviour is unchanged.
- **fund**: the agent layer no longer imports the TUI. `StepStatus` and
  `StreamEvent` moved from `fund/tui/stream.py` to `fund/stream_events.py`;
  `MAX_MESSAGE_CHARS`, `strip_control`, `clip`, `defang_markdown` and
  `describe_error` moved from `fund/tui/safe_text.py` to `fund/text_safety.py`;
  and `build_context` moved from `fund/tui/ask.py` to `fund/ask_context.py`.
  `fund/agents/graph.py`, `graph_stream.py` and `ask_agent.py` import them from
  their new modules. The old modules re-export those names, so imports from the
  old paths still work. Replacing a module attribute reaches only code that reads
  the name from that module, and the Ask agent's `fund_snapshot` tool now reads
  `build_context` from `fund.ask_context`, so `test_ask_tools_contract.py` and
  `test_ask_agent.py` now patch `fund.ask_context` instead of `fund.tui.ask`. A
  new guard, `test_agents_do_not_import_tui.py`, fails on an `import` or
  `from ... import` statement under `fund/agents` that names `fund.tui` or one of
  its submodules, function-local, type-only and relative statements included,
  and on an `import_module`/`__import__` call whose first positional argument is
  a string literal naming one; computed names, keyword arguments, relative string
  names and the `fromlist` form are not detected. It also checks that the three
  new modules load no `fund.tui` module and none of `deepagents`, `langchain`,
  `langchain_core`, `langgraph`, `optimizer`, `skfolio` or `textual`. Behaviour
  is unchanged.
- **fund**: the reads `fund` ran through `YFinanceRepository`, `FxRatesRepository` and
  `UniverseRepository` go through the `portopt_db.ports` protocols. In
  `fund/readers.py`, `price_reader`, `fx_rate_reader` and `universe_reader` return those
  repositories typed as `PriceReader`, `FxRateReader` and `UniverseReader`.
  `fund.tools.orders`, `fund.tools.prices`, `fund.tools.mandate`, `fund.tools.universe`,
  `fund.tools.eligibility`, `fund.actions` and `fund.performance` take their readers
  from it and no longer import the three repositories, and the five of them that read
  instrument, profile, price or FX rows now read the DTOs instead of ORM rows. Tool and
  public function signatures are unchanged. Every numeric column those five read from
  the rows was already passed through `float()`, so the `float` fields of the DTOs give
  the same numbers. `price_bars_for` and `rates_for` call `get_price_history` and `get_rates`, so
  tests that replace either on the repository class still see each read. The complexity
  ratchet's baselines for `_check_tradeable` and `_load_price_frame`, both shorter now,
  are lowered. Behaviour is unchanged.
- **fund**: statements that eight `fund` modules built and ran inline now run in
  repository methods that return builtins or frozen dataclasses: `fund.worker` calls
  `FundJobRepository.fail_active_slots_of`, `fund.scheduler` calls
  `FundJobRepository.jobs_started_since` (`StartedJob`), `fund.actions` calls
  `HumanAuditLogRepository.latest_idempotency_key`, `fund.tools.orders` calls
  `OrderRepository.restamp_created_at`, `fund.performance` calls
  `OrderRepository.filled_tickets` and `latest_filled_ticket` (`FilledTicket`) and
  `NavHistoryRepository.newest_nav_dates`, `fund.agents.graph_failures` calls
  `AgentRunRepository.insert_run_if_absent`, `fund.observe` calls
  `YFinanceRepository.newest_close_dates` through the `PriceReader` port, and
  `fund.tools.eligibility` calls `UniverseRepository.instrument_classes_for`
  (`InstrumentClass`) through the `UniverseReader` port and
  `ETFMetadataRepository.newest_stock_pct`. Each method runs the statement the module
  ran before, on the session the caller passes, with the same parameters except the time
  stamp noted below. None of the methods commits; the callers that committed after the
  inline statement still do. Code that read columns of ORM rows or entities now reads
  them from the returned values instead: frozen dataclasses with the same field names,
  or, for the fund stock shares, a mapping of instrument id to share.
  `fund.performance`'s private ticket helpers, for example, hand `FilledTicket` values
  instead of `PaperOrder` rows to the code that reads a ticket's id, fill date, notional
  and lines. The one change in a stored value is that `fail_active_slots_of` takes the
  `finished_at` and `updated_at` stamp of the slots it fails just after the session
  opens instead of just before. `performance.py` may now import the `fund.audit`
  repositories: the static import scan in `test_performance_nav.py` bars only the
  `deepagents`, `langgraph`, `langchain` and `fund.agents` prefixes for it (it still
  bars `fund.audit` too for `attribution.py`). A new fresh-interpreter probe imports
  `fund.performance` and every module it names in an import statement, and fails if any
  of them loads a module with one of those four prefixes. A new guard,
  `fund/tests/unit/hygiene/test_no_orm_outside_repositories.py`, counts `sqlalchemy`
  `select`/`insert`/`update`/`delete`/`text` calls bound by import, `.execute`, `.query`
  and `.add_all` calls, `.scalar`/`.scalars` calls with a positional argument, and
  `.get(Model, ...)`/`.add(Model(...))` calls with a model imported by name from
  `portopt_db.models`, in every module under `fund/src/fund` except
  `fund/audit/*repository.py`. It fails on a call its allowlist `orm_baseline.txt` does
  not hold and on an entry the tree no longer matches; its docstring lists the forms it
  does not detect. The guard found 36 calls under 34 keys; the allowlist now holds 11
  calls under 9 keys: `fund.tools.universe` (`list_universe`, `_investable`,
  `uninvestable_reasons`), the Ask tools' `SET TRANSACTION READ ONLY` in
  `fund.agents.ask_agent`, and the psycopg schema bootstrap in `fund.audit.persistence`.
  The complexity ratchet's long-function baselines are lowered for
  `run_scheduled_nav_mark` (56 to 47 lines) and `build_nav_series` (118 to 107), and
  `_fail_in_flight_slots`, now within the limit, is dropped from them.
- **db**: `YFinanceRepository` is split into seven repositories in
  `portopt_db/repositories/market_data/`: `PricesRepository`, `FundamentalsRepository`,
  `AnalystRepository`, `OwnershipRepository`, `NewsRepository`, `OptionsRepository` and
  `StalenessRepository`. `YFinanceRepository` subclasses the seven and keeps its 53
  public methods with the signatures they had; `test_yfinance_repository_facade.py`
  compares them with a snapshot taken before the split. The lookups by Yahoo symbol
  (`get_instruments_with_yfinance_ticker`, `get_instrument_by_yfinance_ticker`,
  `get_benchmark_coverage`) move to `UniverseRepository`, and `YFinanceRepository`
  forwards those three calls to it; `DORMANT_AFTER_DAYS` moves to the
  `universe_repository` module. The four `PriceReader` methods are still defined in
  `yfinance_repository.py`. `_safe_val`, `_safe_int`, `_safe_float`,
  `_safe_percent_as_fraction`, `_safe_str`, `_safe_date`, `_strip_nul`,
  `_refreshable_columns` and `_last_wins` move to `_mapping.py`, whose new
  `truncate(model, column, value)` reads a string column's width from the model.
  `truncate` replaces 12 of the 48 literal widths passed to `_safe_str`. Of the other
  36, 2 keep their literal because no model width matches it (`SecFiling.url` has no
  length, and the insider-purchase label has no column). The remaining 34 sit in eight
  functions (`upsert_profile`, `upsert_profile_extras`, `upsert_analyst_actions`,
  `upsert_sec_filings`, `upsert_financial_statements`, `upsert_insider_transactions`,
  `upsert_insider_roster`, `upsert_news`): converting every such call in one of them,
  measured on a copy, made ruff format wrap enough lines to push that function past
  its complexity ratchet baseline or the 30-line limit, so those 34 keep their
  literals. Apart from the 12 `truncate` calls, the moved code is the code that was
  there before, except that the `get_benchmark_coverage` docstring no longer names its
  callers and `get_instrument_by_yfinance_ticker` takes its sort keys from a
  module-level tuple it shares with `instrument_classes_for`. The constants, helpers
  and function that ingestion and this package's tests import from
  `yfinance_repository` are re-exported from it.
  `upsert_financial_statements` and `upsert_dividends` now log under the
  `fundamentals_repository` and `prices_repository` logger names. The ratchet baseline
  entries of the moved functions now use the new keys, with the values they had.
- **fund**: `place_orders` places its ticket through an execution venue, by default
  `PaperVenue`, which prices the ticket through `fund.pricing.price_ticket`, and
  `build_nav_series` is now `load_nav_inputs` followed by `compute_nav`. The six
  `1e4` literals of `fund/tools/orders.py` are `BPS_PER_UNIT` in the code that moved
  to `fund/pricing.py` (five) and `fund/execution.py` (one), and `_held` and
  `_DUST_WEIGHT` are now `fund.pricing.held_weights` and `DUST_WEIGHT`. `PaperVenue`
  runs what `place_orders` ran inline after checking its arguments: the stored-ticket
  lookup by weights hash, the cost-param guard, the re-stamp of a returned ticket, the
  dust check, the pricing and the `paper_orders` insert. `_cost_params_match`,
  `_ticket_from_row` and `_make_newest` move to `fund/execution.py`. `place_orders`
  keeps its existing parameters, its error texts and the order of its early exits, and
  the bound `place_orders` tool passes `RunContext.venue` on. `_next_close` and
  `_base_close` stay in `fund/tools/orders.py`, beside a new `_fill_quotes` that calls
  them, and `place_orders` builds the paper venue with `_fill_quotes` on each call
  that passes no venue, so tests that replace `orders._next_close` still reach the
  fill. `load_nav_inputs` reads the tickets, closes and FX rates, applies the currency
  and FX-coverage guards, converts the closes into the base-currency mark frame and
  picks the benchmark column, with a warning when the benchmark is left out; it
  returns `None` when there is nothing to mark. `compute_nav` takes that `NavInputs`
  and no session and marks it: shares from the ticket lines, the chain links and the
  per-bar marks. `test_price_ticket.py` and `test_performance_nav_inputs.py` hold
  tickets and NAV series printed by the code before this change, and the new code
  reproduces them exactly. The complexity ratchet drops `place_orders` and
  `build_nav_series` from its baselines and lowers `_place_orders_impl` from 49 to
  41 lines.

### Removed

- **ci**: the `publish` job of `release.yml`. This project is no longer published to
  PyPI: the `pypi` environment, the `id-token: write` grant and the
  `pypa/gh-action-pypi-publish` step are gone, so a `v*` tag cannot upload anything.
  A tag is still checked (on `main`, equal to the `pyproject.toml` version), runs
  the full CI workflow and then builds the `portopt-core` sdist and wheel as the
  `dist` artifact. `test_release_workflow_never_uploads_to_pypi` fails if an upload
  step comes back, and the README, CONTRIBUTING and CLAUDE.md no longer describe one.
- **api**: the entire HTTP layer — every `/api/v1/*` route, FastAPI, uvicorn, the
  API-key auth middleware, and the `api_keys` table
- **api**: the portfolio, optimization, backtest, factor, risk, rebalancing,
  attribution, dashboard, reports, scenarios, and views domains, across routes,
  services, repositories, models, and schemas
- **api**: six yfinance sub-clients that wrote nothing to the database — `market`,
  `sectors`, `screener`, `calendars`, `streaming`, `funds`
- **db**: migration `d1e2f3a4b5c6` drops the 17 tables those domains owned. It is
  **destructive and one-way** — `downgrade()` raises rather than recreate empty
  tables whose rows and owning code are both gone. Restore from a pre-upgrade dump
- `scheduler/smoke.sh` and `smoke.yml`, which drove `/optimize` and `/backtest`
- `TRADING_ECONOMICS_API_KEY`, plus Azure OpenAI / `OPENAI_API_KEY` /
  `ANTHROPIC_API_KEY` from `.env.example`. None were read by any code — Trading
  Economics and Il Sole 24 Ore are scraped from HTML and take no key
- The `examples/` directory and the MkDocs documentation site (#50, #51). Both were
  part of the 0.1.0 tree
- **ingestion**: code nothing called. `ArticleScraper.fetch_multiple` and its
  `ArticleScraperProtocol` declaration.
  `TradingEconomicsIndicatorsScraper.get_all_portfolio_countries`. The `__main__`
  blocks of the Trading Economics and Il Sole scrapers, which scraped live pages
  when the module was run as a script. Also 28 response schemas left from the
  HTTP API:
  - `_shared`: `AsyncJobCreateResponse`.
  - `macro`: `MacroFetchJobResponse`, `FredObservationResponse`,
    `EconomicIndicatorObservationResponse`, `TradingEconomicsObservationResponse`,
    `BondYieldObservationResponse` and `MacroNewsResponse`.
  - `market_data`: `YFinanceFetchJobResponse`, `YFinanceSingleFetchResponse`,
    `TickerProfileResponse`, `PriceHistoryResponse`, `FinancialStatementResponse`,
    `DividendResponse`, `StockSplitResponse`, `AnalystRecommendationResponse`,
    `AnalystPriceTargetResponse`, `InstitutionalHolderResponse`,
    `MutualFundHolderResponse`, `InsiderTransactionResponse` and
    `TickerNewsResponse`.
  - `universe`: `ExchangeResponse`, `InstrumentResponse`, `InstrumentListResponse`,
    `BuildResultResponse`, `BuildJobResponse`, `BuildProgressResponse`,
    `CacheStatsResponse` and `UniverseStatsResponse`.

### Security

- **deps**: `soupsieve` 2.9.2 -> 4.1 in `uv.lock`. 4.0.0 is the first release that
  fixes CVE-2026-126190 and CVE-2026-126192 (super-linear CSS selector matching on
  untrusted HTML, reachable through the news and macro scrapers); the lock takes
  the current 4.1. `pip-audit --strict` failed on both, which turned the `lint`
  job red on every branch; `tests/test_lockfile_security_floors.py` now pins the
  4.0.0 floor.
- **deps**: `wcmatch` 11.0.1 -> 11.2 and its helper `bracex` 3.0.1 -> 3.2.4 in
  `uv.lock`. 11.2 is the first release that fixes CVE-2026-132276 (a glob pattern with
  several `*` wildcards takes polynomial time to reject a crafted file name);
  `deepagents` pulls it in. `pip-audit --strict` flagged it, which turned the `lint`
  job red on every branch and on `development` itself;
  `tests/test_lockfile_security_floors.py` now pins the 11.2 floor. The lock stays on
  the 11 line, since 12.0 is a major release.

### Fixed

- **launcher, fund**: `optimizer status`, or any argument that is not a portfolio
  UUID, no longer rebuilds the images and asks for the master passphrase before
  crashing the cockpit with a `ValueError: badly formed hexadecimal UUID string`
  traceback. The launcher now rejects the argument first (exit 2) and points at the
  `portopt` stack commands, and `fund-tui` reports a bad portfolio id as a usage
  error instead of a traceback. The launcher accepts a UUID written with hyphens
  (8-4-4-4-12) or as 32 hex digits, in any case, and rejects everything else: an
  argument that starts with `-`, more than one argument, and the `{...}` and
  `urn:uuid:` spellings. So `optimizer --help` now exits 2 with the same message
  instead of starting the stack.
- **fund, ingestion, portopt-db**: API keys, the broker secret, database
  passwords and the notification webhook URL no longer appear in `repr()` or
  `str()` of `FundConfig`, `DbConfig` or the ingestion `Settings`. A traceback that renders locals or a stray
  `logger.info(config)` used to print every provider key and the DB URL.
- **fund**: the risk gate and the weighting tools no longer judge a book on its
  youngest holding. The drawdown ceiling, `optimize_portfolio` and
  `estimate_moments` share one sample-depth rule (a fit needs at least half the
  median own history); an unverifiable drawdown now blocks instead of warning;
  `universe_filter` drops only assets that are thin on their own and no longer
  loses any asset that starts a bar after the oldest. A risk verdict is
  re-checked against the current constraint set before orders are placed, and the
  ESG look-through fails closed on non-finite weights, counts unreported weight
  as possible exposure at a strict tolerance, and ignores snapshots dated after
  the decision bar.
- **fund**: the risk gate compares the client's drawdown ceilings with the worst
  loss inside any one-year window of the history, because the stated tolerance is a
  one-year figure (the full-history drawdown is still reported). A common history
  shorter than one year blocks with `drawdown_unverified`, and a stated tolerance of
  zero is reported as `zero_loss_tolerance` instead of an opaque breach. Bars per
  year are derived from each panel's calendar (about 261 on a weekday union of
  venues, not a fixed 252) for moments, the optimizer, the risk-free rate and the
  Performance strip, so annualised figures move by up to about 3%. The profile's
  `moments_estimator` now reaches the optimizer's prior, so the covariance the PM
  reads is the covariance `optimize_portfolio` solves under. A legacy percent-style
  drift threshold that was clamped to "never fires" is shown as a warning on save,
  in `fund mandate show` and on the Posture view.
- **fund**: NAV starts at capital when the first ticket leaves cash undeployed
  (a later ticket used to lever the returns), a re-approved identical ticket
  becomes the active book again, holding contributions sum to the NAV return, a
  held currency with no FX rate fails loudly, and the NAV upsert drops rows the
  rebuilt series no longer emits.
- **fund**: an approve, edit or Ask approve resolves the gate the adviser was shown:
  the Decisions view remembers the id of the gate it rendered and the decision is
  refused (`GateMovedError`) when the run has since moved to another gate.
  `tradeable_only` keeps an allowlisted name the Trading 212 overlay could not judge
  (no ISIN) but names it in the PM seed and in the mandate-save warnings instead of
  letting it through silently.
- **fund**: approving a second gate on one run works (the idempotency key now
  names the gate, not the run), a database error inside a tool no longer rolls
  back the round's audit rows, a failed round is recorded after its rollback and
  its checkpoint thread deleted, mandate saves detect a concurrent change
  (`MandateConflictError`), and the first-round flag no longer blocks a freeze.
- **fund**: `OLLAMA_API_KEY` is sent only to `ollama.com` over https; a keyed
  gateway elsewhere needs `OLLAMA_BASE_URL_SEND_KEY=true`. The LangGraph
  bootstrap lock polls `pg_try_advisory_lock`, so two processes starting on a
  fresh database can no longer deadlock behind `CREATE INDEX CONCURRENTLY`.
- **ingestion**: `t212_annotate` judges mandate-pinned instruments, so
  `tradeable_only` bars a pinned name the broker does not list; the broker scope
  ignores delisted twin rows; a mandate save no longer revives delisted sibling
  rows or erases `delisting_return`; an empty Trading 212 catalogue no longer
  clears stored tickers; "Gold Explorers" and natural-gas equity funds are no
  longer labelled commodity (they skip the ESG look-through) and minimum-volatility
  equity ETFs are no longer dropped as volatility products.
- **ingestion**: a failed Yahoo fetch is no longer cached as "no data" for 72
  hours; the news search fallback goes through the shared rate limiter and
  circuit breaker; the news sweep reads only the ids it needs; an options sweep
  through an outage fails instead of reporting zero errors; a full-history fetch
  stops before today's unfinished bar; a delisted instrument with no bar for a
  year leaves the daily sweep. Migration `b8d0f2a4c6e1` turns JSON `null` values
  in `background_jobs` and `portfolio_journal` into SQL `NULL`.
- **ingestion**: `ticker_news` is pruned weekly (`NEWS_RETENTION_DAYS`, default
  365, 0 disables) in bounded batches as its own job slot; a prune error is
  recorded on that slot and never fails the refetch. The directly imported
  `certifi`, `urllib3`, `prompt-toolkit` and `python-dateutil` are declared in
  `ingestion/pyproject.toml`, with a guard test.
- **ops**: `install.sh` installs the CLI against constraints exported from the
  checkout's `uv.lock` (a failed pinned install is retried without them), and
  `install.ps1` now updates an existing checkout (fast-forward only, refusing a
  checkout of another repo) and stops when it cannot, as `install.sh` does. The CI
  boot test also starts and stops the fund container on a placeholder provider key,
  and a `windows-install` job runs `install.ps1` against stub git, uv and portopt on
  a Windows runner under Windows PowerShell 5.1 and PowerShell 7.
- **ops**: on a Linux host the fund container runs as the invoking user
  (`PORTOPT_FUND_UID` / `PORTOPT_FUND_GID`, handed to every compose call and
  defaulting to the image's 1000), so TUI exports to `./exports` are writable and
  readable by that user; macOS, a uid-1000 host and root keep the image's user. A
  leftover root-owned `./exports` is reported with the command that fixes it.
- **ops**: `portopt start` rebuilds an image whose source-hash label no longer
  matches the checkout (the first start after upgrading rebuilds once, because
  older images carry no label), so old containers no longer run against a newly
  migrated database. The ingestion entrypoint handles SIGTERM during boot,
  `portopt status` reports a deliberately disabled fund and times out docker
  calls, `./exports` is created for the invoking user, `install.sh` stops when
  the checkout cannot be updated, and the LLM placeholder keys in `.env.example`
  are commented out.
- **docker**: `docker-compose.yml` now pins the project name with a top-level
  `name: optimizer`. Without it Compose took the name from the checkout
  directory, so re-cloning or unzipping under another basename (for example
  `optimizer-development`) created a new, empty `<basename>_postgres_data`
  volume: the database looked wiped and a full refetch started. The pin matches
  the `optimizer_postgres_data` volume of installs cloned as `optimizer` (what
  the README says to do), which need no action. **Upgrade note — checkouts
  under any other name:** their data lives in `<basename>_postgres_data`, and
  the old containers still hold the fixed `container_name`s (`optimizer_db`,
  …), so the next `portopt start` would either fail with a name conflict or
  come up on an empty database. Before upgrading, either
  - keep the old project: set `COMPOSE_PROJECT_NAME=<basename>` (it overrides
    `name:`, as does `-p`) and nothing moves; or
  - move to the pinned name: run `docker compose -p <basename> --profile
    ingestion --profile fund --profile tools down` (it frees the container names
    and keeps the volume; never use `down -v`, which deletes the database), then
    copy the data across with `docker volume create optimizer_postgres_data &&
    docker run --rm -v <basename>_postgres_data:/from -v
    optimizer_postgres_data:/to postgres:16-alpine cp -a /from/. /to/`. Compose
    may warn that it did not create `optimizer_postgres_data`; it still uses it
- **api**: synchronous scheduler steps now run a heartbeat companion. Only the
  heartbeat stamps `last_heartbeat_at`, so a step running in the scheduler thread
  went silent to the orphan reaper and was failed mid-run once it outlived the
  300s timeout. The reference-index seed (~12 minutes) was reaped at 5/12 tickers
  while still fetching successfully — the row said `failed`, the data said fine,
  and nothing reconciled the two
- **api**: the Il Sole scraper now pins `Accept-Encoding: gzip, deflate` instead of
  inheriting requests' default, which silently becomes `gzip, deflate, br` as soon
  as brotli is importable anywhere on `sys.path`. That is the same undecodable-body
  failure that froze the Trading Economics table for 16 days; TE was pinned
  afterwards, Il Sole never was
- **build**: `mypy` was configured for Python 3.10, so it aborted on numpy's PEP 695
  stubs before reaching any project file — the typecheck job had been passing while
  checking nothing. It now checks all 98 source files
- **core**: `benjamini_hochberg` delegates to `correct_pvalues`, so a NaN p-value is
  left out of the family size instead of shrinking every threshold. With
  `[0.02, 0.04, NaN]` it used to mark nothing significant; it now marks the first
  two, as `correct_pvalues` always did
- **ingestion**: a Trading 212 `Retry-After` is capped at the same ceiling as
  `x-ratelimit-reset` (120 s) and a negative value falls back to the backoff, so a
  server-sent hour-scale value can no longer stall the universe build or make
  `time.sleep` raise
- **ingestion**: `retry_with_backoff` logs a WARNING with the last exception (or
  "result rejected by is_valid") when it gives up. Its callers only report "failed
  after retries", so the cause used to be lost. The text is passed through
  `redact_secrets` and no traceback is attached, because FRED sends its key as
  `?api_key=` and `requests` echoes the URL in its errors

## [0.1.0] - 2026-02-21

### Added

- **preprocessing**: Data validation, outlier treatment, sector imputation, regression imputation, delisting adjustment
- **pre_selection**: Pipeline assembly with skfolio selectors (SelectComplete, DropZeroVariance, DropCorrelated, SelectKExtremes, SelectNonDominated, SelectNonExpiring)
- **moments**: Expected return and covariance estimation (empirical, shrinkage, denoised), HMM regime blending, DMM via Pyro, lognormal scaling
- **views**: Black-Litterman, Entropy Pooling, Opinion Pooling integration frameworks
- **optimization**: Mean-Risk, Risk Budgeting, HRP, HERC, NCO, Maximum Diversification, Benchmark Tracking, Equal-Weighted, Inverse-Volatility, Stacking; robust and distributionally robust variants; regime-conditional risk
- **synthetic**: Vine copula models, synthetic data generation, conditional stress testing
- **validation**: Walk-Forward, Combinatorial Purged CV, Multiple Randomized CV
- **scoring**: Performance scoring for model selection
- **tuning**: Grid search and randomized search with temporal cross-validation
- **rebalancing**: Calendar-based, threshold-based, and hybrid rebalancing; turnover and cost computation
- **pipeline**: End-to-end orchestration from prices to validated weights
- **universe**: Investability screening with hysteresis-based entry/exit thresholds
- **factors**: Factor construction, standardization, composite scoring, stock selection, regime tilts, validation, mimicking portfolios, integration with optimization

[Unreleased]: https://github.com/SilvioBaratto/optimizer/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/SilvioBaratto/optimizer/releases/tag/v0.2.0
[0.1.0]: https://github.com/SilvioBaratto/optimizer/releases/tag/v0.1.0
