# Phase 0 — Project foundation

> **Status:** built. Code: `src/contagion/clock.py`, `src/contagion/data/`,
> `src/contagion/config.py`.

## 1. What this phase actually is

Phase 0 has no AI in it at all. That's the point.

Before any model call exists, we build the thing the model calls will be
*judged against*: a simulated world with a hard rule about what is knowable at
any given moment. Everything in later phases — agents, retrieval, memory,
evals — plugs into this.

Concretely, Phase 0 gives us three things:

- a **clock** (`SimClock`) that defines a simulated "now"
- **data adapters** (`MarketData`, `TimelineData`) that physically cannot serve
  data from after that "now"
- a **project shape** — pinned dependencies, config, tests — that makes runs
  reproducible

## 2. Why it exists: the failure it prevents

### Lookahead bias

Here's the bug that makes projects like this worthless, and it never announces
itself:

```python
# Somewhere in a data helper, innocently:
prices = load_all_prices("SPY")
signal = prices["2010-05-07"].close > prices["2010-05-06"].close
```

An agent using that signal on 2010-05-06 is reading tomorrow's close. It will
produce a beautiful equity curve. It will be complete fiction. And crucially:
**nothing crashes.** There's no stack trace, no warning, no failing test. The
numbers just quietly stop meaning anything.

This is the single most common way backtests lie, and it's insidious precisely
because the symptom is *success*. A strategy that suddenly looks great is more
likely to have a lookahead bug than an edge.

### Why a rule in the prompt doesn't fix it

The obvious move is to tell the model: *"Do not use information from after the
simulated date."* This is worth doing, and it is not close to sufficient:

- The model can't verify dates it wasn't shown. If tomorrow's price is in the
  prompt, "don't use it" is a request, not a constraint.
- The model has genuine memory of these events from training. Ask it about
  2010-05-06 and it may recall the SEC report — never having read it here.
- Prompts are advice. In Phase 9 you'll see agents given adversarial input
  designed to make them ignore advice. A defence that a paragraph of text can
  disable isn't a defence.

So the rule lives in the **data layer**, and it raises:

```python
market.bar_on("SPY", date(2010, 5, 7))
# LookaheadError: lookahead: SPY bar for 2010-05-07 is dated
# 2010-05-07T00:00:00+00:00, but the simulated present is 2010-05-06...
```

You can see this yourself:

```bash
.venv/bin/contagion lookahead-demo
```

This is the general principle, and it's worth internalising early because it
recurs in every later phase:

> **Enforce in code what you'd otherwise ask the model to promise.**
> Prompts express intent. Code expresses guarantees.

In Phase 3 this exact check moves *inside* the MCP servers, so that a
deliberately malicious agent asking for tomorrow's close is refused by the data
service — not merely discouraged by its own instructions.

## 3. How it works internally

### The clock

`SimClock` is ~100 lines and holds one piece of state: `now()`, the boundary
between knowable and unknowable.

```python
clock = SimClock.over(start=date(2010, 4, 1), end=date(2010, 5, 6))
clock.now()                      # 2010-04-01
clock.advance()                  # 2010-04-02
clock.is_visible(date(2010, 4, 1))   # True
clock.is_visible(date(2010, 5, 1))   # False — the future
```

Three design decisions worth understanding, because each one is a trap avoided:

**It raises instead of filtering.** `assert_visible` could have silently
dropped future rows. That would turn a lookahead bug into a slightly-wrong
number — the worst outcome, because it stays hidden. An exception turns it into
a stack trace pointing at the offending line.

**It's passed explicitly, never a global.** Every data adapter takes a clock in
its constructor. A module-level global would be more convenient and would make
it *possible to forget* — and anything possible to forget in a data layer
eventually is. A required parameter can't be skipped.

**It normalises timezones at the boundary.** Comparing a naive `datetime` to an
aware one raises `TypeError` in Python. If that happened deep inside a
comparison, the traceback would point somewhere useless. `_as_utc` coerces on
the way in so the failure can't happen at all.

### The data adapters

Both adapters wrap a clock and expose two kinds of accessor, deliberately
different:

| Accessor | Behaviour on future data | Why |
|---|---|---|
| `bar_on(ticker, day)` / `timeline.on(day)` | **raises** | You named a specific date. If it's in the future, you have a bug. |
| `history(...)` / `timeline.visible(...)` | **filters** | You asked "what's known so far". The honest answer is the visible prefix. |

That distinction matters. Asking "what happened on 2010-05-07" while standing
on 2010-05-06 is an error. Asking "what do I know so far" is a legitimate
question with a correct, filtered answer.

### The timeline trap

`timeline_2010_flash_crash.json` contains a deliberate trap. The SEC/CFTC joint
report explaining the Flash Crash is in there, dated **2010-09-30** — its real
publication date.

An agent trading 2010-05-06 that could read that entry would produce
spectacular reasoning and would have learned nothing, because it would be
reading the answer. The filter withholds it, and a test asserts that it does:

```python
def test_timeline_hides_the_post_mortem(timeline):
    assert not any("SEC/CFTC" in entry.headline for entry in timeline.visible())
```

This is a good habit generally: **put the tempting wrong answer in your test
fixtures**, so your defences are exercised rather than assumed.

### Fixtures are real data, not invented numbers

`spy_2010_flash_crash.json` is 41 cached bars of genuine yfinance data. Not
made up, not approximated. `scripts/refresh_fixtures.py` regenerates it.

Committing real data means offline runs and tests use the same numbers as live
ones, so a test passing offline means something. The tests even assert the
crash day's *shape* — low near 105, range above 9%, volume above 600M — which
catches fixture corruption:

```python
def test_crash_day_bar_is_real_data(market):
    bar = market.bar_on("SPY", CRASH)
    assert bar.low < 106
    assert bar.range_pct > 9
```

One honest caveat: the narrative entries in `timeline_*.json` are
**hand-authored summaries** of well-documented public events, not verbatim
source text. The file says so in its `provenance` field. The *dates* are
accurate, which is what makes the point-in-time filter meaningful today; Phase 4
replaces the bodies with real retrieved documents.

## 4. Pros, cons, and scope

### What this buys you

- **Lookahead becomes impossible, not unlikely.** The strongest guarantee you
  can get, and you get it before writing any AI code.
- **Runs are reproducible.** Pinned deps + committed fixtures + a deterministic
  clock means two runs of the same regime give the same inputs. Phase 7's evals
  are meaningless without this.
- **Offline development.** Everything except the model call runs with no API
  key and no network.
- **One seam for later phases.** Caching (Phase 6) keys naturally on
  `(date, ticker)`. Observability (Phase 8) hangs off the same clock.

### What it costs

- **Ceremony.** Passing a clock into everything is more typing than a global.
  That's the price of the guarantee.
- **Fixtures drift.** Yahoo occasionally revises historical bars, so refreshing
  a fixture can move eval baselines. Review the diff; don't refresh blind.
- **A daily clock is coarse.** The Flash Crash happened in *minutes*. A daily
  bar shows the 10.32% range but not the shape of it. M4 needs intraday data,
  and the clock's `step` is already parameterised for that — but the fixtures
  aren't intraday yet.

### Where this approach stops working

- **Point-in-time correctness of the source data itself.** Our clock stops us
  reading a row dated in the future. It does *not* protect against a data
  vendor silently revising a past row — the bar you see for 2010-05-06 today is
  the *restated* one, not necessarily what a trader saw that evening. True
  point-in-time datasets track revisions; free sources don't. This is a real
  limitation of the project, not something to paper over.
- **Survivorship bias.** SPY exists today. A universe of individual stocks
  selected today silently excludes everything that went to zero. Any expansion
  past index ETFs needs to confront this.
- **The model's own memory.** Nothing stops the model *recalling* 2010 from
  training. The system prompt asks it not to, and that's genuinely all we can
  do at this layer. Phase 7 addresses it by measurement: if an agent performs
  suspiciously well on famous events and poorly on obscure ones, that gap is
  the tell.

## 5. How it lands in our code

| File | Role |
|---|---|
| `src/contagion/clock.py` | `SimClock`, `LookaheadError` — the invariant |
| `src/contagion/data/market.py` | OHLCV bars, fixture or live yfinance |
| `src/contagion/data/timeline.py` | Dated narrative context, PIT-filtered |
| `src/contagion/data/fixtures/` | Committed real data |
| `src/contagion/config.py` | Env-driven settings |
| `scripts/refresh_fixtures.py` | Regenerate fixtures from live data |
| `tests/test_clock.py`, `tests/test_data.py` | 20 tests on the invariant |

### Try it

```bash
.venv/bin/contagion lookahead-demo     # watch the invariant fire
.venv/bin/python -m pytest -q          # 31 tests
```

## Exercises

1. **Break the clock on purpose.** In `market.py`, change `bar_on` to skip its
   `assert_visible` call. Run the tests. Notice which ones fail — and that
   nothing about the *output* looked wrong before they did.

2. **Move the present.** Run `lookahead-demo` after editing `crash_day` to
   `2010-05-10`. The SEC report is still hidden (published September) but
   2010-05-07 becomes readable. Convince yourself the filter is date-driven,
   not hardcoded.

3. **Add an entry that shouldn't be visible.** Put a fake entry dated
   `2010-05-20` into the timeline fixture, then check `visible()` on the crash
   day still excludes it — and that `on(date(2010,5,20))` raises.

4. **Reason about the harder bug.** The clock stops us reading a row dated in
   the future. Does it stop us using a *restated* value for a past date? Why
   not? What would you need to fix it? (This is the "point-in-time correctness"
   limitation above — sit with it; it's the kind of thing that separates a real
   backtest from a toy.)

---

**Next:** [Phase 1 — LLM fundamentals](phase-01-llm-fundamentals.md), where we
make the first model call against this world.
