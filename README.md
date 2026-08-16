# Contagion

A multi-agent market-bottleneck arena that replays real historical stress
events — the 2010 Flash Crash, the 2021 GameStop squeeze, the 2023 regional-bank
run — using free public market data. LLM trader archetypes trade against
replayed order flow and are scored not against an answer key but through
tournament brackets, gated by an Integrity Judge that hunts for strategies which
win by *gaming the simulation* rather than by trading well.

It's the capstone for an agentic-AI roadmap: each phase adds one real capability
(agents, MCP, RAG, memory, caching, evals, observability, reliability) to the
same project rather than to a new demo.

> **Hard boundary, by construction.** This is a historical-replay research
> sandbox. It holds no brokerage credentials and has no code path that could
> place a real order. Every "trade" is an entry in a simulated ledger against
> replayed data.

## Why markets

Not because trading is interesting — because there's **no answer key, and the
scoring function can be gamed**. An agent can win by trading well, or by
wash-trading with a sibling agent, spamming the matching engine, or peeking at
future data. That's the same shape as reward hacking in RL or gaming an
LLM-as-judge, which makes evals and security load-bearing rather than
afterthoughts.

## Status

| Milestone | Phase | What it adds | State |
|---|---|---|---|
| — | 0 | Point-in-time clock, PIT-filtered data layer | ✅ |
| M0 | 1 | One day, one headline, one structured call | ✅ |
| M1 | 2 | One agent, one order book, enforced order-rate cap | ✅ |
| M2 | 3 | Real MCP servers enforcing the PIT cutoff | next |
| M3 | 4 | RAG over filings, PIT-filtered retrieval | |
| M4 | 5 | Six archetypes, journals, context budgeting | |
| M5 | 6+7 | Tournament brackets + Integrity Judge | |
| M6 | 8+9 | Dashboards, rate limits, prompt-injection red team | |

## Quickstart

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Everything runs offline — no API key required
.venv/bin/contagion m0 --day 2010-05-06 --offline   # one structured call
.venv/bin/contagion m1 --offline --verbose          # replay the window
.venv/bin/contagion lookahead-demo                  # the PIT invariant bites
.venv/bin/contagion runaway-demo                    # the guardrails bite
.venv/bin/python -m pytest -q                       # 70 tests
```

For live model calls, copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`:

```bash
.venv/bin/contagion m0 --day 2010-05-06
.venv/bin/contagion m0 --day 2010-05-06 --show-prompt   # see what's actually sent
```

## The invariant everything rests on

No component may read data timestamped after the simulated present. This isn't
a convention — it raises:

```
$ .venv/bin/contagion lookahead-demo

Simulated present: 2010-05-06

Today is readable:
  SPY 2010-05-06: open 116.26, high 117.00, low 105.00, close 112.94 (-2.86%),
  intraday range 10.32%, volume 647,356,600

Tomorrow is not:
  LookaheadError: lookahead: SPY bar for 2010-05-07 is dated 2010-05-07...

Visible narrative entries: 3 of 5
```

The two withheld entries include the SEC/CFTC report explaining this crash,
published 2010-09-30. An agent that could read it would look prescient and
would have learned nothing.

The general principle, which recurs in every later phase:

> **Enforce in code what you'd otherwise ask the model to promise.**

## Layout

```
src/contagion/
  clock.py            SimClock, LookaheadError — the invariant
  config.py           Env-driven settings
  data/
    market.py         OHLCV bars (cached fixtures or live yfinance)
    timeline.py       Dated narrative context, PIT-filtered
    fixtures/         Committed real data
  llm/
    schemas.py        Structured output contracts
    client.py         The single Anthropic API seam
  exchange/
    orders.py         Order, Fill, Rejection
    engine.py         Bar-fill execution (+ its stated simplifications)
    ledger.py         Cash, position, realized/unrealized PnL
    guardrails.py     Order-rate and position caps
  agents/
    base.py           Observation; Brain and Agent protocols
    brains.py         RuleBrain (control arm) / LLMBrain (live)
    momentum.py       Target-position translation
    runaway.py        Deliberately broken agents, to test the caps
  milestones/         m0.py, m1.py
  cli.py
docs/phases/          One teaching doc per roadmap phase
scripts/              Fixture regeneration
tests/                70 tests, all offline
```

## Data sources

| Signal | Source | Notes |
|---|---|---|
| Daily OHLCV | yfinance | No auth; cached as fixtures for reproducibility |
| Company filings | SEC EDGAR | Phase 4 |
| Macro / liquidity | FRED | Phase 4 |
| Event narrative | Wikipedia timelines | Phase 4; currently hand-authored summaries with accurate dates |

## Learning docs

`docs/` has one doc per phase covering internals, scope, pros/cons, and
exercises — written for someone new to agentic AI. Start with
[docs/README.md](docs/README.md).
