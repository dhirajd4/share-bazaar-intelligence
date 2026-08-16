# Contagion — learning docs

One doc per roadmap phase. They're written for someone new to agentic AI, so
each one covers the same five things:

1. **What this phase actually is** — the concept, in plain terms
2. **Why it exists** — the failure it prevents, because every one of these
   ideas is a response to something going wrong
3. **How it works internally** — the mechanism, not just the API
4. **Pros, cons, and scope** — what it buys you, what it costs, where it stops
   working
5. **How it lands in our code** — the specific files, with things to try

## How to read these

Read the doc for a phase *before* reading the code for it. The code is short;
the reasoning behind it isn't, and the reasoning is the part worth having.

Each doc ends with **Exercises** — small changes that break something on
purpose. Do them. Watching an invariant fire teaches more than reading about it.

## Phases

| Phase | Doc | Status |
|---|---|---|
| 0 — Project foundation | [phase-00-foundation.md](phases/phase-00-foundation.md) | ✅ built |
| 1 — LLM fundamentals | [phase-01-llm-fundamentals.md](phases/phase-01-llm-fundamentals.md) | ✅ built (M0) |
| 2 — Agents | [phase-02-agents.md](phases/phase-02-agents.md) | ✅ built (M1) |
| 3 — MCP | — | next |
| 4 — RAG + embeddings | — | pending |
| 5 — Memory + context engineering | — | pending |
| 6 — Caching | — | pending |
| 7 — Evals | — | pending |
| 8 — Observability | — | pending |
| 9 — Reliability & security | — | pending |
| 10 — Production architecture | — | pending |

Docs land as their phase is built. Writing them ahead of the code would mean
describing an implementation that doesn't exist yet, and those docs are always
subtly wrong.

## The one idea that runs through everything

If you take a single thing from this project, take this:

> **An agent is a distributed, stateful, probabilistic system. The
> probabilistic part gets the attention; the distributed and stateful parts are
> what actually break in production.**

Prompt quality matters. It matters less than caching, timeouts, backpressure,
cost control, and knowing what your agent did when it went wrong. Most of the
phases below are about those.

## Why a market simulation

Not because trading is interesting — because of a specific property most demo
projects lack: **there is no answer key, and the scoring function can be
gamed.**

An agent in this arena can win by trading well, or it can win by wash-trading
with a sibling agent, spamming the order book, or peeking at data from the
future. That's the same shape of problem as reward hacking in RL, or gaming an
LLM-as-judge. It means Phase 7 (evals) and Phase 9 (security) can't be
checkboxes bolted on at the end — they're the load-bearing parts.

**Hard boundary:** this is a historical-replay research sandbox. It holds no
brokerage credentials and has no code path that could place a real order. Not
as a policy, but by construction — there is no credential surface to abuse.
