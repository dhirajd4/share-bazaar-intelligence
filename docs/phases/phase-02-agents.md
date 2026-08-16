# Phase 2 — Agents

> **Status:** built (milestone M1). Code: `src/contagion/exchange/`,
> `src/contagion/agents/`, `src/contagion/milestones/m1.py`.
>
> **M1 — "One agent, one order book."** The Momentum archetype trades solo
> against a real historical price series, with a hard per-tick order-rate cap.
> **Done when: the agent can't submit more than N orders per tick, and the
> replay stops cleanly.** ✅

## 1. What makes something an agent

The word is used loosely enough to be almost meaningless, so here's a usable
line:

> **A single LLM call is a function. An agent is a loop with state.**

M0 was a function: data in, `DayRead` out, done. M1 is an agent, because three
things are now true:

1. **It runs repeatedly** over a sequence of ticks
2. **It has state that persists** between iterations — a position, cash, a
   trade history
3. **Its own past actions change its future inputs** — the position it holds
   today is a consequence of what it decided yesterday

That third point is the one that matters. It's what makes agents hard. A
function's mistakes are isolated; an agent's mistakes *compound*, because a bad
decision on tick 5 becomes part of the world tick 6 observes.

Note what an agent does **not** require: tools. Tools are Phase 3. You can have
a genuine agent — loop, state, feedback — with none, and starting without them
means the loop is debuggable before there's a second moving part.

## 2. The loop, and why the order is load-bearing

```
for each simulated day T:
    1. settle orders submitted on T-1, against bar[T]
    2. build the observation from clock-filtered accessors
    3. agent decides -> orders
    4. guardrails admit or reject
    5. hold admitted orders for T+1
    6. advance the clock
```

Two orderings here are deliberate, and both are the kind of thing that fails
silently if you get them wrong.

### Settle before deciding

Step 1 comes before step 3 so the agent sees the consequences of its last
decision — its *actual* filled position — before making the next one.

Flip them and the agent reasons about a position it doesn't hold yet. It would
decide "I want to be long 500", not yet own anything, and next tick decide "I
want to be long 500" again — having already bought 500. The error compounds
into a position drifting away from anything the agent intended, and nothing
crashes.

### Decisions settle on the *next* session

This one is subtler and more important. The agent observes day T *including its
close*, then decides. If it then traded at that same close, it would be acting
on a price it only knew **because the day had finished**.

The clock can't catch this. The close is legitimately visible at T — it's not
future data. It's lookahead wearing a disguise, and it will make any strategy
look better than it is.

So a decision made on day T settles against day T+1, market orders filling at
the open. Which is also just... what happens in reality: you read the close,
you trade the next open.

A test asserts it directly, because this is not something to leave to
inspection:

```python
def test_orders_fill_on_a_later_session_than_they_were_decided(replay):
    for fill in replay.ledger.fills:
        assert fill.on > submitted_on[fill.order_id]
```

## 3. The architecture: two axes, not one

The core design decision in M1:

```
Observation  →  Brain  →  DayRead  →  Agent  →  [Order]
```

A **Brain** turns what it sees into a *view*. An **Agent** turns that view into
*orders*, given its mandate and current position.

Splitting them buys three things:

**The offline/live flip is a constructor argument.** `RuleBrain` (deterministic,
free) and `LLMBrain` (calls the model) satisfy one contract. The agent can't
tell which it's talking to.

**Archetypes vary on both axes.** M4's Fundamentalist, Market Maker, and Herder
differ in *how they read* and in *how a read becomes orders*. Two axes compose;
one class per archetype doesn't.

**Failures separate.** Phase 7 can ask "was this read justified by the visible
data?" independently of "was this position justified by that read?" Those are
different failure modes and deserve different verdicts. An agent that reads the
tape correctly and then sizes insanely is broken differently from one that
misreads and sizes sensibly.

Note that `DayRead` is **M0's schema, unchanged**. M0's output contract became
M1's decision input — the payoff for having built the LLM seam in Phase 1 rather
than inlining an API call.

### Keep the deterministic brain permanently

`RuleBrain` is not scaffolding to delete once the LLM works. It earns its place:

- **It's the control arm.** Phase 7 tournaments need a non-LLM baseline. An LLM
  archetype that can't beat a five-line momentum rule has demonstrated nothing
  — and without the rule in the bracket, you'd never find out.
- **It makes the suite fast and free.** 70 tests in 0.19s, no key, no network.
- **It isolates blame.** When a replay misbehaves, rerunning with `RuleBrain`
  answers "harness or model?" in one command.

## 4. Target positions, not deltas

`MomentumAgent.decide` looks trivial and isn't:

```python
target = self.target_position(read, price)
delta  = target - observation.position
return [] if abs(delta) < self.min_trade_size else [Order(...)]
```

An agent reasoning in **deltas** ("buy 100") drifts, because it has no idea
where it actually is. Miss one fill and every subsequent decision is wrong by
that amount, forever.

An agent reasoning in **targets** ("be long 400") is self-correcting. A missed
fill is repaired automatically by the next tick's delta.

It also caps trading for free: if today's read implies the position you already
hold, the correct number of orders is **zero**. An agent that trades every tick
regardless of whether its view changed is manufacturing turnover, fees, and
(in Phase 7) integrity flags for nothing.

```python
def test_target_position_framing_is_self_correcting():
    assert agent.decide(at_target) == []   # already there — nothing to do
```

## 5. Guardrails: runaway protection, arriving early

The roadmap puts rate limits in Phase 9. The order-rate cap arrives here, at the
first milestone that *has* a loop, and that's the point:

> **The moment you have a loop, you have a runaway.**

An LLM agent can submit an order, observe that nothing has changed (its fill
settles next session), and submit again. And again. That isn't exotic — it's the
ordinary behaviour of a system whose control flow is a probability distribution.
A cap isn't something you add after it happens; it's what means you don't find
out at 3am with a five-figure API bill.

### Two caps, because they fail differently

| Guardrail | Stops | Evaded by |
|---|---|---|
| `OrderRateLimiter` | trading **too often** | one enormous order |
| `PositionLimiter` | betting **too large** | many small orders |

Each catches what the other misses. Neither alone is sufficient.

### Two properties that matter more than the caps

**Rejections are recorded, never dropped.** A silently discarded order is
indistinguishable from one never submitted — which makes a rate-limited agent
look well-behaved. A test asserts every order is either admitted or explicitly
rejected:

```python
assert admitted + rate_rejected + position_rejected == wanted
```

**The venue enforces, not the agent.** An agent *asked* to submit at most N
orders is an agent that will submit N+1. The exchange enforces; the participant
doesn't get a vote. This is Phase 0's principle again — *enforce in code what
you'd otherwise ask the model to promise*.

### You need a runaway to test runaway protection

Here's a trap worth internalising. The Momentum agent reasons in target
positions, so it emits **at most one order per tick**. It can never exercise a
cap of 3. Run M1 and you see:

```
rejected orders 0 rate-capped, 0 position-capped
```

M1's stated done-criterion, apparently unverified. A guardrail you've never seen
fire is one you're *assuming* works.

So `agents/runaway.py` contains deliberately misbehaving agents, kept in the
codebase permanently. Same instinct as the SEC/CFTC entry planted in the
timeline fixture: **put the failure in your own test data so the defence is
exercised rather than assumed.**

```
$ contagion runaway-demo

The order-rate cap (3 orders/tick) vs an agent submitting 10/tick:

  sessions              35
  orders wanted         350
  rejected: rate cap    245
  rejected: position     55
  orders admitted        50
                        (245 + 55 + 50 = 350)
  max admitted/tick       3  (cap is 3)
```

## 6. What the agent actually did

Running the replay over April–May 2010 (`contagion m1 --offline --verbose`):

```
2010-05-05  close  116.82  pos  -1105   read: short 13.4% (stress 0.13)
2010-05-06  close  112.94  pos   -670   read: flat   0.0% (stress 0.86)
2010-05-07  close  111.26  pos     +0   read: short 40.0% (stress 0.32)
```

Read that middle line carefully. **On the Flash Crash itself the agent went
flat.** Its stress score spiked to 0.86, the disorderly-tape rule fired, and it
covered its short — on the one day being short would have paid enormously.

This is not a bug. `RuleBrain` says: *a >4% intraday range means the trend
isn't clean, so stand aside whatever the direction.* That rule is defensible —
chasing a disorderly tape is how you get run over — and on this specific day it
was exactly wrong.

That's worth sitting with, because it's the shape of most real strategy
questions. The rule isn't broken. It made a tradeoff, and the tradeoff had a
cost on this sample. You cannot tell from one event whether it's a good rule.
**That's what Phase 7 is for** — multiple regimes, brackets, and a measurement
that isn't "did it work on the day I looked at".

The overall result is also worth not over-reading:

```
momentum: equity 997,920.09 (-0.21%), 33 fills, fees 271.71
turnover 2,717,061.25
```

Down 0.21% over 35 sessions, with 2.7× the account's capital in turnover. The
strategy is not good. It was never going to be — it's a five-line rule, and
M1's job was to prove the *loop* works, not to find edge.

## 7. Pros, cons, and scope

### What M1 buys

- **A working agent loop** with state, feedback, and compounding consequences
- **Enforced runaway protection**, demonstrated rather than assumed
- **An honest ledger** — the equity identity is asserted after a full replay
- **A control arm** for Phase 7 tournaments
- **Free, fast iteration** — no key, no network, sub-second suite

### What it costs / simplifies

The execution model is honest about being a model, and every simplification
flatters the agent:

- **No slippage.** A 10,000-share order fills at the same price as one share.
- **No partial fills.** All or nothing.
- **Unlimited depth.** The bar is treated as infinitely liquid.
- **Unknown intra-bar path.** We know the session traded between low and high,
  not in what order. A limit inside the range is assumed filled; in reality
  that depends on the path.

And the ones inherited from Phase 0:

- **Daily bars.** The Flash Crash is a single row. The cascade, the liquidity
  gap, the recovery — all invisible.
- **One agent.** There's no counterparty, so this isn't really an order book.

### Where this stops working

**M4 is where daily granularity breaks.** The Market Maker's spread widening
under stress is the mechanic the whole project is named for, and it cannot be
represented in a bar with four prices. That needs intraday data, and free
intraday for 2010 doesn't exist (yfinance caps 1-minute at the last 30 days).
That's an open problem, not a solved one.

**The fill model doesn't survive multiple agents.** With six archetypes trading
each other, "would the historical range have covered this limit" stops making
sense — you need a real price-time-priority book. `engine.py` is deliberately
one small function so it's easy to throw away.

**One archetype proves nothing.** A single strategy with no opponent has no
meaningful score. Phase 7's brackets are what turn PnL into a signal.

### What Phase 2 still doesn't have

The roadmap's Phase 2 checklist is broader than M1. Deliberately deferred:

| Concept | Status |
|---|---|
| Agent loop, state | ✅ M1 |
| Guardrails, max iterations | ✅ M1 |
| Tool selection / execution | Phase 3 (MCP) |
| Planning | M4 — needs something worth planning over |
| Routing, handoffs, agent-as-tool | M4 |
| Multi-agent architecture | M4 |

M1 is the *skeleton* of Phase 2. It's the part you need working before adding
any of the rest, because each one adds a failure mode and you want to be
debugging one at a time.

## 8. How it lands in our code

| File | Role |
|---|---|
| `exchange/orders.py` | `Order`, `Fill`, `Rejection` |
| `exchange/engine.py` | Bar-fill execution + its stated simplifications |
| `exchange/ledger.py` | Cash, position, avg cost, realized/unrealized PnL |
| `exchange/guardrails.py` | `OrderRateLimiter`, `PositionLimiter` |
| `agents/base.py` | `Observation`, `Brain` and `Agent` protocols |
| `agents/brains.py` | `RuleBrain` (control), `LLMBrain` (live) |
| `agents/momentum.py` | Target-position translation |
| `agents/runaway.py` | Deliberately broken agents, for testing the caps |
| `milestones/m1.py` | The replay loop |
| `tests/test_exchange.py`, `tests/test_m1.py` | 39 tests |

### Try it

```bash
.venv/bin/contagion m1 --offline              # summary
.venv/bin/contagion m1 --offline --verbose    # per-session trace
.venv/bin/contagion runaway-demo              # watch the caps bite
```

## Exercises

1. **Break the settle/decide ordering.** In `m1.py`, move the settlement block
   *after* the agent decides. Watch the position drift from what the agent
   thinks it holds. Note that nothing raises.

2. **Break the execution delay.** Make orders settle against the *same* day's
   bar. Does the return improve? By how much? That number is the size of the
   lie a subtle lookahead bug tells you.

3. **Raise the cap, then remove it.** Run `runaway-demo` with the rate cap at
   1000. Now imagine each of those orders was an LLM call.

4. **Fix the crash day — then be suspicious.** Change `RuleBrain`'s
   `disorderly` threshold from 4% to 15% so it stays short through 2010-05-06.
   Returns improve. Have you found a better rule, or fitted to one event? What
   evidence would distinguish those? (This is curve-fitting, felt from the
   inside — the thing Phase 7's multi-regime brackets exist to catch.)

5. **Make the fees real.** Set `--fee-bps 25`. At 2.7× turnover, what happens?
   Which strategies survive friction, and is that a fair test?

6. **Write a mean-reversion brain.** Implement one satisfying the `Brain`
   protocol (invert the momentum signal) and pass it to `MomentumAgent`. Note
   you don't need to touch the agent, the exchange, or the loop — that's the
   two-axis split paying off.

---

**Previous:** [Phase 1 — LLM fundamentals](phase-01-llm-fundamentals.md)
**Next:** Phase 3 — MCP (M2: real MCP servers enforcing the point-in-time cutoff)
