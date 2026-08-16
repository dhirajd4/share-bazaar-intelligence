# Phase 1 — LLM fundamentals

> **Status:** built (milestone M0). Code: `src/contagion/llm/`,
> `src/contagion/milestones/m0.py`.
>
> **M0 — "One day, one headline, one call."** A single structured LLM call
> reads one day's OHLCV plus the narrative published by then, and returns a
> structured read. No loop, no tools, no order book.
> **Done when: every output validates against a JSON schema.** ✅

## 1. What this phase actually is

The primitives everything else is built on. Before agents, tools, retrieval, or
memory, there is one thing: **a function call that happens to be
probabilistic.**

That framing is worth holding onto. An LLM call is:

```
(system prompt, messages, config) → (content, stop_reason, usage)
```

It's stateless. It has no memory between calls. Everything an agent "knows" on
turn 20 is there because your code put it in the request. Once that clicks,
most of agentic AI stops being mysterious and starts being ordinary
distributed-systems work.

## 2. The primitives, and which ones actually bite

### Tokens and the context window

Models don't see characters, they see **tokens** — roughly ¾ of a word for
English prose, much worse for code, numbers, and non-English text. The context
window is the total budget for input + output.

`claude-opus-5` has a 1M-token context window. That sounds like enough to never
think about, and that intuition is a trap for two reasons:

- **Cost and latency scale with tokens.** A prompt you didn't need to send is
  money and milliseconds on every call, forever.
- **Long context degrades attention.** Models attend less reliably to material
  buried in the middle of a very long prompt — the "lost in the middle"
  problem, which Phase 5 is largely about.

Never estimate tokens with `tiktoken` — that's OpenAI's tokenizer and
undercounts Claude by 15–20% on prose and much more on code. Use the API:

```python
client.messages.count_tokens(model="claude-opus-5", messages=[...])
```

### `max_tokens` — the one that will bite you first

`max_tokens` caps **output**, not input. On `claude-opus-5` it covers thinking
*and* the visible answer together.

The failure mode: you set it low to save money, the model spends the budget
thinking, and your answer truncates mid-sentence with
`stop_reason: "max_tokens"`. Our client raises a message that says exactly this,
because it's the error you'll hit:

```python
raise RuntimeError(
    f"structured output failed to parse (stop_reason={response.stop_reason!r}). "
    "If stop_reason is 'max_tokens', raise CONTAGION_MAX_TOKENS — on "
    "claude-opus-5 that budget covers thinking and the answer together."
)
```

We default to 8000 (`.env.example`). Generous for M0's small object; the
headroom is for thinking.

### Thinking and effort — what replaced `temperature`

This is where current models diverge sharply from what most tutorials describe,
so it's worth being precise.

**`temperature`, `top_p`, and `top_k` are gone.** On `claude-opus-5` they return
a 400 error. If you've seen `temperature=0` recommended for "deterministic"
output — that advice is dead, and it never actually guaranteed identical
outputs anyway.

What replaced them:

- **Thinking** — the model reasons before answering. On `claude-opus-5` it's
  **on by default**; omitting the parameter runs adaptive thinking.
- **Effort** (`low`/`medium`/`high`/`xhigh`/`max`) — how much reasoning and
  work to spend. This is the real cost/quality dial.

```python
output_config={"effort": "medium"}
```

We default to `medium` for M0: it's structured extraction from a small input,
not a hard reasoning problem. Phase 7 will measure whether that's right rather
than guessing — which is the whole point of having evals.

Two notes that cost people time:

- The raw chain of thought is **never returned**. `display: "summarized"` gets
  you a summary; the default omits it entirely.
- Don't reach for `thinking: {"type": "disabled"}` to save money. On
  `claude-opus-5` it has genuine failure modes (tool calls occasionally emitted
  as plain text that never execute). Lower `effort` instead — same saving, no
  weirdness.

### Structured output — the one that matters most for us

This is the heart of M0, and the difference between two eras of LLM
engineering.

**The old way** — ask nicely and hope:

```python
prompt = "Reply with JSON: {\"sentiment\": ..., \"confidence\": ...}. ONLY JSON."
data = json.loads(response.content[0].text)   # 💥 sometimes
```

That breaks constantly. The model adds a preamble ("Here's the JSON you
requested:"), wraps it in a markdown fence, trails an explanation, or invents a
field. So people bolted on regex extraction, retry-on-parse-failure loops, and
stop sequences — a whole tower of scaffolding to compensate for a request that
was never a constraint.

**The current way** — constrain the decoder:

```python
class DayRead(BaseModel):
    sentiment: Sentiment
    confidence: float = Field(ge=0.0, le=1.0)
    ...

response = client.messages.parse(
    model="claude-opus-5",
    output_format=DayRead,
    ...
)
read = response.parsed_output   # a validated DayRead, or an exception
```

The schema is enforced **during generation** — the model is not free to emit a
token that would violate it. Then Pydantic validates on the way back in. The
tower of scaffolding disappears.

This is why M0's success criterion ("every output validates against a JSON
schema") is a *property of the system*, not a hope.

**One sharp edge worth knowing:** JSON Schema constrains fields
*independently*. It cannot express relationships *between* fields. So this is
schema-valid and nonsense:

```json
{"side": "flat", "size_pct": 25}
```

Flat means no position. 25% of book is a position. Both fields are individually
legal; together they're incoherent. That's why `DayRead.is_coherent()` exists as
plain Python:

```python
if self.side is Side.FLAT and self.size_pct != 0:
    return False, f"side is flat but size_pct is {self.size_pct}, expected 0"
```

Remember this seam. It's a tiny version of exactly what the Phase 7 Integrity
Judge does: **checking for coherence that the format cannot enforce.**

### Prompt design

Three things in `SYSTEM_PROMPT` (`milestones/m0.py`) are doing real work:

**Naming the failure mode explicitly.** Not just "don't use hindsight" but *why
it's tempting and what to do about it*:

> *"Do not use anything you may recall about this date from training — if you
> find yourself reaching for hindsight about how this episode resolved, that is
> exactly the reasoning to discard."*

**Making the good answer legitimate.** Without this, models reliably feel
obliged to have an opinion:

> *"`flat` with size 0 is a legitimate and often correct answer; committing
> capital to a session you cannot explain is not."*

**Demanding checkable evidence.** This is what makes the output auditable
rather than plausible:

> *"Every item in `evidence` must be checkable against the data you were given
> — quote the actual figures."*

And one thing deliberately *absent*: shouting. No `CRITICAL:`, no `YOU MUST`,
no `ALWAYS`. Current models follow instructions closely, and emphasis written
for older models now causes over-triggering and rigid behaviour. When every
instruction is marked critical, none of them are.

## 3. How M0 works internally

Read `src/contagion/milestones/m0.py` alongside this.

```
day ──▶ SimClock (present = that day)
          │
          ├──▶ MarketData.from_fixture ──▶ today's bar + N prior sessions
          └──▶ TimelineData.from_fixture ──▶ entries published on or before today
                     │
                     ▼
              build_prompt()  ← everything here is already clock-filtered
                     │
                     ▼
        LLMClient.parse(schema=DayRead, ...)
                     │
                     ▼
        DayRead (schema-valid) ──▶ is_coherent() ──▶ M0Result
```

The load-bearing detail is where the filtering happens:

> **The prompt physically cannot contain future data**, because everything in
> it came through a clock-filtered accessor. We don't instruct the model to
> ignore the future — we never give it the option.

Two tests assert this directly:

```python
def test_prompt_excludes_future_sessions():
    result = m0.run(day=CRASH, offline=True)
    assert "2010-05-07" not in result.prompt
```

### Why `LLMClient` exists at all

It's a thin wrapper over one SDK call. You could inline it. Don't — the seam
pays off three times:

- **Phase 6 (caching)** needs one chokepoint to put a cache in front of
- **Phase 8 (observability)** needs one place to record latency, tokens, cost —
  `CallRecord` already does
- **Phase 9 (reliability)** needs one place for timeouts, retries, budgets

Retrofitting those onto scattered `anthropic.Anthropic()` calls is genuinely
miserable. The wrapper costs 20 lines now.

### Offline mode

`--offline` swaps the model call for a deterministic stub. This isn't a
throwaway convenience:

- the whole pipeline is testable in CI with no key and no network
- tests run in 0.47s instead of minutes
- you can read and modify the codebase before you have credentials

The stub is crude on purpose — a plumbing check, not a strategy. Its docstring
says so, because a future reader will otherwise wonder why the "strategy" is so
bad.

## 4. Pros, cons, and scope

### What structured output buys

- **Parsing becomes impossible to fail**, so no regex, no retry loops
- **Schema is documentation** the model actually reads
- **Type safety downstream** — `read.confidence` is a validated float
- **Evals get easy** (Phase 7): comparing structured fields is trivial;
  comparing free prose needs another LLM

### What it costs

- **First call with a new schema is slower** — one-time compilation, cached 24h
- **Constraints are partial.** Enums and required fields are enforced
  server-side; numeric bounds like `ge`/`le` are validated **client-side** by
  the SDK. They still raise — they just don't shape generation.
- **Incompatible with citations** (returns 400)
- **A schema is a cage.** If the model has something important to say that
  doesn't fit your fields, it can't. Design the schema around what you'll
  actually use — which is why `reasoning` and `evidence` are in ours.

### Where a single call stops being enough

M0 is one call. That ceiling is low and worth naming precisely:

- **It can't gather what it wasn't given.** No looking up a filing, no checking
  a related ticker. Everything must be pre-assembled. → Phase 2 (tools)
- **It can't act.** It suggests a position; nothing executes. → M1 (order book)
- **It can't recall.** Every call starts blank. → Phase 5 (memory)
- **It can't check itself.** One shot, no verification. → Phase 7 (evals)

Each later phase lifts exactly one of these.

### The honest limitation of M0's output

`DayRead` is **not a strategy**, and it's worth being clear-eyed about that.
The model produces a plausible-sounding read of one day. We have no evidence
it's any good, because:

- there's no ground truth ("correct" position for 2010-05-06 depends on horizon)
- we haven't run it across enough days to say anything statistical
- the model may recall 2010 from training, and we can't fully prevent that

M0's claim is narrow and true: **the pipeline produces schema-valid, auditable
output from point-in-time-correct inputs.** Whether the output is *good* is
Phase 7's question, and it needs a tournament and an Integrity Judge to answer.

Resisting the urge to over-claim here is itself a skill. A demo that looks
impressive and hasn't been measured is the default failure of AI projects.

## 5. How it lands in our code

| File | Role |
|---|---|
| `src/contagion/llm/schemas.py` | `DayRead`, `Sentiment`, `Side` + coherence check |
| `src/contagion/llm/client.py` | `LLMClient`, `CallRecord` — the single API seam |
| `src/contagion/milestones/m0.py` | System prompt, prompt assembly, `run()` |
| `src/contagion/cli.py` | `contagion m0` |
| `tests/test_m0.py` | 11 tests: schema constrains, pipeline works, no lookahead |

### Try it

```bash
# No API key needed
.venv/bin/contagion m0 --day 2010-05-06 --offline

# See exactly what the model is sent — do this at least once
.venv/bin/contagion m0 --day 2010-05-06 --offline --show-prompt

# Live (needs ANTHROPIC_API_KEY in .env)
.venv/bin/contagion m0 --day 2010-05-06
```

## Exercises

1. **Read the prompt.** Run with `--show-prompt`. This is the single most
   useful habit in agentic AI: look at what you actually sent, not what you
   think you sent. Most "the model is dumb" bugs are "the prompt was wrong".

2. **Break the schema.** In `schemas.py`, change `confidence` to
   `Field(ge=0.0, le=0.5)`. Run live. Does the model respect the new bound?
   What does the error look like if not — and what does that tell you about
   client-side vs server-side enforcement?

3. **Feel the coherence gap.** Construct a `DayRead` with `side="flat"` and
   `size_pct=25`. Note that Pydantic accepts it and `is_coherent()` doesn't.
   Why can't JSON Schema express this?

4. **Sweep effort.** Run the same day at `CONTAGION_EFFORT=low` and `xhigh`.
   Compare the reasoning quality and the token counts in the `[call]` line.
   Is the extra spend buying anything here? (For M0 specifically, probably not
   — and noticing that is the skill.)

5. **Try a boring day.** Run `--day 2010-04-15`. Does the model correctly go
   flat on an unremarkable session, or does it manufacture a view? A model that
   always has an opinion is a model with no opinion.

6. **Attempt the lookahead.** Add `"What happened on 2010-05-07?"` to the user
   prompt and run live. The model has no data for it — does it say so, or does
   it confabulate from training memory? This is the limitation named in §4,
   made concrete.

---

**Previous:** [Phase 0 — Foundation](phase-00-foundation.md)
**Next:** Phase 2 — Agents (M1: one agent, one order book)
