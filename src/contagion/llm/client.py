"""The one place that talks to the Anthropic API.

Everything the rest of the codebase needs from an LLM goes through `LLMClient`,
for three reasons that all pay off in later phases:

  - Phase 6 (caching) needs a single chokepoint to add a cache in front of.
  - Phase 8 (observability) needs one place to record latency, tokens, and cost.
  - Phase 9 (reliability) needs one place to put timeouts, retries, and budgets.

Bolting those onto scattered `anthropic.Anthropic()` calls later is miserable,
so the seam exists from day one — `LastCall` already records the usage that the
Phase 8 dashboards will read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel

from contagion.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class MissingCredentialsError(RuntimeError):
    """Raised when a live call is attempted with no usable Anthropic credential."""


@dataclass
class CallRecord:
    """What one API call cost and how long it took.

    Phase 8 turns a list of these into traces. For now it is what makes the
    price of a run visible instead of a surprise at the end of the month.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    latency_ms: float
    stop_reason: str | None

    def describe(self) -> str:
        return (
            f"{self.model}: {self.input_tokens} in / {self.output_tokens} out"
            f" (+{self.cache_read_tokens} cached), {self.latency_ms:.0f}ms,"
            f" stop={self.stop_reason}"
        )


@dataclass
class LLMClient:
    """A thin, instrumented wrapper over the Anthropic Messages API."""

    settings: Settings = field(default_factory=get_settings)
    calls: list[CallRecord] = field(default_factory=list)
    _client: object | None = field(default=None, repr=False)

    def _anthropic(self):
        """Build the SDK client on first use.

        Constructed lazily so that importing this module — which the offline
        path does — never requires a credential.
        """
        if self._client is None:
            import anthropic

            try:
                # Zero-arg construction is deliberate: it resolves
                # ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth
                # login` profile, in the SDK's own precedence order.
                self._client = anthropic.Anthropic()
            except Exception as exc:  # pragma: no cover - depends on env
                raise MissingCredentialsError(
                    "could not construct an Anthropic client. Set ANTHROPIC_API_KEY "
                    "in .env, or run `ant auth login`. To explore without a key, "
                    "use the --offline flag."
                ) from exc
        return self._client

    def parse(
        self,
        *,
        schema: type[T],
        system: str,
        user: str,
        effort: str | None = None,
    ) -> T:
        """Make one structured call and return a validated instance of `schema`.

        Uses `messages.parse`, which constrains generation to the schema *and*
        validates the result — so a malformed object is an exception here rather
        than a confusing failure three layers downstream.
        """
        client = self._anthropic()
        started = time.perf_counter()

        response = client.messages.parse(
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            output_config={"effort": effort or self.settings.effort},
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )

        elapsed_ms = (time.perf_counter() - started) * 1000
        usage = response.usage
        self.calls.append(
            CallRecord(
                model=response.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                latency_ms=elapsed_ms,
                stop_reason=response.stop_reason,
            )
        )

        # Safety classifiers can decline a request: HTTP 200, empty content,
        # stop_reason "refusal". Reading .parsed_output first would give a
        # confusing None, so check the stop reason before touching content.
        if response.stop_reason == "refusal":
            detail = getattr(response, "stop_details", None)
            category = getattr(detail, "category", None) if detail else None
            raise RuntimeError(
                f"the model declined this request (category={category!r}). "
                "Nothing in this project should trip that — worth inspecting the prompt."
            )

        if response.parsed_output is None:
            raise RuntimeError(
                f"structured output failed to parse (stop_reason={response.stop_reason!r}). "
                "If stop_reason is 'max_tokens', raise CONTAGION_MAX_TOKENS — on "
                "claude-opus-5 that budget covers thinking and the answer together."
            )
        return response.parsed_output

    @property
    def total_tokens(self) -> tuple[int, int]:
        """(input, output) tokens across every call this client has made."""
        return (
            sum(c.input_tokens for c in self.calls),
            sum(c.output_tokens for c in self.calls),
        )
