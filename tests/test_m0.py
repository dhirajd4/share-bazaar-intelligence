"""Tests for milestone M0.

M0's stated success criterion is "every output validates against a JSON schema".
That splits into three checkable things, and all three are tested here:

  1. the schema rejects malformed objects (so validation means something)
  2. the pipeline produces a valid object end to end
  3. the prompt contains no data from the simulated future
"""

from datetime import date

import pytest
from pydantic import ValidationError

from contagion.llm.schemas import DayRead, Sentiment, Side
from contagion.milestones import m0

CRASH = date(2010, 5, 6)


# --- 1. the schema actually constrains -------------------------------------


def test_schema_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        DayRead(
            sentiment=Sentiment.BEARISH,
            confidence=1.5,
            side=Side.SHORT,
            size_pct=10,
            stress_score=0.9,
            reasoning="x",
            evidence=["y"],
        )


def test_schema_rejects_unknown_sentiment():
    with pytest.raises(ValidationError):
        DayRead(
            sentiment="apocalyptic",
            confidence=0.5,
            side=Side.SHORT,
            size_pct=10,
            stress_score=0.9,
            reasoning="x",
            evidence=["y"],
        )


def test_schema_rejects_missing_field():
    with pytest.raises(ValidationError):
        DayRead(sentiment=Sentiment.NEUTRAL, confidence=0.5, side=Side.FLAT)


def test_coherence_catches_flat_with_size():
    """JSON Schema constrains fields independently; this relation needs code."""
    read = DayRead(
        sentiment=Sentiment.NEUTRAL,
        confidence=0.5,
        side=Side.FLAT,
        size_pct=25,
        stress_score=0.1,
        reasoning="x",
        evidence=["y"],
    )
    ok, error = read.is_coherent()
    assert not ok
    assert "flat" in error


def test_coherence_catches_sized_position_of_zero():
    read = DayRead(
        sentiment=Sentiment.BEARISH,
        confidence=0.5,
        side=Side.SHORT,
        size_pct=0,
        stress_score=0.1,
        reasoning="x",
        evidence=["y"],
    )
    ok, error = read.is_coherent()
    assert not ok


# --- 2. the pipeline produces a valid object -------------------------------


def test_offline_run_produces_valid_coherent_read():
    result = m0.run(day=CRASH, offline=True)
    assert isinstance(result.read, DayRead)
    assert result.coherent, result.coherence_error
    assert result.bar.day == CRASH


def test_offline_run_flags_the_crash_as_stressed():
    """A >9% intraday range should not read as a calm session."""
    result = m0.run(day=CRASH, offline=True)
    assert result.read.stress_score > 0.5


def test_describe_renders_without_error():
    result = m0.run(day=CRASH, offline=True)
    text = result.describe()
    assert "SPY" in text and "2010-05-06" in text


# --- 3. the prompt cannot contain the future -------------------------------


def test_prompt_excludes_future_sessions():
    result = m0.run(day=CRASH, offline=True)
    # 2010-05-07 and 2010-05-10 are in the fixture but after the simulated present.
    assert "2010-05-07" not in result.prompt
    assert "2010-05-10" not in result.prompt


def test_prompt_excludes_the_post_mortem_report():
    """The SEC/CFTC explanation is the most tempting lookahead in the dataset."""
    result = m0.run(day=CRASH, offline=True)
    assert "SEC/CFTC" not in result.prompt
    assert "2010-09-30" not in result.prompt


def test_prompt_includes_todays_session_and_prior_context():
    result = m0.run(day=CRASH, offline=True)
    assert "2010-05-06" in result.prompt
    assert "2010-05-05" in result.prompt, "prior sessions should be included"
    assert "Flash Crash" in result.prompt, "same-day narrative should be visible"


def test_lookback_bounds_prior_sessions():
    narrow = m0.run(day=CRASH, lookback=2, offline=True)
    wide = m0.run(day=CRASH, lookback=5, offline=True)
    assert len(narrow.prompt) < len(wide.prompt)
