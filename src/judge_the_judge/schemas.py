"""
Core data types shared across the project.

Dataset and judgment types are added in Phase 2, after the real MT-Bench
field names have been inspected.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from switchboard import Usage


class Verdict(StrEnum):
    """A pairwise verdict: which answer won."""

    A = "A"
    B = "B"
    TIE = "TIE"

    def swapped(self) -> "Verdict":
        """
        The same verdict seen from the other answer order.

        When a judge sees the answers reversed (B shown first, A second),
        it says "A" if it preferred the answer in the FIRST slot, which is
        really answer B. ``swapped()`` maps that back to the original
        answer identities, so both orders can be compared directly:

            Verdict.A.swapped()   -> Verdict.B
            Verdict.B.swapped()   -> Verdict.A
            Verdict.TIE.swapped() -> Verdict.TIE
        """

        if self is Verdict.A:
            return Verdict.B
        if self is Verdict.B:
            return Verdict.A
        return Verdict.TIE


class LLMResult(BaseModel):
    """
    One model call as Judge the Judge records it: the answer plus
    everything needed to audit and reproduce it.

    Built from Switchboard's ChatResponse by the Gateway, and stored in
    the response cache as JSON.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # What was asked for
    alias: str
    provider: str
    requested_model: str  # model id from models.yaml
    request_params: dict[str, Any]
    # Repeat number: 0 for a normal call, 1, 2, ... for deliberate repeats
    # of the same prompt (each one is a separate, fresh call)
    sample: int = Field(ge=0)

    # What came back
    text: str
    model_used: str  # model id the provider reported
    usage: Usage  # input, output and reasoning tokens (Switchboard's type)
    cost_usd: float | None = Field(default=None, ge=0)
    latency_ms: int = Field(ge=0)
    attempts: int = Field(ge=1)

    # Cache bookkeeping
    cache_key: str
    cache_hit: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
