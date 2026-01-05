"""Execution budgets — the thing that turns a loop into a bounded loop."""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceeded(RuntimeError):
    def __init__(self, dimension: str):
        super().__init__(f"budget exhausted: {dimension}")
        self.dimension = dimension


@dataclass
class Budget:
    """Four independent ceilings.

    One limit is not enough. Capping steps alone still allows three calls to an
    expensive tool; capping cost alone allows a hundred cheap calls that never
    converge. Each dimension fails for a different reason and each is reported
    separately, so "why did this abstain?" has an answer.
    """

    max_steps: int = 6
    max_tool_calls: int = 5
    max_cost_units: float = 4.0
    max_latency_ms: int = 1_500

    steps: int = 0
    tool_calls: int = 0
    cost_units: float = 0.0
    latency_ms: int = 0
    exhausted: str | None = field(default=None)

    def remaining(self) -> dict[str, float]:
        return {
            "steps": self.max_steps - self.steps,
            "tool_calls": self.max_tool_calls - self.tool_calls,
            "cost_units": round(self.max_cost_units - self.cost_units, 4),
            "latency_ms": self.max_latency_ms - self.latency_ms,
        }

    def can_step(self) -> bool:
        return self.steps < self.max_steps

    def can_call(self, cost: float, latency: int) -> bool:
        return (
            self.tool_calls < self.max_tool_calls
            and self.cost_units + cost <= self.max_cost_units
            and self.latency_ms + latency <= self.max_latency_ms
        )

    def charge(self, cost: float, latency: int) -> None:
        """Charge before running, so an over-budget call is never made."""
        if self.tool_calls >= self.max_tool_calls:
            self.exhausted = "tool_calls"
            raise BudgetExceeded("tool_calls")
        if self.cost_units + cost > self.max_cost_units:
            self.exhausted = "cost_units"
            raise BudgetExceeded("cost_units")
        if self.latency_ms + latency > self.max_latency_ms:
            self.exhausted = "latency_ms"
            raise BudgetExceeded("latency_ms")
        self.tool_calls += 1
        self.cost_units = round(self.cost_units + cost, 4)
        self.latency_ms += latency

    def step(self) -> None:
        if not self.can_step():
            self.exhausted = "steps"
            raise BudgetExceeded("steps")
        self.steps += 1

    def as_dict(self) -> dict[str, object]:
        return {
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "cost_units": self.cost_units,
            "latency_ms": self.latency_ms,
            "exhausted": self.exhausted,
        }
