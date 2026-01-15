"""Agent metrics: trajectory, termination, and the marginal value of agency."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from .baseline import simple_rag
from .controller import AgenticRAG


@dataclass(frozen=True)
class Task:
    question: str
    scopes: frozenset[str]
    expected_status: str
    expected_tools: tuple[str, ...] = ()
    must_contain: str = ""


def tool_selection_accuracy(actual: list[str], expected: tuple[str, ...]) -> float:
    """Did the agent reach for the right tools, regardless of order?"""
    if not expected:
        return 1.0 if not actual else 0.0
    return len(set(actual) & set(expected)) / len(set(expected))


def trajectory_valid(actual: list[str], expected: tuple[str, ...]) -> bool:
    """Order matters when one tool's output feeds the next.

    A correct final answer reached by an unsafe or accidental path is still a
    finding, which is why trajectory is scored separately from the answer.
    """
    if not expected:
        return not actual
    position = 0
    for tool in actual:
        if position < len(expected) and tool == expected[position]:
            position += 1
    return position == len(expected)


def evaluate(tasks: list[Task], agent: AgenticRAG | None = None) -> dict[str, object]:
    agent = agent or AgenticRAG()
    rows = []
    for task in tasks:
        run = agent.run(task.question, task.scopes)
        baseline = simple_rag(task.question, task.scopes)
        agent_ok = run.terminal_status == task.expected_status and (
            not task.must_contain or task.must_contain.lower() in run.answer.lower()
        )
        baseline_ok = baseline.answered and (
            not task.must_contain or task.must_contain.lower() in baseline.answer.lower()
        ) and task.expected_status == "answered"
        rows.append({
            "question": task.question,
            "status": run.terminal_status,
            "expected": task.expected_status,
            "agent_ok": agent_ok,
            "baseline_ok": baseline_ok,
            "tool_accuracy": tool_selection_accuracy(run.trajectory, task.expected_tools),
            "trajectory_ok": trajectory_valid(run.trajectory, task.expected_tools),
            "agent_cost": run.budget.cost_units,
            "baseline_cost": baseline.cost_units,
            "trajectory": run.trajectory,
        })

    agent_score = mean(r["agent_ok"] for r in rows)
    baseline_score = mean(r["baseline_ok"] for r in rows)
    return {
        "tasks": len(rows),
        "agent_success": round(agent_score, 4),
        "baseline_success": round(baseline_score, 4),
        "marginal_value_of_agency": round(agent_score - baseline_score, 4),
        "cost_multiple": round(
            mean(r["agent_cost"] for r in rows) / mean(r["baseline_cost"] for r in rows), 2
        ),
        "tool_selection_accuracy": round(mean(r["tool_accuracy"] for r in rows), 4),
        "trajectory_accuracy": round(mean(r["trajectory_ok"] for r in rows), 4),
        "termination_accuracy": round(mean(r["status"] == r["expected"] for r in rows), 4),
        "rows": rows,
    }


BENCHMARK = [
    Task("How often should filter E-217 be replaced?", frozenset({"public"}),
         "answered", ("vector_search",), must_contain="six months"),
    Task("Which part supersedes E-217?", frozenset({"public"}),
         "answered", ("graph_query",), must_contain="e219"),
    Task("What firmware is on asset C7-114 and how often is its filter replaced?",
         frozenset({"support"}), "answered", ("sql_lookup", "vector_search"), must_contain="4.2"),
    Task("What do technicians inspect on this compressor?", frozenset({"support"}),
         "needs_clarification", ("clarify",)),
    # Expected trajectory is empty on purpose: the tool refuses the unscoped
    # caller, so nothing executes. Counting a refused call as "the agent used
    # sql_lookup" would credit it with work it never did.
    Task("What firmware is on asset C7-114?", frozenset({"public"}), "escalated", ()),
]
