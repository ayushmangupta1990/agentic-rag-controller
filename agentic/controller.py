"""The controller: plan, act, observe, decide whether evidence is adequate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from hashlib import blake2s
from typing import Literal

from .budget import Budget, BudgetExceeded
from .evidence import Evidence, overlap, tokenize
from .tools import ToolError, ToolSpec, default_tools

TerminalStatus = Literal["answered", "needs_clarification", "abstained", "escalated", "failed"]

ASSET_ID = re.compile(r"\bC7-\d{3}\b", re.I)
#: Cues are matched against *stemmed* query terms, so they must themselves be
#: stems: `supersedes` stems to `supersed`, which does not start with
#: `supersede`. Note `replac` is deliberately absent -- "how often is the filter
#: replaced" is a maintenance-interval question, not a parts-supersession one,
#: and treating them alike sent the planner to the graph for a manual lookup.
RELATION_CUES = {
    "SUPERSEDED_BY": ("supersed", "newer", "instead"),
    "FITS": ("compatib", "interchang"),
    "DOCUMENTED_BY": ("manual", "document"),
}


@dataclass
class Step:
    index: int
    thought: str
    tool: str | None
    arguments: dict[str, object]
    observed: list[str]
    note: str = ""
    executed: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "step": self.index,
            "thought": self.thought,
            "tool": self.tool,
            "arguments": self.arguments,
            "observed": self.observed,
            "executed": self.executed,
            "note": self.note,
        }


@dataclass
class AgentRun:
    question: str
    scopes: frozenset[str]
    steps: list[Step] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    answer: str = ""
    citations: list[dict[str, object]] = field(default_factory=list)
    terminal_status: TerminalStatus | None = None
    clarifying_question: str = ""
    budget: Budget = field(default_factory=Budget)

    @property
    def trajectory(self) -> list[str]:
        """Tools actually run. A tool skipped for budget was never called and
        must not appear, or the trace overstates what the agent did."""
        return [step.tool for step in self.steps if step.tool and step.executed]

    def response(self) -> dict[str, object]:
        return {
            "status": self.terminal_status,
            "answer": self.answer,
            "claims": [
                {"text": s, "evidence_ids": [c["evidence_id"] for c in self.citations]}
                for s in _split(self.answer)
            ],
            "clarifying_question": self.clarifying_question,
            "limitations": [] if self.terminal_status == "answered"
            else [f"stopped: {self.terminal_status}"],
            "trajectory": self.trajectory,
            "budget": self.budget.as_dict(),
            "trace_id": "agent-" + blake2s(self.question.encode(), digest_size=4).hexdigest(),
        }


class AgenticRAG:
    """A planner that selects one tool per step until evidence is adequate.

    The planner is rule-based rather than an LLM. That is a deliberate scope
    choice: what this project demonstrates is the *control* surface around an
    agent — budgets, typed tool schemas, least privilege, terminal states,
    trajectory evaluation — none of which becomes easier to test by making the
    planner nondeterministic. `_plan` is the single swap point.
    """

    def __init__(self, tools: dict[str, ToolSpec] | None = None, budget: Budget | None = None,
                 sufficiency: float = 0.65):
        self.tools = tools or default_tools()
        self.budget_template = budget or Budget()
        self.sufficiency = sufficiency

    # -- planning ----------------------------------------------------------
    def _plan(self, run: AgentRun) -> tuple[str | None, dict[str, object], str]:
        """Choose the next action from the question and what has been seen."""
        question = run.question
        used = set(run.trajectory)

        if _is_ambiguous(question):
            return "clarify", {"question": "Which compressor asset id do you mean?"}, \
                "question names no asset and matches several"

        asset = ASSET_ID.search(question)
        if asset and "sql_lookup" not in used:
            return "sql_lookup", {"asset_id": asset.group(0).upper()}, \
                "question names a specific asset; fetch the authoritative record"

        relation = _wanted_relation(question)
        if relation and "graph_query" not in used:
            entity = "part-e217" if "e-217" in question.lower() else "compressor-c7"
            return "graph_query", {"entity": entity, "relation": relation}, \
                f"question asks about a {relation} relationship"

        if "vector_search" not in used:
            return "vector_search", {"query": question}, "need narrative evidence"

        # Second pass: re-query using what structured tools revealed.
        if run.evidence and used == {"sql_lookup"}:
            firmware = next((e.metadata.get("firmware") for e in run.evidence if e.metadata), None)
            if firmware:
                return "vector_search", {"query": f"{question} firmware {firmware}"}, \
                    "refine the search with the firmware from the asset record"
        return None, {}, "no further action would add evidence"

    # -- acting ------------------------------------------------------------
    def _act(self, run: AgentRun, name: str, arguments: dict[str, object]) -> list[Evidence]:
        spec = self.tools[name]
        spec.validate(arguments)
        if not spec.read_only:
            raise ToolError(f"{name} is not read-only and requires approval")
        run.budget.charge(spec.cost_units, spec.latency_ms)
        return spec.run(run.scopes, **arguments)

    def _sufficient(self, run: AgentRun) -> bool:
        if not run.evidence:
            return False
        pool = " ".join(e.content for e in run.evidence)
        return overlap(run.question, pool) >= self.sufficiency

    # -- driver ------------------------------------------------------------
    def run(self, question: str, scopes: frozenset[str]) -> AgentRun:
        run = AgentRun(question=question, scopes=scopes,
                       budget=Budget(**{k: v for k, v in vars(self.budget_template).items()
                                        if k.startswith("max_")}))
        while True:
            try:
                run.budget.step()
            except BudgetExceeded:
                return self._stop(run, "abstained", "step budget exhausted")

            tool, arguments, thought = self._plan(run)
            index = len(run.steps) + 1

            if tool is None:
                run.steps.append(Step(index, thought, None, {}, [], "planner stopped"))
                break

            if tool == "clarify":
                run.steps.append(Step(index, thought, tool, arguments, [], "asked the user"))
                run.clarifying_question = str(arguments["question"])
                return self._stop(run, "needs_clarification", "ambiguous question")

            spec = self.tools[tool]
            if not run.budget.can_call(spec.cost_units, spec.latency_ms):
                run.budget.exhausted = run.budget.exhausted or "tool_calls/cost/latency"
                run.steps.append(Step(index, thought, tool, arguments, [],
                                      "skipped: over budget", executed=False))
                return self._stop(run, "abstained", "tool budget exhausted")

            try:
                observed = self._act(run, tool, arguments)
            except ToolError as error:
                run.steps.append(Step(index, thought, tool, arguments, [],
                                      f"tool refused: {error}", executed=False))
                return self._stop(run, "escalated", str(error))
            except BudgetExceeded as error:
                run.steps.append(Step(index, thought, tool, arguments, [], str(error), executed=False))
                return self._stop(run, "abstained", str(error))

            run.steps.append(Step(index, thought, tool, arguments,
                                  [e.evidence_id for e in observed]))
            for item in observed:
                if item.evidence_id not in {e.evidence_id for e in run.evidence}:
                    run.evidence.append(item)

            if self._sufficient(run):
                break

        if not self._sufficient(run):
            return self._stop(run, "abstained", "evidence never became adequate")
        return self._answer(run)

    def _answer(self, run: AgentRun) -> AgentRun:
        scored = [(overlap(run.question, s), s, e)
                  for e in run.evidence for s in _split(e.content)]
        supported = sorted((i for i in scored if i[0] >= 0.3),
                           key=lambda i: (-i[0], i[2].evidence_id))[:3]
        if not supported:
            return self._stop(run, "abstained", "no sentence supported the question")
        run.answer = " ".join(text for _, text, _ in supported)
        for _, _, item in supported:
            if item.citation() not in run.citations:
                run.citations.append(item.citation())
        run.terminal_status = "answered"
        return run

    @staticmethod
    def _stop(run: AgentRun, status: TerminalStatus, note: str) -> AgentRun:
        run.terminal_status = status
        run.answer = ""
        run.citations = []
        run.steps.append(Step(len(run.steps) + 1, note, None, {}, [], f"terminal: {status}", executed=False))
        return run


def _is_ambiguous(question: str) -> bool:
    lowered = question.lower()
    return "this compressor" in lowered or "my unit" in lowered


def _wanted_relation(question: str) -> str | None:
    terms = set(tokenize(question))
    for relation, cues in RELATION_CUES.items():
        if any(any(t.startswith(cue) for t in terms) for cue in cues):
            return relation
    return None


def _split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
