"""The single-pass baseline every agent must beat."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .evidence import Evidence, overlap
from .tools import vector_search


@dataclass
class BaselineRun:
    question: str
    answer: str = ""
    citations: list[dict[str, object]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    cost_units: float = 1.0
    latency_ms: int = 120

    @property
    def answered(self) -> bool:
        return bool(self.answer)


def simple_rag(question: str, scopes: frozenset[str], top_k: int = 3) -> BaselineRun:
    """Retrieve once, generate once. No grading, no second tool, no loop.

    This exists to be the control. "The agent answered it" means nothing until
    you know whether one hybrid lookup would also have answered it -- that
    comparison is the marginal value of agency.
    """
    evidence = vector_search(question, scopes, top_k)
    run = BaselineRun(question=question, evidence=evidence)
    scored = [(overlap(question, s), s, e)
              for e in evidence for s in re.split(r"(?<=[.!?])\s+", e.content) if s.strip()]
    supported = sorted((i for i in scored if i[0] >= 0.5),
                       key=lambda i: (-i[0], i[2].evidence_id))[:2]
    if supported:
        run.answer = " ".join(t for _, t, _ in supported)
        run.citations = [e.citation() for _, _, e in supported]
    return run
