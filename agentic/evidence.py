"""The evidence contract every retriever must return."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an the is are was were be do does did of for to in on at and or with what "
    "which how when where why can should must this that it its".split()
)


def normalise(token: str) -> str:
    """Cheap suffix stripping so `replaced` matches `replace`.

    Without it the grader scores an obviously relevant document as merely
    ambiguous purely on inflection, and the demo never reaches the `correct`
    branch. A real system uses a stemmer or an embedding model here.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > 4 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    # Also drop a trailing 'e', or `replace` and `replaced` stem to different
    # roots ("replace" vs "replac") and never match each other.
    return token[:-1] if len(token) > 4 and token.endswith("e") else token


def tokenize(text: str) -> list[str]:
    return [normalise(t) for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def overlap(query: str, text: str) -> float:
    """Fraction of query terms present. Stands in for a relevance model."""
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    return len(terms & set(tokenize(text))) / len(terms)


@dataclass(frozen=True)
class Evidence:
    """Uniform across retrievers so filtering, fusion, citation and tracing
    stay consistent no matter which index produced the item.

    `acl_tags` is a frozenset rather than a set: this object is written into
    trace exports and response payloads, and a bare set is neither hashable nor
    JSON-encodable.
    """

    evidence_id: str
    source_id: str
    content: str
    title: str
    authority: str = "internal"
    version: str | None = None
    valid_to: date | None = None
    acl_tags: frozenset[str] = frozenset({"public"})
    retriever: str = "vector"
    raw_score: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def citation(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "source_id": self.source_id,
            "title": self.title,
            "version": self.version,
            "authority": self.authority,
        }

    def readable_by(self, scopes: frozenset[str]) -> bool:
        return bool(self.acl_tags & scopes)

    def is_fresh(self, today: date) -> bool:
        return self.valid_to is None or self.valid_to >= today
