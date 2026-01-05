"""Typed tool schemas over least-privilege backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

from .evidence import Evidence, overlap

ToolKind = Literal["vector", "sql", "graph", "clarify"]


class ToolError(RuntimeError):
    """A tool refused the call — bad arguments, or an unpermitted operation."""


@dataclass(frozen=True)
class ToolSpec:
    """A tool the controller may select.

    `read_only` is not decoration. The controller may call read-only tools
    freely; anything else requires approval, which is what keeps an autonomous
    loop from taking a consequential action nobody sanctioned.
    """

    name: str
    kind: ToolKind
    description: str
    arguments: dict[str, str]
    run: Callable[..., list[Evidence]]
    cost_units: float = 1.0
    latency_ms: int = 100
    read_only: bool = True

    def validate(self, arguments: dict[str, object]) -> None:
        missing = set(self.arguments) - set(arguments)
        if missing:
            raise ToolError(f"{self.name} missing required arguments: {sorted(missing)}")
        unexpected = set(arguments) - set(self.arguments)
        if unexpected:
            raise ToolError(f"{self.name} received unknown arguments: {sorted(unexpected)}")


# --------------------------------------------------------------------------
# Backends. Each applies the caller's scopes itself rather than trusting the
# controller to filter afterwards.
# --------------------------------------------------------------------------

DOCS = [
    Evidence("d-01", "manual-4471", title="Compressor C7 manual",
             content="Replace filter E-217 every six months under normal duty. "
                     "Under continuous duty the interval drops to ninety days.",
             authority="official", version="4.2",
             acl_tags=frozenset({"public", "support", "engineering"})),
    Evidence("d-02", "kb-8802", title="Seal inspection note",
             content="Technicians inspect seal E-217 for scoring before every replacement.",
             authority="internal", acl_tags=frozenset({"support", "engineering"})),
    Evidence("d-03", "policy-0031", title="Warranty policy",
             content="Warranty claims require a maintenance log covering twelve months.",
             authority="official", acl_tags=frozenset({"public", "support", "engineering"})),
]

#: Read-only projection of an operational table. The agent never sees raw SQL
#: access; it sees a parameterised lookup with a fixed shape.
ASSETS = {
    "C7-114": {"asset": "C7-114", "site": "Rotterdam", "firmware": "4.2", "last_service": "2026-02-11"},
    "C7-220": {"asset": "C7-220", "site": "Hull", "firmware": "3.9", "last_service": "2025-11-02"},
}

#: Typed edges. Relation direction carries meaning: SUPERSEDES is not symmetric.
EDGES = [
    ("part-e217", "SUPERSEDED_BY", "part-e219"),
    ("part-e219", "FITS", "compressor-c7"),
    ("part-e217", "FITS", "compressor-c7"),
    ("compressor-c7", "DOCUMENTED_BY", "manual-4471"),
]


def vector_search(query: str, scopes: frozenset[str], top_k: int = 3) -> list[Evidence]:
    permitted = [d for d in DOCS if d.readable_by(scopes)]
    scored = [(overlap(query, f"{d.title} {d.content}"), d) for d in permitted]
    ranked = sorted((i for i in scored if i[0] > 0), key=lambda i: (-i[0], i[1].evidence_id))
    return [Evidence(**{**d.__dict__, "raw_score": round(s, 4), "retriever": "vector"})
            for s, d in ranked[:top_k]]


def sql_lookup(asset_id: str, scopes: frozenset[str]) -> list[Evidence]:
    if "engineering" not in scopes and "support" not in scopes:
        raise ToolError("asset lookup requires the support or engineering scope")
    row = ASSETS.get(asset_id.upper())
    if row is None:
        return []
    return [Evidence(
        f"sql-{row['asset']}", "asset-db", retriever="sql", authority="official",
        title=f"Asset record {row['asset']}",
        content=f"Asset {row['asset']} at {row['site']} runs firmware {row['firmware']}; "
                f"last serviced {row['last_service']}.",
        acl_tags=frozenset({"support", "engineering"}),
        metadata=dict(row),
    )]


def graph_query(entity: str, relation: str, scopes: frozenset[str]) -> list[Evidence]:
    hits = [(s, r, t) for s, r, t in EDGES if s == entity and r == relation.upper()]
    return [Evidence(
        f"kg-{s}-{r}-{t}", "knowledge-graph", retriever="graph", authority="official",
        title=f"{s} -[{r}]-> {t}",
        content=f"{s} {r.lower().replace('_', ' ')} {t}.",
        acl_tags=frozenset({"public", "support", "engineering"}),
        metadata={"source": s, "relation": r, "target": t},
    ) for s, r, t in hits]


def clarify(question: str, scopes: frozenset[str]) -> list[Evidence]:
    """Asking the user is a legitimate terminal action, not a failure."""
    return []


def default_tools() -> dict[str, ToolSpec]:
    specs = [
        ToolSpec("vector_search", "vector",
                 "Semantic search over manuals, notes and policies.",
                 {"query": "natural language query"},
                 lambda scopes, query: vector_search(query, scopes),
                 cost_units=1.0, latency_ms=120),
        ToolSpec("sql_lookup", "sql",
                 "Read-only asset record lookup by asset id.",
                 {"asset_id": "asset identifier such as C7-114"},
                 lambda scopes, asset_id: sql_lookup(asset_id, scopes),
                 cost_units=0.3, latency_ms=40),
        ToolSpec("graph_query", "graph",
                 "Traverse one typed relation from an entity.",
                 {"entity": "canonical entity id", "relation": "relation type"},
                 lambda scopes, entity, relation: graph_query(entity, relation, scopes),
                 cost_units=0.5, latency_ms=60),
        ToolSpec("clarify", "clarify",
                 "Ask the user one disambiguating question.",
                 {"question": "the question to ask"},
                 lambda scopes, question: clarify(question, scopes),
                 cost_units=0.0, latency_ms=0),
    ]
    return {spec.name: spec for spec in specs}
