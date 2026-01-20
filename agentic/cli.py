"""Command line entry point: `python -m agentic`."""

from __future__ import annotations

import argparse
import json

from .baseline import simple_rag
from .controller import AgenticRAG
from .evaluation import BENCHMARK, evaluate

SCENARIOS = {
    "simple": ("How often should filter E-217 be replaced?", frozenset({"public"})),
    "multihop": ("What firmware is on asset C7-114 and how often is its filter replaced?",
                 frozenset({"support"})),
    "relation": ("Which part supersedes E-217?", frozenset({"public"})),
    "ambiguous": ("What do technicians inspect on this compressor?", frozenset({"support"})),
    "unauthorized": ("What firmware is on asset C7-114?", frozenset({"public"})),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic", description="Agentic RAG with bounded control")
    parser.add_argument("command", nargs="?", default="all",
                        choices=[*SCENARIOS, "evaluate", "budget", "all"])
    parser.add_argument("--steps", action="store_true", help="print the full trajectory")
    args = parser.parse_args(argv)

    if args.command in {"evaluate", "all"}:
        report = evaluate(BENCHMARK)
        print("# agent vs single-pass baseline")
        summary = {k: v for k, v in report.items() if k != "rows"}
        print(json.dumps(summary, indent=2))
        print(f"\n{'question':<58} {'status':<20} {'traj':<30}")
        for row in report["rows"]:
            print(f"{row['question'][:56]:<58} {row['status']:<20} {','.join(row['trajectory'])[:28]:<30}")

    if args.command in {"budget", "all"}:
        print("\n# what each budget dimension does when it binds")
        from .budget import Budget
        for label, budget in {
            "generous": Budget(),
            "one tool call": Budget(max_tool_calls=1),
            "tiny cost cap": Budget(max_cost_units=0.2),
            "two steps": Budget(max_steps=2),
        }.items():
            run = AgenticRAG(budget=budget).run(*SCENARIOS["multihop"])
            print(f"  {label:<16} status={run.terminal_status:<20} "
                  f"exhausted={str(run.budget.exhausted):<12} traj={run.trajectory}")

    if args.command in SCENARIOS:
        question, scopes = SCENARIOS[args.command]
        run = AgenticRAG().run(question, scopes)
        print(json.dumps(run.response(), indent=2))
        if args.steps:
            print("--- trajectory")
            for step in run.steps:
                print("   ", json.dumps(step.as_dict()))
        base = simple_rag(question, scopes)
        print(f"--- baseline answered: {base.answered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
