import unittest

from agentic.baseline import simple_rag
from agentic.budget import Budget, BudgetExceeded
from agentic.controller import AgenticRAG
from agentic.evaluation import BENCHMARK, evaluate, tool_selection_accuracy, trajectory_valid
from agentic.tools import ToolError, default_tools, graph_query, sql_lookup, vector_search

PUBLIC = frozenset({"public"})
SUPPORT = frozenset({"support"})


class ToolContractTests(unittest.TestCase):
    def setUp(self):
        self.tools = default_tools()

    def test_missing_arguments_are_rejected(self):
        with self.assertRaises(ToolError):
            self.tools["graph_query"].validate({"entity": "part-e217"})

    def test_unknown_arguments_are_rejected(self):
        with self.assertRaises(ToolError):
            self.tools["vector_search"].validate({"query": "x", "limit": 5})

    def test_valid_arguments_pass(self):
        self.tools["graph_query"].validate({"entity": "part-e217", "relation": "SUPERSEDED_BY"})

    def test_every_default_tool_is_read_only(self):
        self.assertTrue(all(spec.read_only for spec in self.tools.values()))


class ToolBackendTests(unittest.TestCase):
    def test_vector_search_enforces_acl(self):
        self.assertEqual(vector_search("technicians inspect seal", PUBLIC), [])
        self.assertTrue(vector_search("technicians inspect seal", SUPPORT))

    def test_sql_lookup_requires_a_scope(self):
        with self.assertRaises(ToolError):
            sql_lookup("C7-114", PUBLIC)

    def test_sql_lookup_returns_the_record_for_an_entitled_caller(self):
        found = sql_lookup("C7-114", SUPPORT)
        self.assertEqual(found[0].metadata["firmware"], "4.2")

    def test_unknown_asset_returns_nothing(self):
        self.assertEqual(sql_lookup("C7-999", SUPPORT), [])

    def test_graph_relations_are_directional(self):
        self.assertTrue(graph_query("part-e217", "SUPERSEDED_BY", PUBLIC))
        self.assertEqual(graph_query("part-e219", "SUPERSEDED_BY", PUBLIC), [])


class BudgetTests(unittest.TestCase):
    def test_each_dimension_can_be_the_binding_one(self):
        for kwargs, dimension in [
            ({"max_tool_calls": 0}, "tool_calls"),
            ({"max_cost_units": 0.0}, "cost_units"),
            ({"max_latency_ms": 0}, "latency_ms"),
        ]:
            budget = Budget(**kwargs)
            with self.assertRaises(BudgetExceeded):
                budget.charge(1.0, 100)
            self.assertEqual(budget.exhausted, dimension)

    def test_charging_happens_before_the_call(self):
        budget = Budget(max_cost_units=1.0)
        with self.assertRaises(BudgetExceeded):
            budget.charge(2.0, 10)
        self.assertEqual(budget.cost_units, 0.0)

    def test_steps_are_bounded(self):
        budget = Budget(max_steps=1)
        budget.step()
        with self.assertRaises(BudgetExceeded):
            budget.step()

    def test_remaining_is_reported(self):
        budget = Budget(max_steps=6, max_cost_units=4.0)
        budget.step()
        budget.charge(1.0, 100)
        self.assertEqual(budget.remaining()["steps"], 5)
        self.assertEqual(budget.remaining()["cost_units"], 3.0)


class TerminalStateTests(unittest.TestCase):
    def setUp(self):
        self.agent = AgenticRAG()

    def test_a_simple_question_is_answered(self):
        run = self.agent.run("How often should filter E-217 be replaced?", PUBLIC)
        self.assertEqual(run.terminal_status, "answered")
        self.assertIn("six months", run.answer)

    def test_an_ambiguous_question_asks_rather_than_guesses(self):
        run = self.agent.run("What do technicians inspect on this compressor?", SUPPORT)
        self.assertEqual(run.terminal_status, "needs_clarification")
        self.assertTrue(run.clarifying_question)
        self.assertEqual(run.answer, "")

    def test_a_refused_tool_escalates(self):
        run = self.agent.run("What firmware is on asset C7-114?", PUBLIC)
        self.assertEqual(run.terminal_status, "escalated")

    def test_an_unanswerable_question_abstains(self):
        run = self.agent.run("What is the orbital period of Neptune?", PUBLIC)
        self.assertEqual(run.terminal_status, "abstained")
        self.assertEqual(run.citations, [])

    def test_every_run_reaches_a_terminal_state(self):
        for task in BENCHMARK:
            run = self.agent.run(task.question, task.scopes)
            self.assertIn(run.terminal_status,
                          {"answered", "needs_clarification", "abstained", "escalated", "failed"})


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.agent = AgenticRAG()

    def test_a_relation_question_reaches_for_the_graph(self):
        run = self.agent.run("Which part supersedes E-217?", PUBLIC)
        self.assertIn("graph_query", run.trajectory)
        self.assertIn("e219", run.answer.replace("-", "").lower())

    def test_a_maintenance_question_does_not_go_to_the_graph(self):
        # "replaced" must not be read as parts supersession.
        run = self.agent.run("How often should filter E-217 be replaced?", PUBLIC)
        self.assertNotIn("graph_query", run.trajectory)

    def test_a_multihop_question_chains_structured_then_semantic(self):
        run = self.agent.run(
            "What firmware is on asset C7-114 and how often is its filter replaced?", SUPPORT)
        self.assertEqual(run.trajectory[0], "sql_lookup")
        self.assertIn("vector_search", run.trajectory)
        self.assertEqual(run.terminal_status, "answered")

    def test_a_skipped_tool_is_not_counted_as_used(self):
        run = AgenticRAG(budget=Budget(max_tool_calls=1)).run(
            "What firmware is on asset C7-114 and how often is its filter replaced?", SUPPORT)
        self.assertEqual(len(run.trajectory), 1)
        self.assertTrue(any(not s.executed for s in run.steps if s.tool))

    def test_a_tight_budget_abstains_rather_than_answering_badly(self):
        run = AgenticRAG(budget=Budget(max_cost_units=0.2)).run(
            "What firmware is on asset C7-114 and how often is its filter replaced?", SUPPORT)
        self.assertEqual(run.terminal_status, "abstained")

    def test_the_step_budget_binds(self):
        run = AgenticRAG(budget=Budget(max_steps=1)).run("Which part supersedes E-217?", PUBLIC)
        self.assertLessEqual(run.budget.steps, 1)

    def test_runs_are_deterministic(self):
        first = AgenticRAG().run("Which part supersedes E-217?", PUBLIC)
        second = AgenticRAG().run("Which part supersedes E-217?", PUBLIC)
        self.assertEqual(first.trajectory, second.trajectory)
        self.assertEqual(first.answer, second.answer)


class MetricTests(unittest.TestCase):
    def test_tool_selection_accuracy(self):
        self.assertEqual(tool_selection_accuracy(["a", "b"], ("a", "b")), 1.0)
        self.assertEqual(tool_selection_accuracy(["a"], ("a", "b")), 0.5)
        self.assertEqual(tool_selection_accuracy([], ()), 1.0)

    def test_trajectory_order_matters(self):
        self.assertTrue(trajectory_valid(["sql_lookup", "vector_search"],
                                         ("sql_lookup", "vector_search")))
        self.assertFalse(trajectory_valid(["vector_search", "sql_lookup"],
                                          ("sql_lookup", "vector_search")))

    def test_agency_beats_the_baseline_on_the_benchmark(self):
        report = evaluate(BENCHMARK)
        self.assertGreater(report["marginal_value_of_agency"], 0.0)
        self.assertEqual(report["termination_accuracy"], 1.0)

    def test_the_baseline_answers_the_simple_question_too(self):
        # If the baseline also answers it, agency added nothing on this slice.
        base = simple_rag("How often should filter E-217 be replaced?", PUBLIC)
        self.assertTrue(base.answered)

    def test_the_baseline_cannot_do_the_multihop_question(self):
        base = simple_rag("What firmware is on asset C7-114 and how often is its filter replaced?",
                          SUPPORT)
        self.assertNotIn("4.2", base.answer)


if __name__ == "__main__":
    unittest.main()
