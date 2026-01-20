"""Agentic RAG: a bounded controller that selects tools and terminates explicitly."""

from .baseline import BaselineRun, simple_rag
from .budget import Budget, BudgetExceeded
from .controller import AgenticRAG, AgentRun, Step
from .evaluation import BENCHMARK, Task, evaluate, tool_selection_accuracy, trajectory_valid
from .evidence import Evidence, overlap, tokenize
from .tools import ToolError, ToolSpec, default_tools, graph_query, sql_lookup, vector_search

__version__ = "0.1.0"

__all__ = [
    "AgentRun", "AgenticRAG", "BENCHMARK", "BaselineRun", "Budget", "BudgetExceeded",
    "Evidence", "Step", "Task", "ToolError", "ToolSpec", "default_tools", "evaluate",
    "graph_query", "overlap", "simple_rag", "sql_lookup", "tokenize",
    "tool_selection_accuracy", "trajectory_valid", "vector_search",
]
