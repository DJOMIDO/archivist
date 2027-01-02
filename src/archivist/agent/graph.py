"""Build the LangGraph RAG agent."""

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from archivist.agent.nodes import (
    collect_results,
    create_decision_node,
    create_generation_node,
    create_grading_node,
    create_rewrite_node,
    prepare_turn,
)
from archivist.agent.routing import create_retry_router
from archivist.agent.state import AgentState


def build_agent_graph(
    decision_model: Runnable,
    search_tool: BaseTool,
    relevance_grader: Runnable,
    query_rewriter: Runnable,
    answer_model: BaseChatModel,
    *,
    max_rewrites: int,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build a grounded RAG agent with bounded retrieval retries."""
    retry_route = create_retry_router(max_rewrites)
    builder = StateGraph(AgentState)
    builder.add_node("prepare_turn", prepare_turn)
    builder.add_node("decide", create_decision_node(decision_model))
    builder.add_node("tools", ToolNode([search_tool], handle_tool_errors=False))
    builder.add_node("collect_results", collect_results)
    builder.add_node("grade_documents", create_grading_node(relevance_grader))
    builder.add_node("rewrite", create_rewrite_node(query_rewriter))
    builder.add_node("generate", create_generation_node(answer_model))
    builder.add_edge(START, "prepare_turn")
    builder.add_edge("prepare_turn", "decide")
    builder.add_conditional_edges(
        "decide",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    builder.add_edge("tools", "collect_results")
    builder.add_edge("collect_results", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        retry_route,
        {"rewrite": "rewrite", "finish": "generate"},
    )
    builder.add_edge("rewrite", "tools")
    builder.add_edge("generate", END)

    # Each retry executes rewrite, tools, collection, and grading.
    return builder.compile(checkpointer=checkpointer).with_config(
        recursion_limit=10 + 4 * max_rewrites,
    )
