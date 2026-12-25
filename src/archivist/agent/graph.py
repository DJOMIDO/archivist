"""Build the LangGraph RAG agent."""

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from archivist.agent.nodes import (
    collect_results,
    create_decision_node,
    create_grading_node,
)
from archivist.agent.state import AgentState


def build_agent_graph(
    decision_model: Runnable,
    search_tool: BaseTool,
    relevance_grader: Runnable,
) -> CompiledStateGraph:
    """Build the agent graph, currently ending after relevance grading."""
    builder = StateGraph(AgentState)
    builder.add_node("decide", create_decision_node(decision_model))
    builder.add_node("tools", ToolNode([search_tool], handle_tool_errors=False))
    builder.add_node("collect_results", collect_results)
    builder.add_node("grade_documents", create_grading_node(relevance_grader))
    builder.add_edge(START, "decide")
    builder.add_conditional_edges(
        "decide",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    builder.add_edge("tools", "collect_results")
    builder.add_edge("collect_results", "grade_documents")
    builder.add_edge("grade_documents", END)
    return builder.compile()
