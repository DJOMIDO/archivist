"""Route retrieval retries within a fixed rewrite budget."""

from collections.abc import Callable
from typing import Literal

from archivist.agent.state import AgentState


def create_retry_router(
    max_rewrites: int,
) -> Callable[[AgentState], Literal["rewrite", "finish"]]:
    """Route empty retrieval results through a bounded rewrite budget."""
    if type(max_rewrites) is not int or max_rewrites < 0:
        raise ValueError("max_rewrites must be a nonnegative integer")

    def route(state: AgentState) -> Literal["rewrite", "finish"]:
        if state["retrieved"] or state["rewrite_count"] >= max_rewrites:
            return "finish"
        return "rewrite"

    return route
