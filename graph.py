from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from .state import ResearchState
from .agents import (
    supervisor_node,
    search_agent_node,
    fact_check_agent_node,
    writer_agent_node,
)


def route_after_supervisor(state: ResearchState) -> str:
    """
    This is the conditional edge. After the supervisor runs,
    we check its decision and route to the correct agent node.
    """
    completed = state.get("completed_steps", [])

    # Find the supervisor's latest decision
    decisions = [s for s in completed if s.startswith("supervisor_decided:")]
    if not decisions:
        return "search_agent"

    latest = decisions[-1].replace("supervisor_decided:", "")

    routing_map = {
        "search":     "search_agent",
        "fact_check": "fact_check_agent",
        "write":      "writer_agent",
        "done":       END,
    }

    return routing_map.get(latest, END)


def build_graph():
    """
    Assembles the full LangGraph.

    Flow:
        supervisor → (conditional) → search → supervisor
                                    → fact_check → supervisor
                                    → writer → supervisor → END
    """
    graph = StateGraph(ResearchState)

    # Register all nodes
    graph.add_node("supervisor",        supervisor_node)
    graph.add_node("search_agent",      search_agent_node)
    graph.add_node("fact_check_agent",  fact_check_agent_node)
    graph.add_node("writer_agent",      writer_agent_node)

    # The graph always starts at the supervisor
    graph.set_entry_point("supervisor")

    # After the supervisor, we conditionally route to the right agent
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "search_agent":     "search_agent",
            "fact_check_agent": "fact_check_agent",
            "writer_agent":     "writer_agent",
            END:                END,
        }
    )

    # After each agent finishes, control returns to the supervisor
    graph.add_edge("search_agent",     "supervisor")
    graph.add_edge("fact_check_agent", "supervisor")
    graph.add_edge("writer_agent",     "supervisor")

    # MemorySaver lets the graph remember state across multiple runs (checkpointing)
    memory = MemorySaver()
    compiled = graph.compile(checkpointer=memory)

    return compiled


# Build once at import time so both the API and CLI share the same instance
research_graph = build_graph()
