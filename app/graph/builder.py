from langgraph.graph import StateGraph, END
from app.graph.state import GraphState
from app.graph.edges import route_after_classify, route_after_unknown_check
from app.graph.nodes import (
    load_context_node,
    route_node,
    explain_node,
    retrieve_node,
    unknown_check_node,
    generate_node,
    teach_node,
    respond_node,
)


def build_graph():
    graph = StateGraph(GraphState)

    # Register nodes
    graph.add_node("load_context",  load_context_node)
    graph.add_node("route",         route_node)
    graph.add_node("explain",       explain_node)
    graph.add_node("retrieve",      retrieve_node)
    graph.add_node("unknown_check", unknown_check_node)
    graph.add_node("generate",      generate_node)
    graph.add_node("teach",         teach_node)
    graph.add_node("respond",       respond_node)

    # Entry point
    graph.set_entry_point("load_context")

    # Fixed edges
    graph.add_edge("load_context", "route")
    graph.add_edge("retrieve", "unknown_check")
    graph.add_edge("explain", "respond")
    graph.add_edge("generate", "respond")
    graph.add_edge("teach", "respond")
    graph.add_edge("respond", END)

    # Conditional edges
    graph.add_conditional_edges("route",         route_after_classify,      {"explain": "explain", "retrieve": "retrieve"})
    graph.add_conditional_edges("unknown_check", route_after_unknown_check, {"generate": "generate", "teach": "teach"})

    return graph.compile()
