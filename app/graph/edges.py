from app.graph.state import GraphState


def route_after_classify(state: GraphState) -> str:
    """After route_node: go to explain or retrieve."""
    return "explain" if state["intent"] == "explain" else "retrieve"


def route_after_unknown_check(state: GraphState) -> str:
    """After unknown_check_node: go to generate or teach."""
    return "generate" if state["intent"] == "generate" else "teach"
