from typing import TypedDict, Optional


class GraphState(TypedDict):
    user_prompt:  str
    intent:       Optional[str]
    history:      Optional[list]
    history_str:  Optional[str]
    docs:         Optional[list]
    context:      Optional[str]
    response:     Optional[str]
    knowledge:    Optional[str]
