from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from  langchain_classic.memory import ConversationBufferMemory 

from app.graph.state import GraphState
from app.rag.retriever import retrieve_similar_examples
from app.rag.generator import generate_code, explain_code
from app.rag.vectordb import get_vectorstore
from app.rag.self_learning_rag import detect_unknown, store_new_knowledge
from app.core.config import OPENROUTER_API_KEY, ROUTER_MODEL

# ─────────────────────────────────────────────
# Shared memory
# ─────────────────────────────────────────────
memory = ConversationBufferMemory(memory_key="history", return_messages=True)

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
FOLLOWUP_KEYWORDS = [
    "you just wrote", "you wrote", "above", "previous",
    "that function", "this function", "explain it", "make it"
]

def is_followup(prompt: str) -> bool:
    return any(kw in prompt.lower() for kw in FOLLOWUP_KEYWORDS)

def format_context(docs: list) -> str:
    cleaned = []
    for doc in docs:
        lines = doc.page_content.split("\n")
        formatted = [
            "Example: " + line.strip()[3:].strip()
            if line.strip().startswith(">>>") else line
            for line in lines
        ]
        cleaned.append("\n".join(formatted))
    return "\n\n".join(cleaned)

def build_history_string(history: list) -> str:
    if not history:
        return ""
    lines = ["Previous conversation:"]
    for msg in history:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content}")
    return "\n".join(lines) + "\n\n"

router_prompt = ChatPromptTemplate.from_template(
"""
You are an intent classifier for a programming assistant.

Classify the user request into ONE category:

generate → user wants code written
explain  → user wants explanation of code or concepts

Rules:
- Respond with only one word
- Output must be lowercase

Examples:
User: write a python function for binary search
Output: generate

User: create a REST API in flask
Output: generate

User: what does this python code do?
Output: explain

User: explain how quicksort works
Output: explain

User request:
{input}

Output:
"""
)

def get_router_model():
    return ChatOpenAI(
        model=ROUTER_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        max_tokens=5,
    )


# ─────────────────────────────────────────────
# NODE 1 — Entry: load conversation context
# ─────────────────────────────────────────────
def load_context_node(state: GraphState) -> GraphState:
    get_vectorstore()
    history     = memory.load_memory_variables({}).get("history", [])
    history_str = build_history_string(history)
    return {**state, "history": history, "history_str": history_str}


# ─────────────────────────────────────────────
# NODE 2 — Router: classify intent
# ─────────────────────────────────────────────
def route_node(state: GraphState) -> GraphState:
    user_prompt = state["user_prompt"]
    history     = state.get("history", [])

    if is_followup(user_prompt) and history:
        intent = "explain"
    else:
        chain  = router_prompt | get_router_model() | StrOutputParser()
        intent = chain.invoke({"input": user_prompt}).strip().lower()
        if intent not in ["generate", "explain"]:
            intent = "generate"

    print(f"[Router] Intent: {intent}")
    return {**state, "intent": intent}


# ─────────────────────────────────────────────
# NODE 3a — Explain path
# ─────────────────────────────────────────────
def explain_node(state: GraphState) -> GraphState:
    prompt_with_history = state["history_str"] + state["user_prompt"]
    response = explain_code(prompt=prompt_with_history)
    return {**state, "response": response}


# ─────────────────────────────────────────────
# NODE 3b — Retrieve: fetch similar examples
# ─────────────────────────────────────────────
def retrieve_node(state: GraphState) -> GraphState:
    docs = retrieve_similar_examples(state["user_prompt"])
    return {**state, "docs": docs}


# ─────────────────────────────────────────────
# NODE 4 — Unknown check
# ─────────────────────────────────────────────
def unknown_check_node(state: GraphState) -> GraphState:
    docs    = state.get("docs", [])
    unknown = detect_unknown(state["user_prompt"], docs)
    intent  = "unknown" if unknown else "generate"
    return {**state, "intent": intent}


# ─────────────────────────────────────────────
# NODE 5a — Generate: known knowledge
# ─────────────────────────────────────────────
def generate_node(state: GraphState) -> GraphState:
    context             = format_context(state["docs"])
    prompt_with_history = state["history_str"] + state["user_prompt"]
    response            = generate_code(prompt=prompt_with_history, context=context)
    return {**state, "context": context, "response": response}


# ─────────────────────────────────────────────
# NODE 5b — Teach: unknown knowledge
# ─────────────────────────────────────────────
def teach_node(state: GraphState) -> GraphState:
    knowledge = state.get("knowledge")

    if not knowledge:
        return {
            **state,
            "response": (
                "I could not find reliable knowledge for this request. "
                "Please resubmit with the 'knowledge' field containing your solution."
            ),
        }

    store_new_knowledge(prompt=state["user_prompt"], knowledge=knowledge)
    docs                = retrieve_similar_examples(state["user_prompt"])
    context             = format_context(docs)
    prompt_with_history = state["history_str"] + state["user_prompt"]
    response            = generate_code(prompt=prompt_with_history, context=context)
    return {**state, "response": response}


# ─────────────────────────────────────────────
# NODE 6 — Respond: save to memory
# ─────────────────────────────────────────────
def respond_node(state: GraphState) -> GraphState:
    memory.save_context(
        {"input":  state["user_prompt"]},
        {"output": state["response"]},
    )
    return state
