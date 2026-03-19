from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.core.config import (
    OPENROUTER_API_KEY,
    CODE_MODEL_NAME,
    SYSTEM_PROMPT,
    EXPLAIN_SYSTEM_PROMPT
)


def get_model():
    return ChatOpenAI(
        model=CODE_MODEL_NAME,
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.2,
        max_tokens=2000
    )


def build_messages(system_prompt: str, history: list, user_input: str) -> list:
    """
    Build the full message list to send to the LLM:
      [system] + [past human/ai turns from memory] + [current user message]
    """
    messages = [SystemMessage(content=system_prompt)]

    for msg in (history or []):
        if isinstance(msg, HumanMessage):
            messages.append(HumanMessage(content=msg.content))
        elif isinstance(msg, AIMessage):
            messages.append(AIMessage(content=msg.content))

    messages.append(HumanMessage(content=user_input))

    return messages


def generate_code(prompt: str, context: str = "", history: list = None) -> str:
    """
    Generate Python code using retrieved context and conversation history.
    """
    model = get_model()

    full_input = prompt
    if context:
        full_input = f"Reference Examples:\n{context}\n\nProblem:\n{prompt}"

    messages = build_messages(SYSTEM_PROMPT, history, full_input)

    return model.invoke(messages).content


def explain_code(prompt: str, history: list = None) -> str:
    """
    Explain Python code or concepts.
    """
    model = get_model()

    messages = build_messages(EXPLAIN_SYSTEM_PROMPT, history, prompt)

    return model.invoke(messages).content