from langchain_core.documents import Document
from app.rag.vectordb import get_vectorstore
from app.rag.retriever import retrieve_similar_examples
from app.core.config import SIMILARITY_THRESHOLD

def detect_unknown(prompt: str, docs: list = None):
    """
    Checks whether the vector DB has relevant knowledge.
    Returns:
        is_unknown (True/False)
    """
    if docs is None:
        docs = retrieve_similar_examples(prompt)

    if not docs:
        return True
    if "score" in docs[0].metadata:
        score = docs[0].metadata["score"]
        if score > SIMILARITY_THRESHOLD:
            return True

    return False

def ask_user_to_teach(prompt: str):
    """
    Ask user to provide correct knowledge.
    """

    print("\n I could not find reliable knowledge for this request.")
    print("Would you like to teach me the correct solution? or skip\n")

    lines = []
    while True:
        line = input()       # reads a NEW line each iteration
        if line.strip().lower() == "skip":
            return None
        if line.strip() == "END":
            break
        lines.append(line)

    if not lines:
        return None

    return "\n".join(lines)

def store_new_knowledge(prompt: str, knowledge: str):
    """
    Store new knowledge into the vector database.
    """

    vectorstore = get_vectorstore()

    combined_text = f"""
Problem:
{prompt}

Solution:
{knowledge}
"""

    doc = Document(
        page_content=combined_text,
        metadata={
            "source": "user_learned",
            "type": "self_learning"
        }
    )

    vectorstore.add_documents([doc])
    vectorstore.persist()

    print(" New knowledge stored successfully!")
