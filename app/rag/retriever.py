from app.rag.vectordb import get_vectorstore
from app.core.config import TOP_K


def retrieve_similar_examples(query: str):
    """
    Retrieve top-k similar coding examples from ChromaDB
    based on the user's prompt.
    """

    vectorstore = get_vectorstore()

    results = vectorstore.similarity_search_with_score(
        query=query,
        k=TOP_K
    )

    docs = []
    for doc, score in results:
        doc.metadata["score"] = score
        docs.append(doc)

    return docs

