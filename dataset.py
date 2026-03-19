from datasets import load_dataset
from langchain_core.documents import Document
from app.rag.vectordb import get_vectorstore
from app.core.config import CHROMA_PATH

DATASET_NAME = "openai/openai_humaneval"
DATASET_SPLIT = "test"

def load_humaneval() -> list:
    """
    Load HumanEval test split and return a clean list containing:
    - task_id
    - prompt
    - canonical_solution
    """
    print("Loading HumanEval dataset...")
    dataset = load_dataset(DATASET_NAME, split=DATASET_SPLIT)

    examples = [
        {
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "canonical_solution": row["canonical_solution"],
        }
        for row in dataset
    ]

    print(f"Loaded {len(examples)} examples from HumanEval.\n")
    return examples


def prepare_documents() -> list:
    """
    Convert HumanEval examples into LangChain Documents.
    Embed prompt and canonical_solution together.
    """
    examples = load_humaneval()
    documents = []

    for ex in examples:

        combined_text = (
            f"Problem:\n{ex['prompt']}\n\n"
            f"Reference Solution:\n{ex['canonical_solution']}"
        )

        doc = Document(
            page_content=combined_text,  # both embedded
            metadata={
                "task_id": ex["task_id"],
                "source": "humaneval",
            },
        )

        documents.append(doc)

    return documents


def embed_and_store():
    """
    Embed HumanEval prompts and store in ChromaDB.
    """
    print("Embedding and storing HumanEval prompts into ChromaDB...\n")

    vectorstore = get_vectorstore()
    documents = prepare_documents()

    vectorstore.add_documents(documents)
    vectorstore.persist()
    print(f"Stored {len(documents)} documents in {CHROMA_PATH}")

embed_and_store()