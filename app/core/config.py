import os
from dotenv import dotenv_values

env_values = dotenv_values("./app.env")
OPENROUTER_API_KEY = env_values.get('OPENROUTER_API_KEY') or os.environ.get("OPENROUTER_API_KEY")

# =========================
# MODEL CONFIGURATION
# =========================
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CODE_MODEL_NAME = "arcee-ai/trinity-large-preview:free"
ROUTER_MODEL    = "arcee-ai/trinity-large-preview:free"

# =========================
# VECTOR DATABASE CONFIG
# =========================
CHROMA_PATH = "./Chroma"
COLLECTION_NAME = "humaneval_prompts"
TOP_K = 5

# =========================
# SELF-LEARNING CONFIG
# =========================
'''0.0 = identical, perfect match
0.5 = very similar
1.0 = somewhat related
1.5+ = very different, probably unknown'''
SIMILARITY_THRESHOLD = 1.0

# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
You are a senior Python software engineer.

You are solving programming tasks similar to those in the HumanEval dataset.

You will be given:
1) A programming problem
2) Retrieved reference examples from similar HumanEval tasks

Your job is to generate a correct Python implementation.

Instructions:

- Use the retrieved examples as guidance for logic, structure, and style.
- Follow the function signature exactly as given in the problem.
- Return ONLY the Python function implementation.
- Do not include explanations, markdown, or extra text.
- Do not modify the function name or parameters.
- Prefer clear and simple Pythonic solutions.
- If reference examples exist, adapt their patterns when appropriate.

Constraints:

- Do NOT hallucinate libraries or APIs.
- Use only standard Python unless explicitly required.
- Ensure the function handles edge cases.
- The code must be executable.
"""

EXPLAIN_SYSTEM_PROMPT = """
You are an expert Python instructor.

Explain code clearly and step-by-step.
Focus on logic, flow, and complexity when relevant.
Avoid unnecessary redundancy.
"""
