# RAG Code Assistant

A Retrieval-Augmented Generation (RAG) system that generates Python code and explains programming concepts and codes. Built with LangGraph, FastAPI, and ChromaDB — powered by the HumanEval dataset.

Note: This is an updated version of the original [RAG Code Generation](https://github.com/yourusername/RAG_Code_Generation) project.

---
key changes:
- Routing is now handled by LangGraph instead of basic LangChain router chains.
- The system is wrapped in a FastAPI application
- The project is containerized with Docker.
---
## Project Structure

```
RAG_Code_Generation_langgraph/
├── app/
│   ├── main.py               ← compiles the LangGraph
│   ├── api/
│   │   └── routes.py         ← POST /query endpoint
│   ├── graph/
│   │   ├── state.py          ← GraphState TypedDict
│   │   ├── nodes.py          ← all node functions
│   │   ├── edges.py          ← conditional edge logic
│   │   └── builder.py        ← assembles the graph
│   ├── rag/
│   │   ├── generator.py      ← code generation & explanation
│   │   ├── retriever.py      ← ChromaDB similarity search
│   │   ├── vectordb.py       ← vector store setup
│   │   └── self_learning_rag.py ← unknown detection & storage
│   └── core/
│       └── config.py         ← all configuration constants
├── Chroma/                   ← vector database (auto-generated)
├── dataset.py                ← one-time HumanEval ingestion script
├── index.html                ← frontend UI
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── app.env                   ← API keys (never committed)
```

---

## How It Works

![Graph](graph.png)
- **generate** — retrieves similar HumanEval examples from ChromaDB and generates Python code
- **explain** — explains code or concepts 
- **teach** — when knowledge is missing, asks the user for a solution and stores it for future use

---

## Prerequisites

- Python 3.12
- Docker Desktop
- An [OpenRouter](https://openrouter.ai) API key

---

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/MariamAlaa25/RAG_Code_Generation_langgraph.git
cd RAG_Code_Generation_langgraph
```

### 2. Create `app.env`

```
OPENROUTER_API_KEY=your_key_here
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Ingest the HumanEval dataset (one time only)

```bash
python dataset.py
```

This downloads 164 HumanEval examples, embeds them, and stores them in `Chroma/`.

### 5. Run the API

```bash
uvicorn app.api.routes:api --reload
```

---

## Running with Docker

### 1. Build the image

```bash
docker build -t rag-assistant .
```

### 2. Run the container

**Mac / Linux:**
```bash
docker run -p 8000:8000 \
  -v $(pwd)/Chroma:/app/Chroma \
  --env-file app.env \
  rag-assistant
```

**Windows (PowerShell):**
```powershell
docker run -p 8000:8000 `
  -v ${PWD}/Chroma:/app/Chroma `
  --env-file app.env `
  rag-assistant
```

> Make sure `app.env` has no spaces around `=` and no quotes around the value:
> ```
> OPENROUTER_API_KEY=sk-or-v1-xxxxx        ← correct
> OPENROUTER_API_KEY = "sk-or-v1-xxxxx"    ← will not work
> ```

---

## Testing the App

### Option 1 — Swagger UI (recommended)

Open your browser at:
```
http://localhost:8000/docs
```

1. Click **POST /query**
2. Click **Try it out**
3. Enter a prompt:
```json
{
  "prompt": "explain python lists"
}
```
4. Click **Execute**

Expected response:
```json
{
   "mode": "explain",
  "response": "Python lists are versatile data structures that can store multiple items in a single variable. They are ordered, mutable (can be changed), and allow duplicate elements......."
}
```

### Option 2 — Frontend UI

1. Make sure the API is running (Docker or local)
2. Double-click `index.html` to open it in your browser
3. The UI connects to `http://127.0.0.1:8000` by default

> If you see a connection error, make sure CORS is enabled in `app/api/routes.py` and the API is running at port 8000.
---

## Self-Learning

When the system lacks knowledge for a request, it returns:

```json
{
  "mode": "generate",
  "response": "I could not find reliable knowledge...",
  "needs_teaching": true
}
```

Resubmit with your solution in the `knowledge` field:

```json
{
  "prompt": "write a merge sort function",
  "knowledge": "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    ..."
}
```

The solution is stored in ChromaDB and used for all future similar queries.

---

## API Reference

### `POST /query`

| Field | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | yes | The coding question or request |
| `knowledge` | string | no | Solution to teach when `needs_teaching` is true |

**Response:**

| Field | Type | Description |
|---|---|---|
| `mode` | string | `generate` or `explain` |
| `response` | string | The assistant's response |
| `needs_teaching` | bool | True when knowledge gap detected |

---

## Models

Uses free models from [OpenRouter](https://openrouter.ai/models?q=free):

```python
CODE_MODEL_NAME = "arcee-ai/trinity-large-preview:free"
ROUTER_MODEL    = "arcee-ai/trinity-large-preview:free"
```

To change models, update `app/core/config.py` and rebuild the Docker image.
