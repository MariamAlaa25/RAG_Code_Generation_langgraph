from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware

from app.main import langgraph_app

api = FastAPI(title="RAG Pyhton Code Assistant")
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],# accept requests from ANY website/origin
    allow_methods=["*"],# accept ANY HTTP method (GET, POST, etc.)
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    prompt:    str
    knowledge: Optional[str] = None  # provide this when needs_teaching was True


class QueryResponse(BaseModel):
    mode:     str   # "generate" or "explain"
    response: str


# ─────────────────────────────────────────────
# Endpoint
# ─────────────────────────────────────────────
@api.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = langgraph_app.invoke({
            "user_prompt": request.prompt,
            "knowledge":   request.knowledge,
            "intent":      None,
            "history":     None,
            "history_str": None,
            "docs":        None,
            "context":     None,
            "response":    None,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(
        mode=     result.get("intent") or "generate",
        response= result["response"],
    )
