# ================================================================
# 04_api.py  —  FastAPI Search Server for RAG Pipeline
# RUN: uvicorn 04_api:app --reload --port 8000
# TEST: Open browser at http://127.0.0.1:8000/docs
# ================================================================

from fastapi  import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import the model and collection from embedder03.py
# This avoids loading the model twice — 03_embedder already loaded it.
from embedder03  import model, collection


# ── App setup ─────────────────────────────────────────────────────
app = FastAPI(
    title       = "RAG Document Search API",
    description = "Search your knowledge base using semantic similarity",
    version     = "1.0.0"
)


# ── Request / Response schemas ────────────────────────────────────
class SearchRequest(BaseModel):
    query:             str = Field(...,  example="How does Kafka handle consumer groups?")
    top_k:             int = Field(5,    ge=1, le=20)
    filter_source_type: str = Field(None, example="web")
    # filter_source_type: pass "web" or "pdf" to search only that type
    # leave as None to search everything


class SearchResult(BaseModel):
    text:        str
    source:      str
    similarity:  float
    chunk_index: int


# ── Routes ────────────────────────────────────────────────────────
@app.get("/")
def root():
    """ Health check — confirms the API is running """
    return {
        "status":    "online",
        "documents": collection.count(),
        "message":   "RAG Pipeline API is running. Go to /docs to test it."
    }


@app.post("/search", response_model=list[SearchResult])
def search(request: SearchRequest):
    """
    Semantic search — finds chunks most similar to your query.
    Returns top_k results ranked by similarity score (highest first).
    """

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Build optional filter (search only "web" or only "pdf")
    where = None
    if request.filter_source_type:
        where = {"source_type": request.filter_source_type}

    # Convert query to vector
    q_vector = model.encode(
        [request.query],
        normalize_embeddings=True
    ).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings = q_vector,
        n_results        = request.top_k,
        where            = where,
        include          = ["documents", "metadatas", "distances"]
    )

    # Format results
    output = []
    for i in range(len(results["documents"][0])):
        output.append(SearchResult(
            text        = results["documents"][0][i],
            source      = results["metadatas"][0][i]["source"],
            similarity  = round(1 - results["distances"][0][i], 4),
            chunk_index = int(results["metadatas"][0][i]["chunk_index"]),
        ))

    return output


@app.get("/stats")
def stats():
    """ Show how many documents and sources are stored """
    all_items   = collection.get(include=["metadatas"])
    sources     = set(m["source"] for m in all_items["metadatas"])
    source_types = set(m["source_type"] for m in all_items["metadatas"])
    return {
        "total_chunks":   collection.count(),
        "unique_sources": len(sources),
        "source_types":   list(source_types),
        "sources":        list(sources),
    }
