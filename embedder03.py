# ================================================================
# embedder03.py  —  Embedding Generation for RAG Pipeline
# RUN: python embedder03.py   (after 02_chunker.py)
# NOTE: First run downloads ~90MB model. After that: fully offline.
# ================================================================

from sentence_transformers import SentenceTransformer
import chromadb
import json
from tqdm import tqdm


# ── Load model and connect to DB at module level ─────────────────
# These run once when the file is imported or executed directly.
# Other files (like 04_api.py) import this file — so the model
# and collection are shared, not loaded twice.

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
# Free model, 90 MB, runs on CPU, produces 384-dimensional vectors.
# Downloads once to: C:\Users\YourName\.cache\huggingface\
# After that: works 100% offline, no internet needed.
print("Model loaded ")

# Connect to ChromaDB — creates the chroma_db folder if missing
client = chromadb.PersistentClient(path="./chroma_db")

# Get or create the collection (like a table in a normal database)
collection = client.get_or_create_collection(
    name     = "rag_documents",
    metadata = {"hnsw:space": "cosine"}
    # cosine = measure similarity by angle between vectors
    # Two vectors pointing the same direction = similarity of 1.0
    # Two vectors at 90 degrees = similarity of 0.0
)

print(f"Collection ready. Current size: {collection.count()} chunks")


# ── FUNCTION 1: Embed chunks and store in ChromaDB ───────────────
def embed_and_store(chunks: list[dict], batch_size: int = 32) -> None:
    """
    Takes list of chunk dicts (output of 02_chunker.py).
    Generates a 384-dimensional vector for each chunk.
    Stores vector + original text + metadata in ChromaDB.
    Skips chunks that are already stored (deduplication).
    """

    # ── Step 1: Find which chunks already exist in the DB ────────
    try:
        existing     = collection.get()        # fetch everything stored
        existing_ids = set(existing["ids"])     # extract just the IDs
    except Exception:
        existing_ids = set()                    # DB is empty — no existing IDs

    # Keep only chunks whose chunk_id is NOT already in the DB
    new_chunks   = [c for c in chunks if c["chunk_id"] not in existing_ids]
    already_done = len(chunks) - len(new_chunks)

    print(f"\n  Total chunks        : {len(chunks)}")
    print(f"  Already in DB       : {already_done}  (skipping these)")
    print(f"  New chunks to embed : {len(new_chunks)}")

    if not new_chunks:
        print("  Nothing new to embed database is already up to date!")
        return

    # ── Step 2: Process in batches ───────────────────────────────
    # Why batches? Embedding 1000 chunks at once uses too much RAM.
    # batch_size=32 means: process 32 chunks at a time.
    for i in tqdm(range(0, len(new_chunks), batch_size),
                  desc="  Embedding"):

        batch = new_chunks[i : i + batch_size]     # slice one batch
        texts = [chunk["text"] for chunk in batch] # extract text strings

        # ── Step 3: Generate embeddings for this batch ───────────
        embeddings = model.encode(
            texts,
            show_progress_bar  = False,
            normalize_embeddings = True   # needed for cosine similarity
        ).tolist()
        # model.encode() returns a numpy array — .tolist() converts to
        # plain Python lists so ChromaDB can store them.

        # ── Step 4: Add batch to ChromaDB ────────────────────────
        collection.add(
            ids        = [c["chunk_id"] for c in batch],
            embeddings = embeddings,
            documents  = texts,
            metadatas  = [
                {
                    "source":      c["source"],
                    "source_type": c["source_type"],
                    "chunk_index": str(c["chunk_index"]),
                    "doc_id":      c["doc_id"],
                    "ingested_at": c["ingested_at"],
                }
                for c in batch
            ]
        )

    print(f"\n  Embedding complete!")
    print(f"  Total chunks now in database: {collection.count()}")


# ── FUNCTION 2: Search the vector DB ─────────────────────────────
def search(query: str, top_k: int = 5) -> list[dict]:
    """
    Takes a plain-English question string.
    Converts it to a vector using the same model.
    Finds the top_k most similar chunks in ChromaDB.
    Returns a list of result dicts.
    """

    # Convert the query text to a vector (same model, same dimensions)
    query_vector = model.encode(
        [query],
        normalize_embeddings = True
    ).tolist()

    # Ask ChromaDB to find the nearest vectors
    results = collection.query(
        query_embeddings = query_vector,
        n_results        = top_k,
        include          = ["documents", "metadatas", "distances"]
    )
    # distances are in cosine-distance space (0=identical, 2=opposite)
    # We convert to similarity: similarity = 1 - distance
    # similarity of 1.0 = perfect match
    # similarity of 0.0 = completely unrelated

    # Format into clean dicts
    output = []
    for i in range(len(results["documents"][0])):
        output.append({
            "text":       results["documents"][0][i],
            "source":     results["metadatas"][0][i]["source"],
            "similarity": round(1 - results["distances"][0][i], 4),
        })

    return output


# ── MAIN ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 55)
    print("  STEP 4: Embedding Generation Starting...")
    print("=" * 55)

    # Load chunks saved by 02_chunker.py
    print("\nLoading data/chunks.json ...")
    with open("data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"  Loaded {len(chunks)} chunks")

    # Embed and store — skips any already in the DB
    print("\nEmbedding and storing in ChromaDB...")
    embed_and_store(chunks)

    # Test search immediately so you can verify it works
    print("\n" + "=" * 55)
    print("  TESTING SEARCH")
    print("=" * 55)

    test_queries = [
        "How does Kafka handle consumer groups?",
        "What is Apache Spark used for?",
        "What is ETL in data engineering?",
    ]

    for query in test_queries:
        print(f"\n  Query: {query}")
        results = search(query, top_k=2)
        for j, r in enumerate(results):
            print(f"  Result {j+1}  similarity={r['similarity']:.3f}")
            print(f"  Source : {r['source'][:70]}")
            print(f"  Text   : {r['text'][:120]}...")
            print()

    print("  Next step: python 04_api.py  (or  uvicorn 04_api:app --reload)")
