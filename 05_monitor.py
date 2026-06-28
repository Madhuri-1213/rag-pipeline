# ================================================================
# 05_monitor.py  —  Pipeline Monitoring using DuckDB
# RUN: python 05_monitor.py   (after 03_embedder.py)
# ================================================================

import duckdb
import json
from datetime import datetime


# ── Connect to DuckDB (creates file if it does not exist) ─────────
db = duckdb.connect("pipeline_metadata.db")

# Create table to log every pipeline run
db.execute("""
    CREATE TABLE IF NOT EXISTS pipeline_runs (
        run_id       TEXT PRIMARY KEY,
        run_at       TIMESTAMP,
        docs_loaded  INTEGER,
        chunks_made  INTEGER,
        total_in_db  INTEGER,
        status       TEXT
    )
""")

# Create table to log each document ingested
db.execute("""
    CREATE TABLE IF NOT EXISTS document_log (
        doc_id       TEXT,
        source       TEXT,
        source_type  TEXT,
        ingested_at  TEXT,
        chunk_count  INTEGER
    )
""")


# ── FUNCTION 1: Log a pipeline run ───────────────────────────────
def log_run(docs_count: int, chunks_count: int) -> None:
    """
    Records one pipeline run into DuckDB.
    Call this at the end of each full pipeline execution.
    """
    import chromadb
    client     = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("rag_documents")
    total_in_db = collection.count()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    db.execute(
        "INSERT OR REPLACE INTO pipeline_runs VALUES (?, ?, ?, ?, ?, ?)",
        [run_id, datetime.now(), docs_count, chunks_count, total_in_db, "SUCCESS"]
    )

    print(f"  Run logged: {run_id}")
    print(f"    docs={docs_count}  chunks={chunks_count}  total_in_db={total_in_db}")


# ── FUNCTION 2: Show analytics ───────────────────────────────────
def show_analytics() -> None:
    """
    Prints pipeline run history and statistics using SQL queries.
    """

    print("\n" + "=" * 55)
    print("  PIPELINE ANALYTICS  (DuckDB SQL)")
    print("=" * 55)

    # How many runs have we done?
    result = db.execute("SELECT COUNT(*) as total_runs FROM pipeline_runs").fetchdf()
    print(f"\n  Total pipeline runs so far:")
    print(result.to_string(index=False))

    # Stats across all runs
    result = db.execute("""
        SELECT
            MIN(run_at)      AS first_run,
            MAX(run_at)      AS last_run,
            AVG(chunks_made) AS avg_chunks_per_run,
            MAX(total_in_db) AS max_db_size
        FROM pipeline_runs
    """).fetchdf()
    print(f"\n  Run statistics:")
    print(result.to_string(index=False))

    # All individual runs
    result = db.execute("""
        SELECT run_id, run_at, docs_loaded, chunks_made, total_in_db, status
        FROM pipeline_runs
        ORDER BY run_at DESC
        LIMIT 10
    """).fetchdf()
    print(f"\n  Last 10 runs:")
    print(result.to_string(index=False))


# ── MAIN ──────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 55)
    print("  STEP 5: Monitoring")
    print("=" * 55)

    # Load counts from the files created in previous steps
    try:
        with open("data/chunks.json", "r", encoding="utf-8") as f:
            chunks_count = len(json.load(f))
        with open("data/raw_documents.json", "r", encoding="utf-8") as f:
            docs_count = len(json.load(f))
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Run 01_ingestion.py and 02_chunker.py first.")
        exit(1)

    # Log this run
    log_run(docs_count, chunks_count)

    # Show analytics
    show_analytics()

    print("\n  Pipeline metadata saved to: pipeline_metadata.db")
