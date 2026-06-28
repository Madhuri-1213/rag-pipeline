from langchain_text_splitters import RecursiveCharacterTextSplitter
import json, hashlib
def chunk_documents(documents: list[dict],chunk_size: int = 512, # characters per chunk
overlap: int = 64 # characters shared between consecutive chunks
) -> list[dict]:
    """
    Takes a list of document dicts (from ingestion).
    Returns a list of chunk dicts — more chunks than documents.
    """
    # RecursiveCharacterTextSplitter tries to split at paragraph breaks,
    # then sentence breaks, then word breaks — in that order.
    # This produces more natural chunks than splitting at exact character counts.
    splitter = RecursiveCharacterTextSplitter(
    chunk_size = chunk_size,
    chunk_overlap = overlap,
    separators = ["\n\n", "\n", ". ", " ", ""],
    # Try splitting at: blank line → newline → sentence → word → character
    )
    all_chunks = []
    skipped = 0
    for doc in documents:
        # Split this document's text into chunks
        text_chunks = splitter.split_text(doc["content"])
        for chunk_index, chunk_text in enumerate(text_chunks):
            # Skip chunks that are too short to be useful
            if len(chunk_text.strip()) < 50:
                skipped += 1
                continue
    # Create a unique ID for this chunk based on its text
            chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()
            chunk = {
            "chunk_id": chunk_id, # unique fingerprint
            "doc_id": doc["doc_id"], # which document this came from
            "text": chunk_text.strip(), # the actual chunk text
            "source": doc["source"], # original source URL/file
            "source_type": doc["source_type"],
            "chunk_index": chunk_index, # position within document
            "char_count": len(chunk_text), # chunk length
            "ingested_at": doc["ingested_at"],
            }
            all_chunks.append(chunk)
        print(f"Chunking complete: {len(documents)} docs -> {len(all_chunks)} chunks")
        print(f"Skipped {skipped} tiny chunks")
        print(f"Avg chunk size: {sum(c['char_count'] for c in all_chunks)//max(1,len(all_chunks))} chars")
    return all_chunks
    # ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
if __name__ == "__main__":
# Load documents saved by step 1
    with open("data/raw_documents.json", "r", encoding="utf-8") as f:
        documents = json.load(f)
        # Chunk them
        chunks = chunk_documents(documents, chunk_size=512, overlap=64)
        # Save chunks to disk for step 3
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"\n Chunking complete! Saved {len(chunks)} chunks to data/chunks.json")