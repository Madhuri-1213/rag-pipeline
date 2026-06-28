import requests # for downloading web pages
import hashlib # for creating document fingerprints
import json # for saving/loading data as JSON files
import os # for file and folder operations
from pypdf import PdfReader # for reading PDF files
from bs4 import BeautifulSoup # for extracting text from HTML
from datetime import datetime # for timestamps
from pathlib import Path # for cross-platform file paths

def load_webpage(url: str) -> list[dict]:

    """
    Downloads a web page and extracts its readable text.
    url: the full web address e.g. "https://en.wikipedia.org/wiki/Kafka"
    Returns: a list containing ONE document dict
    """
    try:

        # ■■ Stage 1: Download the raw HTML ■■■■■■■■■■■■■■■■■■■■■■■■■■■
        headers = {"User-Agent": "Mozilla/5.0"}
        # User-Agent makes the request look like it comes from a browser
        # Some websites block requests that do not have this header
        response = requests.get(url, headers=headers, timeout=15)
        # timeout=15 means: give up after 15 seconds if no response
        response.raise_for_status()
        # raise_for_status() crashes with an error if page not found (404)
        # or server error (500) — better than silently getting empty data
        # ■■ Stage 2: Parse the HTML with BeautifulSoup ■■■■■■■■■■■■■■■
        soup = BeautifulSoup(response.text, "html.parser")
        # response.text is the raw HTML string
        # "html.parser" is Pythons built-in HTML parser (no extra install)
        # ■■ Stage 3: Remove noise — scripts, ads, navigation ■■■■■■■■■
        for noise_tag in soup(["script", "style", "nav",
        "footer", "header", "aside"]):
            noise_tag.decompose()
        # decompose() completely removes that tag and all its contents
        # This prevents JavaScript code appearing in our text
        # ■■ Stage 4: Extract text from paragraph tags ■■■■■■■■■■■■■■■■■
        paragraphs = soup.find_all("p")
        # find_all("p") finds every ... tag on the page
        # Paragraphs contain the main readable content of most pages
        text = " ".join(p.get_text(separator=" ") for p in paragraphs)
        # get_text() extracts the readable words from inside each tag
        # " ".join(...) connects all paragraphs into one long string
        text = " ".join(text.split())
        # text.split() removes extra spaces and newlines
        # " ".join() puts it back together cleanly
        # ■■ Guard: skip if page had almost no text ■■■■■■■■■■■■■■■■■■■
        if len(text) < 100:
            print(f"WARNING: Very little text found at {url}")
            return []
        # ■■ Build the document dict ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
        content_hash = hashlib.md5(text.encode()).hexdigest()
        # md5() creates a 32-character fingerprint of the text
        # .encode() converts string to bytes (md5 needs bytes not string)
        # .hexdigest() converts the bytes result to a readable hex string
        doc = {
        "doc_id": content_hash,
        "content": text,
        "source": url,
        "source_type": "web",
        "page": 1,
        "char_count": len(text),
        "ingested_at": datetime.now().isoformat()
        }
        print(f" Loaded: {url[:60]}... ({len(text):,} chars)")
        return [doc]
        # return a LIST with one item — consistent with load_pdf()
        # which returns a list with one item per page
    except Exception as e:
        print(f" ERROR loading {url}: {e}")
        return []
    # return empty list on failure — do not crash the whole pipeline
    # other URLs will still be processed

def load_pdf(file_path: str) -> list[dict]:
    """ Opens a PDF file and extracts text from every page.
    file_path: path to the PDF e.g. "data/raw_docs/report.pdf"
    Returns: a list of document dicts — one dict per page
    """
    documents = []
    # documents starts as an empty list
    # we will append one dict per page
    try:
        reader = PdfReader(file_path)
        # PdfReader opens the PDF and reads its structure
        # reader.pages is a list — reader.pages[0] is page 1, etc.
        print(f" PDF: {file_path} ({len(reader.pages)} pages)")
        for page_num, page in enumerate(reader.pages):
        # enumerate gives us both the index (0,1,2...) and the page object
            text = page.extract_text()
        # extract_text() reads all text from that page
        # Some PDFs have scanned images — extract_text() returns empty string
        # Those pages will be skipped by the check below
        # Skip empty pages or pages with almost no text
            if not text or len(text.strip()) < 50:
                continue
        # text.strip() removes whitespace from both ends
        # If fewer than 50 characters remain, the page is essentially empty
            content_hash = hashlib.md5(text.encode()).hexdigest()
            # Same fingerprinting as load_webpage()
            doc = {
            "doc_id": content_hash,
            "content": text.strip(),
            "source": file_path,
            "source_type": "pdf",
            "page": page_num + 1,
            # page_num starts at 0, humans count pages from 1
            "char_count": len(text),
            "ingested_at": datetime.now().isoformat()
            }
            documents.append(doc)
        # append() adds this dict to the end of our list
        print(f" -> Extracted {len(documents)} pages with text")
        return documents
    except Exception as e:
        print(f" ERROR reading PDF {file_path}: {e}")
        return []

def load_folder(folder_path: str) -> list[dict]:
    """
    Loads all PDF files found inside a folder.
    folder_path: path to the folder e.g. "data/raw_docs"
    Returns: combined list of all document dicts from all PDFs
    """
    all_documents = []
    folder = Path(folder_path)
    # Path() creates a pathlib object — smarter than a plain string
    # Check the folder actually exists before trying to read it
    if not folder.exists():
        print(f" Folder not found: {folder_path} — skipping")
        return []
    pdf_files = list(folder.glob("*.pdf"))
    # glob("*.pdf") finds all files ending in .pdf
    # The * means "any filename". So *.pdf means "anything.pdf"
    # list() converts the result into a regular Python list
    if not pdf_files:
        print(f" No PDF files found in {folder_path}")
        return []
    print(f" Found {len(pdf_files)} PDF files in {folder_path}")
    for pdf_file in pdf_files:
        docs = load_pdf(str(pdf_file))
        # str(pdf_file) converts the Path object back to a plain string
        # load_pdf() expects a string, not a Path object
        all_documents.extend(docs)
        # extend() adds all items from docs into all_documents
        # Different from append(): append([a,b]) makes [[a,b]]
        # extend([a,b]) makes [a,b]
        print(f" Total pages loaded from folder: {len(all_documents)}")
        return all_documents
if __name__ == "__main__":
    print("=" * 50)
    print("STEP 2: Document Ingestion Starting...")
    print("=" * 50)
    all_documents = [] # this will hold every document we load
    # ■■ Load from websites ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
    # These are free public pages — no login needed
    urls = [
    "https://en.wikipedia.org/wiki/Apache_Kafka",
    "https://en.wikipedia.org/wiki/Apache_Spark",
    "https://en.wikipedia.org/wiki/Data_engineering",
    "https://en.wikipedia.org/wiki/Extract,_transform,_load",
    ]
    print(f"\nLoading {len(urls)} web pages...")
    for url in urls:
        docs = load_webpage(url)
    # load_webpage() returns a list with one dict
        all_documents.extend(docs)
    # extend() adds that one dict into all_documents
    # ■■ Load PDFs from folder (optional) ■■■■■■■■■■■■■■■■■■■■
    # If you have PDF files, put them in data/raw_docs/
    # If the folder is empty, load_folder() just prints "No PDF files found"
    print("\nChecking for PDF files in data/raw_docs/...")
    pdf_docs = load_folder("data/raw_docs")
    all_documents.extend(pdf_docs)
    # ■■ Guard: check we actually got some documents ■■■■■■■■■■
    if not all_documents:
        print("ERROR: No documents were loaded. Check your URLs and try again.")
        exit(1)
    # exit(1) stops the script with an error code
    # This prevents saving an empty JSON file
    # ■■ Remove duplicates using doc_id ■■■■■■■■■■■■■■■■■■■■■■■
    seen_ids = set()
    unique_documents = []
    for doc in all_documents:
        if doc["doc_id"] not in seen_ids:
            seen_ids.add(doc["doc_id"])
            unique_documents.append(doc)
    duplicates_removed = len(all_documents) - len(unique_documents)
    # ■■ Save to JSON file ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
    output_path = "data/raw_documents.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(unique_documents, f, indent=2, ensure_ascii=False)
    # indent=2 makes the JSON human-readable (pretty-printed)
    # ensure_ascii=False allows non-English characters to save correctly
    # encoding="utf-8" handles all international characters
    # ■■ Print summary ■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■■
    total_chars = sum(d["char_count"] for d in unique_documents)
    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print("=" * 50)
    print(f"Documents loaded: {len(unique_documents)}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"Total characters: {total_chars:,}")
    print(f"Avg doc length: {total_chars // len(unique_documents):,} chars")
    print(f"Saved to: {output_path}")
    print("\nNext step: run python 02_chunker.py")
