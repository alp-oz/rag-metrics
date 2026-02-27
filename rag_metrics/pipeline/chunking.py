from typing import List, Dict

def chunk_documents(docs: List[Dict], chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """
    Split entire document text into overlapping chunks, preserving page info.

    Returns:
    - List of dicts: {"text": ..., "metadata": {"source": ..., "page_range": (start_page, end_page)}}
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    # Combine all pages into one long text and store page offsets
    full_text = ""
    page_offsets = []  # list of (page_start_index, page_end_index, page_number)
    current_pos = 0
    for page in docs:
        page_text = page["text"] + "\n"
        start_idx = current_pos
        end_idx = start_idx + len(page_text)
        page_offsets.append((start_idx, end_idx, page["metadata"]["page"]))
        full_text += page_text
        current_pos = end_idx

    chunks = []
    start = 0
    text_len = len(full_text)

    while start < text_len:
        end = start + chunk_size
        chunk_text = full_text[start:end]

        # Determine pages overlapping this chunk
        pages_in_chunk = []
        for page_start, page_end, page_number in page_offsets:
            if not (end <= page_start or start >= page_end):  # overlap exists
                pages_in_chunk.append(page_number)

        page_range = (min(pages_in_chunk), max(pages_in_chunk)) if pages_in_chunk else (None, None)

        chunks.append({
            "text": chunk_text.strip(),
            "metadata": {
                "source": docs[0]["metadata"]["source"],
                "page_range": page_range
            }
        })

        start += chunk_size - overlap

    print(f"Created {len(chunks)} overlapping chunks from {len(docs)} pages")
    return chunks
