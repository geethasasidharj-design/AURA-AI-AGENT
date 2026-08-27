from pypdf import PdfReader


def extract_pdf_text(file_path):
    """
    Extract text from all pages of a PDF.

    Returns:
        str: Combined text from the PDF.
    """

    reader = PdfReader(file_path)

    pages = []

    for page in reader.pages:

        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n\n".join(pages)

def split_text_into_chunks(
    text,
    chunk_size=2500,
    overlap=300
):
    """
    Split document text into overlapping chunks.

    Args:
        text: Full extracted document text.
        chunk_size: Approximate characters per chunk.
        overlap: Characters shared between chunks.

    Returns:
        list: Document chunks.
    """

    if not text:
        return []

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks

def retrieve_relevant_chunks(
    query,
    chunks,
    top_k=2
):
    """
    Retrieve the most relevant document chunks
    using simple keyword matching.

    Args:
        query: User's question.
        chunks: List of document chunks.
        top_k: Number of chunks to return.

    Returns:
        list: Most relevant chunks.
    """

    if not query or not chunks:
        return []

    query_words = set(
        word.lower().strip(".,!?;:()[]{}\"'")
        for word in query.split()
        if len(word) > 2
    )

    scored_chunks = []

    for chunk in chunks:

        chunk_words = set(
            word.lower().strip(".,!?;:()[]{}\"'")
            for word in chunk.split()
        )

        score = len(
            query_words.intersection(chunk_words)
        )

        scored_chunks.append(
            (score, chunk)
        )

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk
        for score, chunk in scored_chunks[:top_k]
        if score > 0
    ]