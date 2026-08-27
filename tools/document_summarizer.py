from groq import Groq


def split_text(text, chunk_size=12000):
    """
    Split a large document into manageable chunks.
    """

    chunks = []

    for start in range(0, len(text), chunk_size):
        chunks.append(
            text[start:start + chunk_size]
        )

    return chunks


def summarize_chunk(client, text):
    """
    Summarize one document chunk using Groq.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are AURA's document summarization engine. "
                    "Summarize the provided document section accurately. "
                    "Preserve important facts, names, numbers, conclusions "
                    "and technical details. Do not invent information. "
                    "Keep the summary concise."
                )
            },
            {
                "role": "user",
                "content": text
            }
        ],
        temperature=0.1
    )

    return response.choices[0].message.content


def summarize_document(client, text):
    """
    Summarize a complete document by processing it in chunks.
    """

    chunks = split_text(text)

    summaries = []

    for chunk in chunks:

        summary = summarize_chunk(
            client,
            chunk
        )

        summaries.append(summary)

    combined = "\n\n".join(summaries)

    return combined