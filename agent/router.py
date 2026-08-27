from groq import Groq


def decide_tool(
    client: Groq,
    user_message: str,
    document_available: bool = False
) -> str:
    """
    Decide which source AURA should use.

    Returns:
        "web"      -> current information is needed
        "document" -> uploaded document should be used
        "direct"   -> normal knowledge is sufficient
    """

    document_instruction = ""

    if document_available:
        document_instruction = """
A document is currently uploaded.

Choose DOCUMENT when the user's question refers to:
- this document
- the uploaded document
- the PDF
- the file
- the text above/in the document
- what the document is about
- what the document says
- information contained in the document
- specific facts, sections, topics, findings, or details from the document

Examples:
"What is this document about?" -> document
"What are the main points in the PDF?" -> document
"What does the document say about X?" -> document
"According to the file, what is Y?" -> document

Do NOT choose DOCUMENT merely because a document is uploaded.
If the question is unrelated to the document, use DIRECT or WEB normally.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": f"""
You are AURA's tool-selection router.

Decide which source should answer the user's question.

Return ONLY one word:

web
document
direct

Choose WEB when the question requires CURRENT or LIVE information:
- latest information
- current information
- today's information
- recent events
- news
- current prices
- current weather
- current people/roles
- current software versions
- changing regulations
- live statistics
- anything where freshness matters

Choose DOCUMENT when the question is specifically about
the currently uploaded document.

{document_instruction}

Choose DIRECT when:
- explaining concepts
- programming concepts
- mathematics
- general knowledge
- writing or rewriting
- brainstorming
- casual conversation
- questions unrelated to the uploaded document
- questions that don't require current information

Priority:
1. If the question clearly asks about the uploaded document -> document
2. Otherwise, if current information is required -> web
3. Otherwise -> direct

Do not explain your decision.
Return only "web", "document", or "direct".
"""
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        temperature=0
    )

    decision = (
        response.choices[0]
        .message
        .content
        .strip()
        .lower()
    )

    if "document" in decision:
        return "document"

    if "web" in decision:
        return "web"

    return "direct"