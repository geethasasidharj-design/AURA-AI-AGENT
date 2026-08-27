import os
import sqlite3
from datetime import datetime

import streamlit as st
import textwrap
from dotenv import load_dotenv
from groq import Groq
import ollama
from tavily import TavilyClient

from agent.router import decide_tool
from tools.speech_to_text import transcribe_audio
from tools.pdf_reader import (
    extract_pdf_text,
    split_text_into_chunks,
    retrieve_relevant_chunks
)
from tools.document_summarizer import summarize_document


# ============================================================
# AURA - AI Universal Real-world Assistant
# Version 0.8
# Automatic Tool Selection
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

DATABASE = "aura_history.db"
MAX_CHATS = 5

OLLAMA_MODEL = "llama3.2:3b"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AURA AI",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# 🎨 AURA V0.9.7 — PROFESSIONAL UI FOUNDATION
# ============================================================

st.markdown("""
<style>

:root {
    --aura-bg: #090d1c;
    --aura-panel: rgba(19, 27, 52, 0.72);
    --aura-panel-strong: rgba(25, 35, 67, 0.88);
    --aura-line: rgba(162, 187, 255, 0.15);
    --aura-line-bright: rgba(121, 155, 255, 0.36);
    --aura-text: #f4f7ff;
    --aura-muted: #9ba9c7;
    --aura-blue: #6ca8ff;
    --aura-violet: #a88cff;
    --aura-green: #57d9a3;
}

/* Main application */
.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(36, 61, 150, 0.35),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 90%,
            rgba(83, 52, 134, 0.28),
            transparent 30%
        ),
        var(--aura-bg);
    color: var(--aura-text);
}

/* Main content width */
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
h1, h2, h3 {
    color: var(--aura-text);
}

/* Normal text */
p {
    color: var(--aura-muted);
}

/* Buttons */
.stButton > button {
    border-radius: 13px;
    border: 1px solid var(--aura-line);
    background: rgba(255, 255, 255, 0.045);
    color: var(--aura-text);
    transition:
        transform 0.2s ease,
        box-shadow 0.2s ease,
        border-color 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    border-color: var(--aura-line-bright);
    box-shadow:
        0 10px 28px rgba(72, 108, 214, 0.20);
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    border: 1px solid var(--aura-line);
    border-radius: 18px;
    background: var(--aura-panel);
    box-shadow:
        0 18px 50px rgba(0, 0, 0, 0.16);
    margin-bottom: 0.8rem;
}

/* Status boxes */
div[data-testid="stStatusWidget"] {
    border-radius: 16px;
}

/* Images */
div[data-testid="stImage"] img {
    border-radius: 16px;
    transition:
        transform 0.3s ease,
        box-shadow 0.3s ease;
}

div[data-testid="stImage"] img:hover {
    transform: scale(1.015);
    box-shadow:
        0 15px 40px rgba(0, 0, 0, 0.35);
}

/* Input */
div[data-testid="stChatInput"] {
    border-radius: 18px;
}

/* Dividers */
hr {
    border-color: var(--aura-line);
}
/* ============================================================
   🏠 AURA LANDING SCREEN
   ============================================================ */

.aura-landing {
    position: relative;
    text-align: center;
    padding: 70px 20px 35px;
    overflow: hidden;
}

.aura-glow-orb {
    position: absolute;
    width: 280px;
    height: 280px;
    left: 50%;
    top: 25px;
    transform: translateX(-50%);
    background: radial-gradient(
        circle,
        rgba(108, 168, 255, 0.18),
        rgba(168, 140, 255, 0.08),
        transparent 70%
    );
    filter: blur(8px);
    animation: auraGlow 4s ease-in-out infinite;
    pointer-events: none;
}

.aura-logo-large {
    position: relative;
    width: 92px;
    height: 92px;
    margin: 0 auto 20px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;

    background:
        radial-gradient(
            circle at 35% 30%,
            rgba(255,255,255,0.18),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            rgba(108,168,255,0.28),
            rgba(168,140,255,0.25)
        );

    border: 1px solid rgba(150,180,255,0.30);

    box-shadow:
        0 0 35px rgba(108,168,255,0.22),
        inset 0 0 25px rgba(168,140,255,0.08);

    animation: auraPulse 3.5s ease-in-out infinite;
}

.aura-logo-large span {
    font-size: 42px;
    color: #ffffff;
    text-shadow:
        0 0 12px rgba(108,168,255,0.9),
        0 0 28px rgba(168,140,255,0.65);
}

.aura-landing-title {
    position: relative;
    font-size: 54px;
    font-weight: 800;
    letter-spacing: 0.18em;
    color: #f5f7ff;
    margin-bottom: 8px;
}

.aura-landing-subtitle {
    position: relative;
    font-size: 18px;
    color: #aeb9d4;
    margin-bottom: 18px;
}

.aura-description {
    position: relative;
    max-width: 650px;
    margin: 0 auto 20px;
    color: #8f9bb7;
    font-size: 15px;
    line-height: 1.7;
}

.aura-status {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid rgba(87,217,163,0.20);
    background: rgba(87,217,163,0.06);
    color: #a8e8ca;
    font-size: 13px;
}

.aura-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #57d9a3;
    box-shadow: 0 0 10px rgba(87,217,163,0.8);
    animation: statusPulse 2s ease-in-out infinite;
}


/* ============================================================
   ✨ QUICK ACTION CARDS
   ============================================================ */

.aura-quick-actions {
    max-width: 900px;
    margin: 20px auto 30px;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
}

.aura-action-card {
    padding: 20px 15px;
    border-radius: 18px;

    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(162,187,255,0.11);

    text-align: left;

    transition:
        transform 0.25s ease,
        border-color 0.25s ease,
        box-shadow 0.25s ease,
        background 0.25s ease;
}

.aura-action-card:hover {
    transform: translateY(-5px);
    border-color: rgba(108,168,255,0.35);
    background: rgba(108,168,255,0.07);

    box-shadow:
        0 15px 35px rgba(0,0,0,0.20),
        0 0 25px rgba(108,168,255,0.08);
}

.action-icon {
    font-size: 24px;
    margin-bottom: 12px;
}

.action-title {
    color: #f4f7ff;
    font-weight: 650;
    font-size: 15px;
    margin-bottom: 5px;
}

.action-text {
    color: #8f9bb7;
    font-size: 12px;
    line-height: 1.5;
}

/* ============================================================
   ⚡ FUNCTIONAL QUICK ACTION BUTTONS
   ============================================================ */

div[data-testid="stHorizontalBlock"] button {

    min-height: 110px;
    border-radius: 18px;

    border: 1px solid rgba(162,187,255,0.11);
    background: rgba(255,255,255,0.035);

    color: #f4f7ff;

    font-size: 15px;
    font-weight: 650;

    padding: 18px 12px;

    transition:
        transform 0.25s ease,
        border-color 0.25s ease,
        box-shadow 0.25s ease,
        background 0.25s ease;
}

@media (hover: hover) and (pointer: fine) {

    div[data-testid="stHorizontalBlock"] button:hover {

        transform: translateY(-5px);

        border-color: rgba(108,168,255,0.35);

        background: rgba(108,168,255,0.07);

        box-shadow:
            0 15px 35px rgba(0,0,0,0.20),
            0 0 25px rgba(108,168,255,0.08);
    }
}

div[data-testid="stHorizontalBlock"] button:active {
    transform: translateY(-1px);
}


/* ============================================================
   🎬 ANIMATIONS
   ============================================================ */

@keyframes auraGlow {

    0%, 100% {
        transform: translateX(-50%) scale(0.95);
        opacity: 0.65;
    }

    50% {
        transform: translateX(-50%) scale(1.08);
        opacity: 1;
    }
}

@keyframes auraPulse {

    0%, 100% {
        transform: scale(1);
        box-shadow:
            0 0 35px rgba(108,168,255,0.22),
            inset 0 0 25px rgba(168,140,255,0.08);
    }

    50% {
        transform: scale(1.045);
        box-shadow:
            0 0 55px rgba(108,168,255,0.34),
            inset 0 0 35px rgba(168,140,255,0.14);
    }
}

@keyframes statusPulse {

    0%, 100% {
        opacity: 0.65;
        transform: scale(0.9);
    }

    50% {
        opacity: 1;
        transform: scale(1.15);
    }
}


/* ============================================================
   📱 RESPONSIVE DESIGN
   ============================================================ */

/* Tablets / smaller laptops */
@media (max-width: 900px) {

    .aura-landing {
        padding-top: 45px;
        padding-left: 20px;
        padding-right: 20px;
    }

    .aura-landing-title {
        font-size: 42px;
    }

    .aura-landing-subtitle {
        font-size: 14px;
    }

    .aura-quick-actions {
        grid-template-columns: repeat(2, 1fr);
        max-width: 700px;
        gap: 12px;
    }

}


/* Mobile */
@media (max-width: 600px) {

    .aura-landing {
        padding: 30px 15px;
    }

    .aura-landing-title {
        font-size: 36px;
    }

    .aura-landing-subtitle {
        font-size: 13px;
    }

    .aura-description {
        font-size: 13px;
        max-width: 90%;
        margin-left: auto;
        margin-right: auto;
    }

    .aura-quick-actions {
        grid-template-columns: repeat(2, 1fr);
        width: 100%;
        max-width: 100%;
        gap: 10px;
        padding: 0 10px;
        box-sizing: border-box;
    }

    .aura-action-card {
        padding: 16px 12px;
        border-radius: 14px;
    }

    .action-icon {
        font-size: 22px;
        margin-bottom: 8px;
    }

    .action-title {
        font-size: 14px;
    }

    .action-text {
        font-size: 11px;
    }

}


/* Very small phones */
@media (max-width: 380px) {

    .aura-quick-actions {
        grid-template-columns: 1fr;
    }

    .aura-landing-title {
        font-size: 32px;
    }

}


</style>
""", unsafe_allow_html=True)


# ============================================================
# API KEY CHECK
# ============================================================

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY was not found.")
    st.stop()

if not TAVILY_API_KEY:
    st.warning(
        "TAVILY_API_KEY was not found. "
        "Web research will be unavailable."
    )


# ============================================================
# CLIENTS
# ============================================================

groq_client = Groq(
    api_key=GROQ_API_KEY
)

tavily_client = None

if TAVILY_API_KEY:
    tavily_client = TavilyClient(
        api_key=TAVILY_API_KEY
    )


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    return sqlite3.connect(DATABASE)


def initialize_database():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(chat_id) REFERENCES chats(id)
        )
    """)

    conn.commit()
    conn.close()


def create_chat(title="New Chat"):

    now = datetime.now().isoformat()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO chats
        (title, created_at, updated_at)
        VALUES (?, ?, ?)
        """,
        (title, now, now)
    )

    chat_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return chat_id


def get_recent_chats():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, title, created_at, updated_at
        FROM chats
        ORDER BY updated_at DESC
        LIMIT ?
    """, (MAX_CHATS,))

    chats = cursor.fetchall()

    conn.close()

    return chats


def get_chat_messages(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT role, content
        FROM messages
        WHERE chat_id = ?
        ORDER BY id ASC
    """, (chat_id,))

    messages = cursor.fetchall()

    conn.close()

    return [
        {
            "role": role,
            "content": content
        }
        for role, content in messages
    ]


def save_message(chat_id, role, content):

    now = datetime.now().isoformat()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO messages
        (chat_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (chat_id, role, content, now)
    )

    cursor.execute(
        """
        UPDATE chats
        SET updated_at = ?
        WHERE id = ?
        """,
        (now, chat_id)
    )

    conn.commit()
    conn.close()


def delete_chat(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM messages WHERE chat_id = ?",
        (chat_id,)
    )

    cursor.execute(
        "DELETE FROM chats WHERE id = ?",
        (chat_id,)
    )

    conn.commit()
    conn.close()


def get_chat_title(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT title FROM chats WHERE id = ?",
        (chat_id,)
    )

    result = cursor.fetchone()

    conn.close()

    if result:
        return result[0]

    return "AURA Chat"


# ============================================================
# WEB SEARCH
# ============================================================

def web_search(
    query,
    include_images=False
):

    if not tavily_client:
        return {
            "results":[],
            "images":[]

        } 

    response = tavily_client.search(
        query=query,
        max_results=5,
        include_images=include_images
    )

    return {
        "results":response.get(
        "results",
        []
    ),
    "images": response.get(
        "images",
        []
    )
    }


def format_search_results(results):

    if not results:
        return "No web search results were found."

    formatted = []

    for index, result in enumerate(
        results,
        start=1
    ):

        formatted.append(
            f"""
SOURCE {index}

Title:
{result.get("title", "Untitled")}

URL:
{result.get("url", "")}

Content:
{result.get("content", "")}
"""
        )

    return "\n".join(formatted)


# ============================================================
# INITIALIZE DATABASE
# ============================================================

initialize_database()


# ============================================================
# SESSION STATE
# ============================================================

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None

if "ai_mode" not in st.session_state:
    st.session_state.ai_mode = "Online"
if "document_text" not in st.session_state:
    st.session_state.document_text = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

if "document_summary" not in st.session_state:
    st.session_state.document_summary = None

if "quick_action" not in st.session_state:
    st.session_state.quick_action = None

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🤖 AURA")

    st.caption(
        "AI Universal Real-world Assistant"
    )

    st.divider()

    # --------------------------------------------------------
    # DOCUMENT UPLOAD
    # --------------------------------------------------------

    st.subheader("📄 Documents")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type=["pdf"]
    )

    if uploaded_file is not None:

        try:

            import tempfile

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getbuffer()
                )

                temp_path = temp_file.name


            document_text = extract_pdf_text(
                temp_path
            )


            st.session_state.document_text = (
                document_text
            )

            st.session_state.document_name = (
                uploaded_file.name
            )


            st.success(
                "✅ Document loaded"
            )

            st.caption(
                f"📄 {uploaded_file.name}"
            )

            st.caption(
                f"Characters extracted: "
                f"{len(document_text):,}"
            )


            # ------------------------------------------------
            # SUMMARIZE DOCUMENT
            # ------------------------------------------------

            if st.button(
                "📝 Summarize Document",
                use_container_width=True
            ):

                if st.session_state.document_text:

                    with st.status(
                        "📝 AURA is preparing your document...",
                        expanded=True
                    ) as status:

                        st.write(
                            "📚 Splitting the document into sections..."
                        )

                        try:

                            summary = summarize_document(
                                groq_client,
                                st.session_state.document_text
                            )

                            st.write(
                                "🧠 Building the final summary..."
                            )

                            st.session_state.document_summary = (
                                summary
                            )

                            status.update(
                                label="✅ Document summary ready!",
                                state="complete"
                            )

                        except Exception as e:

                            status.update(
                                label="❌ Summarization failed",
                                state="error"
                            )

                            st.error(
                                str(e)
                            )


        except Exception as e:

            st.error(
                "❌ Could not read this PDF."
            )

            st.code(
                str(e)
            )

    # --------------------------------------------------------
    # AI ENGINE
    # --------------------------------------------------------

    st.subheader("🧠 AI Engine")

    ai_mode = st.radio(
        "Choose AI engine:",
        [
            "🟢 Online — Groq",
            "⚫ Offline — Ollama"
        ],
        index=(
            0
            if st.session_state.ai_mode == "Online"
            else 1
        )
    )

    if ai_mode.startswith("🟢"):

        st.session_state.ai_mode = "Online"

        st.success("Online: Groq")

    else:

        st.session_state.ai_mode = "Offline"

        st.info("Offline: Ollama")

    st.divider()

    # --------------------------------------------------------
    # NEW CHAT
    # --------------------------------------------------------

    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        st.session_state.current_chat_id = None

        st.rerun()

    st.divider()

    # --------------------------------------------------------
    # RECENT CHATS
    # --------------------------------------------------------

    st.subheader("📚 Recent Chats")

    recent_chats = get_recent_chats()

    if not recent_chats:

        st.caption("No previous chats yet.")

    else:

        for chat in recent_chats:

            chat_id = chat[0]
            title = chat[1]

            col1, col2 = st.columns([4, 1])

            with col1:

                if st.button(
                    title,
                    key=f"open_{chat_id}",
                    use_container_width=True
                ):

                    st.session_state.current_chat_id = chat_id

                    st.rerun()

            with col2:

                if st.button(
                    "🗑️",
                    key=f"delete_{chat_id}"
                ):

                    delete_chat(chat_id)

                    if (
                        st.session_state.current_chat_id
                        == chat_id
                    ):
                        st.session_state.current_chat_id = None

                    st.rerun()

# ============================================================
# CURRENT CHAT
# ============================================================

current_chat_id = (
    st.session_state.current_chat_id
)

if current_chat_id:

    current_messages = get_chat_messages(
        current_chat_id
    )

else:

    current_messages = []


# ============================================================
# 🏠 AURA MAIN UI — V0.9.7
# ============================================================

if current_chat_id:

    current_title = get_chat_title(
        current_chat_id
    )

    st.html(
    f"""
    <div class="aura-chat-header">

        <div class="aura-brand-small">

            <span class="aura-symbol">✦</span>

            <div>
                <div class="aura-name">
                    AURA
                </div>

                <div class="aura-subtitle">
                    AI Universal Real-world Assistant
                </div>
            </div>

        </div>

        <div class="aura-online">
            <span></span>
            Online
        </div>

    </div>
    """
)

    st.html(
    f"""
    <div class="aura-conversation-title">
        💬 {current_title}
    </div>
    """
)

else:

    # ========================================================
    # ✦ AURA LANDING SCREEN
    # ========================================================

    st.html(
    textwrap.dedent("""
        <div class="aura-landing">

            <div class="aura-glow-orb"></div>

            <div class="aura-logo-large">
                <span>✦</span>
            </div>

            <div class="aura-landing-title">
                AURA
            </div>

            <div class="aura-landing-subtitle">
                AI Universal Real-world Assistant
            </div>

            <div class="aura-description">
                Your intelligent assistant for
                research, documents, visuals and everyday questions.
            </div>

            <div class="aura-status">
                <span class="aura-status-dot"></span>
                AI Engine Online
            </div>

        </div>
    """)
)

    # ========================================================
    # QUICK ACTION CARDS
    # ========================================================

# ============================================================
# ⚡ FUNCTIONAL QUICK ACTIONS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button(
        "🌐\nResearch",
        key="quick_research",
        use_container_width=True
    ):
        st.session_state.quick_action = "web"
        st.toast("🌐 Research mode selected", icon="🌐")

with col2:
    if st.button(
        "📄\nDocuments",
        key="quick_documents",
        use_container_width=True
    ):
        st.session_state.quick_action = "document"
        st.toast("📄 Document mode selected", icon="📄")

with col3:
    if st.button(
        "🖼️\nVisuals",
        key="quick_visuals",
        use_container_width=True
    ):
        st.session_state.quick_action = "visual"
        st.toast("🖼️ Visual search selected", icon="🖼️")

with col4:
    if st.button(
        "🎤\nVoice",
        key="quick_voice",
        use_container_width=True
    ):
        st.session_state.quick_action = "voice"
        st.toast("🎤 Voice input ready", icon="🎤")

# ============================================================
# 🎯 ACTIVE AURA MODE
# ============================================================

active_mode = st.session_state.quick_action

if active_mode == "web":

    st.info(
        "🌐 **Research Mode Active** — "
        "AURA will research current web information."
    )

elif active_mode == "document":

    st.info(
        "📄 **Document Mode Active** — "
        "Upload a PDF and chat with your document."
    )

elif active_mode == "visual":

    st.info(
        "🖼️ **Visual Mode Active** — "
        "Ask AURA for images and visual results."
    )

elif active_mode == "voice":

    st.info(
        "🎤 **Voice Mode Active** — "
        "Use the microphone to speak with AURA."
    )

# ============================================================
# DISPLAY MESSAGES
# ============================================================

for message in current_messages:

    with st.chat_message(
        message["role"]
    ):

        st.write(
            message["content"]
        )


# ============================================================
# DOCUMENT SUMMARY DISPLAY
# ============================================================

# ============================================================
# DOCUMENT SUMMARY DISPLAY
# ============================================================

if st.session_state.document_summary:

    with st.expander(
        "📝 Document Summary",
        expanded=False
    ):

        st.markdown(
            st.session_state.document_summary
        )


# ============================================================
# CHAT INPUT
# ============================================================

voice_text=""
voice_audio = st.audio_input(
    "🎤 Speak to AURA"
)
if voice_audio is not None:

    with st.spinner("🎙️ AURA is transcribing..."):

        voice_text = transcribe_audio(
            groq_client,
            voice_audio
        )

    st.caption(
        f"🎤 You said: {voice_text}"
    )




user_message = st.chat_input(
    "Message AURA anything..."
)



if user_message or voice_text.strip():
    if not user_message and voice_text.strip():
        user_message = voice_text

    # ========================================================
    # CREATE CHAT
    # ========================================================

    if st.session_state.current_chat_id is None:

        title = user_message.strip()

        if len(title) > 35:
            title = title[:35] + "..."

        new_chat_id = create_chat(title)

        st.session_state.current_chat_id = new_chat_id

        current_chat_id = new_chat_id

    else:

        current_chat_id = (
            st.session_state.current_chat_id
        )


    # ========================================================
    # SAVE USER MESSAGE
    # ========================================================

    save_message(
        current_chat_id,
        "user",
        user_message
    )


    # ========================================================
    # DISPLAY USER MESSAGE
    # ========================================================

    with st.chat_message("user"):

        st.write(user_message)


    # ========================================================
    # GET CONVERSATION
    # ========================================================

    conversation = get_chat_messages(
        current_chat_id
    )


    # ========================================================
    # DECIDE TOOL
    # ========================================================

    with st.status(
        "🧠 AURA is deciding what it needs..."
    ):

        decision = decide_tool(
            groq_client,
            user_message
        )
    # ========================================================
    # 🎯 APPLY AURA MODE
    # ========================================================

    active_mode = st.session_state.quick_action

    if active_mode == "visual":

        decision = "visual"

    elif active_mode == "document":

        decision = "document"

    elif active_mode == "web":

        decision = "web"


    
    # ========================================================
    # SHOW DECISION
    # ========================================================

    if decision == "web":

        st.info(
            "🌐 **Web Research** — "
            "AURA is checking current information..."
        )
    elif decision == "document":
        st.info(
        "📄 **Document Q&A** — "
        "AURA is reading the uploaded document..."
    )

    else:

        st.success(
            "🧠 **AURA Knowledge** — "
            "No web search needed."
        )


    # ========================================================
    # AI RESPONSE
    # ========================================================

    with st.chat_message("assistant"):

        spinner_message=(
            "⚫ AURA-Ollama is thinking..."
            if st.session_state.ai_mode == "Offline"
            else "🚀 AURA is processing your request...."

        )

        with st.spinner(spinner_message):
            #"🚀 AURA is processing your request...."
         

            try:
                # ====================================================
                # 🖼️ VISUAL ROUTE
                # ====================================================

                if decision == "visual":

                    if not tavily_client:

                        st.error(
                            "Visual search is unavailable "
                            "because TAVILY_API_KEY is missing."
                        )

                        st.stop()


                    with st.status(
                        "🖼️ Finding visual results..."
                    ):

                        search_data = web_search(
                            user_message,
                            include_images=True
                        )

                    image_results = search_data.get(
                        "images",
                        []
                    )


                    if image_results: 

                        st.markdown(
                            "### 🖼️ Visual Results"
                        )

                        cols = st.columns(3)

                        for index, image_url in enumerate(
                            image_results[:6]
                        ):

                            with cols[index % 3]:

                                st.image(
                                    image_url,
                                    use_container_width=True
                                )

                                st.caption(
                                    f"Visual result {index + 1}"
                                )

                        else:

                            st.warning(
                                "No images were found "
                                "for this request."
                            )

                    #st.session_state.quick_action = None





                # ====================================================
                # WEB ROUTE
                # ====================================================

                if decision == "web":

                    if not tavily_client:

                        st.error(
                            "Web research is unavailable "
                            "because TAVILY_API_KEY is missing."
                        )

                        st.stop()


                    # ====================================================
                    # 🖼️ CHECK IF USER REQUESTED IMAGES
                    # ====================================================

                    image_keywords = [
                        "image",
                        "images",
                        "photo",
                        "photos",
                        "picture",
                        "pictures",
                        "visual",
                        "visuals"
                    ]

                    wants_images = any(
                        keyword in user_message.lower()
                        for keyword in image_keywords
                    )


                    # ====================================================
                    # 🌐 WEB SEARCH
                    # ====================================================

                    with st.status(
                        "🌐 Searching current sources..."
                    ):

                        search_data = web_search(
                            user_message,
                            include_images=wants_images
                        )

                        results = search_data["results"]

                        image_results = search_data.get(
                            "images",
                            []
                        )

                        search_context = (
                            format_search_results(
                                results
                            )
                        )


                    # ====================================================
                    # 🖼️ OPTIONAL WEB IMAGES
                    # ====================================================

                    if wants_images and image_results:

                        #if wants_images and image_results:

                        st.markdown(
                            "### 🖼️ Related Images"
                        )

                        cols = st.columns(3)

                        for index, image_url in enumerate(
                            image_results[:6]
                        ):

                            with cols[index % 3]:

                                st.image(
                                    image_url,
                                    use_container_width=True
                                )

                                st.caption(
                                    f"Related image {index + 1}"
                                )


                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are AURA. "
                                "Answer accurately and concisely. "
                                "The user requested current information. "
                                "Use the provided web sources as your "
                                "primary evidence. Do not invent facts. "
                                "If sources disagree, say so."
                            )
                        }
                    ] 
                    # ------------------------------------------------------------
                    # DOCUMENT CONTEXT
                    # ------------------------------------------------------------

                    if st.session_state.document_summary:

                        messages.append(
                            {
                                "role": "system",
                                "content": (
                                    "A document has been uploaded and summarized. "
                                    "Use the following document summary when answering "
                                    "questions related to the document. "
                                    "Do not invent information that is not supported "
                                    "by the summary.\n\n"
                                    "DOCUMENT SUMMARY:\n"
                                    + st.session_state.document_summary
                                )
                            }
                        )

                    

                    messages.extend(
                        conversation
                    )

                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "CURRENT WEB SOURCES:\n\n"
                                + search_context
                            )
                        }
                    )


                    response = (
                        groq_client
                        .chat
                        .completions
                        .create(
                            model="openai/gpt-oss-20b",
                            messages=messages,
                            temperature=0.1
                        )
                    )


                    answer = (
                        response
                        .choices[0]
                        .message
                        .content
                    )


                    st.write(answer)


                    # ------------------------------------------------
                    # SOURCES
                    # ------------------------------------------------

                    if results:

                        st.divider()

                        st.markdown(
                            "**🌐 Sources used**"
                        )

                        for index, source in enumerate(
                            results,
                            start=1
                        ):

                            title = source.get(
                                "title",
                                "Source"
                            )

                            url = source.get(
                                "url",
                                ""
                            )

                            st.markdown(
                                f"{index}. [{title}]({url})"
                            )
                elif decision == "document":

                    # ====================================================
                    # DOCUMENT ROUTE
                    # ====================================================

                    document_text = (
                        st.session_state.document_text
                    )
                    document_chunks = split_text_into_chunks(
                        document_text
                    )
                    relevant_chunks = retrieve_relevant_chunks(
                     user_message,document_chunks,
                     top_k=2
                    )


                    if not document_text:

                        st.error(
                            "📄 No document is currently loaded."
                        )

                        st.stop()


                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are AURA, answering a question "
                                "about an uploaded document. "
                                "Use ONLY the provided document content "
                                "to answer the user's question. "
                                "Do not invent information. "
                                "If the answer cannot be found in the "
                                "document, clearly say that it is not "
                                "available in the document.\n\n"
                                "RELEVANT DOCUMENT CONTENT:\n\n"
                                + "\n\n---\n\n".join(
                                   relevant_chunks 
                                )

                            )
                        }
                    ]


                    messages.extend(
                        conversation
                    )


                    # ------------------------------------------------
                    # ONLINE → GROQ
                    # ------------------------------------------------

                    if (
                        st.session_state.ai_mode
                        == "Online"
                    ):

                        response = (
                            groq_client
                            .chat
                            .completions
                            .create(
                                model="openai/gpt-oss-20b",
                                messages=messages,
                                temperature=0.2
                            )
                        )

                        answer = (
                            response
                            .choices[0]
                            .message
                            .content
                        )


                    # ------------------------------------------------
                    # OFFLINE → OLLAMA
                    # ------------------------------------------------

                    else:

                        response = ollama.chat(
                            model=OLLAMA_MODEL,
                            messages=messages
                        )

                        answer = (
                            response[
                                "message"
                            ][
                                "content"
                            ]
                        )


                    st.write(answer)


                

                # ====================================================
                # DIRECT ROUTE
                # ====================================================

                else:

                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are AURA, an accurate and "
                                "concise AI assistant. "
                                "Use previous conversation context "
                                "for follow-up questions. "
                                "Do not invent facts."
                            )
                        }
                    ]

                    messages.extend(
                        conversation
                    )


                    # ------------------------------------------------
                    # ONLINE → GROQ
                    # ------------------------------------------------

                    if (
                        st.session_state.ai_mode
                        == "Online"
                    ):

                        response = (
                            groq_client
                            .chat
                            .completions
                            .create(
                                model="openai/gpt-oss-20b",
                                messages=messages,
                                temperature=0.2
                            )
                        )


                        answer = (
                            response
                            .choices[0]
                            .message
                            .content
                        )


                    # ------------------------------------------------
                    # OFFLINE → OLLAMA
                    # ------------------------------------------------

                    else:

                        response = ollama.chat(
                            model=OLLAMA_MODEL,
                            messages=messages
                        )

                        answer = (
                            response[
                                "message"
                            ][
                                "content"
                            ]
                        )


                    st.write(answer)


                # ====================================================
                # SAVE ANSWER
                # ====================================================

                save_message(
                    current_chat_id,
                    "assistant",
                    answer
                )


            except Exception as e:

                st.error(
                    "AURA couldn't generate a response."
                )

                st.exception(e)