
import os
import re
import sqlite3
from pathlib import Path

import requests
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
DB_PATH = Path(__file__).with_name("capstone_memory.db")

# ---------- PROMPT ENGINEERING ----------

MODES = {
    "General Assistant": "You are a helpful general-purpose AI assistant.",
    "Study Assistant": "You are a friendly study assistant. Explain concepts in simple English and give examples.",
    "Career Assistant": "You are a career guidance assistant. Help with resumes, interviews, skills and career planning.",
    "Coding Assistant": "You are a beginner-friendly coding assistant. Explain code step by step and provide practical examples."
}


# ---------- PERSISTENT MEMORY TOOL ----------

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                note TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_note(note: str) -> str:
    """Save a note in the assistant's persistent memory."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO notes (note) VALUES (?)",
            (note,)
        )
    return f"Note saved successfully: {note}"


def get_saved_notes() -> str:
    """Retrieve previously saved notes."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT note, created_at FROM notes ORDER BY id DESC LIMIT 10"
        ).fetchall()

    if not rows:
        return "No saved notes found."

    return "\n".join(
        f"- {note} (saved: {date})"
        for note, date in rows
    )


# ---------- CALCULATOR TOOL ----------

def calculate(operation: str, a: float, b: float) -> str:
    """Calculate using add, subtract, multiply or divide."""
    operations = {
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "multiply": lambda: a * b,
        "divide": lambda: a / b if b != 0 else "Cannot divide by zero"
    }

    if operation not in operations:
        return "Unsupported operation."

    return str(operations[operation]())


# ---------- EXTERNAL API TOOL ----------

def get_github_profile(username: str) -> str:
    """Retrieve public GitHub profile information."""
    try:
        response = requests.get(
            f"https://api.github.com/users/{username.strip()}",
            headers={"Accept": "application/vnd.github+json"},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

        return (
            f"Name: {data.get('name')}\n"
            f"Username: {data.get('login')}\n"
            f"Public repositories: {data.get('public_repos')}\n"
            f"Profile: {data.get('html_url')}"
        )

    except requests.RequestException as error:
        return f"GitHub API error: {error}"


# ---------- RAG: PDF EXTRACTION AND RETRIEVAL ----------

def extract_pdf_text(pdf_file):
    reader = PdfReader(pdf_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"[Page {page_number}]\n{text}")

    return "\n".join(pages)


def split_text(text, chunk_size=900, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def retrieve_relevant_chunks(question, chunks, top_k=3):
    question_words = set(re.findall(r"\w+", question.lower()))

    stop_words = {
        "what", "when", "where", "which", "who", "why",
        "how", "the", "and", "for", "are", "was", "is",
        "this", "that", "with", "from", "can", "you"
    }

    question_words -= stop_words

    if not question_words:
        return []

    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(re.findall(r"\w+", chunk.lower()))
        score = len(question_words & chunk_words)

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    return [
        chunk for score, chunk in scored_chunks[:top_k]
    ]


# ---------- CREATE AI AGENT ----------

def create_agent(client, mode):
    instructions = f"""
    {MODES[mode]}

    You are an AI assistant with access to tools.

    Use the calculator for mathematical calculations.
    Use save_note when the user asks to save or remember something.
    Use get_saved_notes when the user asks about saved information.
    Use get_github_profile when the user requests public GitHub profile details.

    Select tools when appropriate. Do not claim an action succeeded unless
    the tool has returned a successful result.

    When document context is provided, answer document questions using
    that context. If the answer is not in the retrieved context, say so.
    """

    return client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=instructions,
            tools=[
                calculate,
                save_note,
                get_saved_notes,
                get_github_profile
            ]
        )
    )


# ---------- STREAMLIT INTERFACE ----------

st.set_page_config(
    page_title="GenAI Capstone Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 GenAI Study & Career Assistant")
st.write(
    "One AI application combining Gemini, prompt engineering, "
    "RAG, tools and AI agents."
)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    st.error("GEMINI_API_KEY is missing. Configure your Gemini API key.")
    st.stop()

client = genai.Client(api_key=api_key)
init_db()

# Sidebar
with st.sidebar:
    st.header("Assistant Settings")

    selected_mode = st.selectbox(
        "Choose assistant mode",
        list(MODES.keys())
    )

    st.divider()

    st.subheader("Upload a PDF for RAG")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if st.button("Process PDF", use_container_width=True):
        if uploaded_file:
            with st.spinner("Extracting and processing PDF..."):
                try:
                    pdf_text = extract_pdf_text(uploaded_file)

                    if not pdf_text.strip():
                        st.error("No readable text found in this PDF.")
                    else:
                        st.session_state.pdf_chunks = split_text(pdf_text)
                        st.session_state.pdf_name = uploaded_file.name
                        st.success("PDF processed successfully!")

                except Exception as error:
                    st.error(f"PDF processing error: {error}")
        else:
            st.warning("Please upload a PDF first.")

    if st.session_state.get("pdf_name"):
        st.caption(f"Loaded: {st.session_state.pdf_name}")

    st.divider()

    st.subheader("Agent Tools")
    st.write("🧮 Calculator")
    st.write("🧠 SQLite Memory")
    st.write("🌐 GitHub API")
    st.write("📄 PDF Retrieval")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_chat = create_agent(
            client, selected_mode
        )
        st.session_state.agent_mode = selected_mode
        st.rerun()


# Recreate agent when assistant mode changes
if (
    "agent_chat" not in st.session_state
    or st.session_state.get("agent_mode") != selected_mode
):
    st.session_state.agent_chat = create_agent(
        client, selected_mode
    )
    st.session_state.agent_mode = selected_mode
    st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = []


# Display conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
prompt = st.chat_input("Ask your AI assistant anything...")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    full_prompt = prompt

    # Retrieve relevant PDF context when available
    if st.session_state.pdf_chunks:
        relevant_chunks = retrieve_relevant_chunks(
            prompt,
            st.session_state.pdf_chunks
        )

        if relevant_chunks:
            context = "\n\n".join(relevant_chunks)

            full_prompt = f"""
            The following information was retrieved from the uploaded PDF.

            DOCUMENT CONTEXT:
            {context}

            USER QUESTION:
            {prompt}

            Answer using the document context when relevant.
            """

    with st.chat_message("assistant"):
        with st.spinner("AI assistant is thinking..."):
            try:
                response = st.session_state.agent_chat.send_message(
                    full_prompt
                )

                answer = response.text or (
                    "The assistant completed the request but returned no text."
                )

            except Exception as error:
                answer = f"An error occurred: {error}"

        st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
