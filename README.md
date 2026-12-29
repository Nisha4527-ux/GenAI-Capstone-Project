
# GenAI Study & Career Assistant

An AI-powered application combining Generative AI, prompt engineering, Retrieval-Augmented Generation (RAG), tool calling, and AI agents.

## Features

- Gemini-powered conversational chatbot
- General, Study, Career and Coding assistant modes
- PDF upload and text extraction
- Keyword-based document retrieval for RAG
- Calculator tool
- SQLite persistent memory
- GitHub profile API integration
- Conversation history

## Technologies

Python, Streamlit, Google Gemini API, PyPDF, SQLite, Requests.

## Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Assistant Mode and Prompt]
    C --> D[Gemini AI Agent]
    D --> E{Choose Action}
    E --> F[Calculator]
    E --> G[SQLite Memory]
    E --> H[GitHub API]
    E --> I[PDF Retrieval]
    I --> J[Text Extraction]
    J --> K[Text Chunking]
    K --> L[Relevant Context]
    L --> D
    F --> M[Result]
    G --> M
    H --> M
    D --> M
    M --> B
```

## Installation

1. Clone the repository.
2. Install Python 3.12.
3. Create a virtual environment:

```bash
py -3.12 -m venv venv
```

4. Install dependencies:

```bash
venv\Scripts\python.exe -m pip install -r requirements.txt
```

5. Configure the `GEMINI_API_KEY` environment variable.
6. Start the application:

```bash
venv\Scripts\python.exe -m streamlit run app.py
```

## Project Structure

```text
GenAI-Capstone-Project/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Testing

Tested chatbot responses, assistant modes, calculator operations, PDF question answering and document retrieval.

## Learning Outcomes

- Generative AI application development
- Prompt engineering
- RAG and document processing
- Gemini API integration
- Tool calling and AI agents
- Persistent memory and external API integration
