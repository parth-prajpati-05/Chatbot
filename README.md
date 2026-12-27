# StudyBuddy Chatbot

A multi-turn AI chatbot powered by the Google Gemini API (`google-genai`) and Flask, with sliding-window context management, a custom system prompt, error handling, and a clean web UI.

## Features

- **Real LLM backend** (`POST /chat`) using Google's `google-genai` SDK
- **Multi-turn conversation memory** keyed by `conversation_id`
- **Context window management** via sliding-window truncation (`MAX_TURNS`, default `10` turns = `20` messages), with live turn/trim status shown in the UI and bounded server-side storage
- **Custom persona** (`StudyBuddy`, a patient programming tutor) configured via `system_instruction`
- **Resilient error handling** for timeouts, rate limits (429), invalid API keys, missing keys, network issues, blocked/empty responses, and invalid input
- **Environment-based secrets** (`.env` is git-ignored; `.env.example` provides the template)
- **Web chat UI** served from `static/index.html` with typing indicator, New Chat reset, character counter, and safe formatting for code blocks

## Structure

```text
chatbot/
├── app.py            # Flask routes and error handling
├── llm.py            # Gemini client, call wrapper, and system prompt
├── memory.py         # Per-conversation history and context window truncation
├── static/
│   └── index.html    # Chat UI
├── .env              # Your API key (never commit)
├── .env.example      # Environment variable template
├── .gitignore        # Excludes .env, .venv/, __pycache__/
├── requirements.txt  # Python dependencies
└── README.md
```

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure your API key:

   ```bash
   # Copy .env.example to .env and paste your Google AI Studio key
   copy .env.example .env   # Windows
   cp .env.example .env     # macOS / Linux
   ```

   Edit `.env`:

   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_FALLBACK_MODELS=gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.5-flash
   MAX_TURNS=10
   ```

## Run

```bash
python app.py
```

Open <http://127.0.0.1:5000> in your browser.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Serves the chat UI (`static/index.html`) |
| `POST` | `/chat` | Body: `{"conversation_id": "...", "message": "..."}` → returns `{"reply": "...", "context": {...}}` |
| `DELETE` | `/chat/<conversation_id>` | Clears stored history for a conversation |
| `GET` | `/health` | Returns server status, configured model, `max_turns`, and whether `GEMINI_API_KEY` is set |

## Context Window Management

Each conversation stores user/model turns in memory in `memory.py`. Before each API call, only the most recent `MAX_TURNS` turns (user message + assistant reply pairs) are sent to Gemini. After a successful turn is saved, older turns beyond `MAX_TURNS` are pruned so memory usage stays bounded. Failed API calls are **not** saved into conversation history.
