# Shopping Chatbot

A conversational chatbot for an e-commerce mobile application. Users chat with it to find products, compare options, and get decision help — powered by Gemini and a FAISS-backed product index (Retrieval-Augmented Generation).

## Features

- Natural-language product search and comparison
- Retrieval-Augmented Generation over a FAISS product index
- Multi-turn conversation with session memory
- Suggested follow-up questions
- Product grouping and side-by-side comparison
- Language mirroring (responds in the user's language)

## Project Structure

```
chatbot-project/
├── main.py                 # FastAPI entry point
├── config.py               # Shared configuration
├── requirements.txt        # Python dependencies
├── chat/                   # Core chatbot logic
│   ├── routes.py           # Chat API endpoints
│   ├── models.py           # Pydantic request/response models
│   ├── prompts.py          # Prompt templates (compare, decision, summary, ...)
│   ├── rag_search.py       # RAG retrieval over the product index
│   ├── search.py           # Query helpers
│   ├── services.py         # Business logic
│   ├── session.py          # Conversation session memory
│   ├── build_index.py      # FAISS index builder
│   └── index_builder.py    # Index maintenance
├── auth/                   # Auth middleware
└── security/               # Rate limiting, input validation
```

## Getting Started

### 1. Set up the environment

```bash
git clone <your-repo-url>
cd chatbot-project

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Required:

- `GEMINI_API_KEY` — for the chat LLM
- `MSSQL_*` — product catalog database
- `SESSION_SECRET_KEY` — random string

### 3. Build the product index

```bash
python chat/build_index.py
```

### 4. Run the server

```bash
uvicorn main:app --reload --port 8002
```

Open [http://localhost:8002/docs](http://localhost:8002/docs).

## Main endpoint

`POST /chat` — send a user message + session id; get back a structured response containing matching products, a natural-language answer, and suggested follow-ups.

## License

MIT
