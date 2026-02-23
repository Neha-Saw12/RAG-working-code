# 🚀 Advanced RAG Chatbot System

A production-grade intelligent document analysis and question-answering system built with **Django, LangChain, OpenAI, and Qdrant**.

---

## ⚡ Quick Start (5 Minutes)

1. **Setup**: Run `python -m venv venv` and `venv\Scripts\activate`.
2. **Install**: `pip install -r backend/requirements.txt`.
3. **Configure**: Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`.
4. **Qdrant**: Start the vector DB with `docker-compose up -d`.
5. **Run**: `python backend/manage.py runserver 0.0.0.0:8080`.
6. **Open**: [http://localhost:8080](http://localhost:8080)

---

## ✨ Key Features

- **Hybrid Search**: Combines Dense Vector (OpenAI) + Sparse BM25 search.
- **Figure/Table-Aware**: Intelligent detection and retrieval of figures and tables.
- **Persistent Chat**: Continuous conversation history saved in SQLite.
- **Modern UI**: Clean, responsive frontend with real-time performance metrics.
- **Source Citations**: Automatic tracking of file names and page numbers.

---

## 📁 Directory Structure

```text
sample-rag/
├── backend/                # Django Backend (Core RAG System)
│   ├── config/             # Django Settings & URLs
│   ├── core/               # Application Models & Views
│   ├── rag/                # Advanced RAG Pipeline Modules
│   └── uploads/            # Storage for uploaded PDFs
├── frontend/               # Modern HTML/CSS/JS Interface
├── docker-compose.yml      # Infrastructure (Qdrant)
├── .env.example            # Configuration Template
└── README.md               # Complete Documentation
```

---

## 🔄 RAG Pipeline

1. **Ingestion**: PDF Upload → Text Extraction → Smart Chunking (1000 tokens).
2. **Indexing**: OpenAI Embeddings → Qdrant Vector DB + BM25 Sparse Index.
3. **Retrieval**: Hybrid Search → Figure/Table Context Expansion.
4. **Generation**: Prompt Engineering → GPT-4o → Answer with Sources.

---

## 📊 Terminal Metrics & Monitoring

The system logs real-time performance data to your terminal, including:
- **Retrieval Latency**: Time taken to search dense and sparse indices.
- **LLM Performance**: GPT-4o response time and token usage.
- **Success Indicators**: Page numbers and confidence scores.

---

## 🔐 Configuration (`.env`)

- `OPENAI_API_KEY`: Your OpenAI Secret Key.
- `QDRANT_URL`: URL for the vector database (default: http://localhost:6333).
- `CHUNK_SIZE`: Default 1000 tokens for optimal context.

---

## 🐛 Troubleshooting

- **Proxy Errors**: If you see `proxies` issues, ensure `httpx<0.28`.
- **404/Missing Input**: Hard refresh (Ctrl+Shift+R) to clear CSS cache.
- **Qdrant Down**: Check Docker Status with `docker ps`.

---

**Version**: 1.0.1  
**Last Updated**: February 2026  
**Status**: Production-Ready ✅
