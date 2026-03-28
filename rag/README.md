# 📄 PDF Buddy — RAG Summarization App

Upload a PDF → get an **instant structured summary** → ask **any question** about the document using RAG.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

### 3. Open in your browser
Streamlit will print a local URL (usually `http://localhost:8501`).

---

## 🔑 LLM Options

| Option | Pros | Cons |
|--------|------|------|
| **Gemini (API)** | Fast, high quality, no GPU needed | Requires a free API key |
| **TinyLlama (Local)** | Fully offline | Slower, lower quality, needs ~2GB RAM |

Get a free Gemini API key at: https://aistudio.google.com/

---

## 📁 Project Structure

```
pdf_buddy/
├── app.py              ← Streamlit UI (upload, summarize, chat)
├── rag_engine.py       ← Document processing + RAG logic
├── llm_providers.py    ← Gemini / TinyLlama wrappers
├── requirements.txt    ← Python dependencies
└── README.md
```

---

## 🧠 How It Works

1. **Upload** — PyPDF2 extracts text from your PDF
2. **Chunk** — Text is split into 800-char overlapping chunks (100-char overlap)
3. **Embed** — Each chunk is embedded with `all-MiniLM-L6-v2` via SentenceTransformers
4. **Index** — Embeddings stored in a FAISS flat L2 index
5. **Summarize** — First 6,000 chars sent to LLM with a structured summary prompt
6. **Q&A** — User question is embedded → top-4 chunks retrieved → passed to LLM as context

---

## 🌐 Deploying (Google Colab)

```python
# Install
!pip install -r requirements.txt
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb

# Run Streamlit in background
import subprocess, threading, time
threading.Thread(target=lambda: subprocess.run(
    ['streamlit', 'run', 'app.py', '--server.port', '8501']
), daemon=True).start()
time.sleep(10)

# Public URL
!cloudflared tunnel --url http://localhost:8501
```
