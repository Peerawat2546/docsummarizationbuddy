"""RAG Engine - loads PDFs, chunks, embeds, retrieves, and generates answers."""
from typing import List, Tuple

import faiss
import PyPDF2
from sentence_transformers import SentenceTransformer


class SimpleRAG:
    def __init__(self, llm_provider, embedding_model: str = "all-MiniLM-L6-v2"):
        print("Initialising RAG engine...")
        self.llm = llm_provider
        self.embedder = SentenceTransformer(embedding_model)
        self.chunks: List[str] = []
        self.index = None
        self.full_text: str = ""
        print("RAG engine ready!")

    def load_pdf(self, pdf_file) -> str:
        reader = PyPDF2.PdfReader(pdf_file)
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text.strip())
        return "\n\n".join(pages)

    def load_txt(self, txt_file) -> str:
        return txt_file.read().decode("utf-8")

    def chunk_text(self, text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += chunk_size - overlap
        return chunks

    def process_document(self, text: str):
        self.full_text = text
        self.chunks = self.chunk_text(text)
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype("float32"))

    def retrieve(self, question: str, top_k: int = 4) -> List[Tuple[str, float]]:
        q_emb = self.embedder.encode([question]).astype("float32")
        distances, indices = self.index.search(q_emb, top_k)
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            similarity = round(1 / (1 + dist), 4)
            results.append((self.chunks[idx], similarity))
        return results

    def summarize(self) -> str:
        sample = self.full_text[:6000]
        total_chars = len(self.full_text)
        prompt = (
            "You are an expert document analyst. Read the following document excerpt and produce a clear, well-structured summary.\n\n"
            "Document excerpt (" + str(total_chars) + " characters total, showing first portion):\n"
            '"""\n'
            + sample
            + '\n"""\n\n'
            "Please provide:\n"
            "1. **Overview** - What is this document about? (2-3 sentences)\n"
            "2. **Key Topics** - The main subjects or sections covered (bullet points)\n"
            "3. **Key Findings / Main Points** - The most important information or conclusions\n"
            "4. **Who Should Read This** - The intended audience or use case\n\n"
            "Be concise but thorough. Use markdown formatting."
        )
        return self.llm.generate(prompt)

    def ask(self, question: str, chat_history: list = None, top_k: int = 4) -> dict:
        """
        Answer a question using retrieved context + conversation history.
        chat_history: list of {"role": "user"|"assistant", "content": str}
        """
        retrieved = self.retrieve(question, top_k=top_k)
        context = "\n\n---\n\n".join([chunk for chunk, _ in retrieved])

        # Build conversation history string (last 6 messages to keep prompt short)
        history_text = ""
        if chat_history:
            recent = chat_history[-6:]
            for msg in recent:
                role = "User" if msg["role"] == "user" else "Assistant"
                # Strip HTML tags from assistant messages before feeding back
                content = msg["content"]
                import re
                content = re.sub(r"<[^>]+>", "", content).strip()
                history_text += role + ": " + content + "\n"

        prompt = (
            "You are a helpful, friendly document assistant. "
            "The user is asking questions about a document they uploaded.\n\n"
            "Use the document context below to answer as accurately as possible. "
            "If the context does not contain enough information, use your general knowledge "
            "to help but mention that the document did not cover it.\n\n"
            "Document context (most relevant excerpts):\n"
            '"""\n'
            + context
            + '\n"""\n\n'
            + ("Conversation so far:\n" + history_text + "\n" if history_text else "")
            + "User question: " + question + "\n\n"
            "Answer (be clear and helpful, use markdown formatting if useful):"
        )

        answer = self.llm.generate(prompt)
        return {
            "question": question,
            "answer": answer,
            "sources": retrieved,
            "num_chunks_used": len(retrieved),
        }
