# Tiny RAG Assistant

A Streamlit PDF question-answering app using Retrieval-Augmented Generation (RAG).

## Features
- PDF text extraction with PyPDF
- Text chunking with overlap
- Local embeddings using Sentence Transformers (all-MiniLM-L6-v2)
- FAISS similarity retrieval
- Gemini-powered grounded answers
- Display retrieved passages and similarity scores

## Architecture
PDF upload → text extraction → chunking → embeddings → FAISS retrieval → relevant context → Gemini → answer

## Run locally (Windows)

1. Install Python 3.10+.
2. Clone:
   ```bash
   git clone https://github.com/Sarveshmoc-5/tiny-rag-assistant.git
   cd tiny-rag-assistant
   ```
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run:
   ```bash
   streamlit run app.py
   ```
6. Create a Gemini API key at Google AI Studio and enter it in the app sidebar.

## Deploy to Streamlit Community Cloud
1. Sign in to Streamlit Community Cloud and connect GitHub.
2. Create an app using this repository, branch `main`, and entry file `app.py`.
3. Deploy.
4. In app settings → Secrets, add:
   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```

Never commit API keys or secrets.

## Limitations
- Text-based PDFs only; scanned PDFs need OCR.
- Embeddings are computed locally and the model is downloaded on first run.
- Gemini is used for generation; verify important information against the original document.
