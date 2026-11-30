import streamlit as st
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

st.set_page_config(page_title="Tiny RAG Assistant", page_icon="📄", layout="wide")
st.title("📄 Tiny RAG Assistant")
st.caption("Ask questions about your PDF using Retrieval-Augmented Generation.")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

def extract_pdf(upload):
    reader = PdfReader(upload)
    return "\n\n".join(
        f"[Page {i + 1}]\n" + (page.extract_text() or "")
        for i, page in enumerate(reader.pages)
    )

def chunk_text(text, size=900, overlap=150):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks

def build_index(chunks):
    model = load_embedder()
    vectors = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(query, index, chunks, top_k=4):
    model = load_embedder()
    qvec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    qvec = np.asarray(qvec, dtype="float32")
    scores, ids = index.search(qvec, min(top_k, len(chunks)))
    return [(chunks[int(i)], float(score)) for i, score in zip(ids[0], scores[0]) if i >= 0]

def generate_answer(query, passages, api_key):
    context = "\n\n---\n\n".join(text for text, _ in passages)
    prompt = f"""Answer using ONLY the retrieved document context below.
If the context does not contain the answer, say that the document does not provide enough information.
Cite page labels when available. Do not invent facts.

CONTEXT:
{context}

QUESTION:
{query}"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=st.secrets.get("GEMINI_API_KEY", "")
    )
    st.caption("Text embeddings are generated locally. Never commit your API key.")

uploaded = st.file_uploader("Upload a text-based PDF", type=["pdf"])
if uploaded:
    with st.spinner("Extracting PDF text..."):
        document = extract_pdf(uploaded)
    chunks = chunk_text(document)
    if not chunks:
        st.warning("No extractable text found. Scanned PDFs are not supported yet.")
    else:
        with st.spinner("Building semantic search index..."):
            index = build_index(chunks)
        st.success(f"Indexed {len(chunks)} text passages.")
        question = st.text_input("Ask a question about this document")
        if question:
            if not api_key:
                st.warning("Enter your Gemini API key in the sidebar.")
            else:
                with st.spinner("Retrieving relevant text and generating an answer..."):
                    passages = retrieve(question, index, chunks)
                    try:
                        st.subheader("Answer")
                        st.write(generate_answer(question, passages, api_key))
                        with st.expander("View retrieved passages"):
                            for i, (text, score) in enumerate(passages, 1):
                                st.markdown(f"**Passage {i} · similarity {score:.3f}**")
                                st.write(text)
                    except Exception as error:
                        st.error(f"Gemini API request failed: {error}")
else:
    st.info("Upload a PDF to get started.")
