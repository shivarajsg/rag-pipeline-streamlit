import os
import streamlit as st
import pandas as pd
import PyPDF2

from langchain_community.llms import HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from transformers import pipeline
from ddgs import DDGS   # ✅ correct import


# ---------------- Streamlit Config ----------------
st.set_page_config(page_title="📄 Hybrid RAG Demo", layout="wide")
st.title("📄 Hybrid RAG Demo")
st.write("Ask questions about your document. If not found, it will search DuckDuckGo 🌍.")


# ---------------- Utilities ----------------
def load_document(file_path: str) -> str:
    """Extract text from PDF, CSV, or Excel file."""
    if file_path.endswith(".pdf"):
        text = ""
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ""
        return text
    elif file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
        return "\n".join(df.astype(str).apply(" ".join, axis=1))
    elif file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path)
        return "\n".join(df.astype(str).apply(" ".join, axis=1))
    else:
        raise ValueError("Unsupported file format")


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into smaller chunks for embeddings."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_text(text)


def create_vectorstore(chunks: list[str]):
    """Create a FAISS vectorstore from text chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    return vectorstore


def web_search(query: str, max_results: int = 3):
    """Search DuckDuckGo and return results with title, snippet, and link."""
    with DDGS() as ddgs:
        results = []
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", "No title"),
                "snippet": r.get("body", "No snippet"),
                "link": r.get("href", "No link")
            })
        return results


def is_relevant(chunk: str, query: str) -> bool:
    """Check if chunk is relevant to the query."""
    query_keywords = set(query.lower().split())
    return any(q in chunk.lower() for q in query_keywords)


# ---------------- File Upload ----------------
uploaded_file = st.file_uploader("Upload a document (PDF, CSV, Excel)", type=["pdf", "csv", "xlsx"])

if uploaded_file:
    st.success(f"File **{uploaded_file.name}** uploaded successfully! ✅")

    # Save uploaded file
    os.makedirs("data", exist_ok=True)
    file_path = f"data/{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load & preview document
    text = load_document(file_path)
    st.subheader("📑 Extracted Text (Preview)")
    st.write(text[:1000] + ("..." if len(text) > 1000 else ""))

    # Split and embed
    chunks = split_text(text)
    st.write(f"✅ Split into {len(chunks)} chunks.")
    vectorstore = create_vectorstore(chunks)
    st.write("✅ Document embedded and stored in FAISS.")

    # ---------------- LLM Setup ----------------
    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_length=150,
        do_sample=False
    )
    llm = HuggingFacePipeline(pipeline=generator)

    # ---------------- Query Input ----------------
    query = st.text_input("💬 Ask a question:")

    if query:
        with st.spinner("Searching in your document..."):
            # get top 3 chunks from FAISS
            docs = vectorstore.similarity_search(query, k=3)

            relevant_chunks = [d.page_content for d in docs if is_relevant(d.page_content, query)]

            if relevant_chunks:
                context = " ".join(relevant_chunks)
                pdf_answer = llm(
                    f"Answer this question based only on the given context. "
                    f"If not found, reply with 'Not found in document'.\n\n"
                    f"Context:\n{context}\n\nQuestion: {query}"
                )
                pdf_answer = pdf_answer.strip()
            else:
                pdf_answer = "Not found in document"

        # ---------------- Show Answer or Fallback ----------------
        st.subheader("🤖 Answer")

        if "not found" in pdf_answer.lower():
            st.info("No relevant answer in PDF, searching the web... 🔎")
            results = web_search(query, max_results=3)
            if results:
                for r in results:
                    st.write(f"**{r['title']}**")
                    st.write(r['snippet'])
                    st.write(r['link'])
                    st.write("---")
            else:
                st.error("❌ No results found on the web either.")
        else:
            st.success("Answer found in PDF:")
            st.write(pdf_answer)
