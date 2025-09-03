from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def create_vectorstore(chunks):
    """
    Create a FAISS vectorstore from text chunks.

    Args:
        chunks (list[str]): List of text chunks.

    Returns:
        FAISS: FAISS vectorstore with embedded text.
    """
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Create FAISS vectorstore from text chunks
    vectorstore = FAISS.from_texts(texts=chunks, embedding=embeddings)
    
    return vectorstore
