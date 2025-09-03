import pandas as pd
import PyPDF2

def load_document(file_path: str) -> str:
    """
    Extract text from PDF, CSV, or Excel file and return as a single string.

    Args:
        file_path (str): Path to the file.

    Returns:
        str: Extracted text.
    """
    if file_path.endswith(".pdf"):
        text = ""
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"  # Add newline between pages
        return text.strip()

    elif file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
        # Join all rows into a single string
        return "\n".join(df.astype(str).apply(" ".join, axis=1))

    elif file_path.endswith(".xlsx"):
        df = pd.read_excel(file_path)
        # Join all rows into a single string
        return "\n".join(df.astype(str).apply(" ".join, axis=1))

    else:
        raise ValueError(f"Unsupported file format: {file_path}")
