# 📄 RAG Pipeline Demo (Streamlit + LangChain + HuggingFace)

This project is a **Retrieval-Augmented Generation (RAG) pipeline** built with **Streamlit, LangChain, FAISS, and Hugging Face Hub**.  
It allows you to upload documents (PDF, CSV, Excel), extract their text, embed it, and then ask questions about the content.

---

##  Features
-  Upload **PDF, CSV, or Excel** documents  
-  Extract and preview document text  
-  Split text into chunks for efficient retrieval  
-  Embed text with **HuggingFace models**  
-  Store & search embeddings in **FAISS**  
-  Ask natural language questions about your document  

---

##  Step-by-Step Setup Guide

```bash
# 1️⃣ Clone Repository
git clone https://github.com/<your-username>/rag-pipeline-demo.git
cd rag-pipeline-demo

# 2️⃣ Create Virtual Environment
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate

# 3️⃣ Create requirements.txt file
echo "streamlit
langchain
langchain-community
langchain-core
faiss-cpu
pypdf
python-dotenv
huggingface_hub" > requirements.txt

# 4️⃣ Install Dependencies
pip install -r requirements.txt

# 5️⃣ Setup Environment Variable
# Create .env file and paste your HuggingFace API key
echo "HUGGINGFACEHUB_API_TOKEN=hf_your_api_key_here" > .env

# (Optional) Create example env file for GitHub
echo "HUGGINGFACEHUB_API_TOKEN=your_hf_api_key_here" > .env.example

# 6️⃣ Create project folders
mkdir utils data

# 7️⃣ Run the App
streamlit run app.py

PROJECT STRUCTURE:
rag-pipeline-demo/
│── app.py              # Main Streamlit app
│── requirements.txt    # Python dependencies
│── .env                # API key (ignored in Git)
│── .env.example        # Example key file
│── README.md           # Documentation
│── utils/
    ├── document_loader.py
    ├── text_splitter.py
    ├── vectorstore.py
│── data/               # Uploaded documents

⚡ Example Usage

Upload your ShivarajResume.pdf

Extracted text will be shown in preview

Ask questions like:

"What programming languages do I know?"