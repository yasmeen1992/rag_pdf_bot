import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from load_pdf import load_pdf

load_dotenv()

def build_vector_store(pdf_path, store_path="store"):
    # 1. Load PDF text
    text = load_pdf(pdf_path)

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n", " ", ""]
    )
    chunks = splitter.split_text(text)

    print(f"عدد المقاطع: {len(chunks)}")

    # 3. Embedding model
    model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # 4. Create FAISS store
    store = FAISS.from_texts(chunks, model)
    store.save_local(store_path)

    print("تم إنشاء الـ vector store بنجاح 🎉")

if __name__ == "__main__":
    build_vector_store("sample.pdf")