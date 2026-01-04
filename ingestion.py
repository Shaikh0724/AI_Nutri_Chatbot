import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# API Key load karein
load_dotenv()

# Configuration
DATA_PATH = "wellness_data/"
DB_PATH = "chroma_db_wellness"

def create_wellness_db():
    # 1. Folder check karein
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        print(f"📁 Folder '{DATA_PATH}' ban gaya hai. Isme Health & Nutrition PDFs dalein.")
        return

    # 2. Documents load karein
    loader = PyPDFDirectoryLoader(DATA_PATH)
    raw_docs = loader.load()
    
    if len(raw_docs) == 0:
        print("⚠️ 'wellness_data' folder khali hai! PDFs download karke isme rakhein.")
        return

    # 3. Text Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150
    )
    documents = text_splitter.split_documents(raw_docs)
    
    # 4. Embeddings aur Database Creation
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(
        documents, 
        embeddings, 
        persist_directory=DB_PATH
    )
    print(f"✅ Wellness Database Ready! Total {len(documents)} chunks save hue.")

if __name__ == "__main__":
    create_wellness_db()