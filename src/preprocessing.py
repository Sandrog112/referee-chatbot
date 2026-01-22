from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
import os

dotenv_path = "/Users/aleksandre_kurtishvili/Desktop/referee-chatbot/.env"
load_dotenv(dotenv_path)

AZURE_ENDPOINT = "https://ai-proxy.lab.epam.com"
API_VERSION = "2024-02-01"
EMBEDDING_DEPLOYMENT = "text-embedding-3-small-1"

def pdf_text_extraction(file_path, first_pages=0, last_pages=0):
    with open(file_path, 'rb') as file:
        pdf_reader = PdfReader(file)
        total_pages = len(pdf_reader.pages)
        
        start_page = first_pages
        end_page = total_pages - last_pages if last_pages > 0 else total_pages          
        
        text = ""
        for page_num in range(start_page, end_page):
            page = pdf_reader.pages[page_num]
            text += page.extract_text()
        
        return text
    
def chunk_text(text, org, regex, separator):

    text_splitter = RecursiveCharacterTextSplitter(
        separators=separator,
        chunk_size=10000,
        chunk_overlap=0,
        is_separator_regex=regex
    )
    
    chunks = text_splitter.split_text(text)
    
    chunks_with_metadata = []
    for chunk in chunks:
        chunks_with_metadata.append({
            "content": chunk,
            "metadata": {
                "rulebook": org,
                "source": f"{org} Rulebook",
                "year": "2024"
            }
        })
    
    return chunks_with_metadata

def dial_embedding_model():

    api_key = os.getenv("DIAL_API_KEY")

    return AzureOpenAIEmbeddings(
        azure_deployment=EMBEDDING_DEPLOYMENT,
        openai_api_key=api_key,
        azure_endpoint=AZURE_ENDPOINT,
        openai_api_version=API_VERSION,
    )

def create_vectorstore(chunks_with_metadata, vectorstore_path="./vectorstore"):
    embeddings = dial_embedding_model()
    
    documents = [
        Document(page_content=chunk["content"], metadata=chunk["metadata"])
        for chunk in chunks_with_metadata
    ]
    
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(vectorstore_path)
    return vectorstore

def load_vectorstore(vectorstore_path="./vectorstore"):
    embeddings = dial_embedding_model()
    
    vectorstore = FAISS.load_local(
        vectorstore_path, 
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

if __name__ == "__main__":

    nba_text = pdf_text_extraction("../data/NBA.pdf", first_pages=9, last_pages=71)
    nba_chunks = chunk_text(
        text=nba_text,
        org="NBA",
        regex=False,
        separator=["RULE NO."],  
    )
    
    fiba_text = pdf_text_extraction("../data/FIBA.pdf", first_pages=5, last_pages=61)
    fiba_chunks = chunk_text(
        text=fiba_text,
        org="FIBA",
        regex=False,
        separator=["RULE ONE", "RULE TWO", "RULE THREE", "RULE FOUR", "RULE FIVE", "RULE SIX", "RULE SEVEN", "RULE EIGHT", "\n\n"],  
    )
    
    all_chunks = nba_chunks + fiba_chunks
    create_vectorstore(all_chunks, "../vectorstore")

