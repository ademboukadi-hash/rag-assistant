import os
import shutil
import time
from dotenv import load_dotenv

# --- CONFIGURE OLLAMA OPEN SERVER VIA CODE ---
os.environ["OLLAMA_HOST"] = "0.0.0.0:11434"

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (API Key for Groq)
load_dotenv()

# --- STEP 1 & 2: Loading, Parsing & Preprocessing ---
def load_and_parse_documents(folder_path="./data"):
    """Loads PDFs and extracts text."""
    loader = PyPDFDirectoryLoader(folder_path)
    documents = loader.load()
    for doc in documents:
        doc.page_content = doc.page_content.replace('\n', ' ').strip()
    return documents

# --- STEP 3: Chunking & Metadata ---
def chunk_documents(documents):
    """Splits documents into chunks and keeps metadata (source)."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

# --- STEP 4 & 5: Embeddings & Indexing (THE FIXED VERSION) ---
def create_vector_store(chunks, persist_directory="./chroma_db"):
    """Creates a fresh ChromaDB vector store safely on Windows."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Safely try to delete the old broken folder
    if os.path.exists(persist_directory):
        print("🗑️ Removing old database...")
        try:
            shutil.rmtree(persist_directory)
            time.sleep(1) # Wait a second for Windows to release the lock
        except Exception as e:
            print(f"Could not delete folder (it might be locked). Error: {e}")
            # If it fails, we generate a unique folder name to avoid the crash
            persist_directory = "./chroma_db_new"

    print("🆕 Creating new ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vectorstore

# --- STEP 6, 7, 8: Hybrid Retrieval, Augmentation & Generation ---
def get_rag_chain(vectorstore, chunks, llm_choice="groq"):
    """Sets up the hybrid retrieval and LLM generation chain."""
    
    # --- HYBRID RETRIEVAL SETUP ---
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3
    
    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5]
    )
    
    # --- LLM SWITCHING LOGIC ---
    if llm_choice == "ollama":
        print("🤖 Using Local Ollama Server (llama3.1:8b) on 0.0.0.0:11434")
        llm = ChatOllama(
            model="llama3.1:8b", 
            base_url="http://127.0.0.1:11434", 
            temperature=0
        )
    else:
        print("☁️ Using Groq (openai/gpt-oss-120b)")
        llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    
    # --- PROMPT TEMPLATE ---
    template = """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    
    If the answer is not in the context, strictly say "I don't have enough information to answer that."
    Always mention the source document at the end of your answer.
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # --- CHAIN SETUP ---
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    rag_chain = (
        {"context": ensemble_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, ensemble_retriever

# Helper function to initialize everything
def initialize_rag(llm_choice="groq"):
    docs = load_and_parse_documents()
    chunks = chunk_documents(docs)
    vectorstore = create_vector_store(chunks)
    rag_chain, retriever = get_rag_chain(vectorstore, chunks, llm_choice)
    return rag_chain, retriever, chunks


# ============================================================
# BM25 : fonction utilitaire pour tester la recherche lexicale
# ============================================================
def build_bm25_retriever(chunks, k=3):
    """Construit un retriever BM25 à partir des chunks."""
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = k
    return bm25


def test_bm25(chunks, query="What is the main topic?", k=3):
    """Affiche les top-k chunks retournés par BM25 pour une requête."""
    print("\n" + "=" * 60)
    print(f"🔎 TEST BM25 — Requête : {query!r} (top {k})")
    print("=" * 60)
    bm25 = build_bm25_retriever(chunks, k=k)
    results = bm25.invoke(query)
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "inconnu")
        page = doc.metadata.get("page", "?")
        snippet = doc.page_content[:300].replace("\n", " ")
        print(f"\n[{i}] source={source} | page={page}")
        print(f"    {snippet}...")
    return results


if __name__ == "__main__":
    # 1) Chargement + nettoyage
    docs = load_and_parse_documents()
    print("--- EXTRAIT DU TEXTE EXTRAIT ET NETTOYÉ ---")
    print(docs[0].page_content[:800])  # Affiche les 800 premiers caractères

    # 2) Chunking
    chunks = chunk_documents(docs)
    print(f"\n📄 Nombre de chunks : {len(chunks)}")

    # 3) Test BM25 seul (recherche lexicale)
    test_bm25(chunks, query="What is the main topic?", k=3)

#     # 4) (Optionnel) Test du pipeline complet hybride + LLM
#     #    Décommente les lignes ci-dessous pour lancer la génération.
    
#     # vectorstore = create_vector_store(chunks)
#     # rag_chain, ensemble_retriever = get_rag_chain(vectorstore, chunks, llm_choice="groq")
#     # answer = rag_chain.invoke("What is the main topic?")
#     # print("\n🧠 Réponse :\n", answer)

# if __name__ == "__main__":
#     docs = load_and_parse_documents()
#     chunks = chunk_documents(docs)
#     print(f"Nombre total de chunks : {len(chunks)}")
#     print("\n--- CHUNK 1 ---")
#     print(chunks[0].page_content[:300] + "...")
#     print("Métadonnées :", chunks[0].metadata)
#     print("\n--- CHUNK 2 ---")
#     print(chunks[1].page_content[:300] + "...")
#     print("Métadonnées :", chunks[1].metadata)