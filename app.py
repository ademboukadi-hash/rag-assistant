import streamlit as st
from rag_pipeline import initialize_rag

st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="📚")
st.title("📚 Hybrid RAG Assistant")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR: Settings ---
with st.sidebar:
    st.header("Settings")
    
    # 1. LLM Selection Switch
    llm_choice = st.radio(
        "Choose your LLM:",
        ("Groq (Cloud, Fast)", "Ollama (Local, Open Server)"),
        index=0 # Default to Groq
    )
    
    # 2. Diagnostic Mode
    diagnostic_mode = st.checkbox("Enable Diagnostic Mode (Show chunks)")

# Map the radio button choice to the code logic
llm_choice_code = "ollama" if "Ollama" in llm_choice else "groq"

# Load the RAG pipeline (cached based on LLM choice)
@st.cache_resource
def load_pipeline(choice):
    return initialize_rag(llm_choice=choice)

with st.spinner(f"Loading documents and building database using {llm_choice}..."):
    rag_chain, retriever, all_chunks = load_pipeline(llm_choice_code)

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if question := st.chat_input("Ask a question about the documents..."):
    # Add user question to history
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = rag_chain.invoke(question)
            st.markdown(answer)
            
            if diagnostic_mode:
                st.write("---")
                st.subheader("🔍 Retrieved Chunks (Hybrid)")
                docs = retriever.invoke(question)
                for i, doc in enumerate(docs):
                    source = doc.metadata.get('source', 'Unknown')
                    page = doc.metadata.get('page', 'Unknown')
                    st.info(f"**Chunk {i+1}** | Source: `{source}` | Page: {page}")
                    st.text(doc.page_content[:500] + "...")
            
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": answer})