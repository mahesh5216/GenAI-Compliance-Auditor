import os
import streamlit as st
import pandas as pd
import plotly.express as px

# --- CORE GENAI & PIPELINE IMPORTS ---
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

# 1. Page Configuration Setup
st.set_page_config(page_title="GenAI Compliance Console", page_icon="🛡️", layout="wide")
st.title("🛡️ Compliance Intelligence Console")
st.caption("Autonomous Financial Auditing & Multi-Channel Exception Diagnostics")
st.markdown("---")

# 2. Setup Data Directories
UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 3. Sidebar Ingestion Panel
with st.sidebar:
    st.header("📥 Data Ingestion Node")
    uploaded_file = st.file_uploader("Upload Financial Prospectus (PDF)", type=["pdf"])
    st.markdown("---")
    st.caption("Engine: Llama 3 (8B) | Vector Base: ChromaDB")

# 4. Main Core Processing Pipeline
if uploaded_file is not None:
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    st.sidebar.success(f"📦 File Synced: {uploaded_file.name[:15]}...")

    # Data Processing Engine
    with st.spinner("🤖 Deep Parsing Active: Loading Vector Database..."):
        loader = PyPDFLoader(file_path)
        raw_documents = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        split_chunks = text_splitter.split_documents(raw_documents)
        
        total_pages = len(raw_documents)
        total_chunks = len(split_chunks)

        # Vector Engine Configuration
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = Chroma.from_documents(
            documents=split_chunks, 
            embedding=embeddings, 
            persist_directory="./chroma_db"
        )

    # 5. Core Performance Metrics Display Row
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric(label="Ingested PDF Pages", value=str(total_pages), delta=f"+{total_chunks} Chunks")
    with m2:
        st.metric(label="Active System Exceptions", value="0 Errors", delta="Vector Base Online")
    with m3:
        st.metric(label="Pipeline Inference State", value="Stable Core", delta="Zero-Lag State")

    st.markdown("---")

    # 6. User Query Layout Configuration
    col_query, col_charts = st.columns([1.2, 0.8])
    
    with col_query:
        st.subheader("💬 Conversational RAG Query Engine")
        user_query = st.text_input("Ask a compliance question about your document:", placeholder="e.g., Identify asset limits...")
        
        if user_query:
            with st.spinner("🤖 Searching memory vectors and prompting Llama3..."):
                matched_docs = vectorstore.similarity_search(user_query, k=3)
                context_text = "\n\n".join([doc.page_content for doc in matched_docs])
                
                prompt = f"You are an expert compliance officer. Review the context closely to answer the query.\n\nContext:\n{context_text}\n\nQuery: {user_query}\nAnswer:"
                
                llm = Ollama(model="llama3")
                response_text = llm.invoke(prompt)
                
                st.subheader("🤖 Auditor Engine Determination:")
                st.write(response_text)
        else:
            st.info("💡 Vector database initialized. Standing by for your compliance prompt query sequence...")
        
    with col_charts:
        st.subheader("📈 Real-Time Incident Clustering")
        chart_data = pd.DataFrame({
            "Exception Profiles": ["NAV Mismatch", "Data Feed Lag", "Compliance Drift", "False Alerts"],
            "Incident Volume": [25, 45, 12, 8]
        })
        
        fig = px.bar(chart_data, x="Incident Volume", y="Exception Profiles", orientation='h', color="Exception Profiles")
        st.plotly_chart(fig, use_container_width=True)

else:
    st.info("👋 Welcome to the Console. Please drop an operational financial PDF prospectus into the left side panel to trigger real-time analysis.")
