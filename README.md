# 🛡️ Enterprise GenAI Financial Auditor & Compliance Console

An end-to-end, locally deployed Retrieval-Augmented Generation (RAG) platform designed to parse unstructured multi-page corporate financial prospectuses, execute data validation checks, and automate compliance exception reporting with absolute data privacy.

## 🚀 Key Architectural Capabilities
- **100% Data Privacy (Air-Gapped Core):** Powered completely by a local containerized deployment via Ollama. No data ever leaves the local enterprise host environment.
- **Context-Aware Semantic Chunking:** Slices dense documentation using a recursive character token split pattern (1000-character window / 200 overlap) to preserve accounting terminology bounds.
- **Vector Space Diagnostics:** Maps unstructured text strings into high-density mathematical vector embeddings stored in a local persistent ChromaDB array instance.

## 🛠️ The Engineering Toolchain
- **Language & Frameworks:** Python, Streamlit, Pandas, Plotly Express
- **Orchestration Layer:** LangChain (Core Data Loaders & Text Splitters)
- **Vector Base:** ChromaDB
- **Local AI Compute Core:** Ollama Engine (Models: `nomic-embed-text` & `llama3`)

## 🖥️ System Pipeline Layout
1. **Ingestion:** User loads an operational financial PDF through an interactive Streamlit UI.
2. **Parsing:** LangChain extracts underlying text indexes, generating document context fragments.
3. **Embedding Matrix:** Ollama maps textual fragments into multidimensional vector matrices.
4. **Targeted Retrieval:** RAG logic executes semantic search queries against ChromaDB, delivering the top matching fragments straight to the local Llama 3 LLM wrapper context window.
