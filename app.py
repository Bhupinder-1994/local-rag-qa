import os, tempfile
import streamlit as st
from rag_pipeline import (
    load_documents, split_documents, build_vectorstore,
    load_vectorstore, vectorstore_exists, answer_question, OLLAMA_MODEL,
)

st.set_page_config(page_title="Local RAG Document Q&A", page_icon="📄", layout="wide")
st.title("📄 Local RAG Document Q&A")
st.caption(f"100% local & free — embeddings via sentence-transformers, generation via Ollama ({OLLAMA_MODEL}).")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader("PDF, DOCX, or TXT files", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    if st.button("Build index", type="primary", disabled=not uploaded_files):
        with st.spinner("Loading, chunking, and embedding documents..."):
            tmp_dir = tempfile.mkdtemp()
            file_paths = []
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                file_paths.append(path)
            docs = load_documents(file_paths)
            chunks = split_documents(docs)
            st.session_state.vectorstore = build_vectorstore(chunks)
        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")

    st.divider()
    if vectorstore_exists() and st.session_state.vectorstore is None:
        if st.button("Load previously saved index"):
            st.session_state.vectorstore = load_vectorstore()
            st.success("Loaded saved index from disk.")

    st.divider()
    top_k = st.slider("Chunks to retrieve (k)", 1, 10, 4)

if st.session_state.vectorstore is None:
    st.info("👈 Upload documents and click **Build index** to get started.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s.metadata.get('source')}** (chunk {s.metadata.get('chunk_id')})")
                        st.text(s.page_content[:500] + "...")

    question = st.chat_input("Ask a question about your documents...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(st.session_state.vectorstore, question, k=top_k)
            st.markdown(answer)
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s.metadata.get('source')}** (chunk {s.metadata.get('chunk_id')})")
                    st.text(s.page_content[:500] + "...")
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "sources": sources})