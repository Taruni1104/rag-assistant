"""Interactive offline baseline for the existing RAG learning experiments."""
from pathlib import Path
import streamlit as st
from offline_retrieval import retrieve

st.set_page_config(page_title="Document Retrieval Lab", page_icon="📚", layout="wide")
st.title("Document Retrieval Lab")
st.caption("A reproducible local retrieval baseline for the RAG Assistant experiments.")
st.info("Offline lexical ranking using LangChain text splitting. No embeddings, LLM, network request or generated answer in this demo. The original vector-search experiments are separate.")
source = (Path(__file__).parent / "sample_policy.txt").read_text(encoding="utf-8")
source = st.text_area("Source document (fictional sample by default)", source, height=220)
query = st.text_input("Search query", value="Smoking policy")
limit = st.slider("Maximum retrieved chunks", 1, 5, 3)
if st.button("Retrieve passages", type="primary"):
    matches = retrieve(source, query, limit)
    st.subheader("Retrieved source passages")
    if not matches:
        st.warning("No matching terms in the supplied document. Try a different query.")
    for result in matches:
        with st.container(border=True):
            st.markdown(f"**Source chunk {result.chunk_id} · lexical score {result.score:.2f}**")
            st.write(result.text)
    st.caption("Scores rank keyword overlap; they do not establish truth, relevance certainty, or model confidence.")
