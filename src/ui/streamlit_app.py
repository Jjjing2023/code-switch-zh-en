"""Streamlit UI for the code-switch aware RAG system."""

import os
import streamlit as st

from src.rag.pipeline import format_references, run_rag


def main() -> None:
    st.set_page_config(page_title="Code-Switch RAG (EN/ZH)", page_icon="🈺", layout="wide")
    st.title("Code-Switch Aware RAG (English–Chinese)")
    st.markdown("Enter an English/Chinese or mixed query. The app will detect code-switching, retrieve passages, and generate an answer with citations.")

    query = st.text_area("Query", value="如何申请 OPT？", height=80)
    lang_choice = st.selectbox("Answer language", options=["auto", "English", "Chinese"], index=0)
    run_button = st.button("Run RAG", type="primary")

    with st.expander("Runtime settings", expanded=False):
        st.caption("These are set via environment variables to avoid BLAS thread issues.")
        st.code("OMP_NUM_THREADS=1\nMKL_NUM_THREADS=1", language="bash")

    if run_button and query.strip():
        with st.spinner("Running RAG..."):
            # Limit threads to keep FAISS/BLAS stable on macOS/ARM.
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            target = None if lang_choice == "auto" else lang_choice
            answer, retrieved = run_rag(query, target_language=target)
        st.success("Done")
        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### References")
        st.code(format_references(retrieved), language="text")


if __name__ == "__main__":
    main()
