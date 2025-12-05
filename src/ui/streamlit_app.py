"""Streamlit UI for the code-switch aware RAG system."""

import os
import streamlit as st

from src.rag.pipeline import format_references, run_rag


def main() -> None:
    st.set_page_config(page_title="Code-Switch RAG (EN/ZH)", page_icon="🈺", layout="wide")

    night_mode = st.sidebar.checkbox("Night mode", value=True)
    if night_mode:
        st.markdown(
            """
            <style>
            body, .stApp { background-color: #0f172a; color: #e2e8f0; }
            textarea, .stTextInput>div>div>input { background-color: #1e293b !important; color: #e2e8f0 !important; }
            .stButton>button { background-color: #2563eb; color: white; border: none; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            body, .stApp { background-color: #f8fafc; color: #0f172a; }
            textarea, .stTextInput>div>div>input { background-color: #ffffff !important; color: #0f172a !important; }
            .stButton>button { background-color: #2563eb; color: white; border: none; }
            </style>
            """,
            unsafe_allow_html=True,
        )

    st.title("Code-Switch Aware RAG (English–Chinese)")
    st.markdown("Enter an English/Chinese or mixed query. The app will detect code-switching, retrieve passages, and generate an answer with citations.")

    if "query_box" not in st.session_state:
        st.session_state["query_box"] = "如何申请 OPT？"
    if "answer_text" not in st.session_state:
        st.session_state["answer_text"] = ""

    sample_queries = [
        {"label": "OPT application (mixed)", "query": "如何申请 OPT？", "expected": "Steps to apply for OPT with citations."},
        {"label": "OPT vs CPT (mixed)", "query": "OPT 和 CPT 有什么区别？", "expected": "Difference between OPT/CPT and when to use each."},
        {"label": "Visa interview prep (zh)", "query": "赴美留学签证面签需要准备什么？", "expected": "Documents and preparation tips for visa interview."},
        {"label": "Hong Kong cases (mixed)", "query": "The number of 犯罪案件 in Hong Kong courts – is it increasing?", "expected": "Respond in English with available context; may note missing data."},
    ]

    col_left, col_right = st.columns([2, 1])
    expected_text = None
    selected_query_text = None
    with col_right:
        chosen = st.selectbox("Sample queries", options=["Custom"] + [s["label"] for s in sample_queries], index=0)
        if chosen != "Custom":
            sample = next(s for s in sample_queries if s["label"] == chosen)
            st.session_state["query_box"] = sample["query"]
            expected_text = sample["expected"]
            selected_query_text = sample["query"]
            st.info(f"Expected: {expected_text}")
            st.code(f"Sample query: {selected_query_text}", language="text")
    with col_left:
        query = st.text_area("Query", key="query_box", height=100)

    lang_choice = st.selectbox("Answer language", options=["auto", "English", "Chinese"], index=0)
    action_cols = st.columns([1, 1, 1])
    with action_cols[0]:
        run_button = st.button("Run RAG", type="primary")
    with action_cols[1]:
        clear_button = st.button("Clear", type="secondary")
    with action_cols[2]:
        copy_button = st.button("Copy Answer", type="secondary")

    with st.expander("Runtime settings", expanded=False):
        st.caption("These are set via environment variables to avoid BLAS thread issues.")
        st.code("OMP_NUM_THREADS=1\nMKL_NUM_THREADS=1", language="bash")

    if clear_button:
        st.session_state["query_box"] = ""
        st.session_state["answer_text"] = ""

    if copy_button and st.session_state["answer_text"]:
        st.code(st.session_state["answer_text"], language="text")

    if run_button and query.strip():
        with st.spinner("Running RAG..."):
            # Limit threads to keep FAISS/BLAS stable on macOS/ARM.
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            target = None if lang_choice == "auto" else lang_choice
            answer, retrieved = run_rag(query, target_language=target)
        st.session_state["answer_text"] = answer
        st.success("Done")
        st.markdown("### Answer")
        st.write(answer)

        st.markdown("### References")
        ref_lines = format_references(retrieved).splitlines()
        for line in ref_lines:
            st.markdown(f"- {line}")


if __name__ == "__main__":
    main()
