"""
streamlit_app.py — Multimodal RAG, Streamlit UI
==================================================
A thin UI layer over the existing pipeline in src/. Parsing, per-modality
indexing, query routing, retrieval, and generation all still live in src/,
exactly as in main.py. This file wires that pipeline to a browser interface.

Run with:
    streamlit run streamlit_app.py
"""

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Multimodal RAG", page_icon="🖼️", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🖼️ Multimodal RAG")
    st.caption("Ask questions over text, images, and tables in a PDF.")

    model_name = st.selectbox("Text generation model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"], index=0)
    vision_model = st.selectbox(
        "Vision model (image captioning)",
        ["meta-llama/llama-4-scout-17b-16e-instruct", "meta-llama/llama-4-maverick-17b-128e-instruct"],
        index=0,
        help="Groq's Llama 4 Scout/Maverick models handle vision directly — text and images in one model.",
    )
    api_key = os.getenv("GROQ_API_KEY")
    if api_key and api_key != "your_groq_api_key_here":
        st.success("GROQ_API_KEY found in environment")
    else:
        st.error("GROQ_API_KEY not set — add it to your .env file")

    st.divider()
    skip_images = st.checkbox("Skip image captioning", help="Saves vision API cost during development.")
    skip_tables = st.checkbox("Skip table description generation")

# ---------------------------------------------------------------------------
# Main — upload PDF
# ---------------------------------------------------------------------------
st.header("1. Upload a PDF")

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

index_clicked = st.button("📚 Parse & index document", type="primary", disabled=not uploaded_file)

if index_clicked:
    if not api_key or api_key == "your_groq_api_key_here":
        st.error("GROQ_API_KEY is not set. Add it to your .env file and restart the app.")
        st.stop()

    from langchain_groq import ChatGroq
    from openai import OpenAI
    from src.multimodal_parser import parse_document
    from src.text_indexer import index_text_chunks
    from src.image_processor import process_all_images
    from src.image_indexer import index_image_captions
    from src.table_processor import process_all_tables
    from src.table_indexer import index_table_descriptions

    llm = ChatGroq(model=model_name, groq_api_key=api_key)
    # Groq's API is OpenAI-SDK-compatible — reuse the openai client, repointed.
    openai_client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    work_dir = tempfile.mkdtemp(prefix="multimodal_")
    pdf_path = os.path.join(work_dir, uploaded_file.name)
    with open(pdf_path, "wb") as out:
        out.write(uploaded_file.getbuffer())

    images_dir = os.path.join(work_dir, "extracted", "images")
    tables_dir = os.path.join(work_dir, "extracted", "tables")

    with st.status("Processing document…", expanded=True) as status:
        st.write("Step 1/4 — Parsing PDF (text, images, tables)")
        doc = parse_document(pdf_path, images_dir=images_dir, tables_dir=tables_dir)
        st.write(
            f"Found {len(doc.text_blocks)} text block(s), "
            f"{len(doc.image_paths)} image(s), {len(doc.tables)} table(s)"
        )

        text_index = None
        if doc.text_blocks:
            st.write("Step 2/4 — Indexing text")
            text_index = index_text_chunks(doc.text_blocks, index_path=os.path.join(work_dir, "text_faiss_index"))

        image_index = None
        if doc.image_paths and not skip_images:
            st.write(f"Step 3/4 — Captioning {len(doc.image_paths)} image(s) with Groq vision")
            image_data = process_all_images(doc.image_paths, openai_client, vision_model)
            image_index = index_image_captions(image_data, index_path=os.path.join(work_dir, "image_faiss_index"))
        elif skip_images:
            st.write("Step 3/4 — Skipped image captioning")

        table_index = None
        if doc.tables and not skip_tables:
            st.write(f"Step 4/4 — Describing {len(doc.tables)} table(s)")
            table_data = process_all_tables(doc.tables, llm, tables_dir=tables_dir)
            table_index = index_table_descriptions(table_data, index_path=os.path.join(work_dir, "table_faiss_index"))
        elif skip_tables:
            st.write("Step 4/4 — Skipped table description")

        status.update(label="Document indexed ✅", state="complete")

    st.session_state["llm"] = llm
    st.session_state["text_index"] = text_index
    st.session_state["image_index"] = image_index
    st.session_state["table_index"] = table_index
    st.session_state["file_name"] = uploaded_file.name
    st.session_state["doc_stats"] = {
        "text_blocks": len(doc.text_blocks),
        "images": len(doc.image_paths),
        "tables": len(doc.tables),
    }
    st.session_state.pop("chat_history", None)

if st.session_state.get("file_name"):
    stats = st.session_state["doc_stats"]
    st.caption(
        f"Indexed **{st.session_state['file_name']}** — "
        f"{stats['text_blocks']} text block(s), {stats['images']} image(s), {stats['tables']} table(s)"
    )

st.divider()

# ---------------------------------------------------------------------------
# Main — Q&A
# ---------------------------------------------------------------------------
st.header("2. Ask questions")

if "llm" not in st.session_state:
    st.info("Upload a PDF and click **Parse & index document** to get started.")
else:
    from src.query_router import classify_query
    from src.multi_retriever import retrieve_all, merge_and_rank_results
    from src.generator import generate_answer

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for entry in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            if entry.get("modalities"):
                st.caption("Searched: " + ", ".join(entry["modalities"]))
            for img in entry.get("images", []):
                if os.path.exists(img):
                    st.image(img, width=300)

    question = st.chat_input("Ask about the text, images, or tables in this document…")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Routing query and retrieving relevant content…"):
                try:
                    query_types = classify_query(question, st.session_state["llm"])
                    raw_results = retrieve_all(
                        query=question,
                        query_types=query_types,
                        text_index=st.session_state["text_index"],
                        image_index=st.session_state["image_index"],
                        table_index=st.session_state["table_index"],
                        k=3,
                    )
                    ranked_results = merge_and_rank_results(raw_results)
                    answer = generate_answer(question, ranked_results, st.session_state["llm"])

                    st.write(answer)

                    modalities = sorted({r["modality"] for r in ranked_results})
                    if modalities:
                        st.caption("Searched: " + ", ".join(modalities))

                    image_paths = [
                        r["metadata"].get("image_path")
                        for r in ranked_results
                        if r["modality"] == "image" and r["metadata"].get("image_path")
                    ]
                    for img in image_paths:
                        if os.path.exists(img):
                            st.image(img, width=300)

                    st.session_state["chat_history"].append(
                        {"question": question, "answer": answer, "modalities": modalities, "images": image_paths}
                    )
                except Exception as e:
                    st.error(f"Error answering question: {e}")
