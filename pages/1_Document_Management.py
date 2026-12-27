"""Page 2 - Document Management (upload, delete, metadata, re-indexing)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, SUPPORTED_EXTENSIONS
from src.document_loader import is_ocr_available
from src.ui_helpers import apply_theme, ensure_index_ready, get_manager, render_sidebar_status

st.set_page_config(
    page_title="Document Management | Semantic Search",
    page_icon="📁",
    layout="wide",
)

apply_theme()
manager = get_manager()
ensure_index_ready(manager)
render_sidebar_status(manager)

st.title("Document Management")
st.caption(
    "Import local PDF, DOCX, TXT, or Markdown files, inspect extraction status and provenance metadata, "
    "and rebuild the FAISS & BM25 indices when needed."
)

# Corpus mode & chunking controls
with st.expander("Corpus Sources & Chunking Parameters", expanded=True):
    col_src1, col_src2, col_cfg1, col_cfg2 = st.columns(4)
    with col_src1:
        include_demo = st.checkbox(
            "Include Demo Corpus",
            value=st.session_state.get("include_demo", True),
            help="Built-in 12 bilingual synthetic educational documents (MIT License).",
        )
    with col_src2:
        include_user = st.checkbox(
            "Include User Documents",
            value=st.session_state.get("include_user", True),
            help="Locally uploaded files stored in data/user_uploads/ (never committed to Git).",
        )
    with col_cfg1:
        chunk_size = st.number_input(
            "Chunk size (words)",
            min_value=60,
            max_value=400,
            value=int(manager.chunk_size or DEFAULT_CHUNK_SIZE),
            step=10,
        )
    with col_cfg2:
        max_ov = max(0, int(chunk_size) - 10)
        chunk_overlap = st.number_input(
            "Chunk overlap (words)",
            min_value=0,
            max_value=max_ov,
            value=min(int(manager.chunk_overlap or DEFAULT_CHUNK_OVERLAP), max_ov),
            step=5,
        )

    ocr_ready = is_ocr_available()
    enable_ocr = st.checkbox(
        "Enable optional OCR fallback for scanned PDFs",
        value=False,
        disabled=not ocr_ready,
        help=(
            "Tesseract OCR is detected on this machine."
            if ocr_ready
            else "Tesseract OCR binary / pytesseract not installed. Scanned PDFs will be flagged as incompatible."
        ),
    )

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        reindex_smart = st.button("Apply & Index (Reuse Cache)", type="primary", width="stretch")
    with col_btn2:
        reindex_force = st.button("Force Full Re-embedding", width="stretch")

    if reindex_smart or reindex_force:
        st.session_state["include_demo"] = include_demo
        st.session_state["include_user"] = include_user
        manager.chunk_size = int(chunk_size)
        manager.chunk_overlap = int(chunk_overlap)
        progress_bar = st.progress(0.0, text="Starting indexing pipeline...")
        try:
            new_status = manager.build_or_load_index(
                include_demo=include_demo,
                include_user=include_user,
                force_recompute=bool(reindex_force),
                enable_ocr=enable_ocr,
                progress_callback=lambda frac, msg: progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg),
            )
            progress_bar.empty()
            if new_status.ready:
                st.success(new_status.message)
            else:
                st.warning(new_status.message)
            st.rerun()
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Indexing failed: {exc}")

st.divider()

# Upload section
st.subheader("Upload User Documents")
st.caption(
    "Privacy guarantee: uploaded files are stored locally inside `data/user_uploads/`, which is strictly "
    "excluded by `.gitignore` and never published to GitHub."
)
uploaded_files = st.file_uploader(
    "Choose PDF, TXT, DOCX, or Markdown files",
    type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
    accept_multiple_files=True,
)
if uploaded_files:
    if st.button("Save & Index Uploaded Files", type="primary"):
        saved_names = []
        errors = []
        for uf in uploaded_files:
            try:
                saved_path = manager.save_uploaded_file(uf.name, uf.getvalue())
                saved_names.append(saved_path.name)
            except Exception as exc:
                errors.append(f"{uf.name}: {exc}")

        if saved_names:
            st.session_state["include_user"] = True
            with st.spinner("Updating search index..."):
                manager.build_or_load_index(
                    include_demo=st.session_state.get("include_demo", True),
                    include_user=True,
                    force_recompute=False,
                    enable_ocr=enable_ocr,
                )
            st.success(f"Saved and indexed {len(saved_names)} file(s): {', '.join(saved_names)}")
        for err in errors:
            st.error(err)
        st.rerun()

st.divider()

# Document table & metadata inspection
st.subheader("Indexed Document Inventory")
rows = manager.get_corpus_dataframe_rows()
if not rows:
    st.info("No documents loaded in the active configuration.")
else:
    df = pd.DataFrame(rows)
    display_cols = ["filename", "source", "format", "pages", "words", "chunks", "size_kb", "status"]
    st.dataframe(
        df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "filename": "Filename",
            "source": "Source",
            "format": "Format",
            "pages": st.column_config.NumberColumn("Pages", format="%d"),
            "words": st.column_config.NumberColumn("Words", format="%d"),
            "chunks": st.column_config.NumberColumn("Chunks", format="%d"),
            "size_kb": st.column_config.NumberColumn("Size (KB)", format="%.1f"),
            "status": "Status",
        },
    )

    skipped = df[df["status"] != "ok"]
    if not skipped.empty:
        st.warning("Some files were skipped during extraction:")
        for _, row in skipped.iterrows():
            st.write(f"- **{row['filename']}** (`{row['status']}`): {row['message']}")

    col_meta, col_del = st.columns([3, 2])
    with col_meta:
        st.subheader("Inspect Provenance & Metadata")
        selected_file = st.selectbox("Select document", options=df["filename"].tolist())
        rec = df[df["filename"] == selected_file].iloc[0]
        st.json(
            {
                "doc_id": rec["doc_id"],
                "filename": rec["filename"],
                "title": rec["title"],
                "source_type": rec["source"],
                "format": rec["format"],
                "pages": int(rec["pages"]),
                "chunks": int(rec["chunks"]),
                "author": rec["author"],
                "license": rec["license"],
                "origin_url": rec["origin_url"],
                "retrieved_at": rec["retrieved_at"],
                "status": rec["status"],
                "message": rec["message"] or "OK",
            }
        )

    with col_del:
        st.subheader("Delete User Document")
        user_files = df[df["source"] == "user"]["filename"].tolist()
        if not user_files:
            st.info("No user-uploaded documents to delete. Built-in Demo Corpus files are protected.")
        else:
            to_delete = st.selectbox("Select uploaded file to remove", options=user_files)
            if st.button("Delete Selected Upload", width="stretch"):
                removed = manager.delete_user_document(to_delete)
                if removed:
                    with st.spinner("Updating indices after deletion..."):
                        manager.build_or_load_index(
                            include_demo=st.session_state.get("include_demo", True),
                            include_user=st.session_state.get("include_user", True),
                            force_recompute=False,
                        )
                    st.success(f"Removed '{to_delete}' and refreshed indices.")
                    st.rerun()
                else:
                    st.error(f"Could not delete '{to_delete}'.")
