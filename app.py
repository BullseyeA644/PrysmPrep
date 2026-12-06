from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables from .env, if present.
load_dotenv(Path(__file__).resolve().parent / ".env")

from src.analytics import find_repeated_questions
from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_RERANKER_MODEL,
    DEMO_CSV_PATH,
    ensure_storage,
)
from src.ingestion import ingest_csv, ingest_pdf, get_document_id
from src.llm import generate_answer
from src.rag import fallback_answer
from src.storage import load_state, save_state
from src.vector_store import load_index, rebuild_index, search_chunks

st.set_page_config(
    page_title="PrysmPrep",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1180px;}
      .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(90,85,220,.15), rgba(20,160,150,.10));
        border: 1px solid rgba(130,130,160,.25);
        margin-bottom: 1.2rem;
      }
      .hero h1 {margin: 0 0 .25rem 0; letter-spacing: -.04em;}
      .hero p {margin: 0; opacity: .78;}
      .small-muted {font-size: .88rem; opacity: .72;}
      div[data-testid="stMetric"] {
        border: 1px solid rgba(130,130,160,.22);
        padding: 12px 14px;
        border-radius: 14px;
        background: rgba(130,130,160,.045);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

ensure_storage()


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(DEFAULT_EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Loading the reranking model...")
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(DEFAULT_RERANKER_MODEL)


def get_configured_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    try:
        if not key and "GEMINI_API_KEY" in st.secrets:
            key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return key


def safe_api_error(exc, api_key):
    detail = str(exc)
    if api_key:
        detail = detail.replace(api_key, "[REDACTED]")
    detail = re.sub(r"AIza[A-Za-z0-9_-]{20,}", "[REDACTED]", detail)
    return f"{type(exc).__name__}: {detail}"[:1800]


def refresh_index(chunks):
    model = get_embedding_model()
    rebuild_index(chunks, model)


def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources used", expanded=False):
        for i, item in enumerate(sources, start=1):
            filename = item.get("source") or item.get("filename") or "Unknown file"
            page = item.get("page")
            subject = item.get("subject") or "General"
            year = item.get("year") or "Year not set"
            location = f"Page {page}" if page else "Question-bank entry"
            st.text(f"[S{i}] {filename}\n{subject} · {year} · {location}")
            st.text(item.get("text", ""))


def render_overview(chunks, questions, documents):
    st.markdown(
        """
        <div class="hero">
          <h1>📚 PrysmPrep</h1>
          <p>Your question papers, organised and searchable with AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Papers / files", len(documents))
    c2.metric("Searchable chunks", len(chunks))
    c3.metric("Extracted questions", len(questions))
    years = sorted({str(q.get("year")) for q in questions if q.get("year")})
    c4.metric("Exam years", len(years))

    st.subheader("Your workspace")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("**What PrysmPrep does**")
        st.write(
            "Upload previous-year papers, search questions by meaning, ask questions "
            "across your documents, and identify similar questions that appeared in "
            "different years."
        )
        st.markdown("**Suggested first steps**")
        st.markdown(
            "1. Load the sample question bank or upload a text-based PDF.\n"
            "2. Open **Ask Prysm** and ask a question.\n"
            "3. Check **Question Bank** for extracted questions.\n"
            "4. Run **Repeated Questions** to find recurring themes."
        )
    with right:
        st.markdown("**Try the sample dataset**")
        st.caption(
            "The included sample questions are fictional examples for testing. "
            "They are not official university papers."
        )
        if st.button("Load sample question bank", type="primary", use_container_width=True):
            sample_bytes = DEMO_CSV_PATH.read_bytes()
            doc_id = get_document_id(sample_bytes)
            if any(d.get("doc_id") == doc_id for d in documents):
                st.info("The sample question bank is already loaded.")
            else:
                new_chunks, new_questions, document = ingest_csv(
                    sample_bytes, "demo_question_bank.csv"
                )
                chunks.extend(new_chunks)
                questions.extend(new_questions)
                documents.append(document)
                save_state(chunks, questions, documents)
                with st.spinner("Building the search index..."):
                    refresh_index(chunks)
                st.success(
                    f"Loaded {len(new_questions)} sample questions. "
                    "Open Ask Prysm to try semantic search."
                )
                st.rerun()

    if documents:
        st.subheader("Uploaded files")
        df = pd.DataFrame(
            [
                {
                    "File": d.get("filename"),
                    "Subject": d.get("subject", "General"),
                    "Year": d.get("year") or "Not set",
                    "Pages": d.get("page_count", "-"),
                    "Questions": d.get("question_count", 0),
                }
                for d in documents
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Your workspace is empty. Load the sample question bank or upload your first paper.")


def render_upload(chunks, questions, documents):
    st.title("Upload question papers")
    st.write("Add text-based PDF papers or import a structured CSV question bank.")
    st.info(
        "For this first version, scanned image-only PDFs are not OCR-processed. "
        "Use searchable PDFs where you can select and copy the text."
    )

    with st.container(border=True):
        st.subheader("PDF papers")
        pdf_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploads",
        )
        col1, col2 = st.columns(2)
        with col1:
            subject = st.text_input("Subject for these PDFs", value="General")
        with col2:
            year = st.number_input(
                "Exam year for these PDFs",
                min_value=1990,
                max_value=2100,
                value=2025,
                step=1,
            )
        st.caption("Upload papers from different years in separate batches so each file gets the correct year.")

    with st.container(border=True):
        st.subheader("CSV question bank")
        csv_file = st.file_uploader(
            "Optional: upload a CSV with a question column",
            type=["csv"],
            accept_multiple_files=False,
            key="csv_upload",
        )
        st.caption(
            "Recommended columns: question, subject, year, marks, source, page. "
            "Only question is required."
        )

    if st.button("Process selected files", type="primary", use_container_width=True):
        if not pdf_files and csv_file is None:
            st.warning("Choose at least one PDF or CSV file first.")
            return

        added_chunks = 0
        added_questions = 0
        skipped = []
        model_needed = False

        with st.spinner("Reading files and preparing your question bank..."):
            for uploaded in pdf_files or []:
                content = uploaded.getvalue()
                doc_id = get_document_id(content)
                if any(d.get("doc_id") == doc_id for d in documents):
                    skipped.append(f"{uploaded.name}: already uploaded")
                    continue
                new_chunks, new_questions, document, no_text_pages = ingest_pdf(
                    content,
                    uploaded.name,
                    subject.strip() or "General",
                    int(year),
                )
                if not new_chunks:
                    skipped.append(
                        f"{uploaded.name}: no selectable text found. It may be a scanned PDF."
                    )
                    continue
                chunks.extend(new_chunks)
                questions.extend(new_questions)
                documents.append(document)
                added_chunks += len(new_chunks)
                added_questions += len(new_questions)
                model_needed = True
                if no_text_pages:
                    skipped.append(
                        f"{uploaded.name}: {len(no_text_pages)} page(s) had no extractable text."
                    )

            if csv_file is not None:
                content = csv_file.getvalue()
                doc_id = get_document_id(content)
                if any(d.get("doc_id") == doc_id for d in documents):
                    skipped.append(f"{csv_file.name}: already uploaded")
                else:
                    try:
                        new_chunks, new_questions, document = ingest_csv(content, csv_file.name)
                        chunks.extend(new_chunks)
                        questions.extend(new_questions)
                        documents.append(document)
                        added_chunks += len(new_chunks)
                        added_questions += len(new_questions)
                        model_needed = True
                    except Exception as exc:
                        st.error(f"Could not import CSV: {exc}")

            if model_needed:
                save_state(chunks, questions, documents)
                refresh_index(chunks)

        if added_chunks:
            st.success(
                f"Added {added_chunks} searchable entries and {added_questions} question records."
            )
        else:
            st.info("No new records were added.")
        for message in skipped:
            st.warning(message)
        if model_needed:
            st.rerun()


def render_ask(chunks):
    st.title("Ask Prysm")
    st.write("Ask questions about the material in your uploaded papers.")
    if not chunks:
        st.info("Upload a paper or load the sample question bank before asking questions.")
        return

    subjects = sorted({c.get("subject", "General") for c in chunks})
    years = sorted({int(c["year"]) for c in chunks if c.get("year")}, reverse=True)
    f1, f2, f3 = st.columns([1.2, 1, 1])
    with f1:
        subject_filter = st.selectbox("Subject", ["All subjects"] + subjects)
    with f2:
        year_options = ["All years"] + [str(y) for y in years]
        year_filter = st.selectbox("Year", year_options)
    with f3:
        top_k = st.slider("Sources to retrieve", min_value=2, max_value=10, value=5)
    use_reranker = st.toggle("Rerank sources", value=True)

    if not st.session_state.get("pyprysm_messages"):
        st.session_state.pyprysm_messages = []

    topbar1, topbar2 = st.columns([1, 5])
    with topbar1:
        if st.button("Clear chat"):
            st.session_state.pyprysm_messages = []
            st.rerun()
    with topbar2:
        st.caption("Answers use retrieved passages. Source references identify the originating file and page.")

    for message in st.session_state.pyprysm_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("api_error"):
                st.error(message["api_error"])
            if message.get("retrieval_note"):
                st.info(message["retrieval_note"])
            if message.get("sources"):
                show_sources(message["sources"])

    if not get_active_api_key():
        st.warning(
            "Gemini API key not set. Search still works, and PrysmPrep will show the best matching passages. "
            "Add a key in the sidebar for generated answers."
        )

    prompt = st.chat_input("Ask something from your question papers...")
    if prompt:
        st.session_state.pyprysm_messages.append({"role": "user", "content": prompt})
        model = get_embedding_model()
        index = load_index()
        if index is None or index.ntotal != len(chunks):
            with st.spinner("Preparing the search index..."):
                index = rebuild_index(chunks, model)

        selected_subject = None if subject_filter == "All subjects" else subject_filter
        selected_year = None if year_filter == "All years" else int(year_filter)
        filters = {"top_k": top_k, "subject": selected_subject, "year": selected_year}
        retrieval_note = None
        try:
            results = search_chunks(
                prompt, model, index, chunks,
                reranker=get_reranker() if use_reranker else None,
                **filters,
            )
        except Exception:
            if not use_reranker:
                raise
            results = search_chunks(prompt, model, index, chunks, **filters)
            retrieval_note = "Reranking was unavailable. Sources are ordered by embedding similarity."

        api_error = None
        if not results:
            answer = (
                "I couldn't find a relevant passage in the selected papers. "
                "Try a broader question or change the subject and year filters."
            )
        else:
            api_key = get_active_api_key()
            if api_key:
                try:
                    answer = generate_answer(
                        prompt,
                        results,
                        api_key=api_key,
                        model_name=st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL),
                    )
                except Exception as exc:
                    api_error = safe_api_error(exc, api_key)
                    answer = "Gemini request failed. Showing retrieved passages instead.\n\n" + fallback_answer(results).split("\n", 1)[-1]
            else:
                answer = fallback_answer(results)

        st.session_state.pyprysm_messages.append(
            {"role": "assistant", "content": answer, "sources": results,
             "api_error": api_error, "retrieval_note": retrieval_note}
        )
        st.rerun()


def render_question_bank(questions):
    st.title("Question bank")
    st.write("Browse questions extracted from your PDFs and imported CSV files.")
    if not questions:
        st.info("No question records yet. Upload PDFs or import a question CSV.")
        return

    df = pd.DataFrame(
        [
            {
                "Question": q.get("question", ""),
                "Subject": q.get("subject", "General"),
                "Year": q.get("year") or "Not set",
                "Marks": q.get("marks") or "",
                "Source": q.get("filename") or q.get("source") or "",
                "Page": q.get("page") or "",
            }
            for q in questions
        ]
    )
    search_text = st.text_input("Filter by words or topic", placeholder="e.g. spiral model, cache mapping...")
    subjects = sorted(str(x) for x in df["Subject"].dropna().unique())
    selected_subject = st.selectbox("Subject filter", ["All subjects"] + subjects)
    years = sorted(
        {str(x) for x in df["Year"].tolist() if str(x) != "Not set"},
        reverse=True,
    )
    selected_year = st.selectbox("Year filter", ["All years"] + years)
    marks = sorted({str(x) for x in df["Marks"].tolist() if str(x).strip()})
    selected_marks = st.selectbox("Marks filter", ["All marks"] + marks)

    filtered = df.copy()
    if search_text.strip():
        filtered = filtered[
            filtered["Question"].str.contains(search_text.strip(), case=False, na=False)
        ]
    if selected_subject != "All subjects":
        filtered = filtered[filtered["Subject"] == selected_subject]
    if selected_year != "All years":
        filtered = filtered[filtered["Year"].astype(str) == selected_year]
    if selected_marks != "All marks":
        filtered = filtered[filtered["Marks"].astype(str) == selected_marks]

    st.caption(f"Showing {len(filtered)} of {len(df)} questions.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered questions as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="prysmprep_question_bank.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_repeated_questions(questions):
    st.title("Repeated-question finder")
    st.write(
        "Find questions with similar meaning across different exam years. "
        "The similarity threshold controls how closely two questions must match."
    )
    if len(questions) < 2:
        st.info("Add at least two question records from different years to use this feature.")
        return

    threshold = st.slider(
        "Semantic similarity threshold",
        min_value=0.70,
        max_value=0.95,
        value=0.84,
        step=0.01,
        help="Higher values are stricter. Review the results because semantic similarity is not proof of an exact repeat.",
    )
    if st.button("Find repeated questions", type="primary"):
        with st.spinner("Comparing question meanings..."):
            model = get_embedding_model()
            groups = find_repeated_questions(questions, model, threshold=threshold)
            st.session_state.pyprysm_repeat_groups = groups
            st.session_state.pyprysm_repeat_threshold = threshold

    if "pyprysm_repeat_groups" in st.session_state:
        groups = st.session_state.pyprysm_repeat_groups
        st.metric("Repeated groups found", len(groups))
        if not groups:
            st.info(
                "No cross-year matches found at this threshold. Try lowering the threshold slightly."
            )
        for number, group in enumerate(groups, start=1):
            years_text = ", ".join(str(y) for y in group["years"])
            with st.expander(
                f"{number}. {group['representative']}  ·  Years: {years_text}",
                expanded=number == 1,
            ):
                st.write(f"**Appeared in:** {years_text}")
                for item in group["items"]:
                    source = item.get("filename") or item.get("source") or "Unknown source"
                    page = f", page {item['page']}" if item.get("page") else ""
                    marks = f", {item['marks']} marks" if item.get("marks") else ""
                    st.markdown(
                        f"- **{item.get('year') or 'Year not set'}:** "
                        f"{item.get('question', '')}  \n"
                        f"  <span class='small-muted'>{source}{page}{marks}</span>",
                        unsafe_allow_html=True,
                    )


# Sidebar
st.sidebar.markdown("## PrysmPrep")
st.sidebar.caption("Previous Year Question Paper Intelligence")
page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Upload Papers", "Ask Prysm", "Question Bank", "Repeated Questions"],
)
st.sidebar.divider()
st.sidebar.markdown("**AI settings**")
saved_key = get_configured_api_key()
api_key_input = st.sidebar.text_input(
    "Gemini API key",
    value=saved_key,
    type="password",
    help="Used only for answer generation. It is not written to your project files.",
)
if api_key_input.strip():
    # Keep the key in this Streamlit session only.
    st.session_state["session_gemini_api_key"] = api_key_input.strip()
else:
    st.session_state.pop("session_gemini_api_key", None)

# Prefer the key entered in the current session over the environment key.
def get_active_api_key():
    return st.session_state.get("session_gemini_api_key") or get_configured_api_key()



gemini_model = st.sidebar.text_input("Gemini model", value=DEFAULT_GEMINI_MODEL)
st.session_state["gemini_model"] = gemini_model.strip() or DEFAULT_GEMINI_MODEL
if st.sidebar.button("Test Gemini connection"):
    key = get_active_api_key()
    if not key:
        st.sidebar.error("No API key detected.")
    else:
        try:
            from google import genai
            with st.spinner("Testing Gemini..."):
                client = genai.Client(api_key=key)
                response = client.models.generate_content(
                    model=st.session_state["gemini_model"],
                    contents="Reply with the single word OK.",
                )
                if not getattr(response, "text", None):
                    raise RuntimeError("Gemini returned no text.")
            st.sidebar.success("Gemini connection successful.")
        except Exception as exc:
            st.sidebar.error(safe_api_error(exc, key))
st.sidebar.caption(f"Embedding model: `{DEFAULT_EMBEDDING_MODEL}`")
st.sidebar.caption("The embedding model downloads on first use.")

chunks, questions, documents = load_state()

if page == "Overview":
    render_overview(chunks, questions, documents)
elif page == "Upload Papers":
    render_upload(chunks, questions, documents)
elif page == "Ask Prysm":
    render_ask(chunks)
elif page == "Question Bank":
    render_question_bank(questions)
elif page == "Repeated Questions":
    render_repeated_questions(questions)

st.sidebar.divider()
st.sidebar.caption("Your files and search index stay in the local project folder.")
