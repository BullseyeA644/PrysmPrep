# PrysmPrep

**AI-powered Previous Year Question Paper Intelligence**

PrysmPrep is a beginner-friendly RAG application for organising previous-year question papers. Upload text-based PDFs, search their content, ask questions across papers, browse extracted questions, and find semantically similar questions from different years.

The first release focuses on a small, understandable RAG pipeline. It uses direct Python modules rather than hiding the core steps behind a large framework.

## Features

- Upload one or more text-based PDF question papers.
- Extract page text with per-page source references using `pypdf`.
- Split page text into overlapping chunks.
- Create sentence embeddings with Sentence Transformers.
- Store and search embeddings with FAISS.
- Ask questions using retrieval-augmented generation with Gemini.
- Use retrieval-only mode without an API key.
- Filter retrieval by subject and year.
- Extract question-like lines from PDFs using simple heuristics.
- Import a structured CSV question bank.
- Browse and export extracted questions.
- Detect semantically similar questions that appear in multiple years.
- Show source file and page references.

## Technology

| Part | Technology |
|---|---|
| Interface | Streamlit |
| PDF text extraction | pypdf |
| Chunking | Custom Python |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector index | FAISS CPU |
| Answer generation | Google Gemini API |
| Data storage | Local JSON and FAISS files |

## Requirements

- Python 3.11 or 3.12 recommended.
- Internet access for the first installation and embedding-model download.
- A Gemini API key for generated answers. Retrieval and search work without a key.

## Run on Windows

1. Extract the ZIP file.
2. Open the `PrysmPrep` folder.
3. Install Python 3.11 or 3.12 if it is not already installed.
4. Double-click `run_windows.bat`.

Or run these commands in PowerShell from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks environment activation, use Command Prompt and run:

```bat
.venv\Scripts\activate.bat
```

## Run on macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Add a Gemini API key

You have two options.

**Option A: Enter it in the sidebar**

Run PrysmPrep and paste your Gemini API key into the sidebar field. The key remains in the current Streamlit session and is not written to project files.

**Option B: Use an environment file**

Copy `.env.example` to a new file named `.env` in the main `PrysmPrep` folder. Open `.env` and replace the placeholder with your real key:

```env
GEMINI_API_KEY=your_real_gemini_api_key
```

The app loads `.env` automatically at startup. Restart Streamlit after changing the file. The `.env` file is ignored by Git, but do not share it.

You can change the model name in the sidebar if your API account uses a different available Gemini model.

## First run

1. Open the Overview page.
2. Click **Load sample question bank**. The sample records are fictional examples.
3. Open **Ask Prysm** and ask: `Explain the spiral model`.
4. Open **Question Bank** to filter by subject, year, or marks.
5. Open **Repeated Questions** and click **Find repeated questions**.
6. Upload your own text-based PDF papers when ready.

The embedding model downloads the first time it is used. The first run may take longer.

## CSV format

You can import a CSV with these columns:

| Column | Required | Example |
|---|---|---|
| question | Yes | Explain the spiral model. |
| subject | No | Software Engineering |
| year | No | 2024 |
| marks | No | 5 |
| source | No | SE End Semester 2024 |
| page | No | 3 |

Only `question` is required. Save CSV files as UTF-8 when possible.

## How the RAG pipeline works

```text
PDF or CSV
    |
    v
Text extraction
    |
    v
Chunking and metadata
    |
    v
Sentence Transformer embeddings
    |
    v
FAISS vector index
    |
    v
User question -> query embedding
    |
    v
Similarity search + subject/year filters
    |
    v
Retrieved source passages
    |
    v
Gemini answer with source labels
```

## Project structure

```text
PrysmPrep/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── run_windows.bat
├── .env.example
├── data/
│   └── demo_question_bank.csv
├── storage/
│   └── .gitkeep
├── src/
│   ├── config.py
│   ├── chunking.py
│   ├── question_extractor.py
│   ├── pdf_loader.py
│   ├── ingestion.py
│   ├── storage.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── rag.py
│   └── analytics.py
└── tests/
    ├── test_chunking.py
    └── test_question_extractor.py
```

## Important limitations in this starter version

- Scanned/image-only PDFs need OCR. OCR is not included yet.
- Question extraction from PDFs uses heuristics. Review extracted questions before relying on them.
- Repeated-question detection uses embedding similarity. Similar wording does not always mean the questions are identical.
- Year and subject filters use metadata supplied during upload or in the CSV.
- The chat history is shown in the interface, but follow-up questions are not yet rewritten using earlier chat turns.
- The first release rebuilds the FAISS index after ingestion. Incremental indexing is a future improvement.
- The sample CSV contains invented practice examples, not official past-paper questions.

## Run tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Data and privacy

Uploaded files, extracted text, question records, and the FAISS index are stored in the local `storage/` folder. They are not uploaded by PrysmPrep to a project-hosted server. If you enable Gemini answer generation, retrieved text is sent to Google's Gemini API for that request. Review the provider's terms before using confidential documents.

## Suggested next improvements

1. Add OCR for scanned papers.
2. Improve question extraction with layout-aware PDF parsing.
3. Add exact duplicate detection alongside semantic similarity.
4. Add a topic-frequency dashboard.
5. Add conversational query rewriting.
6. Add answer-quality and retrieval evaluation.
7. Add user accounts and a database only if multi-user deployment is needed.
