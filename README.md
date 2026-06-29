# 04 — Multimodal RAG

A Retrieval-Augmented Generation system that understands **text, images, and tables** inside PDF documents.

> A text-only RAG can't answer *"What does the architecture diagram show?"* — but this system can.
> It extracts every content type from the document, builds a dedicated search index per modality,
> routes each query to the right index, and generates an answer that explicitly cites whether the
> information came from a paragraph, a chart, or a data table.

---

## What "Multimodal" Means

| Query | Text-only RAG | This System |
|---|---|---|
| "Explain the authentication flow" | ✅ Can answer | ✅ Can answer |
| "What does the flowchart in section 3 show?" | ❌ Cannot answer | ✅ Captions image, answers from description |
| "What was Q4 revenue?" | ⚠️ Only if table was also in prose | ✅ Extracts table, generates description |
| "Summarise all key findings" | ✅ Partial | ✅ Draws from text + images + tables |

---

## Architecture

```
PDF Document
     │
     ▼
┌────────────────────┐
│  multimodal_parser │  ── pdfplumber extracts text / tables / images
└────────┬───────────┘
         │
    ┌────┴─────────────────────────────────┐
    ▼                ▼                     ▼
┌─────────┐   ┌────────────┐    ┌─────────────────┐
│  Text   │   │   Images   │    │     Tables      │
│ Blocks  │   │  (PNG files)│    │ (list of lists) │
└────┬────┘   └─────┬──────┘    └────────┬────────┘
     │              │                    │
     │       Groq vision caption     LLM description
     │              │                    │
     ▼              ▼                    ▼
┌──────────┐ ┌────────────┐   ┌──────────────────┐
│  FAISS   │ │   FAISS    │   │     FAISS        │
│ Text Idx │ │ Image Idx  │   │   Table Idx      │
└────┬─────┘ └─────┬──────┘   └────────┬─────────┘
     └─────────────┴─────────────────── ┘
                         │
                  ┌──────┴──────┐
                  │ Query Router│  ── classifies query → TEXT / IMAGE / TABLE / ALL
                  └──────┬──────┘
                         │
                  ┌──────┴──────┐
                  │Multi-Retriev│  ── fetches top-k from relevant indexes, merges
                  └──────┬──────┘
                         │
                  ┌──────┴──────┐
                  │  Generator  │  ── Groq builds final answer from mixed context
                  └─────────────┘
```

---

## Model Comparison

| Modality | Model | Why |
|---|---|---|
| Text | all-MiniLM-L6-v2 | Fast, free, runs locally, strong retrieval quality |
| Images | Groq (`meta-llama/llama-4-scout-17b-16e-instruct`) | Vision-capable Llama model — understands charts, diagrams, photos |
| Tables | Groq (`llama-3.3-70b-versatile`) | Strong at structured data reasoning; converts rows to prose |
| Generation | Groq (`llama-3.3-70b-versatile`) | Best reasoning across mixed text / image / table context |

**Alternative (cost-free images):** [LLaVA](https://ollama.com/library/llava) via Ollama runs locally and produces comparable captions without API charges.

---

## Setup

### 1. Clone and enter the project
```bash
cd 04-multimodal-rag
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY
```

### 5. Add a PDF document
```bash
cp /path/to/your/document.pdf data/sample_docs/
```

---

## Usage

### Ask a single question
```bash
python main.py --file data/sample_docs/annual_report.pdf \
               --query "What was Q4 revenue?"
```

### Skip image captioning during development (saves vision API cost)
```bash
python main.py --file data/sample_docs/annual_report.pdf \
               --query "Summarise the key findings" \
               --skip-images
```

### Skip both images and tables (fastest, text-only mode)
```bash
python main.py --file data/sample_docs/report.pdf \
               --query "What is the company's strategy?" \
               --skip-images --skip-tables
```

### Interactive Q&A loop
```bash
python main.py --file data/sample_docs/annual_report.pdf --interactive
```

### Use a different model
```bash
python main.py --file data/sample_docs/report.pdf \
               --query "Describe the architecture diagram" \
               --model llama-3.3-70b-versatile \
               --vision-model meta-llama/llama-4-scout-17b-16e-instruct
```

### Full CLI reference
```
--file           Path to PDF document (required)
--query          Question to answer
--model          Text generation model (default: llama-3.3-70b-versatile)
--vision-model   Vision-capable model for image captioning (default: meta-llama/llama-4-scout-17b-16e-instruct)
--skip-images    Skip Groq vision image captioning
--skip-tables    Skip LLM table description generation
--interactive    Interactive Q&A loop after indexing
```

### Or use the browser UI

```bash
streamlit run streamlit_app.py
```

Upload a PDF at `http://localhost:8501`, see how many text/image/table
elements were found, then ask questions — answers show which modality
(text, image, or table) was used, with matched images displayed inline.

---

## Cost Considerations

> ⚠️ **Vision calls cost more than text-only calls. Use `--skip-images` during development.**

Groq's free tier covers vision calls too — the limiting factor is rate limits
(requests/minute and tokens/minute), not direct dollar cost. Check
[console.groq.com/docs/rate-limits](https://console.groq.com/docs/rate-limits) for current limits. As a rule of thumb:
- Captioning a batch of images on a 50-page document is the single biggest line item
- Captions are generated once and cached; re-running queries does not re-caption

**Cost optimisation tips:**
1. `--skip-images` — bypass Groq vision entirely during development
2. Pre-generate captions once, save to JSON, reload on subsequent runs
3. Use LLaVA locally (no rate limits) for heavy development, Groq vision for production
4. Use `llama-3.1-8b-instant` for table descriptions if you want faster/lighter calls

---

## What This Can vs Cannot Answer

### CAN answer (multimodal RAG)
- "What does the flowchart in section 3 show?" → image caption search
- "What was Q3 revenue according to the table?" → table description search
- "Describe the network architecture diagram" → image caption search
- "What were the year-over-year growth percentages?" → table search
- "Explain the data pipeline shown in figure 2" → image + text combined

### CANNOT answer (text-only RAG)
- "What does the flowchart in section 3 show?" — no image content indexed
- "What was Q3 revenue?" — only if the number also appeared in prose

---

## Comparison with Project 1 (Basic RAG)

| Feature | Project 1 (Basic RAG) | Project 4 (Multimodal RAG) |
|---|---|---|
| Content types | Text only | Text + Images + Tables |
| Indexes | 1 FAISS index | 3 FAISS indexes |
| Embedding model | all-MiniLM-L6-v2 | all-MiniLM-L6-v2 (same) |
| LLM calls | Generation only | Captioning + Table desc + Classification + Generation |
| Query routing | None (always searches) | Router classifies query → selects relevant index(es) |
| Image understanding | ❌ | ✅ Groq vision captions |
| Table understanding | ❌ | ✅ LLM-generated descriptions |
| Cost | Free (local embeddings + Groq free tier, rate-limited) | Free, but rate-limited for heavy image use |
| Complexity | Low | High |

**New concepts introduced in this project:**
- Multimodal document parsing (pdfplumber)
- Vision model integration (Groq vision via base64 image encoding)
- Multiple specialised FAISS indexes (one per modality)
- Query routing / intent classification
- Cross-modality result merging and ranking
- Modality-aware generation prompts

---

## Project Structure

```
04-multimodal-rag/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── sample_docs/         ← Put your PDF files here
│   └── extracted/
│       ├── images/          ← PNG files extracted from PDFs
│       └── tables/          ← CSV files extracted from PDFs
├── src/
│   ├── multimodal_parser.py ← PDF → text + images + tables
│   ├── text_indexer.py      ← FAISS index for text chunks
│   ├── image_processor.py   ← Groq vision image captioning
│   ├── image_indexer.py     ← FAISS index for image captions
│   ├── table_processor.py   ← LLM table → prose description
│   ├── table_indexer.py     ← FAISS index for table descriptions
│   ├── query_router.py      ← Classify query → modality(ies)
│   ├── multi_retriever.py   ← Fetch + merge results from indexes
│   └── generator.py         ← Build prompt + call LLM
└── main.py                  ← CLI entry point
└── streamlit_app.py         ← Browser UI (same pipeline, no CLI flags)
```
