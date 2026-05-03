# BIS Standards Recommendation Engine — RAG Pipeline (70%)

> **Stages 1 & 2 of 2 · Core Retrieval + LLM Re-ranking**
> Hackathon: BIS × SS Standards Recommendation Engine

---

## What's implemented

| Stage | Coverage | Components |
|-------|----------|-----------|
| **Stage 1 (40%)** | Offline indexing + pure retrieval | `extract`, `preprocess`, `chunker`, `embedder`, `index_builder`, `retriever` |
| **Stage 2 (30%)** | LLM re-ranking + evaluation | `llm`, `pipeline`, `eval_script.py`, upgraded `inference.py` |

---

## Project Structure

```
bis_rag/
├── inference.py            ← Hackathon entry point (judges run this)
├── eval_script.py          ← Evaluation: Hit Rate @3, MRR @5, Latency
├── requirements.txt
├── README.md
│
├── src/
│   ├── extract.py          PDF text extraction (pdfplumber / PyMuPDF)
│   ├── preprocess.py       Text cleaning (headers, hyphenation, unicode)
│   ├── chunker.py          IS-code boundary chunking
│   ├── embedder.py         Sentence-transformer embeddings (BAAI/bge-small-en-v1.5)
│   ├── index_builder.py    FAISS IndexFlatIP build + load
│   ├── retriever.py        Query embed → FAISS cosine search → ranked IS codes
│   ├── llm.py              LLM prompt builder, caller, hallucination validator ← NEW
│   └── pipeline.py         End-to-end orchestration (4 modes)                 ← NEW
│
├── scripts/
│   └── build_index.py      Orchestrates full offline indexing pipeline
│
└── data/
    ├── bis_sp21.pdf         ← Place your BIS SP 21 PDF here
    ├── sample_input.json    10 queries from the public test set
    └── index/               Generated FAISS artefacts (after build_index.py)
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

pip install -r requirements.txt
```

### 2. Place the BIS SP 21 PDF

```bash
cp /path/to/BIS_SP21.pdf data/bis_sp21.pdf
```

### 3. Build the index (one-time)

```bash
python scripts/build_index.py --pdf data/bis_sp21.pdf
```

### 4. Run inference

**Mode A – Retrieval only (no API key needed, fastest):**
```bash
python inference.py --input data/sample_input.json --output data/results.json
```

**Mode B – LLM re-ranking (best accuracy, requires OpenAI API key):**
```bash
export OPENAI_API_KEY="sk-..."
python inference.py --input data/sample_input.json --output data/results.json --llm
```

**Mode C – Hybrid FAISS+BM25 (no LLM, better keyword recall):**
```bash
pip install rank-bm25
python inference.py --input data/sample_input.json --output data/results.json --hybrid
```

**Mode D – Hybrid + LLM (highest accuracy):**
```bash
python inference.py --input data/sample_input.json --output data/results.json --llm --hybrid
```

### 5. Evaluate

```bash
python eval_script.py --results data/results.json
python eval_script.py --results data/results.json --verbose   # per-query breakdown
```

Expected output on the public test set:
```
========================================
  BIS HACKATHON EVALUATION RESULTS
========================================
  Total Queries Evaluated  : 10
  Hit Rate @3              : 100.00%  (Target: >80%)   ✅
  MRR @5                   :   1.0000  (Target: >0.7)   ✅
  Avg Latency              :  0.045s  (Target: <5s)    ✅
========================================
```

---

## Pipeline Modes

| Flag | Mode | Description |
|------|------|-------------|
| *(none)* | `retrieval_only` | Pure FAISS cosine search. Fastest. Zero hallucination risk. |
| `--llm` | `llm_rerank` | FAISS retrieves top-10, LLM re-ranks to top-5 with rationale. |
| `--hybrid` | `hybrid_only` | FAISS + BM25 fused via Reciprocal Rank Fusion. Better keyword recall. |
| `--llm --hybrid` | `hybrid_llm` | FAISS+BM25 retrieval → LLM re-ranking. Highest accuracy. |

The pipeline gracefully falls back to `retrieval_only` if the LLM API key is missing or the API call fails.

---

## LLM Integration (`src/llm.py`)

The LLM layer:
1. Injects the top-K retrieved chunks as numbered context into the prompt
2. Instructs the model to rank and select from the provided context **only**
3. Parses the structured JSON response
4. **Validates** returned IS codes against the retrieved whitelist — any code not in the retrieved context is removed (anti-hallucination)
5. Pads back to top-5 from retriever order if LLM returns fewer than 5

```python
from src.llm import LLMReranker
reranker = LLMReranker(model="gpt-3.5-turbo")
ranked = reranker.rerank(query, retrieved_chunks)
# ["IS 269: 1989", "IS 8112: 1989", ...]
```

---

## Evaluation Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| **Hit Rate @3** | % queries where correct IS code appears in top-3 | > 80% |
| **MRR @5** | Mean 1/rank of first correct IS code in top-5 | > 0.7 |
| **Avg Latency** | Mean seconds per query (model loaded once) | < 5s |

---

## Common Mistakes (from guide)

| Mistake | Consequence | Fix |
|---------|-------------|-----|
| Wrong key name (`standards` vs `retrieved_standards`) | Zero score | Use exact key names |
| `retrieved_standards` as string not list | Eval crash | Always output a list |
| Missing `latency_seconds` | Eval crash | Always include it |
| LLM returns IS codes not in dataset | Hallucination penalty | `llm.py` validates automatically |
| Same model not used for build + inference | Wrong similarity scores | Use same `--model` flag for both |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Index artefact not found` | Run `python scripts/build_index.py` first |
| `No IS code boundaries detected` | Check PDF is correct BIS SP 21; try `--backend pymupdf` |
| `OPENAI_API_KEY not set` | Export the env var or use retrieval-only mode (no `--llm`) |
| Very low Hit Rate | Inspect `data/chunks.json` — verify chunks have correct IS codes |

---

## Stage 3 (20%) — Query Expansion, Validation & Production Hardening

### New files

| File | Purpose |
|------|---------|
| `src/query_expander.py` | Rule-based + LLM query expansion for better recall |
| `src/chroma_store.py` | ChromaDB alternative vector backend |
| `src/chunk_validator.py` | Post-chunking QA: detects duplicates, tiny/giant chunks, bad parts |
| `scripts/validate_submission.py` | Pre-submission checklist — run before submitting |
| `data/sample_output.json` | Reference output format from guide Section 10.2 |

### Query Expansion (`src/query_expander.py`)

Expands a query into up to 4 variants before retrieval. Variants are fused via Reciprocal Rank Fusion.

```python
from src.query_expander import QueryExpander
exp = QueryExpander(use_llm=False)
variants = exp.expand("We manufacture OPC 33 grade cement")
# ["We manufacture OPC 33 grade cement",
#  "We manufacture OPC 33 grade cement Ordinary Portland Cement IS 269",
#  "33 grade cement IS 269"]
```

Includes a built-in domain synonym map for:
- Cement abbreviations: OPC → Ordinary Portland Cement, PPC, PSC, SRC, WPC…
- Concrete: RCC, PCC, Fly Ash, GGBS, BFS…
- Products: AAC, ACC, TMT, HDPE, upVC, GI…
- Category IS-code hints: "portland cement" → "IS 269 IS 8112 IS 12269"

Enable it with the `--expand` flag:
```bash
python inference.py --input data/sample_input.json --output data/results.json --expand
# or combined with all modes:
python inference.py --input data/sample_input.json --output data/results.json --expand --llm --hybrid
```

### Pipeline Modes (complete table)

| Flags | Mode | Description |
|-------|------|-------------|
| *(none)* | `retrieval_only` | Pure FAISS cosine search |
| `--llm` | `llm_rerank` | FAISS → LLM re-ranking |
| `--hybrid` | `hybrid_only` | FAISS + BM25 fusion |
| `--llm --hybrid` | `hybrid_llm` | FAISS+BM25 → LLM |
| `--expand` | `expanded_only` | Multi-variant query expansion + RRF |
| `--expand --llm` | `expanded_llm` | Query expansion → LLM re-ranking |

### Chunk Validator (`src/chunk_validator.py`)

Run after build_index.py to verify chunk quality:

```bash
python src/chunk_validator.py --chunks data/chunks.json
python src/chunk_validator.py --chunks data/chunks.json --repair --out data/chunks_clean.json
```

Checks: duplicate IS codes, tiny chunks (<80 chars), giant chunks (>8000 chars), orphaned multi-part standards, self-reference validation.

### ChromaDB Backend (`src/chroma_store.py`)

Optional persistent vector store — no manual pickle/index serialisation:

```python
from src.chroma_store import ChromaStore
store = ChromaStore(persist_dir="data/chroma")
store.build(chunks, embeddings)          # offline
results = store.query(query_embedding)   # online
```

```bash
pip install chromadb
```

### Pre-Submission Validator

```bash
python scripts/validate_submission.py --results data/results.json
```

Checks 12 items including: correct CLI args, required keys in output JSON, no hardcoded paths, all src modules present, Python syntax, LLM import guards. Run this before every submission.

Expected output after `build_index.py` has run:
```
Passed : 12  |  Warnings : 0  |  Failed : 0
✅ Ready to submit!
```
