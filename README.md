# Document Preparation Engine

**A document ingestion pipeline for Czech technical standards and legislation — from scans, DOCX files or official legal JSON to embedding-ready chunks for a RAG database.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/OCR-Gemini%20Vision-4285F4?logo=googlegemini&logoColor=white)

![Main Processing tab](docs/screenshots/01-main-processing.png)

*One uploader for all three pathways — a scan, a DOCX or an e-Sbírka JSON export — with the
canonical Markdown output shown in an editable source view.*

---

## The problem

I needed a RAG database over Czech technical standards (ČSN), acts and decrees for my bachelor's thesis. The retrieval quality of that database depends almost entirely on how well the source documents are parsed and chunked — and that turned out to be the part no existing tool handled.

The tools I evaluated — Unstructured and similar open-source parsers, Azure AI Document Intelligence and comparable cloud services — all fell short on the same three points:

1. **Czech.** OCR accuracy on Czech diacritics and Czech-specific typography (decimal commas, en-dashes in structural headings, `§` notation) was not good enough for documents where a single misread digit changes a technical requirement.
2. **Czech legal structure.** A Czech act is not a flat document. It nests `Část → Hlava → Díl → § → odstavec → písmeno`, and a `§` is the unit a lawyer actually cites. Generic parsers flatten this into paragraphs and lose the one boundary that matters.
3. **Densely structured documents.** ČSN standards are roughly 60 % tables — multi-level headers, merged cells, footnotes. Generic chunkers either split tables mid-row or emit them as one unretrievable blob.

The failure mode is subtle: the Markdown these tools produce *looks* fine. It's the chunking that destroys retrieval. Splitting a legal document on blank lines turns a single `§` into 10–20 fragments of ~50 characters each, and each fragment gets an embedding vector that means nothing on its own.

So I built the pipeline myself — from the raw source, whatever form it arrives in, all the way to embedded chunks ready to be pushed into a vector database.

---

## What it does

**OCR is only one of three input pathways.** All three converge on the same clean, canonical Markdown, which is then chunked and embedded:

```mermaid
flowchart LR
    A[PDF / JPG / PNG / HEIC] -->|Gemini Vision<br/>4-layer fallback| M[Canonical<br/>Markdown]
    B[JSON<br/>official e-Sbírka] -->|FragmentTransformer<br/>47 fragment types| M
    C[DOCX] -->|OOXML parser| M
    M --> V[Read-only<br/>validator]
    V --> D[(SQLite<br/>library)]
    D --> CH[Chunker<br/>§-aware]
    CH -->|Jina v3<br/>late chunking| E[JSON chunks<br/>+ 512-dim vectors]
    E --> R[(Qdrant +<br/>Elasticsearch)]
```

| Pathway | Input | How it is parsed | Typical source |
|---|---|---|---|
| **JSON** | Hierarchical legal fragments | `FragmentTransformer` — deterministic, no model involved | Acts and decrees downloaded from the official Czech **e-Sbírka** |
| **DOCX** | Word documents | Direct OOXML parsing — deterministic, no model involved | Drafts, internal documents, digital-native standards |
| **OCR** | Scans and photographs | Gemini Vision with a 4-layer fallback | Paper ČSN standards, scanned appendices |

### Czech legislation never touches OCR

This is a deliberate design point rather than an implementation detail. Acts and decrees are downloaded from the e-Sbírka as structured JSON, where every fragment already carries its type — `Cast`, `Hlava`, `Dil`, `Paragraf`, `Odstavec_Dc`, `Pismeno_Lb`, `Hlavicka_priloha` and forty more — along with its depth and its parent. `FragmentTransformer` rebuilds that flat fragment array into a tree and renders each type through its own Markdown template:

```yaml
Paragraf:      "### {content}"          # → ### § 1
Odstavec_Dc:   "**{number}** {text}"    # → **(1)** Text of the subsection
Pismeno_Lb:    "- **{letter}** {text}"  # → - **a)** Item text
```

The consequence matters for retrieval: **the legal text is byte-exact.** There is no model in the loop, no transcription error, no run-to-run variance — and the `Část → Hlava → Díl → §` hierarchy arrives as explicit structure rather than something a parser has to infer from formatting. OCR is reserved for what genuinely only exists on paper: older printed ČSN standards and scanned appendices.

Everything runs behind a local Streamlit UI with three tabs: **Main Processing** (convert), **Library** (browse and edit past conversions), and **Chunking Studio** (chunk, embed, inspect the embedding space). The UI routes on file type, so a `.json`, a `.docx` and a folder of scans are all just dropped into the same uploader.

![Library tab](docs/screenshots/04-library.png)

*Every conversion is kept in a local SQLite library, re-editable and re-chunkable without
re-running the expensive conversion step.*

---

## Key design decisions

### 1. Legislative mode — chunk on `§`, not on blank lines

The chunker detects a legal document by counting `### § N` headers; at three or more it switches modes. In legislative mode a blank line no longer flushes the paragraph buffer, so the entire body of a `§` stays in one chunk. Flushing happens only at headers, table starts, or EOF. A `§` exceeding 512 tokens is split at `**(N)**` odstavec boundaries and typed `paragraph_part`, never mid-sentence.

This is the single change that made legal retrieval work. Norms are unaffected — they have fewer than three `§` headers, so the mode never activates and paragraph-level splitting continues as before.

### 2. Late chunking instead of independent embedding

Blocks are grouped into macro-batches that fit Jina's 8192-token context window and sent with `late_chunking: true`. Every block is embedded *with the surrounding batch in context*, then the vectors are mapped back to individual blocks. A table row therefore carries the semantic context of its header row.

Alternatives considered: OpenAI `text-embedding-3-small` (1536-dim, no late chunking), Jina v2 (768-dim, no late chunking), local sentence-transformers (no API dependency, but weaker on Czech). The trade-off accepted is vendor lock-in to Jina in exchange for measurably better coherence on structured documents.

### 3. Table rows as first-class chunks

Tables are exploded into a `table_header` chunk plus one `table_row` chunk per row. Each row is linearised into `Column: Value | Column: Value` for embedding while the original HTML is kept as the chunk text. A query like *"maintained illuminance for an office"* matches the specific row rather than a 200-row table.

### 4. Four-layer OCR fallback

Real scans vary wildly, and the Gemini API has quotas. Rather than failing a page, the pipeline degrades:

| Layer | Strategy | Model |
|---|---|---|
| 1 | Batch of 5 pages | Pro |
| 2 | Page by page | Pro |
| 3 | Page split into halves | Flash |
| 4 | Page split into quarters | Flash |

Each layer catches the one above it. A page that survives none is marked `--- PAGE_N_NOT_PROCESSED ---` rather than silently dropped — a visible gap is recoverable, a silent one is not.

### 5. Prompts as data, not code

OCR behaviour lives in `rules/*.txt`, in Czech, versioned alongside the code. `prevod.txt` (373 lines) defines the canonical Markdown contract: how to transcribe tables, formulas, diagrams; when to emit `[...]` for illegible text instead of guessing; how to distinguish `0/O`, `1/l/I`, `5/S`. Changing extraction behaviour means editing a prompt, not the pipeline.

### 6. The validator never writes

`validator.py` scans the output across four pillars — Text & Layout, Headings Logic, Table Structure, Equations — and reports. It never modifies the document. Auto-correction that silently rewrites OCR output is worse than a warning, because it hides the cases where the model guessed.

---

## Results

Measured on the author's corpus (Czech acts as e-Sbírka JSON, ČSN/EN standards via OCR), before and after the legislative-mode work:

| Metric | Before | After |
|---|---|---|
| Chunks per `§` | 10–16 | 1–2 |
| Short paragraph chunks (<30 chars) | ~250 per act | 0 |
| Average paragraph chunk size | ~50 chars | ~400–500 chars |
| Noise chunk ratio, legislation | ~38 % | ~0 % |
| Noise chunk ratio, norms | ~0.1 % | ~0.1 % |
| Self-referential `parent_id` (`parent_id == id`) | ~40 % of chunks | 0 |

The `parent_id` fix matters as much as the chunk sizes: headers used to point at themselves, which made sibling expansion impossible. A query can now walk `WHERE parent_id = <Část I>.id` and get every `§` beneath it.

The engine has processed 96 documents (~11.4 M characters) to date.

### Verifying the result, not assuming it

Chunk quality is not something you can eyeball from the Markdown, so the Chunking Studio
measures the embedding space directly:

![Embedding space coherence](docs/screenshots/03-embedding-coherence.png)

The **smoothing ratio** is the number that matters — global similarity divided by
neighbour similarity. As it approaches 1.0, a neighbouring chunk becomes indistinguishable
from a random one and retrieval degrades into noise. The run above sits at 0.751 against a
0.85 alarm threshold, with local coherence at 0.694: neighbours are related, but still
distinct. The block structure along the heatmap diagonal is `§` grouping made visible —
each bright square is one paragraph holding together as a unit.

---

## Output schema

The contract with the downstream RAG system:

```json
{
  "id": "uuid",
  "parent_id": "uuid of the parent header, or source_id for the root",
  "text": "raw content (Markdown / HTML)",
  "vector": [512 floats],
  "metadata": {
    "source": "document_id",
    "type": "header | paragraph | paragraph_part | table_header | table_row",
    "chunk_index": 42,
    "header_path": ["Zákon č. 258 Sb.", "Část první", "§ 1"],
    "level": 2
  }
}
```

| Chunk type | Meaning |
|---|---|
| `header` | Heading H1–H6; `parent_id` points one level up |
| `paragraph` | A text paragraph, or an entire `§` in legislative mode |
| `paragraph_part` | A slice of a paragraph or `§` that exceeded 512 tokens |
| `table_header` | The header row of a table |
| `table_row` | One data row, linearised for embedding |

![Generated chunks](docs/screenshots/02-chunk-schema.png)

*Real output for Zákon č. 2 Sb.: the root `header` chunk points at the document `source_id`,
the next chunk points back at the root, and `header_path` carries the full breadcrumb the
RAG system needs to cite the passage.*

---

## Getting started

```bash
git clone https://github.com/stepanzuna/document-preparation-engine.git
cd document-preparation-engine

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then fill in your API keys
streamlit run app.py
```

You need two API keys:

| Variable | Where to get it | Used for |
|---|---|---|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) | OCR via Gemini Vision |
| `JINA_EMBEDDING_API_KEY` | [Jina AI](https://jina.ai/embeddings/) | 512-dim embeddings |

`GEMINI_MODEL` and `GEMINI_PRO_MODEL` are optional overrides; they default to `gemini-2.5-flash` and `gemini-2.5-pro`.

> **Run from the repository root.** Prompt rules are loaded from `rules/` by relative path.

macOS users can double-click `run.command` instead.

---

## Project structure

```
.
├── app.py                        # Streamlit UI — 3 tabs (714 lines)
├── processor.py                  # Pipeline orchestrator, routes OCR / JSON / DOCX
│
├── llm_client.py                 # Gemini client: 4-layer OCR fallback, smart scan, retry
├── docx_converter.py             # DOCX → Markdown via direct OOXML parsing
├── transformers/
│   └── json_transformer.py       # e-Sbírka JSON → Markdown, 4-stage pipeline
│
├── jina_late_chunker.py          # Core: parsing, § grouping, batching, Jina embeddings
├── embedding_analyzer.py         # Embedding-space diagnostics (coherence, PCA, decay)
├── validator.py                  # Read-only Markdown quality scan
├── utils.py                      # PDF → images, HEIC loading, final cleanup
├── database.py                   # SQLite document library
│
├── rules/
│   ├── prevod.txt                # Main OCR contract for Gemini (373 lines, Czech)
│   ├── smart_scan.txt            # Page-number and header detection prompts
│   ├── fallback_prompt.txt       # Minimal prompt for OCR layers 3–4
│   ├── markdown.txt              # Correction rules (loaded, pipeline disabled)
│   └── legal_document_types.yaml # 47 fragment types (39 with templates, 8 virtual)
│
├── process_notes/                # Architecture decisions (ADRs) and lessons learned
└── CLAUDE.md                     # Operating manual: danger zones, verification checklist
```

About 4 200 lines of Python across 11 files, plus ~760 lines of prompt and mapping rules.

---

## Known limitations

- **The Gemini SDK is end-of-life.** `google-generativeai` no longer receives updates; migration to `google-genai` is pending and needs live re-testing of all four OCR layers. Affects the OCR pathway only — the JSON and DOCX pathways use no model at all.
- **The OCR pathway is non-deterministic.** The same scan can produce slightly different Markdown across runs. This is why the validator exists and why nothing auto-corrects silently. The JSON and DOCX pathways are fully deterministic and reproducible.
- **DOCX conversion drops inline formatting**, mathematical content (the OOXML `m:` namespace) and embedded images. Structure, tables and lists are preserved.
- **`rules/markdown.txt` is loaded but its correction pipeline is disabled** — corrections happen per chunk during extraction instead.
- **Uploads use a fixed temporary filename**, so concurrent uploads in the same process would race. Fine for the single-user local tool this is; not safe to expose as a shared service.
- **No automated test suite yet.** Verification snippets covering `§` grouping, norm regression and schema invariants live in `CLAUDE.md` § 7 and are run manually.
- **Single-user by design.** Streamlit plus local SQLite, no authentication or multi-tenancy.

---

Built as part of a bachelor's thesis on retrieval over Czech technical and legal documents.
