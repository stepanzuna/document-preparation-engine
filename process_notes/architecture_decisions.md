# Architecture Decisions — Document Preparation Engine

The reasoning behind the choices that shaped this pipeline, with the alternatives
that were considered and the trade-offs accepted.

---

## AD-001: Jina v3 with late_chunking for embeddings

**Decision:** Use `jina-embeddings-v3` model with `late_chunking=True`, 512 dimensions, `retrieval.passage` task type.

**Reason:** Late chunking allows blocks within the same API batch to share context from a wider window (up to 8192 tokens). This means a table row chunk benefits from the embedding context of its header row within the same batch, producing more semantically rich vectors than independent embedding of each chunk.

**Alternatives considered:**
- OpenAI `text-embedding-3-small` (1536-dim): Higher dimensionality, no late chunking support
- Jina v2: Older model, 768-dim, no late chunking
- Local embedding model (e.g., sentence-transformers): No API dependency but requires GPU, lower Czech language quality
- Cohere embed-v3: Multilingual support but no late chunking

**Trade-off:** Vendor lock-in to Jina AI, API dependency (rate limits, costs, downtime), 512-dim is lower than alternatives. BUT: late chunking provides measurably better semantic coherence for structured documents, and 512-dim is sufficient for the document types in this domain.

**Reference:** `jina_late_chunker.py`

---

## AD-002: 4-layer OCR fallback (Pro → Pro sequential → Flash halves → Flash quarters)

**Decision:** Implement progressive degradation for OCR: batch processing with Pro model, then sequential with Pro, then page halves with Flash, then page quarters with Flash.

**Reason:** Real-world document scans vary wildly in quality and complexity. A single-layer approach fails on: (a) quota exhaustion (429 errors), (b) individual pages that crash the model (complex tables, diagrams), (c) large documents exceeding batch limits. The 4-layer cascade ensures every page produces at least some output.

**Alternatives considered:**
- Single model, single pass: Simpler but fragile
- Parallel processing with multiple models: Complex orchestration, expensive
- Queue-based async processing: Better for scale but adds infrastructure complexity
- Pre-processing to detect "hard" pages: Requires another model pass, doubles cost

**Trade-off:** Each fallback layer produces lower quality output. Layer 3/4 output is significantly worse than Layer 1 (no context between halves/quarters, potential duplicate text at overlap boundaries). But partial output is better than no output for an OCR pipeline.

**Reference:** `llm_client.py`

---

## AD-003: Table explosion into atomic row chunks

**Decision:** Decompose every table into `table_header` + individual `table_row` blocks, with each row's `embedding_content` composed as `caption + header_row + data_row`.

**Reason:** Tables in Czech technical standards (ČSN norms) are the primary content type (~60% of chunks). Full tables can be massive (hundreds of rows) and exceed token limits. Row-level chunking enables precise retrieval: a query like "tensile strength of steel grade S235" can match the specific row with that value. The composite `embedding_content` ensures the embedding knows what each column means.

**Alternatives considered:**
- Keep tables as single chunks: Breaks token limits for large tables
- Split tables by arbitrary token count: Breaks semantic row boundaries
- Use column-wise chunking: Worse for row-oriented queries (most common pattern)
- Markdown linearization (`Col1: Val1 | Col2: Val2`): Tested (`_linearize_html_row` exists but unused) — strips HTML structure needed for display

**Trade-off:** Many more chunks per document (a 50-row table → 51 chunks). BUT: retrieval precision is dramatically better, and the composite embedding preserves semantic context.

**Reference:** `jina_late_chunker.py`

---

## AD-004: Structural parsing via Markdown syntax (not DOM/AST)

**Decision:** The chunking parser (`jina_late_chunker.py`) uses regex-based line-by-line parsing of Markdown/HTML to identify block boundaries (headers by `#` prefix, tables by `<table>`/`|` prefix, paragraphs by blank lines).

**Reason:** The input is mixed Markdown + embedded HTML (tables). A proper Markdown AST parser would normalize away the HTML tables. A proper HTML DOM parser would choke on the Markdown. The regex-based approach handles the hybrid format correctly.

**Alternatives considered:**
- Python `markdown` library AST: Normalizes HTML tables into AST nodes, losing raw HTML
- BeautifulSoup for HTML parsing: Cannot handle Markdown sections
- Unified parser (mistune + custom extensions): More complex, harder to debug
- Two-pass approach (separate Markdown and HTML): Fragile boundary detection between formats

**Trade-off:** The regex-based parser is fragile for edge cases (e.g., `|` in non-table context, HTML comments, nested code blocks). But for the known input formats (Gemini OCR output following `prevod.txt` rules, and `json_transformer` output), it works reliably.

**Reference:** `jina_late_chunker.py`

---

## AD-005: DOCX conversion via direct OOXML parsing (not python-docx library)

**Decision:** `docx_converter.py` extracts OOXML from the ZIP container and parses it with `xml.etree.ElementTree`, implementing custom heading detection, table analysis, and markdown rendering.

**Reason:** The `python-docx` library provides high-level access but doesn't expose the detail needed for complex table handling (colspan/rowspan detection, vertical merge tracking) and doesn't produce Markdown output. Direct OOXML parsing gives full control over the mapping from Word styles to Markdown heading levels.

**Alternatives considered:**
- `python-docx` library: Simpler API but no Markdown output, limited table control
- `pandoc` CLI: External dependency, but excellent DOCX→Markdown conversion
- `mammoth` library: Good for simple documents, poor table support
- LibreOffice CLI (`soffice --convert-to`): Heavy dependency, inconsistent Markdown

**Trade-off:** Custom OOXML parsing is more code (~570 LOC) and handles only a subset of OOXML features (no images, no math, limited formatting). BUT: it produces output perfectly aligned with the project's Markdown rules and requires no external tools.

**Reference:** `docx_converter.py`

---

## AD-006: SQLite for document history (not filesystem)

**Decision:** Processed documents are stored in SQLite (`history.db`) with schema: `id, filename, processed_date, markdown_content, source_metadata`.

**Reason:** The Streamlit UI needs fast document listing, loading, editing, and deletion. SQLite provides ACID transactions, simple querying, and single-file deployment without a database server.

**Alternatives considered:**
- Filesystem (one file per document): Simpler but harder to query/list
- PostgreSQL/MySQL: Overkill for local single-user tool
- JSON file: No concurrency safety, slow for large document sets

**Trade-off:** SQLite in the project root is messy (mixes code and data). Should be configurable via env var. But for a single-user Streamlit tool, it's appropriate.

**Reference:** `database.py`

---

## AD-007: Read-only validator (no auto-correction)

**Decision:** `validator.py` performs read-only scanning and returns a structured report of warnings. It does NOT modify the document. The auto-correction pipeline (using `markdown.txt` rules) was disabled by user request on 2025-12-23.

**Reason:** Auto-correction introduced regressions — the LLM-generated TO-DO list sometimes produced invalid replacements that corrupted data. The user decided that manual review of validator warnings is safer than automatic fixes.

**Alternatives considered:**
- Keep auto-correction with better safeguards: `verify_data_preservation()` was implemented but still produced false positives
- Rule-based (non-LLM) auto-correction: Limited to simple patterns, wouldn't catch complex issues
- Multi-pass validation with human-in-the-loop: Too slow for batch processing

**Trade-off:** Users must manually fix issues flagged by the validator. BUT: no risk of automated data corruption.

**Reference:** `validator.py`, `processor.py`
