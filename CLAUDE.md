# Document Preparation Engine — Operating Manual

## 1. Co je tento projekt

Pipeline pro pripravu dokumentu do formatu vhodneho pro RAG system. Dve hlavni faze:

1. **Prevod na Markdown** — zdrojove dokumenty (legislativa z e-Sbirky, CSN normy, DOCX, PDF/skeny) → cisty strukturovany Markdown
2. **Chunking** — Markdown → chunky s vektory (Jina AI embeddings, 512-dim) → JSON soubory pro ingest do Qdrant + Elasticsearch

Tri vstupni pipeline:
- **OCR Pipeline:** PDF/obrazky → Gemini Vision (4-vrstva fallback) → Markdown
- **JSON Pipeline:** JSON z e-Sbirky → FragmentTransformer → Markdown (pro legislativu)
- **DOCX Pipeline:** .docx → DocxConverter (OOXML parsing) → Markdown

Chunker ma dva mody:
- **Normalní mod** (normy): chunky na urovni odstavcu a tabulkovych radku
- **Legislativni mod** (aktivovany automaticky pri >= 3 § v dokumentu): chunky na urovni celych § paragrafu

## 2. Tech Stack

| Vrstva | Technologie | Pouziti |
|--------|------------|---------|
| Jazyk | Python 3.14 | Venv v projektu |
| Web UI | Streamlit + streamlit-code-editor | app.py |
| OCR | Google Gemini API (gemini-2.5-flash/pro) | llm_client.py |
| Embeddings | Jina AI v3 (512-dim, late chunking) | jina_late_chunker.py |
| PDF | PyMuPDF (fitz) | utils.py |
| Obrazky | Pillow + pillow-heif | utils.py |
| Tokenizace | tiktoken (cl100k_base) | jina_late_chunker.py |
| YAML | PyYAML | transformers/json_transformer.py |
| HTTP | requests | jina_late_chunker.py |
| Analyza | numpy, matplotlib, seaborn, scikit-learn | embedding_analyzer.py |
| DB | SQLite3 | database.py |
| Markdown | markdown (Python) | utils.py |

## 3. Jak spustit

```bash
source venv/bin/activate
streamlit run app.py

# Standalone chunker test
python jina_late_chunker.py
```

**Environment variables (.env):**
```
GOOGLE_API_KEY=...          # Gemini API klic
GEMINI_MODEL=...            # Default model (gemini-2.5-flash)
GEMINI_PRO_MODEL=...        # Pro model (gemini-2.5-pro)
JINA_EMBEDDING_API_KEY=...  # Jina AI API klic
```

## 4. Adresarova struktura

```
ocr/
├── app.py                          # Streamlit web UI (3 taby: Main, Chunking, Library)
├── processor.py                    # Pipeline orchestrator (OCR, JSON, DOCX routing)
├── llm_client.py                   # GeminiClient — 4-vrstva OCR s retry
├── jina_late_chunker.py            # CORE: Chunking engine + Jina embedding + § grouping
├── embedding_analyzer.py           # Analyza embedding prostoru (koherence, PCA)
├── validator.py                    # Read-only Markdown validace
├── utils.py                        # PDF konverze, image loading, document cleanup
├── database.py                     # SQLite manager (history.db)
├── docx_converter.py               # DOCX → Markdown (OOXML parsing)
├── transformers/
│   ├── __init__.py                 # Package init
│   └── json_transformer.py         # JSON → Markdown pro legislativu (4-stage pipeline)
├── rules/
│   ├── prevod.txt                  # Hlavni OCR pravidla pro Gemini
│   ├── markdown.txt                # TO-DO generation pravidla (loaded, pipeline disabled)
│   ├── smart_scan.txt              # Smart scan prompty (cisla stranek + hlavicky)
│   ├── fallback_prompt.txt         # Fallback prompt pro Layer 3/4
│   └── legal_document_types.yaml   # Legislativni typ → sablona mapovani
├── assets/                         # favicon.ico, favicon.png, logo.png
├── process_notes/                  # architecture_decisions.md (ADR log)
├── README.md                       # Verejna dokumentace projektu
├── .env                            # API klice (v .gitignore)
├── .env.example                    # Sablona pro .env
├── .gitignore                      # Chroni .env, venv, __pycache__, *.db, pracovni poznamky
├── requirements.txt                # Python zavislosti
├── run.command                     # macOS double-click launcher
└── history.db                      # SQLite databaze dokumentu
```

## 5. Architektura & Data Flow

```
Vstup                     Konverze                    Chunking              Vystup
─────                     ────────                    ────────              ──────
PDF/Images ──→ llm_client.py ──┐
                               │
JSON (e-Sbirka) → json_transf.─┼──→ finalize_cleanup ──→ validator ──→ DB
                               │         (utils.py)     (read-only)   (SQLite)
DOCX ────→ docx_converter.py ──┘

Markdown (z DB/UI) ──→ jina_late_chunker.py ──→ Jina API
                        │                          │
                        ├─ _is_legal_document()    ▼
                        ├─ parse_document()     JSON s vektory
                        ├─ _merge_short_chunks()
                        └─ create_batches()
```

**Legislativni mod:** Pokud dokument obsahuje >= 3 `### § N` headery, parser grupuje obsah po celych paragrafech (§) misto po prazdnych radcich. Velke § se deli na hranicich odstavcu `**(N)**`.

## 6. DANGER ZONES — Co nesmi byt rozbito

- **DZ-1:** Embedding dimenze MUSI byt 512 — Qdrant kolekce nastavena na 512-dim
- **DZ-2:** Chunk schema `{id, parent_id, text, vector, metadata}` je API kontrakt s RAG
- **DZ-3:** `legal_document_types.yaml` a `json_transformer.py` DEFAULT_RULES MUSI byt synchronni
- **DZ-4:** Legislativni mod threshold >= 3 § v dokumentu — nemen bez testu
- **DZ-5:** Header parent_id hierarchie — root ukazuje na source_id, ostatni na parent header
- **DZ-6:** Jina API parametry (`late_chunking: true`, `task: retrieval.passage`, `model: jina-embeddings-v3`) — zmena znehodnoti existujici embeddings
- **DZ-7:** `prevod.txt` pravidla urcuji format OCR vystupu — zmena muze rozbit chunking parser
- **DZ-8:** Short-chunk merge POUZE se stejnym parent_id — nikdy cross-parent, nikdy headery/tabulky
- **DZ-9:** .env obsahuje API klice — nikdy nezobrazuj, nekopiruj, neloguj

## 7. Verifikacni checklist

```bash
# Syntax check vsech modulu
for f in app.py processor.py llm_client.py jina_late_chunker.py docx_converter.py \
         validator.py database.py embedding_analyzer.py utils.py \
         transformers/json_transformer.py; do
  python3 -c "import ast; ast.parse(open('$f').read()); print('$f: OK')"
done

# YAML validace
python3 -c "import yaml; yaml.safe_load(open('rules/legal_document_types.yaml')); print('YAML OK')"

# Legislativni test (§ grouping) — obsah jednoho § musi zustat JEDEN chunk,
# tj. prazdne radky uvnitr § nesmi delit odstavce (DZ-4)
python3 -c "
from jina_late_chunker import JinaLateChunker
import tiktoken
c = JinaLateChunker.__new__(JinaLateChunker)
c.api_key = None; c.tokenizer = tiktoken.get_encoding('cl100k_base'); c.MAX_TOKENS = 512
md = '# Z\n### § 1\n**(1)** A.\n\n**(2)** B.\n\n**(3)** C.\n### § 2\n**(1)** D.\n### § 3\n**(1)** E.'
b = c.parse_document(md, 'T'); b = c._merge_short_chunks(b)
p = [x for x in b if x.type == 'paragraph']
print(f'legal_mode: {c._is_legal_document(md)} (must be True)')
print(f'Paragraphs: {len(p)} (must be 3 — jeden na kazdy §, ne 5)')
"

# Normovy regresni test
python3 -c "
from jina_late_chunker import JinaLateChunker
import tiktoken
c = JinaLateChunker.__new__(JinaLateChunker)
c.api_key = None; c.tokenizer = tiktoken.get_encoding('cl100k_base'); c.MAX_TOKENS = 512
md = '# CSN\n## 5\n### 5.3\nOdstavec 1.\n\nOdstavec 2.'
b = c.parse_document(md, 'T')
p = [x for x in b if x.type=='paragraph']
print(f'Paragraphs: {len(p)} (must be 2)')
"

# Zadne --- v legislativnich sablonach
grep -c '\-\-\-' transformers/json_transformer.py rules/legal_document_types.yaml
```

## 8. Konvence

- **Naming:** PascalCase pro tridy, snake_case pro funkce a promenne
- **Komentare:** Anglicky pro docstringy, cestina pro inline komentare
- **Type hints:** Na vsech verejnych funkcich
- **Importy:** stdlib → third-party → local
- **Markdown pravidla:** Viz `rules/prevod.txt`
- **HTML v tabulkach:** Pouze `colspan` a `rowspan` atributy

## 9. Architektonicka rozhodnuti

Viz `process_notes/architecture_decisions.md` (7 rozhodnuti).

## 10. Lokalni pracovni poznamky (nejsou v repozitari)

`docs/audits/` a `process_notes/lessons_learned.md` jsou v `.gitignore`. Popisuji stav
kodu pred uklidem — .gitignore chybel, requirements.txt byl neuplny, existovaly bare
`except:` bloky a desitky mrtvych test skriptu. Nic z toho uz neplati, takze publikovat
je by znamenalo tvrdit o projektu nepravdy.

## 11. Zname limitace

1. **OCR je nedeterministicky** — Gemini produkuje ruzne vystupy pro stejny vstup
2. **DOCX ignoruje inline formatovani** — Bold/italic v odstavcich se zahazuji
3. **DOCX ignoruje matematiku a obrazky** — `m:` namespace a images se preskakuji
4. **`markdown.txt` loaded ale pipeline disabled** — Korekce deaktivovany uzivatelem 2025-12-23
5. **`[...SAFETY SPLIT...]` marker** — Layer 3 OCR marker neni cisteny v cleanup
6. **Temp soubor race condition** — `processor.py` pouziva fixni `temp_upload.pdf`

## 12. Integrace s RAG systemem

**Vystupni schema:**
```json
{
  "id": "uuid",
  "parent_id": "uuid (parent header ID, nebo source_id pro root)",
  "text": "raw content (HTML/Markdown)",
  "vector": [512 floats],
  "metadata": {
    "source": "document_id",
    "type": "header|paragraph|paragraph_part|table_row|table_header",
    "chunk_index": 42,
    "header_path": ["Dokument", "Cast 1", "§ 1"],
    "level": 2
  }
}
```

**Typy chunku:**
| Typ | Popis |
|---|---|
| `header` | Nadpis (H1-H6), parent_id → parent header |
| `paragraph` | Textovy odstavec (nebo cely § v legislativnim modu) |
| `paragraph_part` | Cast rozdeleneho odstavce/§ (> 512 tokenu) |
| `table_header` | Hlavicka tabulky (prvni radek) |
| `table_row` | Datovy radek tabulky |

## 13. Quick Reference

```bash
# Spusteni
streamlit run app.py

# Soubory (14 Python modulu)
find . -name "*.py" | grep -v venv | wc -l

# Hlavni soubory (serazene podle dulezitosti)
# 1. jina_late_chunker.py  — chunking engine + § grouping + embedding
# 2. app.py                — web UI
# 3. llm_client.py         — OCR engine (4-layer fallback)
# 4. processor.py          — pipeline orchestrator
# 5. json_transformer.py   — legislativa konverze
# 6. docx_converter.py     — DOCX konverze
# 7. validator.py          — kvalitni kontrola
# 8. utils.py              — PDF utilities + cleanup
```
