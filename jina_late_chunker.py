import os
import re
import uuid
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import requests
import tiktoken
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

@dataclass
class SemanticBlock:
    id: str
    parent_id: str # Flat Block Architecture
    content: str  # Raw content (HTML/Markdown) for UI/Display
    type: str  # 'header', 'paragraph', 'table', 'table_header', 'table_row', 'list'
    metadata: Dict[str, Any]
    embedding_content: Optional[str] = None # Linearized/Optimized content for Jina AI

class JinaLateChunker:
    """
    Robust chunker implementing Jina AI's 'Late Chunking' strategy.
    
    Logic:
    1. Parse text into semantic blocks (preserving HTML/Markdown integrity).
    2. Group blocks into "macro-batches" that fit within the context window (8192 tokens).
    3. Send batches to Jina API with 'late_chunking=True'.
    4. Map resulting embeddings back to the original blocks.
    """
    
    JINA_API_URL = "https://api.jina.ai/v1/embeddings"
    MODEL_NAME = "jina-embeddings-v3"
    MAX_TOKENS = 512 # Aggressive sharpening
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("JINA_EMBEDDING_API_KEY")
        if not self.api_key:
            logger.warning("JINA_EMBEDDING_API_KEY not found in environment.")
            
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base") 
        except Exception:
            logger.warning("tiktoken cl100k_base not found, falling back to p50k_base")
            self.tokenizer = tiktoken.get_encoding("p50k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _clean_html_tag(self, text: str) -> str:
        """Removes HTML tags for linearization."""
        return re.sub(r'<[^>]+>', '', text).strip()

    def _clean_html_attributes(self, text: str) -> str:
        """
        Single hook through which every block passes on its way to the Jina API.

        Intentionally a pass-through right now: stripping noise attributes (style,
        class, ...) would make the embedded text diverge from the stored chunk, and
        the chunk text is what the RAG system shows back to the user. Sanitisation
        belongs here if it is ever wanted; the call site is _send_batch_safe().
        """
        return text

    def _linearize_html_row(self, row_html: str, headers: List[str]) -> str:
        """
        Converts <tr><td>Val1</td><td>Val2</td></tr> into "Col1: Val1 | Col2: Val2"
        """
        # Extract cell values
        cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row_html, re.IGNORECASE | re.DOTALL)
        cells = [self._clean_html_tag(c) for c in cells]
        
        parts = []
        for i, cell in enumerate(cells):
            # If we have a header for this column, use it key
            if i < len(headers):
                 parts.append(f"{headers[i]}: {cell}")
            else:
                 parts.append(cell)
        
        return " | ".join(parts)

    def _explode_atomic_block(self, block: SemanticBlock) -> List[SemanticBlock]:
        """
        Decomposes an atomic table block into Header + Rows.
        Implement Universal Row Splitting logic.
        """
        if block.type != 'table':
            return [block]
            
        sub_blocks = []
        
        # --- HTML TABLE STRATEGY ---
        # --- HTML TABLE STRATEGY (Raw Composite) ---
        if '<table' in block.content.lower():
            # 1. Component Extraction (Regex)
            # Find all rows <tr>...</tr>
            rows = re.findall(r'(<tr[^>]*>.*?</tr>)', block.content, re.IGNORECASE | re.DOTALL)
            
            if not rows:
                return [block]
                
            # 2. Identify Context
            header_path = block.metadata.get('header_path', [])
            table_caption = header_path[-1] if header_path else "Table"
            
            # 3. Identify Header Row (Row 0)
            header_row = rows[0]
            
            # Create Header Block (Atomic)
            sub_blocks.append(SemanticBlock(
                id=str(uuid.uuid4()),
                parent_id=block.parent_id,
                content=header_row, 
                type='table_header',
                metadata={
                    "source": block.metadata.get('source'),
                    "header_path": header_path,
                },
                # For the header block itself, we might want the full table context or just the header?
                # "sent raw html tables alway with current table caption and headders row"
                # For the header chunk, it IS the header row.
                embedding_content=f"#### {table_caption}\n<table>\n{header_row}\n</table>"
            ))
            
            # 4. Process Data Rows
            # Skip rows[0] as it is the header
            for row_html in rows[1:]:
                # Strict Raw Composition: Caption + Header + Row
                composite_html = f"#### {table_caption}\n<table>\n{header_row}\n{row_html}\n</table>"
                
                sub_blocks.append(SemanticBlock(
                    id=str(uuid.uuid4()),
                    parent_id=block.parent_id,
                    content=row_html,
                    type='table_row',
                    metadata={
                        "source": block.metadata.get('source'),
                        "header_path": header_path,
                    },
                    embedding_content=composite_html
                ))
            
            return sub_blocks

        # --- MARKDOWN TABLE STRATEGY ---
        if block.content.strip().startswith('|'):
            lines = block.content.strip().split('\n')
            if len(lines) < 2:
                return [block]
            
            # 1. Identify Context
            header_path = block.metadata.get('header_path', [])
            table_caption = header_path[-1] if header_path else "Table"
                
            # 2. Extract Header & Separator
            header_line = lines[0]
            separator_line = lines[1]
            
            # Create Header Block (Atomic)
            # Embedding Content: Caption + Table Header Structure
            header_composite = f"#### {table_caption}\n{header_line}\n{separator_line}"
            
            sub_blocks.append(SemanticBlock(
                id=str(uuid.uuid4()),
                parent_id=block.parent_id,
                content=header_line + "\n" + separator_line, 
                type='table_header',
                metadata={
                    "source": block.metadata.get('source'),
                    "header_path": header_path,
                },
                embedding_content=header_composite
            ))
            
            # 3. Process Data Rows
            for line in lines[2:]:
                if not line.strip(): continue
                
                # Strict Composite: Caption + Header + Separator + Row
                # This ensures every row chunk is a valid standalone markdown table 
                # containing the full schema context.
                row_composite = f"#### {table_caption}\n{header_line}\n{separator_line}\n{line}"
                
                sub_blocks.append(SemanticBlock(
                    id=str(uuid.uuid4()),
                    parent_id=block.parent_id,
                    content=line,
                    type='table_row',
                    metadata={
                        "source": block.metadata.get('source'),
                        "header_path": header_path,
                    },
                    embedding_content=row_composite
                ))
                
            return sub_blocks

        return [block]

    def _is_legal_document(self, text: str) -> bool:
        """Detect legal document by presence of § paragraph headers."""
        paragraph_pattern = r'^#{1,4}\s*§\s*\d+'
        matches = re.findall(paragraph_pattern, text, re.MULTILINE)
        return len(matches) >= 3

    def parse_document(self, text: str, source_id: str) -> List[SemanticBlock]:
        """
        Parses mixed Markdown/HTML into atomic SemanticBlocks.
        CRITICAL: Never strips HTML tags. Tables are atomic.

        Legal mode: when document contains >= 3 § headers, empty lines
        do NOT flush the buffer. Content is grouped per § paragraph.
        """
        blocks = []
        legal_mode = self._is_legal_document(text)
        if legal_mode:
            logger.info("Legal document detected — activating § grouping mode.")

        # --- PRE-PROCESSING FIX: Tag Collisions ---
        # Ensure </table> and <table... starts are on their own lines to prevent parser merging
        text = re.sub(r'(</table>)', r'\1\n', text, flags=re.IGNORECASE)
        text = re.sub(r'(<table[^>]*>)', r'\n\1', text, flags=re.IGNORECASE)
        
        lines = text.split('\n')
        
        # Regex Patterns
        header_pattern = re.compile(r'^(#{1,6})\s+(.+)$')
        html_table_start = re.compile(r'^\s*<table', re.IGNORECASE)
        html_table_end = re.compile(r'</table>', re.IGNORECASE)
        # Markdown table: Line starts with | and next line matches |--- pattern
        md_table_row = re.compile(r'^\s*\|.*\|\s*$')
        
        # State
        current_buffer = []
        mode = 'text' # text, html_table, md_table
        
        # Hierarchy Tracking (Skeleton Tree)
        # stack items: {'level': int, 'id': str, 'title': str}
        # Level 0 = Document Root
        root_id = source_id # Use source_id as root context ID
        header_stack = [{'level': 0, 'id': root_id, 'title': 'Document Root'}]
        
        # FLAT BLOCK TRACKING
        # Tracks the most recent header ID to use as parent_id for subsequent chunks
        current_header_id = None 
        
        i = 0
        total_lines = len(lines)
        
        def flush_buffer(buffer, block_type='paragraph'):
            if not buffer:
                return
            content = "\n".join(buffer).strip()
            if not content:
                return
            
            # FLAT METADATA (RAG-optimized)
            # Determine proper parent_id (Block Architecture)
            # For headers, they will correct this to self-referential in the header block logic below if needed.
            # But flush_buffer typically flushes PREVIOUS content, so it uses current_header_id.
            
            pid = current_header_id if current_header_id else str(uuid.uuid4()) # Fallback if no header seen
            
            meta = {
                "source": source_id,
                "header_path": [h['title'] for h in header_stack[1:]]
            }

            # Universal Row Splitting Rule:
            # If it's a table, we IMMEDIATELY explode it into rows.
            if block_type == 'table':
                raw_block = SemanticBlock(
                    id=str(uuid.uuid4()),
                    parent_id=pid,
                    content=content,
                    type=block_type,
                    metadata=meta
                )
                sub_blocks = self._explode_atomic_block(raw_block)
                blocks.extend(sub_blocks)
            elif legal_mode and block_type == 'paragraph' and self.count_tokens(content) > self.MAX_TOKENS:
                # Legal mode: split oversized § chunk at Odstavec boundaries **(N)**
                parts = re.split(r'(?=\*\*\(\d+\)\*\*)', content)
                current_part = ""
                for part in parts:
                    if self.count_tokens(current_part + part) > self.MAX_TOKENS and current_part.strip():
                        blocks.append(SemanticBlock(
                            id=str(uuid.uuid4()),
                            parent_id=pid,
                            content=current_part.strip(),
                            type='paragraph_part',
                            metadata={**meta}
                        ))
                        current_part = part
                    else:
                        current_part += part
                if current_part.strip():
                    btype = 'paragraph_part' if len(parts) > 1 and self.count_tokens(content) > self.MAX_TOKENS else 'paragraph'
                    blocks.append(SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=pid,
                        content=current_part.strip(),
                        type=btype,
                        metadata={**meta}
                    ))
            else:
                blocks.append(SemanticBlock(
                    id=str(uuid.uuid4()),
                    parent_id=pid,
                    content=content,
                    type=block_type,
                    metadata=meta
                ))
                
            buffer.clear()

        while i < total_lines:
            line = lines[i]
            
            # --- TABLE HANDLING (Highest Priority - Atomic) ---
            if mode == 'html_table':
                current_buffer.append(line)
                if html_table_end.search(line):
                    flush_buffer(current_buffer, 'table')
                    mode = 'text'
                i += 1
                continue
                
            if mode == 'md_table':
                if md_table_row.match(line):
                    current_buffer.append(line)
                    i += 1
                else:
                    flush_buffer(current_buffer, 'table')
                    mode = 'text'
                    continue 
                continue

            # --- START DETECTION ---
            
            # 1. HTML Table Start
            if html_table_start.match(line):
                flush_buffer(current_buffer) # Flush text before table
                mode = 'html_table'
                current_buffer.append(line)
                if html_table_end.search(line):
                    flush_buffer(current_buffer, 'table')
                    mode = 'text'
                i += 1
                continue
                
            # 2. Markdown Table Start
            if line.strip().startswith('|') and i + 1 < total_lines:
                next_line = lines[i+1].strip()
                if next_line.startswith('|') and set(next_line) <= set('|- :'):
                    flush_buffer(current_buffer)
                    mode = 'md_table'
                    current_buffer.append(line)
                    i += 1
                    continue
            
            # 3. Header
            header_match = header_pattern.match(line)
            if header_match:
                flush_buffer(current_buffer) # Flush text before header
                
                hashes, title = header_match.groups()
                level = len(hashes)
                
                # Stack Management (Pop higher/equal levels)
                # If new header is H2 (level 2), we pop until stack top is H1 (level 1)
                while header_stack[-1]['level'] >= level:
                    header_stack.pop()
                
                new_header_id = str(uuid.uuid4())

                # Capture parent BEFORE pushing new header onto stack
                parent_header_id = header_stack[-1]['id'] if header_stack else new_header_id

                # Push new header
                header_stack.append({'level': level, 'id': new_header_id, 'title': title})

                # UPDATE FLAT BLOCK CONTEXT
                current_header_id = new_header_id

                blocks.append(SemanticBlock(
                    id=new_header_id,
                    parent_id=parent_header_id, # Points to parent header (not self)
                    content=line,
                    type='header',
                    metadata={
                        "source": source_id,
                        "header_path": [h['title'] for h in header_stack[1:]],
                        "level": level
                    }
                ))
                i += 1
                continue
                
            # 4. Standard Text
            if not line.strip():
                if legal_mode:
                    # Legal mode: blank lines are preserved in buffer, NOT flushed.
                    # Flushing happens only at headers, tables, or EOF.
                    if current_buffer:
                        current_buffer.append(line)
                else:
                    if current_buffer:
                        flush_buffer(current_buffer)
            else:
                current_buffer.append(line)
                
            i += 1
            
        flush_buffer(current_buffer, 'table' if mode.endswith('table') else 'paragraph')
        return blocks

    def _merge_short_chunks(self, blocks: List[SemanticBlock]) -> List[SemanticBlock]:
        """
        Post-processing: merge paragraph chunks shorter than MIN_CHUNK_CHARS
        with a same-parent neighbor.

        Safety rules:
        1. Only merge chunks with the SAME parent_id
        2. Never merge header or table chunks
        3. Prefer merging backward (append to previous); forward as fallback
        4. If no compatible neighbor exists, leave the chunk as-is
        """
        MIN_CHUNK_CHARS = 30
        SKIP_TYPES = {'header', 'table_row', 'table_header', 'table'}

        if not blocks:
            return blocks

        merged: List[SemanticBlock] = []
        i = 0
        while i < len(blocks):
            block = blocks[i]

            if block.type in SKIP_TYPES or len(block.content) >= MIN_CHUNK_CHARS:
                merged.append(block)
                i += 1
                continue

            # Short chunk — try merge BACKWARD
            if merged and merged[-1].parent_id == block.parent_id and merged[-1].type not in SKIP_TYPES:
                merged[-1].content = merged[-1].content.rstrip() + '\n' + block.content
                logger.debug(f"Merged short chunk ({len(block.content)} chars) backward")
                i += 1
                continue

            # Try merge FORWARD
            if i + 1 < len(blocks) and blocks[i + 1].parent_id == block.parent_id and blocks[i + 1].type not in SKIP_TYPES:
                blocks[i + 1].content = block.content + '\n' + blocks[i + 1].content
                logger.debug(f"Merged short chunk ({len(block.content)} chars) forward")
                i += 1
                continue

            # Cannot merge safely — keep as-is
            merged.append(block)
            i += 1

        return merged

    def _split_giant_block(self, block: SemanticBlock) -> List[SemanticBlock]:
        """
        Splits a single block that exceeds MAX_TOKENS into smaller blocks.
        Preserves semantic structural integrity as much as possible.
        """
        sub_blocks = []
        
        # --- CASE 1: HTML TABLE ---
        if block.type == 'table' and '<table' in block.content.lower():
            try:
                # 1. Identify Wrapper Tags (Start and End)
                # Simple extraction of opening tag attributes
                start_tag_match = re.search(r'^(<table[^>]*>)', block.content, re.IGNORECASE)
                open_tag = start_tag_match.group(1) if start_tag_match else "<table>"
                close_tag = "</table>"
                
                # 2. Split by Rows (<tr>...</tr>)
                # Note: this split includes the delimiter in the result list because of capturing group
                parts = re.split(r'(<tr[^>]*>.*?</tr>)', block.content, flags=re.IGNORECASE | re.DOTALL)
                
                rows = []
                for p in parts:
                    if re.match(r'<tr[^>]*>', p, re.IGNORECASE):
                        rows.append(p)
                    # Note: we might lose headers (<thead>) or footers if we are not careful.
                    # Current simplifiction assumes <tr> based rows.
                    # If <thead> exists, it might end up in the "non-matching" parts or need special handling.
                    # For now, we focus on not breaking the vectors. 
                
                if not rows:
                     # Fallback if regex failed to find rows
                     raise ValueError("No <tr> rows found")

                # 3. Re-batch Rows
                current_chunk_rows = []
                current_chunk_tokens = 0
                
                # Estimate overhead of tags
                wrapper_overhead = self.count_tokens(open_tag + close_tag)
                
                for row in rows:
                    row_tokens = self.count_tokens(row)
                    
                    if row_tokens > self.MAX_TOKENS:
                         # Single row is massive.
                         # We MUST split this row as text or recursive table?
                         # For now, treat as text part, wrapped in table tags if possible?
                         # Or just append as is (it will fail API) -> Fallback to text splitting of row
                         # Let's accept semantic break here for data access.
                         pass
                    
                    if current_chunk_tokens + row_tokens + wrapper_overhead > self.MAX_TOKENS:
                        # Flush current chunk
                        if current_chunk_rows:
                            content = open_tag + "\n".join(current_chunk_rows) + close_tag
                            sub_blocks.append(SemanticBlock(
                                id=str(uuid.uuid4()),
                                parent_id=block.parent_id,
                                content=content,
                                type='table',
                                metadata={**block.metadata} # Filtered later
                            ))
                            current_chunk_rows = []
                            current_chunk_tokens = 0
                    
                    current_chunk_rows.append(row)
                    current_chunk_tokens += row_tokens
                    
                # Final flush
                if current_chunk_rows:
                    content = open_tag + "\n".join(current_chunk_rows) + close_tag
                    sub_blocks.append(SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=block.parent_id,
                        content=content,
                        type='table',
                        metadata={**block.metadata}
                    ))
                    
                return sub_blocks
            except Exception as e:
                logger.warning(f"Smart HTML table split failed: {e}. Falling back to text splitting.")
        
        # --- CASE 2: MARKDOWN TABLE ---
        # Heuristic: starts with | 
        if block.type == 'table' and block.content.strip().startswith('|'):
             try:
                 lines = block.content.strip().split('\n')
                 # Extract header if present (first 2 lines Usually)
                 header_lines = []
                 if len(lines) >= 2 and set(lines[1].strip()) <= set('|- :'):
                     header_lines = lines[:2]
                     body_lines = lines[2:]
                 else:
                     body_lines = lines
                 
                 header_tokens = self.count_tokens("\n".join(header_lines)) if header_lines else 0
                 
                 current_chunk_lines = []
                 current_chunk_tokens = header_tokens
                 
                 for line in body_lines:
                     line_tokens = self.count_tokens(line) + 1 # + newline
                     
                     if current_chunk_tokens + line_tokens > self.MAX_TOKENS:
                         # Flush
                         chunk_content = "\n".join(header_lines + current_chunk_lines)
                         sub_blocks.append(SemanticBlock(
                            id=str(uuid.uuid4()),
                            parent_id=block.parent_id,
                            content=chunk_content,
                            type='table',
                            metadata={**block.metadata}
                         ))
                         current_chunk_lines = []
                         # Reset tokens (include header cost again for next chunk)
                         current_chunk_tokens = header_tokens
                     
                     current_chunk_lines.append(line)
                     current_chunk_tokens += line_tokens
                     
                 if current_chunk_lines:
                     chunk_content = "\n".join(header_lines + current_chunk_lines)
                     sub_blocks.append(SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=block.parent_id,
                        content=chunk_content,
                        type='table',
                        metadata={**block.metadata}
                     ))
                 return sub_blocks
                 
             except Exception as e:
                 logger.warning(f"Smart MD table split failed: {e}. Falling back.")

        # --- CASE 3: TEXT FALLBACK (Paragraphs/Sections) ---
        # Split by newlines first to preserve lines, then sentences?
        # Simple approach: Split by lines.
        lines = block.content.split('\n')
        current_chunk_lines = []
        current_chunk_tokens = 0
        
        for line in lines:
            line_tokens = self.count_tokens(line) + 1
            
            # If single line is giant (e.g. base64 string or crazy minified text)
            if line_tokens > self.MAX_TOKENS:
                # Flush current
                if current_chunk_lines:
                     sub_blocks.append(SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=block.parent_id,
                        content="\n".join(current_chunk_lines),
                        type=f"{block.type}_part",
                        metadata={**block.metadata}
                    ))
                     current_chunk_lines = []
                     current_chunk_tokens = 0
                
                # Hard split the line by chars
                chunk_size = self.MAX_TOKENS * 3
                for i in range(0, len(line), chunk_size):
                    sub_blocks.append(SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=block.parent_id,
                        content=line[i:i+chunk_size],
                        type=f"{block.type}_part",
                        metadata={**block.metadata}
                    ))
                continue

            if current_chunk_tokens + line_tokens > self.MAX_TOKENS:
                sub_blocks.append(SemanticBlock(
                    id=str(uuid.uuid4()),
                    parent_id=block.parent_id,
                    content="\n".join(current_chunk_lines),
                    type=f"{block.type}_part",
                    metadata={**block.metadata}
                ))
                current_chunk_lines = []
                current_chunk_tokens = 0
            
            current_chunk_lines.append(line)
            current_chunk_tokens += line_tokens
            
        if current_chunk_lines:
             sub_blocks.append(SemanticBlock(
                id=str(uuid.uuid4()),
                parent_id=block.parent_id,
                content="\n".join(current_chunk_lines),
                type=f"{block.type}_part",
                metadata={**block.metadata}
            ))
            
        return sub_blocks

    def create_batches(self, blocks: List[SemanticBlock]) -> List[List[SemanticBlock]]:
        batches = []
        current_batch = []
        current_tokens = 0
        
        # Track active table header for replication across batches
        current_table_header: Optional[SemanticBlock] = None
        
        for block in blocks:
            # Update Active Context (Header tracking)
            if block.type == 'table_header':
                current_table_header = block
            elif block.type != 'table_row' and block.type != 'table':
                # If we hit a non-table block, we exit table mode
                current_table_header = None
            
            # Count tokens (Prefer embedding_content if available)
            text_to_measure = block.embedding_content if block.embedding_content else block.content
            block_tokens = self.count_tokens(text_to_measure) + 10 
            
            # Giant Single Block (e.g. huge text paragraph) - Fallback
            if block_tokens > self.MAX_TOKENS:
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_tokens = 0
                
                # Use legacy splitter for single giant blocks (Paragraphs mostly now)
                # Tables are already exploded, so single rows > 8k tokens are rare but possible.
                logger.warning(f"Giant block detected ({block_tokens} tokens). splitting...")
                sub_blocks = self._split_giant_block(block)
                
                for sub in sub_blocks:
                      # Recursive add? Simplify: just append individually to force process
                      # This is edge case of edge case.
                      batches.append([sub])
                continue

            # Check fit
            if current_tokens + block_tokens > self.MAX_TOKENS:
                batches.append(current_batch)
                
                # START NEW BATCH
                current_batch = []
                current_tokens = 0
                
                # HEADER REPLICATION LOGIC
                # If we are splitting a table, the new batch MUST start with the header
                # to provide context for the orphaned rows.
                if block.type == 'table_row' and current_table_header:
                    # Clone header to avoid reference issues
                    header_clone = SemanticBlock(
                        id=str(uuid.uuid4()),
                        parent_id=current_table_header.parent_id, # Inherit from original header
                        content=current_table_header.content,
                        type='table_header',
                        metadata={**current_table_header.metadata},
                        embedding_content=current_table_header.embedding_content
                    )
                    header_tokens = self.count_tokens(header_clone.embedding_content or header_clone.content) + 10
                    
                    current_batch.append(header_clone)
                    current_tokens += header_tokens
                    logger.info(f"Replicated Table Header for split batch.")

            current_batch.append(block)
            current_tokens += block_tokens
            
        if current_batch:
            batches.append(current_batch)
        return batches

    def _send_batch_safe(self, batch: List[SemanticBlock]) -> List[Dict[str, Any]]:
        if not batch:
            return []
            
        backoff = 2
        max_retries = 5
        
        for attempt in range(max_retries + 1):
            try:
                # Use linearized content for embedding if available, else raw content
                # Sanitize inputs BEFORE sending to API
                inputs = [self._clean_html_attributes(b.embedding_content if b.embedding_content else b.content) for b in batch]
                
                payload = {
                    "model": self.MODEL_NAME,
                    "task": "retrieval.passage",
                    "late_chunking": True,
                    "dimensions": 512,
                    "embedding_type": "float",
                    "input": inputs
                }
                
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}"
                }
                
                response = requests.post(self.JINA_API_URL, headers=headers, json=payload)
                response.raise_for_status()
                
                data = response.json()
                embeddings = data.get('data', [])
                
                results = []
                for block, emb_data in zip(batch, embeddings):
                    results.append({
                        "id": block.id,
                        "text": block.content,
                        "vector": emb_data['embedding'],
                        "metadata": {
                            **block.metadata,
                            "chunk_index": emb_data['index']
                        }
                    })
                
                # Successful - simple sleep to prevent racing
                import time
                time.sleep(0.5) 
                return results

            except requests.exceptions.HTTPError as e:
                # 429 Too Many Requests
                if e.response.status_code == 429:
                    if attempt < max_retries:
                        wait = backoff ** attempt
                        logger.warning(f"Rate limited (429). Retrying in {wait}s...")
                        import time
                        time.sleep(wait)
                        continue
                    else:
                         logger.error("Max retries exceeded for 429.")
                         raise e

                # 400 Bad Request (Too Big)
                if e.response.status_code == 400:
                    if len(batch) == 1:
                        # Logic to re-split THIS specific block even deeper? 
                        # We already did splitting in create_batches, but maybe logic failed?
                        return [{
                            "id": batch[0].id,
                            "text": batch[0].content,
                            "vector": [],
                            "metadata": {**batch[0].metadata, "error": f"API 400: Too large/invalid? {e.response.text}"}
                        }]
                    
                    logger.warning(f"Batch failed with 400. Splitting batch of {len(batch)} items in half and retrying.")
                    mid = len(batch) // 2
                    return self._send_batch_safe(batch[:mid]) + self._send_batch_safe(batch[mid:])
                
                raise e

    def process_document(self, text: str, source_id: str) -> List[Dict[str, Any]]:
        if not self.api_key:
            raise ValueError("JINA_EMBEDDING_API_KEY is missing. Cannot proceed.")

        # --- TASK 1: Safe HTML Cleaning ---
        # (Removed early cleaning; applied at batch level in _send_batch_safe)

        blocks = self.parse_document(text, source_id)
        if not blocks:
            return []

        blocks = self._merge_short_chunks(blocks)

        batches = self.create_batches(blocks)
        logger.info(f"Document split into {len(blocks)} blocks and {len(batches)} API batches.")
        
        final_results = []
        global_chunk_counter = 0 # --- TASK 2: Global Indexing Fix ---
        
        for i, batch in enumerate(batches):
            try:
                logger.info(f"Processing batch {i+1}/{len(batches)} (Size: {len(batch)} blocks)...")
                batch_results = self._send_batch_safe(batch)
                
                # Overwrite local API indices with global sequence
                for res in batch_results:
                    # Final Schema Enforcement
                    # Get the block object corresponding to this result
                    # Note: We rely on ID match or order. batch_results order matches input batch.
                    
                    if 'metadata' not in res: res['metadata'] = {}
                    res['metadata']['chunk_index'] = global_chunk_counter
                    global_chunk_counter += 1
                    
                    # Construct Final Output Object (Schema v3.0)
                    # We need to look up parent_id and type from the block logic.
                    # Since batch_results came from _send_batch_safe which used block, helpfully we have the ID.
                    # But _send_batch_safe returned "metadata" which merged block.metadata.
                    # However, parent_id was NOT in metadata, it was on the object.
                    
                    # To fix this elegantly, we need _send_batch_safe to include parent_id in the result
                    # OR we access the block here. 
                    # Re-mapping is safer.
                    pass 
                
                # Re-construct results to ensure strict schema compliance
                for block, res in zip(batch, batch_results):
                     final_item = {
                         "id": block.id,
                         "parent_id": block.parent_id,
                         "text": block.content,
                         "vector": res['vector'],
                         "metadata": {
                             "source": block.metadata.get('source'),
                             "type": block.type,
                             "chunk_index": res['metadata']['chunk_index'],
                             "header_path": block.metadata.get('header_path', [])
                         }
                     }
                     # Add level optional field for headers
                     if block.type == 'header' and 'level' in block.metadata:
                         final_item['metadata']['level'] = block.metadata['level']
                         
                     final_results.append(final_item)

            except Exception as e:
                logger.error(f"Error processing batch {i} after retries: {str(e)}")
                for block in batch:
                    # Error Fallback Schema
                    final_results.append({
                        "id": block.id,
                        "parent_id": block.parent_id,
                        "text": block.content,
                        "vector": [], 
                        "metadata": {
                            "source": block.metadata.get('source'),
                            "type": block.type,
                            "chunk_index": global_chunk_counter,
                             "header_path": block.metadata.get('header_path', []),
                             "error": str(e)
                        }
                    })
                    global_chunk_counter += 1
                    
        return final_results

# Standalone execution block: chunk a sample document and report embedding coherence.
if __name__ == "__main__":
    # Imported here so the chunker itself stays free of the plotting/ML stack.
    from embedding_analyzer import EmbeddingCoherenceAnalyzer

    # Test with dummy data
    sample_text = """
# Introduction
This is a test document.

## Section 1
Here is a list:
- Item 1
- Item 2

<table border="1">
  <tr><td>Cell 1</td><td>Cell 2</td></tr>
</table>
    """
    
    chunker = JinaLateChunker()
    if chunker.api_key:
        print("Processing document...")
        results = chunker.process_document(sample_text, "test_doc")
        
        # --- INTEGRATED ANALYSIS PHASE ---
        print("\nStarting Embedding Coherence Analysis...")
        try:
            analyzer = EmbeddingCoherenceAnalyzer(results)
            analyzer.generate_report()
            analyzer.visualize(save_path="analysis_results.png")
        except Exception as e:
            print(f"Analysis failed: {e}")
            
    else:
        print("Set JINA_EMBEDDING_API_KEY to run test.")
