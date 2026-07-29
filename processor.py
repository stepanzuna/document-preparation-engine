import json
import os
import re
from typing import List, Tuple

from docx_converter import convert_docx_to_markdown
from llm_client import GeminiClient
from transformers.json_transformer import FragmentTransformer
from utils import convert_pdf_to_images, load_image_file, finalize_document_cleanup
from validator import MarkdownValidator

class DocumentProcessor:
    def __init__(self, api_key: str):
        self.client = GeminiClient(api_key)
        self.rules_dir = "rules"
        self.warnings = []  # Collect all warnings during processing
    
    def add_warning(self, category: str, message: str):
        """Add a warning to the warnings list."""
        self.warnings.append({"category": category, "message": message})
        print(f"[{category}] {message}")  # Also print for debugging

    def load_rule(self, filename: str) -> str:
        with open(os.path.join(self.rules_dir, filename), 'r', encoding='utf-8') as f:
            return f.read()
    
    def _sort_by_filename(self, files: List) -> List:
        """
        Sort files using natural sort algorithm (1, 2, 10 instead of 1, 10, 2).
        This is the fallback sorting method when AI page number detection fails.
        """
        def natural_keys(file):
            text = file.name.lower()
            return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]
        
        return sorted(files, key=natural_keys)
    
    def process_json_document(self, json_data: dict) -> Tuple[str, str, List, dict]:
        """
        Parallel pathway for JSON input (no OCR needed).
        Converts hierarchical JSON fragments (e.g., Czech legal documents) to Markdown.
        
        Args:
            json_data: Dict with 'metadata' and 'fragmenty' keys
            
        Returns:
            Tuple of (raw_markdown, final_markdown, warnings, validation_report)
        """
        # Initialize transformer with rules
        rules_path = os.path.join(self.rules_dir, "legal_document_types.yaml")
        transformer = FragmentTransformer(rules_path)
        
        # Transform JSON to Markdown
        markdown = transformer.transform(json_data)
        
        # Collect transformer warnings
        for warning in transformer.get_warnings():
            self.add_warning("JSON_TRANSFORM", warning)
        
        # Apply final cleanup (same as image pipeline)
        markdown = finalize_document_cleanup(markdown)
        
        # Reuse existing validation
        validator = MarkdownValidator()
        validation_report = validator.scan_document(markdown)
        
        print(f"SUCCESS: JSON transformed. Output: {len(markdown)} characters.")
        
        return markdown, markdown, self.warnings, validation_report

    def process_document(self, uploaded_files: List) -> Tuple[str, str, List, dict]:
        """
        Main OCR pipeline:
        1. Ingestion (PDF/images -> PIL images) and page sorting
        2. Smart Scan (AI page-number detection, header detection)
        3. Complex element processing (Gemini Vision -> Markdown, corrected per chunk)
        4. Final artifact cleanup (page breaks, error markers)
        5. Quality validation (read-only scan)

        Returns (raw_markdown, final_markdown, warnings, validation_report).
        """
        
        # 1. Ingestion & Sorting
        images = []
        temp_pdf_path = "temp_upload.pdf"
        
        # Handle single file upload
        if not isinstance(uploaded_files, list):
            uploaded_files = [uploaded_files]

        # Sort files by name using natural sort (1, 2, 10 instead of 1, 10, 2)
        uploaded_files = self._sort_by_filename(uploaded_files)
        print(f"DEBUG: Processing files in order: {[f.name for f in uploaded_files]}")

        # --- DOCX BRANCH: Direct Conversion (No OCR) ---
        # Check if any file is a .docx - if so, process it directly
        docx_files = [f for f in uploaded_files if f.name.lower().endswith('.docx')]
        if docx_files:
            # Process the first .docx file (DOCX pipelines don't support multi-file merge)
            docx_file = docx_files[0]
            print(f"INFO: Detected .docx file: {docx_file.name}. Using direct conversion (bypassing OCR).")
            
            try:
                raw_markdown = convert_docx_to_markdown(docx_file.getvalue())
                final_markdown = raw_markdown  # No further correction needed for direct conversion
                
                # Run quality validation using the existing validator
                validator = MarkdownValidator()
                validation_report = validator.scan_document(final_markdown)
                
                print(f"SUCCESS: DOCX converted. Output: {len(final_markdown)} characters.")
                return raw_markdown, final_markdown, self.warnings, validation_report
                
            except Exception as e:
                self.add_warning("DOCX_ERROR", f"Failed to convert DOCX: {str(e)}")
                raise ValueError(f"DOCX conversion failed: {str(e)}")
        # --- END DOCX BRANCH ---

        for uploaded_file in uploaded_files:
            file_type = uploaded_file.type
            filename = uploaded_file.name.lower()
            
            if file_type == "application/pdf" or filename.endswith(".pdf"):
                with open(temp_pdf_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                images.extend(convert_pdf_to_images(temp_pdf_path))
                if os.path.exists(temp_pdf_path):
                    os.remove(temp_pdf_path)
            else:
                # Assume image (JPG, PNG, HEIC)
                img = load_image_file(uploaded_file.getvalue(), filename)
                images.append(img)
        
        if not images:
            raise ValueError("No valid images found in upload.")
        
        # 2. Hierarchical Page Sorting: AI Detection → Filename Fallback
        print("INFO: Starting hierarchical page sorting...")
        
        # Attempt AI-based page number detection from footer images
        scan_result = self.client.perform_smart_scan(images)
        
        if scan_result['page_numbers_detected']:
            # Primary: Use AI-detected page numbers for sorting
            sorted_indices = scan_result['sorted_indices']
            images = [images[i] for i in sorted_indices]
            print(f"SUCCESS: Pages sorted by AI-detected page numbers ({scan_result['detected_count']}/{len(images)} detected)")
        else:
            # Secondary: Fallback to filename-based sorting (already applied to uploaded_files)
            # Images list order matches the sorted uploaded_files order, so no re-sorting needed
            print("INFO: No page numbers detected. Using filename-based sort order (fallback)")
        
        # 3. Smart Extraction (masking disabled per user request)
        cleaned_images = images
        
        # 4. Complex Element Processing (Prevod)
        prevod_rule = self.load_rule("prevod.txt")
        # Pre-load markdown rule for per-chunk correction
        markdown_rule = self.load_rule("markdown.txt")
        
        # Extract detected header from Smart Scan
        detected_header = scan_result.get('detected_header_string')
        
        # Pass markdown_rule to enable Per-Chunk Deterministic Corrections
        # Update: returns tuple (text, stats)
        raw_markdown, task_stats = self.client.process_images_to_markdown(cleaned_images, prevod_rule, global_header=detected_header, structure_rule=markdown_rule)
        print(f"DEBUG: Raw Markdown Length: {len(raw_markdown)}")
        print(f"DEBUG: Aggregated Correction Stats: {task_stats}")
        
        # Correction happens per chunk inside llm_client.py (a single global pass over the
        # whole document caused context drift), so the raw output is already the final one.
        final_markdown = raw_markdown
        print(f"DEBUG: Final Markdown Length: {len(final_markdown)} (Corrected in Chunks)")

        # 4. Final Document Cleanup (Page Breaks & Error Markers)
        # This removes internal delimiters <<<PAGE_BREAK>>> and standardizes error tags.
        final_markdown = finalize_document_cleanup(final_markdown)

        # 5. Quality Validation (Read-Only Scan)
        validator = MarkdownValidator()
        validation_report = validator.scan_document(final_markdown)
        
        # Print Processing Summary
        print("\n=== PROCESSING SUMMARY ===")
        print(json.dumps(validation_report, indent=2, ensure_ascii=False))
        print("==========================\n")
        
        return raw_markdown, final_markdown, self.warnings, validation_report




