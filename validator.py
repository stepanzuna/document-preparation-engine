import re
from datetime import datetime
from typing import Dict, List, TypedDict

class ProcessingSummary(TypedDict):
    """
    Structured summary of the document processing status.
    Strictly read-only observation data.
    """
    timestamp: str
    skipped_content: int
    skipped_pages: List[int]
    syntax_warnings: Dict[str, List[str]]

class MarkdownValidator:
    """
    STRICT READ-ONLY VALIDATOR.
    Scans the document against 'rules/prevod.txt' logic and reports issues.
    Does NOT modify content. Does NOT generating corrective prompts.
    """

    def __init__(self):
        self._reset_state()
        # Whitelist for HTML attributes (Rule 5.6)
        self.ALLOWED_ATTRIBUTES = {'colspan', 'rowspan'}

    def _reset_state(self):
        self.warnings = {
            "Text": [],
            "Headings": [],
            "Tables": [],
            "Equations": []
        }
        self.skipped_pages = []
        self.is_mode_a = False # Default to Mode B (Flexible) until "Kapitola" is seen

    def scan_document(self, final_md: str) -> ProcessingSummary:
        """
        Main entry point. Scans the document and returns a summary.
        This function is non-destructive and idempotent.
        """
        self._reset_state()
        lines = final_md.split('\n')

        # 1. Detect Skipped Pages
        self._detect_skipped_pages(final_md)
        
        # 2. Detect Mode (Rule 3.1/3.2)
        self._detect_mode(final_md)

        # 3. Rubric Scans
        self._scan_text_syntax(lines) 
        self._scan_heading_syntax(lines)
        self._scan_table_syntax(final_md, lines)
        self._scan_equation_syntax(lines)

        return {
            "timestamp": datetime.now().isoformat(),
            "skipped_content": len(self.skipped_pages),
            "skipped_pages": sorted(list(set(self.skipped_pages))),
            "syntax_warnings": self.warnings
        }

    def _detect_mode(self, text: str):
        """
        Heuristic to determine if document is implicitly Mode A (Norm/Technical).
        Triggers if formal structural keywords are found.
        """
        if "Kapitola" in text or "Článek" in text:
            self.is_mode_a = True

    def _detect_skipped_pages(self, text: str):
        """
        Identifies pages that were explicitly marked as skipped/failed.
        scans for: --- PAGE_X_NOT_PROCESSED ---
        """
        matches = re.findall(r'PAGE_(\d+)_NOT_PROCESSED', text)
        for m in matches:
            self.skipped_pages.append(int(m))
            
        loose_matches = re.findall(r'FAILED TO PROCESS PAGE\s*(\d+)', text, re.IGNORECASE)
        for m in loose_matches:
            if int(m) not in self.skipped_pages:
                self.skipped_pages.append(int(m))

    def _scan_text_syntax(self, lines: List[str]):
        """
        Scans for general text issues (Artifacts, Loops, Layout).
        Ref: Rule 4) Odstavce, seznamy, poznámky
        """
        text = '\n'.join(lines)
        
        # 1. Artifacts & Leftovers
        artifacts = [
            (r'- TYP:', "Leftover TO-DO instruction (Type)"),
            (r'- NAJDI:', "Leftover TO-DO instruction (Find)"),
            (r'\[SYSTEM ERROR', "System Error Log detected in output"),
            (r'<<<PAGE_BREAK>>>', "Internal Delimiter <<<PAGE_BREAK>>> found (Should be removed by processor)"),
            (r'\[ERROR PROCESSING', "Raw Error Processing tag found"),
            (r'safety split', "Internal 'safety split' marker found. Should be removed."),
            (r'PAGE_\d+_NOT_PROCESSED', "Page Processing Failure detected."),
            (r'Header detected', "OCR artifact 'Header detected' found."),
            (r'Footer detected', "OCR artifact 'Footer detected' found.")
        ]
        for i, line in enumerate(lines):
            for pattern, desc in artifacts:
                if re.search(pattern, line, re.IGNORECASE):
                     self.warnings["Text"].append(f"Line {i+1}: {desc}")

        # 2. Fragmented Layout (Excessive whitespace)
        if re.search(r'\n{4,}', text):
            self.warnings["Text"].append("Excessive vertical whitespace (>3 empty lines) detected.")
            
        # 3. Leading Whitespace (Rule 2.4 check)
        for i, line in enumerate(lines):
            # Only check formatting for non-empty lines
            if not line.strip(): 
                continue
                
            if line.startswith(' ') or line.startswith('\t'):
                # Exempt lists and code blocks
                is_list = re.match(r'^[\s\t]*([-*+]|\d+\.)\s+', line)
                is_code_indent = line.startswith('    ') or line.startswith('\t') 
                is_code_fence = line.strip().startswith('```')
                
                if not is_list and not is_code_indent and not is_code_fence:
                     self.warnings["Text"].append(f"Line {i+1}: Leading whitespace detected. (Rule 2.4)")

    def _scan_heading_syntax(self, lines: List[str]):
        """
        Scans for Header logic violations.
        Ref: Rule 3) Adaptivní struktura nadpisů
        Ref: Rule 42) Indentation
        """
        h1_count = 0
        last_level = 0
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # Check for header
            match = re.match(r'^(#{1,6})\s', stripped)
            if not match:
                # Not a header check logic
                
                # Orbiting checks for Orphaned Kapitola or Inline Headers
                if re.match(r'^Kapitola \d+$', stripped):
                    self.warnings["Headings"].append(f"Line {i+1}: 'Kapitola X' found on separate line (missing ## prefix).")
                
                if line.lstrip() != line and line.lstrip().startswith('#'):
                     self.warnings["Headings"].append(f"Line {i+1}: Header contains leading whitespace (Rule 42 violation). Headers must be flush left.")
                
                continue

            # Is a header
            level = len(match.group(1))
            
            # 1. H1 Singleton Check (Rule 3.1)
            if level == 1:
                h1_count += 1
                if h1_count > 1:
                    self.warnings["Headings"].append(f"Line {i+1}: Multiple H1 headers detected. H1 is reserved for Document Title ONLY (Rule 3.1).")
            
            # 2. H1 Misuse Keywords
            if level == 1:
                 if re.search(r'^#\s+(Kapitola|Část|Hlava|Příloha|Hl\.|.*\d+\.)', stripped, re.IGNORECASE):
                      self.warnings["Headings"].append(f"Line {i+1}: H1 ('#') used for Structure. Reserved for Doc Title only.")

            # 3. Hierarchy Jump Check
            if last_level > 0 and level > last_level + 1:
                is_caption = stripped.startswith("#### Tabulka") or stripped.startswith("#### Obrázek") or stripped.startswith("#### Graf")
                if not is_caption:
                    self.warnings["Headings"].append(f"Line {i+1}: Heading Level Jump detected (H{last_level} -> H{level}). Do not skip levels (Rule 3.2.D).")
            
            last_level = level

            # 3.2.A Strict Numerical Logic (Segments vs Level)
            # Rule: 1 segment (1.) -> H2, 2 segments (1.1) -> H3, etc.
            # Formula: Expected Level = Segments + 1
            # We must find the numerical index at the start.
            
            # Regex for pure numerical index: "1.", "1.2", "1.2.3", "A.", "A.1" (ignoring "Kapitola 1")
            index_match = re.match(r'^#+\s+(([A-Z0-9]+)(\.[A-Z0-9]+)*\.?)\s+', stripped)
            
            if index_match:
                index_str = index_match.group(1)
                
                # Check if it is a structural keyword (Kapitola, Článek) -> Exempt from this math
                if not any(k in stripped for k in ["Kapitola", "Článek", "Příloha", "Hlava", "Tabulka", "Obrázek", "Graf"]):
                     # Count segments by splitting by dot, filtering empty
                     segments = [s for s in index_str.strip('.').split('.') if s]
                     seg_count = len(segments)
                     
                     # Exempt Roman Numerals often used as "I." (1 segment) -> H2. Works.
                     # "1.1" -> 2 segments -> H3 (2+1).
                     
                     expected_level = seg_count + 1
                     
                     if level != expected_level:
                          self.warnings["Headings"].append(f"Line {i+1}: Hierarchy Mismatch (Rule 3.2.A). Index '{index_str}' ({seg_count} segments) requires H{expected_level} (found H{level}).")



            # 5. Strict Separator Logic
            if " - " in stripped:
                 self.warnings["Headings"].append(f"Line {i+1}: Incorrect separator (Hyphen) used in header. Use En-dash ('–').")
            
            if " – " in stripped:
                 # Check if the part before the dash is a valid index
                 # Split by FIRST occurrence
                 parts = stripped.split(" – ", 1)
                 prefix_part = parts[0].replace(match.group(1), '', 1).strip()
                 
                 # Heuristic: Valid index typically ends with digit, letter or dot.
                 # Allowed: "1.", "1.2", "A.", "Kapitola 1", "IV."
                 is_structure = re.match(r'^(\d+(\.\d+)*\.?|[A-Z]\.|[IVX]+\.|(Kapitola|Článek|Příloha|Hlava)\s+\d+|Tabulka\s+\d+|Obrázek\s+\d+[a-z]?|Graf\s+\d+(\.\d+)?)', prefix_part)
                 
                 # Captions are ALWAYS allowed to have separator
                 is_caption_prefix = prefix_part.startswith("Tabulka") or prefix_part.startswith("Obrázek") or prefix_part.startswith("Graf")
                 
                 if not is_structure and not is_caption_prefix:
                      self.warnings["Headings"].append(f"Line {i+1}: Unnumbered heading contains structural separator ('–'). Rule 3.2.C violation.")

            # 6. Caption Format
            if level == 4 and (stripped.startswith("#### Tabulka") or stripped.startswith("#### Obrázek") or stripped.startswith("#### Graf")):
                  if " – " not in stripped:
                       self.warnings["Headings"].append(f"Line {i+1}: Caption format violation. Expected '#### Typ X – Název'.")

    def _scan_table_syntax(self, text: str, lines: List[str]):
        """
        Scans for Table defects (HTML & Markdown).
        Ref: Rule 5) Tabulky
        """
        # 1. Critical Safety
        if re.search(r'</thead>\s*</table>', text, re.DOTALL):
            self.warnings["Tables"].append("CRITICAL: Premature </table> tag detected inside Table Header (orphaned body).")

        # 2. Unsafe Entities
        if re.search(r'(?<!&lt;)(?<!<)\s*<\s*\d', text):
             self.warnings["Tables"].append("Unescaped '<' symbol before number detected.")

        # 3. Tag Mismatch
        open_tables = text.count("<table")
        close_tables = text.count("</table>")
        if open_tables != close_tables:
            self.warnings["Tables"].append(f"HTML Tag Mismatch: {open_tables} <table opens vs {close_tables} closes.")

        # 4. Strict Attribute Whitelist
        attr_pattern = re.compile(r'([a-zA-Z0-9-]+)="([^"]*)"')
        all_tags = re.findall(r'<([a-z]+)\s+([^>]+)>', text, re.IGNORECASE)
        for tag_name, attrs_str in all_tags:
            tag_name = tag_name.lower()
            if tag_name in ['td', 'th', 'tr', 'table', 'thead', 'tbody']:
                found_attrs = attr_pattern.findall(attrs_str)
                for attr_name, attr_val in found_attrs:
                    attr_name = attr_name.lower()
                    if attr_name not in self.ALLOWED_ATTRIBUTES:
                        # sorted() keeps the message stable — a set's repr order varies per process.
                        allowed = ", ".join(sorted(self.ALLOWED_ATTRIBUTES))
                        self.warnings["Tables"].append(f"Forbidden HTML Attribute detected: '{attr_name}' in <{tag_name}>. Whitelist: {allowed}.")

        # 5. Markdown inside HTML Restriction
        td_contents = re.findall(r'<td[^>]*>(.*?)</td>', text, re.DOTALL | re.IGNORECASE)
        for content in td_contents:
            if "**" in content or "__" in content:
                self.warnings["Tables"].append("Forbidden Markdown syntax (bold/italic) detected inside HTML Table cell. Use <b>/<i>.")
            if "[" in content and "](" in content:
                self.warnings["Tables"].append("Forbidden Markdown link detected inside HTML Table cell. Use HTML <a> or plain text.")
                
            # 6. Detect Newlines in cells
            if "\n" in content.strip(): 
                if re.search(r'\S\n\S', content):
                     self.warnings["Tables"].append("Forbidden Newline (\\n) detected inside HTML Table cell content. Use <br>.")

    def _scan_equation_syntax(self, lines: List[str]):
        """
        Scans for LaTeX/Math violations.
        Ref: Rule 6) Vzorce
        """
        for i, line in enumerate(lines):
            # Inline $ check
            if re.search(r'(?<!\$)\$(?!\$)', line): 
                 if not re.search(r'\$\s*\d', line): 
                     self.warnings["Equations"].append(f"Line {i+1}: Forbidden LaTeX Inline detected ($). Use linear syntax.")

            # Block $$ check
            if "$$" in line:
                self.warnings["Equations"].append(f"Line {i+1}: Forbidden LaTeX Block detected ($$). Use linear syntax.")

            # Command check
            forbidden_commands = ['\\frac', '\\sum', '\\int', '\\cdot', '\\sqrt', '\\alpha', '\\beta', 
                                  '\\gamma', '\\delta', '\\theta', '\\pi', '\\infty', '\\partial']
            for cmd in forbidden_commands:
                if cmd in line:
                    self.warnings["Equations"].append(f"Line {i+1}: Forbidden LaTeX Command detected ('{cmd}'). Use Unicode/Linear.")
