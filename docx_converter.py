"""
DOCX to Markdown Converter Module

This module provides direct conversion of .docx files to the system's
standardized Markdown format, bypassing OCR. It adheres strictly to
the formatting rules defined in rules/markdown.txt and rules/prevod.txt.
"""

import zipfile
import io
import re
from xml.etree import ElementTree as ET
from typing import List, Dict, Tuple, Optional

# OOXML Namespaces
NAMESPACES = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
    'dc': 'http://purl.org/dc/elements/1.1/',
    'cp': 'http://schemas.openxmlformats.org/package/2006/metadata/core-properties',
}


class DocxConverter:
    """
    Converts .docx files to standardized Markdown format.
    
    Implements the 4-layer pipeline:
    1. Extraction Layer: Parse OOXML structure
    2. Structural Mapping: Map Word styles to Markdown
    3. Transformation Layer: Handle tables and math
    4. Normalization Layer: Enforce output consistency
    """
    
    def __init__(self):
        self.styles: Dict[str, dict] = {}
        self.numbering: Dict[str, dict] = {}
        self.metadata: Dict[str, str] = {}
    
    def convert(self, file_bytes: bytes) -> str:
        """
        Main entry point for conversion.
        
        Args:
            file_bytes: Raw bytes of the .docx file
            
        Returns:
            Markdown formatted string
        """
        # Phase 1: Extraction
        document_xml, styles_xml, numbering_xml, core_xml = self._extract_ooxml(file_bytes)
        
        # Parse supporting files
        self._parse_styles(styles_xml)
        self._parse_numbering(numbering_xml)
        self._parse_metadata(core_xml)
        
        # Phase 2 & 3: Structural Mapping + Transformation
        markdown_parts = self._process_document(document_xml)
        
        # Phase 4: Normalization
        raw_markdown = '\n\n'.join(markdown_parts)
        normalized_markdown = self._normalize_output(raw_markdown)
        
        return normalized_markdown
    
    # =========================================================================
    # PHASE 1: EXTRACTION LAYER
    # =========================================================================
    
    def _extract_ooxml(self, file_bytes: bytes) -> Tuple[Optional[ET.Element], Optional[ET.Element], Optional[ET.Element], Optional[ET.Element]]:
        """
        Unzips the .docx package and extracts key XML files.
        """
        document_xml = None
        styles_xml = None
        numbering_xml = None
        core_xml = None
        
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes), 'r') as zf:
                # Main document content
                if 'word/document.xml' in zf.namelist():
                    document_xml = ET.fromstring(zf.read('word/document.xml'))
                
                # Style definitions
                if 'word/styles.xml' in zf.namelist():
                    styles_xml = ET.fromstring(zf.read('word/styles.xml'))
                
                # Numbering definitions (lists)
                if 'word/numbering.xml' in zf.namelist():
                    numbering_xml = ET.fromstring(zf.read('word/numbering.xml'))
                
                # Document metadata
                if 'docProps/core.xml' in zf.namelist():
                    core_xml = ET.fromstring(zf.read('docProps/core.xml'))
                    
        except zipfile.BadZipFile:
            raise ValueError("Invalid .docx file: not a valid ZIP archive")
        
        if document_xml is None:
            raise ValueError("Invalid .docx file: word/document.xml not found")
            
        return document_xml, styles_xml, numbering_xml, core_xml
    
    def _parse_styles(self, styles_xml: Optional[ET.Element]) -> None:
        """
        Parses styles.xml to build a mapping of style IDs to properties.
        """
        if styles_xml is None:
            return
            
        for style in styles_xml.findall('.//w:style', NAMESPACES):
            style_id = style.get('{%s}styleId' % NAMESPACES['w'])
            if style_id:
                style_type = style.get('{%s}type' % NAMESPACES['w'])
                
                # Get style name
                name_el = style.find('w:name', NAMESPACES)
                name = name_el.get('{%s}val' % NAMESPACES['w']) if name_el is not None else style_id
                
                # Check for outline level (heading detection)
                outline_lvl = None
                ppr = style.find('w:pPr', NAMESPACES)
                if ppr is not None:
                    outline_el = ppr.find('w:outlineLvl', NAMESPACES)
                    if outline_el is not None:
                        outline_lvl = int(outline_el.get('{%s}val' % NAMESPACES['w']))
                
                self.styles[style_id] = {
                    'name': name,
                    'type': style_type,
                    'outline_level': outline_lvl,
                    'is_heading': name.lower().startswith('heading') or outline_lvl is not None
                }
    
    def _parse_numbering(self, numbering_xml: Optional[ET.Element]) -> None:
        """
        Parses numbering.xml to understand list structures.
        """
        if numbering_xml is None:
            return
            
        # Parse abstract numbering definitions
        abstract_nums = {}
        for abstract in numbering_xml.findall('.//w:abstractNum', NAMESPACES):
            abstract_id = abstract.get('{%s}abstractNumId' % NAMESPACES['w'])
            levels = {}
            for lvl in abstract.findall('w:lvl', NAMESPACES):
                lvl_id = int(lvl.get('{%s}ilvl' % NAMESPACES['w']))
                num_fmt = lvl.find('w:numFmt', NAMESPACES)
                fmt = num_fmt.get('{%s}val' % NAMESPACES['w']) if num_fmt is not None else 'bullet'
                levels[lvl_id] = {'format': fmt}
            abstract_nums[abstract_id] = levels
        
        # Map numId to abstract definitions
        for num in numbering_xml.findall('.//w:num', NAMESPACES):
            num_id = num.get('{%s}numId' % NAMESPACES['w'])
            abstract_ref = num.find('w:abstractNumId', NAMESPACES)
            if abstract_ref is not None:
                abstract_id = abstract_ref.get('{%s}val' % NAMESPACES['w'])
                if abstract_id in abstract_nums:
                    self.numbering[num_id] = abstract_nums[abstract_id]
    
    def _parse_metadata(self, core_xml: Optional[ET.Element]) -> None:
        """
        Extracts document metadata from docProps/core.xml.
        """
        if core_xml is None:
            return
            
        # Title
        title = core_xml.find('dc:title', NAMESPACES)
        if title is not None and title.text:
            self.metadata['title'] = title.text
            
        # Creator/Author
        creator = core_xml.find('dc:creator', NAMESPACES)
        if creator is not None and creator.text:
            self.metadata['author'] = creator.text
            
        # Created date
        created = core_xml.find('cp:created', NAMESPACES)
        if created is not None and created.text:
            self.metadata['created'] = created.text
    
    # =========================================================================
    # PHASE 2 & 3: STRUCTURAL MAPPING + TRANSFORMATION
    # =========================================================================
    
    def _process_document(self, document_xml: ET.Element) -> List[str]:
        """
        Processes the main document body and produces Markdown output.
        """
        output = []
        body = document_xml.find('.//w:body', NAMESPACES)
        
        if body is None:
            return output
        
        is_first_heading = True
        
        for element in body:
            tag = element.tag.split('}')[-1]  # Remove namespace
            
            if tag == 'p':
                # Paragraph
                result = self._process_paragraph(element, is_first_heading)
                if result:
                    if is_first_heading and result.startswith('#'):
                        is_first_heading = False
                    output.append(result)
                    
            elif tag == 'tbl':
                # Table
                result = self._process_table(element)
                if result:
                    output.append(result)
        
        return output
    
    def _process_paragraph(self, para_el: ET.Element, allow_h1: bool = False) -> Optional[str]:
        """
        Processes a single paragraph element.
        """
        # Extract text content
        text_parts = []
        for run in para_el.findall('.//w:r', NAMESPACES):
            for text_el in run.findall('.//w:t', NAMESPACES):
                if text_el.text:
                    text_parts.append(text_el.text)
        
        text = ''.join(text_parts).strip()
        if not text:
            return None
        
        # Get paragraph properties
        ppr = para_el.find('w:pPr', NAMESPACES)
        
        # Check for heading style
        style_id = None
        if ppr is not None:
            style_el = ppr.find('w:pStyle', NAMESPACES)
            if style_el is not None:
                style_id = style_el.get('{%s}val' % NAMESPACES['w'])
        
        # Check for numbering (list)
        num_pr = None
        if ppr is not None:
            num_pr = ppr.find('w:numPr', NAMESPACES)
        
        # Determine output format
        if style_id and style_id in self.styles:
            style = self.styles[style_id]
            if style['is_heading']:
                level = self._get_heading_level(style, allow_h1)
                return f"{'#' * level} {text}"
        
        # Check for outline level directly in paragraph
        if ppr is not None:
            outline_el = ppr.find('w:outlineLvl', NAMESPACES)
            if outline_el is not None:
                level = int(outline_el.get('{%s}val' % NAMESPACES['w'])) + 1
                if not allow_h1 and level == 1:
                    level = 2
                return f"{'#' * level} {text}"
        
        # Handle lists
        if num_pr is not None:
            return self._format_list_item(num_pr, text)
        
        # Handle notes (per markdown.txt rule 4.6)
        if text.lower().startswith('poznámka:') or text.lower().startswith('note:'):
            return self._format_note(text)
        
        # Regular paragraph
        return text
    
    def _get_heading_level(self, style: dict, allow_h1: bool) -> int:
        """
        Determines the heading level from style properties.
        Per rules: H1 only for document title (first heading).
        """
        name = style.get('name', '').lower()
        outline_level = style.get('outline_level')
        
        # Try to extract level from name (e.g., "Heading 1" -> 1)
        match = re.search(r'heading\s*(\d+)', name)
        if match:
            level = int(match.group(1))
        elif outline_level is not None:
            level = outline_level + 1
        else:
            level = 2  # Default to H2
        
        # Enforce H1 restriction (only first heading can be H1)
        if not allow_h1 and level == 1:
            level = 2
            
        return min(level, 6)  # Cap at H6
    
    def _format_list_item(self, num_pr: ET.Element, text: str) -> str:
        """
        Formats a list item. Always uses '-' for bullets per rules.
        """
        num_id_el = num_pr.find('w:numId', NAMESPACES)
        ilvl_el = num_pr.find('w:ilvl', NAMESPACES)
        
        num_id = num_id_el.get('{%s}val' % NAMESPACES['w']) if num_id_el is not None else None
        ilvl = int(ilvl_el.get('{%s}val' % NAMESPACES['w'])) if ilvl_el is not None else 0
        
        indent = '  ' * ilvl
        
        # Check if numbered or bulleted
        is_numbered = False
        if num_id and num_id in self.numbering:
            fmt = self.numbering[num_id].get(ilvl, {}).get('format', 'bullet')
            is_numbered = fmt in ('decimal', 'lowerLetter', 'upperLetter', 'lowerRoman', 'upperRoman')
        
        # Per markdown.txt: bullets must be '-', numbered uses '1.'
        if is_numbered:
            return f"{indent}1. {text}"
        else:
            return f"{indent}- {text}"
    
    def _format_note(self, text: str) -> str:
        """
        Formats notes per markdown.txt rule 4.6.
        Splits "Poznámka: text" into separate lines.
        """
        # Find the colon position
        colon_pos = text.find(':')
        if colon_pos > 0:
            prefix = text[:colon_pos + 1]
            body = text[colon_pos + 1:].strip()
            return f"{prefix}\n{body}"
        return text
    
    # =========================================================================
    # TABLE PROCESSING
    # =========================================================================
    
    def _process_table(self, tbl_el: ET.Element) -> str:
        """
        Processes a table element.
        Uses decision logic: Simple -> Markdown, Complex -> HTML.
        """
        # Analyze table complexity
        is_complex, rows_data = self._analyze_table(tbl_el)
        
        if not rows_data:
            return ""
        
        if is_complex:
            return self._render_table_html(rows_data)
        else:
            return self._render_table_markdown(rows_data)
    
    def _analyze_table(self, tbl_el: ET.Element) -> Tuple[bool, List[List[dict]]]:
        """
        Analyzes table structure and extracts cell data.
        Returns: (is_complex, rows_data)
        """
        is_complex = False
        rows_data = []
        
        for tr in tbl_el.findall('.//w:tr', NAMESPACES):
            row = []
            for tc in tr.findall('w:tc', NAMESPACES):
                cell_data = self._extract_cell(tc)
                row.append(cell_data)
                
                # Check for complexity indicators
                if cell_data['colspan'] > 1 or cell_data['rowspan'] > 1:
                    is_complex = True
            
            if row:
                rows_data.append(row)
        
        return is_complex, rows_data
    
    def _extract_cell(self, tc_el: ET.Element) -> dict:
        """
        Extracts cell content and properties.
        """
        # Get cell properties
        tc_pr = tc_el.find('w:tcPr', NAMESPACES)
        
        colspan = 1
        rowspan = 1
        
        if tc_pr is not None:
            # GridSpan = colspan
            grid_span = tc_pr.find('w:gridSpan', NAMESPACES)
            if grid_span is not None:
                colspan = int(grid_span.get('{%s}val' % NAMESPACES['w']))
            
            # vMerge = rowspan indicator
            v_merge = tc_pr.find('w:vMerge', NAMESPACES)
            if v_merge is not None:
                val = v_merge.get('{%s}val' % NAMESPACES['w'])
                if val == 'restart':
                    # This starts a merged region; we'd need multi-pass for actual rowspan
                    rowspan = 2  # Mark as complex; actual count needs full analysis
                elif val is None:
                    # Continuation of merge - this cell is "eaten"
                    rowspan = 0
        
        # Extract text content
        text_parts = []
        for para in tc_el.findall('.//w:p', NAMESPACES):
            for run in para.findall('.//w:r', NAMESPACES):
                for text_el in run.findall('.//w:t', NAMESPACES):
                    if text_el.text:
                        text_parts.append(text_el.text)
        
        text = ' '.join(text_parts).strip()
        
        # Handle subscript/superscript
        text = self._convert_indices(tc_el, text)
        
        return {
            'text': text,
            'colspan': colspan,
            'rowspan': rowspan
        }
    
    def _convert_indices(self, el: ET.Element, text: str) -> str:
        """
        Converts subscript/superscript to HTML tags for table cells.
        """
        # Look for vertAlign in run properties
        for run in el.findall('.//w:r', NAMESPACES):
            rpr = run.find('w:rPr', NAMESPACES)
            if rpr is not None:
                vert_align = rpr.find('w:vertAlign', NAMESPACES)
                if vert_align is not None:
                    val = vert_align.get('{%s}val' % NAMESPACES['w'])
                    run_text = ''.join(t.text or '' for t in run.findall('.//w:t', NAMESPACES))
                    if val == 'subscript':
                        text = text.replace(run_text, f'<sub>{run_text}</sub>')
                    elif val == 'superscript':
                        text = text.replace(run_text, f'<sup>{run_text}</sup>')
        return text
    
    def _render_table_markdown(self, rows_data: List[List[dict]]) -> str:
        """
        Renders a simple table as Markdown pipe table.
        """
        if not rows_data:
            return ""
        
        lines = []
        
        # Header row
        header = rows_data[0]
        header_line = '| ' + ' | '.join(cell['text'] for cell in header) + ' |'
        lines.append(header_line)
        
        # Separator row (per rules: |---|---|)
        separator = '|' + '|'.join('---' for _ in header) + '|'
        lines.append(separator)
        
        # Data rows
        for row in rows_data[1:]:
            # Pad row to match header length
            while len(row) < len(header):
                row.append({'text': '', 'colspan': 1, 'rowspan': 1})
            row_line = '| ' + ' | '.join(cell['text'] for cell in row) + ' |'
            lines.append(row_line)
        
        return '\n'.join(lines)
    
    def _render_table_html(self, rows_data: List[List[dict]]) -> str:
        """
        Renders a complex table as HTML per rules/prevod.txt specifications.
        Uses clean HTML5 with only colspan/rowspan attributes.
        """
        lines = ['<table>']
        
        # First row as header
        if rows_data:
            lines.append('<thead>')
            lines.append('<tr>')
            for cell in rows_data[0]:
                attrs = []
                if cell['colspan'] > 1:
                    attrs.append(f'colspan="{cell["colspan"]}"')
                if cell['rowspan'] > 1:
                    attrs.append(f'rowspan="{cell["rowspan"]}"')
                attr_str = ' ' + ' '.join(attrs) if attrs else ''
                lines.append(f'<th{attr_str}>{cell["text"]}</th>')
            lines.append('</tr>')
            lines.append('</thead>')
        
        # Body rows
        if len(rows_data) > 1:
            lines.append('<tbody>')
            for row in rows_data[1:]:
                lines.append('<tr>')
                for cell in row:
                    if cell['rowspan'] == 0:
                        continue  # Skip merged cells
                    attrs = []
                    if cell['colspan'] > 1:
                        attrs.append(f'colspan="{cell["colspan"]}"')
                    if cell['rowspan'] > 1:
                        attrs.append(f'rowspan="{cell["rowspan"]}"')
                    attr_str = ' ' + ' '.join(attrs) if attrs else ''
                    lines.append(f'<td{attr_str}>{cell["text"]}</td>')
                lines.append('</tr>')
            lines.append('</tbody>')
        
        lines.append('</table>')
        return '\n'.join(lines)
    
    # =========================================================================
    # PHASE 4: NORMALIZATION LAYER
    # =========================================================================
    
    def _normalize_output(self, text: str) -> str:
        """
        Applies final normalization per markdown.txt rules.
        """
        # 1. Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # 2. Remove trailing whitespace from lines
        lines = [line.rstrip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # 3. Ensure single blank line between blocks (not multiple)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 4. Ensure blank line before headers
        text = re.sub(r'([^\n])\n(#{1,6}\s)', r'\1\n\n\2', text)
        
        # 5. Ensure blank line before and after tables
        text = re.sub(r'([^\n])\n(\|)', r'\1\n\n\2', text)
        text = re.sub(r'(\|[^\n]*)\n([^|\n])', r'\1\n\n\2', text)
        
        # 6. Ensure blank line before and after HTML tables
        text = re.sub(r'([^\n])\n(<table>)', r'\1\n\n\2', text)
        text = re.sub(r'(</table>)\n([^\n])', r'\1\n\n\2', text)
        
        # 7. Remove leading/trailing blank lines
        text = text.strip()
        
        return text


# =========================================================================
# PUBLIC API
# =========================================================================

def convert_docx_to_markdown(file_bytes: bytes) -> str:
    """
    Main entry point for DOCX to Markdown conversion.
    
    Args:
        file_bytes: Raw bytes of the .docx file
        
    Returns:
        Markdown formatted string adhering to system rules
    """
    converter = DocxConverter()
    return converter.convert(file_bytes)
