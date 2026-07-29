"""
JSON-to-Markdown Transformation Engine

Implements a 4-stage pipeline for converting hierarchical JSON OCR output
(specifically Czech legal documents) into structured Markdown.

Pipeline:
1. Parse: Flat fragment array → Tree structure
2. Normalize: HTML cleanup, reference resolution
3. Map: Type → Markdown template application
4. Render: Tree traversal → Final Markdown string
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import yaml


@dataclass
class Fragment:
    """Represents a document fragment node."""
    fragment_id: int
    depth: int
    type: str
    xhtml: Optional[str]
    children: List['Fragment'] = field(default_factory=list)
    markdown: str = ""  # Populated during mapping stage
    

class FragmentTransformer:
    """
    4-Stage Pipeline for JSON-to-Markdown transformation.
    
    Designed for Czech legal documents with hierarchical structure
    (Cast, Hlava, Paragraf, Odstavec, Pismeno, etc.)
    """
    
    # Default rules embedded for standalone usage
    DEFAULT_RULES = {
        'version': '1.0',
        'virtual_types': [
            'Virtual_Document',
            'Virtual_Prefix',
            'Virtual_Norma',
            'Virtual_Postfix',
            'Virtual_Prilohy',
            'Virtual_PPC',
            'Virtual_Zaver',
            'Virtual_Novela',
        ],
        'mappings': {
            # Document Header Section
            'Prefix_Number': {
                'template': '# Zákon č. {content} Sb.',
            },
            'Prefix_Type': {
                'template': '**{content}**',
            },
            'Prefix_Title': {
                'template': '## {content}\n',
            },
            'Prefix_Date': {
                'template': '*{content}*\n',
            },
            'Prefix': {
                'template': '> {content}\n',
            },
            # Structural Sections
            'Cast': {
                'template': '\n\n# {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Hlava': {
                'template': '\n## {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Dil': {
                'template': '\n### {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Nadpis_pod': {
                'template': '#### {content}',
            },
            'Nadpis_nad': {
                'template': '#### {content}',
            },
            # Legal Content
            'Paragraf': {
                'template': '\n\n### {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Odstavec_Dc': {
                'template': '**{number}** {text}',
                'extract_pattern': r'<var>\((\d+)\)</var>\s*(.+)',
                'groups': ['number', 'text'],
            },
            'Pismeno_Lb': {
                'template': '- **{letter}** {text}',
                'extract_pattern': r'<var>([a-z]\))</var>\s*(.+)',
                'groups': ['letter', 'text'],
                'indent_by_depth': True,
            },
            'Bod_Dd': {
                'template': '  {number} {text}',
                'extract_pattern': r'<var>(\d+\.)</var>\s*(.+)',
                'groups': ['number', 'text'],
            },
            'Pokracovani_Text': {
                'template': '{content}',
                'merge_with_previous': True,
            },
            # Appendix types
            'Hlavicka_priloha': {
                'template': '\n\n## {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Block_Priloha': {
                'template': '',
            },
            'Nadpis': {
                'template': '#### {content}',
                'heading_by_depth': True,
            },
            'Tabulka': {
                'template': '\n\n{content}\n',
                'raw_html': True,
            },
            'Poznamka': {
                'template': '\n\n> {content}',
                'extract_pattern': r'<var>\*?</var>\s*(.*)',
            },
            'PPC': {
                'template': '[^({ref})] {text}',
                'extract_pattern': r'<var>\^\((\d+)\)\)</var>\s*(.*)',
                'groups': ['ref', 'text'],
            },
            'Vztah_K': {
                'template': '\n\n*{content}*',
            },
            'Postfix': {
                'template': '\n\n{content}',
            },
            'Oddil': {
                'template': '\n#### {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Pododdil': {
                'template': '\n##### {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Clanek': {
                'template': '\n\n### {content}',
                'extract_pattern': r'<var>(.+?)</var>',
            },
            'Priloha': {
                'template': '{content}',
            },
            'Bod_Ld': {
                'template': '  {number} {text}',
                'extract_pattern': r'<var>([a-z0-9]+[\.\)])</var>\s*(.+)',
                'groups': ['number', 'text'],
            },
            'Bod_Rd': {
                'template': '  {number} {text}',
                'extract_pattern': r'<var>([IVXivx]+\.?)</var>\s*(.+)',
                'groups': ['number', 'text'],
            },
            'Pred_Odrazka': {
                'template': '{content}',
            },
            'Po_Odrazka': {
                'template': '{content}',
            },
            'Uni_Odrazka': {
                'template': '- {content}',
            },
            'Odrazka_Db': {
                'template': '- {content}',
            },
            'Obecny_text': {
                'template': '{content}',
            },
            'Prefix_Author': {
                'template': '**{content}**',
            },
            # Structural containers (no content)
            'Block_Zrusovaci_Ustanoveni': {
                'template': '',
            },
            'Block_Ucinnostni_Ustanoveni': {
                'template': '',
            },
            'Block_Prechodne_Ustanoveni_Nov': {
                'template': '',
            },
            'Block_Citace': {
                'template': '',
            },
        },
    }
    
    def __init__(self, rules_path: Optional[str] = None):
        """
        Initialize transformer with rules.
        
        Args:
            rules_path: Path to YAML rules file. If None, uses default embedded rules.
        """
        if rules_path and os.path.exists(rules_path):
            with open(rules_path, 'r', encoding='utf-8') as f:
                self.rules = yaml.safe_load(f)
        else:
            self.rules = self.DEFAULT_RULES
            
        self.virtual_types = set(self.rules.get('virtual_types', []))
        self.mappings = self.rules.get('mappings', {})
        self.warnings: List[str] = []
    
    def transform(self, json_data: dict) -> str:
        """
        Main entry point: Transform JSON to Markdown.
        
        Args:
            json_data: Dict with 'metadata' and 'fragmenty' keys
            
        Returns:
            Formatted Markdown string
        """
        self.warnings = []
        
        # Extract fragments array
        fragments = json_data.get('fragmenty', [])
        if not fragments:
            return ""
        
        # Stage 1: Parse
        tree = self._parse(fragments)
        
        # Stage 2: Normalize
        tree = self._normalize(tree)
        
        # Stage 3: Map
        tree = self._map(tree)
        
        # Stage 4: Render
        markdown = self._render(tree)
        
        # Post-process: Validate & clean
        markdown = self._validate_and_clean(markdown)
        
        return markdown
    
    # ==========================================================================
    # STAGE 1: PARSE - Build tree from flat array
    # ==========================================================================
    
    def _parse(self, fragments: List[dict]) -> Fragment:
        """
        Convert flat fragment list to tree structure using depth (hloubka).
        
        The fragments are ordered sequentially. Parent is the nearest preceding
        fragment with depth = current_depth - 1.
        """
        if not fragments:
            return Fragment(fragment_id=0, depth=-1, type="ROOT", xhtml=None)
        
        # Create root node
        root = Fragment(fragment_id=0, depth=-1, type="ROOT", xhtml=None)
        
        # Convert dicts to Fragment objects
        nodes: List[Fragment] = []
        for f in fragments:
            node = Fragment(
                fragment_id=f.get('fragmentId', 0),
                depth=f.get('hloubka', 0),
                type=f.get('typ', 'unknown'),
                xhtml=f.get('xhtml')
            )
            nodes.append(node)
        
        # Build tree by finding parent for each node
        # Use a stack to track potential parents at each depth
        parent_stack: Dict[int, Fragment] = {-1: root}
        
        for node in nodes:
            parent_depth = node.depth - 1
            
            # Find parent: look for nearest ancestor at parent_depth
            parent = parent_stack.get(parent_depth)
            if parent is None:
                # Fallback: find closest available parent
                for d in range(parent_depth, -2, -1):
                    if d in parent_stack:
                        parent = parent_stack[d]
                        break
                if parent is None:
                    parent = root
            
            parent.children.append(node)
            
            # Update stack: this node is now the potential parent at its depth
            parent_stack[node.depth] = node
            
            # Clean up deeper entries (they're no longer valid parents)
            depths_to_remove = [d for d in parent_stack if d > node.depth]
            for d in depths_to_remove:
                del parent_stack[d]
        
        return root
    
    # ==========================================================================
    # STAGE 2: NORMALIZE - Clean HTML, resolve references
    # ==========================================================================
    
    def _normalize(self, tree: Fragment) -> Fragment:
        """
        Recursively normalize all nodes in the tree.
        """
        self._normalize_node(tree)
        for child in tree.children:
            self._normalize(child)
        return tree
    
    def _normalize_node(self, node: Fragment) -> None:
        """
        Normalize a single node's xhtml content.
        """
        if not node.xhtml:
            return
        
        xhtml = node.xhtml
        
        # 1. Resolve internal references
        xhtml = re.sub(
            r'<a[^>]*data-odkaz-id="[^"]*"[^>]*class="int_odkaz"[^>]*><sup>(\d+)</sup>\)</a>',
            r'[^\1]',
            xhtml
        )
        xhtml = re.sub(
            r'<a[^>]*class="int_odkaz"[^>]*>([^<]+)</a>',
            r'[\1]',
            xhtml
        )
        
        # 2. Resolve external references
        xhtml = re.sub(
            r'<a[^>]*class="ext_odkaz"[^>]*href="([^"]*)"[^>]*>([^<]+)</a>',
            r'[\2](\1)',
            xhtml
        )
        xhtml = re.sub(
            r'<a[^>]*class="ext_odkaz"[^>]*>([^<]+)</a>',
            r'*\1*',
            xhtml
        )
        
        # 3. Convert sup/sub
        xhtml = re.sub(r'<sup>([^<]+)</sup>', r'^(\1)', xhtml)
        xhtml = re.sub(r'<sub>([^<]+)</sub>', r'_(\1)', xhtml)
        
        # 4. Convert <b> to **
        xhtml = re.sub(r'<b>([^<]+)</b>', r'**\1**', xhtml)
        
        # 5. Clean remaining HTML tags (but preserve content)
        # Don't strip <var> yet - we extract from it in mapping stage
        
        # 6. Normalize whitespace
        xhtml = re.sub(r'\s+', ' ', xhtml).strip()
        
        node.xhtml = xhtml
    
    # ==========================================================================
    # STAGE 3: MAP - Apply type-to-Markdown templates
    # ==========================================================================
    
    def _map(self, tree: Fragment) -> Fragment:
        """
        Recursively map all nodes to their Markdown representation.
        """
        self._map_node(tree)
        for child in tree.children:
            self._map(child)
        return tree
    
    def _sanitize_table_html(self, html: str) -> str:
        """Strip disallowed attributes from HTML table tags. Keep only colspan/rowspan."""
        # Remove class, style, id, width, data-* attributes
        html = re.sub(r'\s+(?:class|style|id|width|border|cellpadding|cellspacing|data-\w+)="[^"]*"', '', html)
        return html

    def _map_node(self, node: Fragment) -> None:
        """
        Apply mapping rules to a single node.
        """
        # Skip virtual types
        if node.type in self.virtual_types or node.type == "ROOT":
            node.markdown = ""
            return

        # Get mapping rule
        rule = self.mappings.get(node.type)

        if not rule:
            # Unknown type: log warning, render as plain text
            self.warnings.append(f"Unknown type: {node.type} (fragment {node.fragment_id})")
            node.markdown = self._strip_all_html(node.xhtml) if node.xhtml else ""
            return

        # Skip empty-template containers
        if rule.get('template') == '':
            node.markdown = ""
            return

        # --- Depth-dependent heading override for Nadpis ---
        if node.type == 'Nadpis' and rule.get('heading_by_depth'):
            heading_level = min(max(node.depth - 1, 3), 5)
            content = self._strip_all_html(node.xhtml) if node.xhtml else ""
            node.markdown = '\n\n' + '#' * heading_level + ' ' + content
            return

        # --- Depth-dependent override for Bod_Dd at h<=4 (factor headings in appendix) ---
        if node.type == 'Bod_Dd' and node.depth <= 4:
            content = node.xhtml or ""
            match = re.search(r'<var>(\d+\.)</var>\s*(.+)', content, re.DOTALL)
            if match:
                number = match.group(1).strip()
                text = self._strip_all_html(match.group(2).strip())
                node.markdown = f'\n\n### {number} {text}'
            else:
                node.markdown = '\n\n### ' + self._strip_all_html(content)
            return

        # --- Raw HTML passthrough for tables ---
        if rule.get('raw_html'):
            content = node.xhtml or ""
            content = self._sanitize_table_html(content)
            node.markdown = rule.get('template', '{content}').format(content=content)
            return

        # Extract content
        content = node.xhtml or ""
        template = rule.get('template', '{content}')
        
        # Apply extraction pattern if specified
        extract_pattern = rule.get('extract_pattern')
        groups = rule.get('groups', ['content'])
        
        if extract_pattern:
            match = re.search(extract_pattern, content, re.DOTALL)
            if match:
                if len(groups) > 1:
                    # Multiple capture groups
                    extracted = {}
                    for i, group_name in enumerate(groups):
                        try:
                            extracted[group_name] = match.group(i + 1).strip()
                        except IndexError:
                            extracted[group_name] = ""
                    # Format template with extracted values
                    try:
                        node.markdown = template.format(**extracted)
                    except KeyError as e:
                        self.warnings.append(f"Template error for {node.type}: missing {e}")
                        node.markdown = self._strip_all_html(content)
                else:
                    # Single capture group
                    content = match.group(1).strip()
                    node.markdown = template.format(content=content)
            else:
                # Pattern didn't match - use cleaned content directly
                # Don't try to use the template as it may have incompatible placeholders
                cleaned = self._strip_all_html(content)
                if len(groups) > 1:
                    # Multi-group template - just output cleaned content
                    node.markdown = cleaned
                else:
                    # Single-group template - try to use it
                    try:
                        node.markdown = template.format(content=cleaned)
                    except KeyError:
                        node.markdown = cleaned
        else:
            # No pattern - strip var tags and use content
            content = re.sub(r'<var>([^<]*)</var>', r'\1', content)
            content = self._strip_all_html(content)
            node.markdown = template.format(content=content)
        
        # Handle indentation for nested items
        if rule.get('indent_by_depth') and node.depth > 4:
            indent = "  " * (node.depth - 4)
            node.markdown = indent + node.markdown
    
    def _strip_all_html(self, text: str) -> str:
        """Remove all HTML tags from text."""
        if not text:
            return ""
        return re.sub(r'<[^>]+>', '', text).strip()
    
    # ==========================================================================
    # STAGE 4: RENDER - Traverse tree and build Markdown string
    # ==========================================================================
    
    def _render(self, tree: Fragment) -> str:
        """
        Render tree to Markdown string using depth-first traversal.
        """
        output_parts: List[str] = []
        self._render_node(tree, output_parts)
        return '\n'.join(output_parts)
    
    def _render_node(self, node: Fragment, output: List[str]) -> None:
        """
        Render a single node and its children.
        """
        # Add this node's markdown if it's not empty
        if node.markdown:
            output.append(node.markdown)
        
        # Recursively render children
        for child in node.children:
            self._render_node(child, output)
    
    # ==========================================================================
    # POST-PROCESSING: Validation & Cleanup
    # ==========================================================================
    
    def _validate_and_clean(self, markdown: str) -> str:
        """
        Post-process the rendered markdown.
        """
        # 1. Remove excessive blank lines (max 2 consecutive)
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        
        # 2. Ensure proper spacing after headings
        markdown = re.sub(r'(^#{1,6} .+)(\n)([^#\n])', r'\1\n\n\3', markdown, flags=re.MULTILINE)
        
        # 3. Clean up leading/trailing whitespace
        markdown = markdown.strip()
        
        # 4. Validate heading hierarchy (log warnings only, don't fix)
        self._check_heading_hierarchy(markdown)
        
        return markdown
    
    def _check_heading_hierarchy(self, markdown: str) -> None:
        """
        Check for heading hierarchy issues (e.g., H1 → H3 without H2).
        """
        heading_pattern = re.compile(r'^(#{1,6}) ', re.MULTILINE)
        headings = heading_pattern.findall(markdown)
        
        prev_level = 0
        for h in headings:
            level = len(h)
            if level > prev_level + 1 and prev_level > 0:
                self.warnings.append(
                    f"Heading hierarchy skip: H{prev_level} → H{level}"
                )
            prev_level = level
    
    def get_warnings(self) -> List[str]:
        """Return any warnings generated during transformation."""
        return self.warnings


# =============================================================================
# Utility function for direct usage
# =============================================================================

def transform_json_to_markdown(json_data: dict, rules_path: Optional[str] = None) -> Tuple[str, List[str]]:
    """
    Convenience function for quick transformation.
    
    Args:
        json_data: Dict with 'metadata' and 'fragmenty' keys
        rules_path: Optional path to YAML rules file
        
    Returns:
        Tuple of (markdown_string, warnings_list)
    """
    transformer = FragmentTransformer(rules_path)
    markdown = transformer.transform(json_data)
    return markdown, transformer.get_warnings()


# =============================================================================
# CLI for testing
# =============================================================================

if __name__ == "__main__":
    import json
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python json_transformer.py <input.json> [rules.yaml]")
        sys.exit(1)
    
    input_path = sys.argv[1]
    rules_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    markdown, warnings = transform_json_to_markdown(data, rules_path)
    
    print(markdown)
    
    if warnings:
        print("\n--- WARNINGS ---", file=sys.stderr)
        for w in warnings:
            print(f"  - {w}", file=sys.stderr)
