import io
import re
from typing import List

import fitz
import markdown
import pillow_heif
from PIL import Image

# Register HEIC opener
pillow_heif.register_heif_opener()


def convert_pdf_to_images(pdf_path: str) -> List[Image.Image]:
    """
    Converts a PDF file to a list of PIL Images.
    """
    doc = fitz.open(pdf_path)
    images = []
    for page in doc:
        pix = page.get_pixmap()
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    return images

def load_image_file(file_bytes: bytes, filename: str) -> Image.Image:
    """
    Loads an image from bytes, converting HEIC if necessary.
    """
    # Pillow-heif handles the conversion automatically when opening if registered
    image = Image.open(io.BytesIO(file_bytes))
    
    # Ensure RGB (HEIC might be RGBA or other modes, standardizing is good)
    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    return image



def render_markdown_preview(text: str) -> str:
    """
    Converts Markdown text to sanitized HTML for preview.
    """
    if not text:
        return ""
        
    html_content = markdown.markdown(text, extensions=['tables'])
    
    # Basic XSS Sanitization
    # Remove script tags and dangerous attributes
    clean_html = re.sub(r'<script.*?>.*?</script>', '', html_content, flags=re.DOTALL | re.IGNORECASE)
    clean_html = re.sub(r'javascript:', '', clean_html, flags=re.IGNORECASE)
    clean_html = re.sub(r' on\w+="', ' data-attr="', clean_html, flags=re.IGNORECASE) # Disable event handlers
    
    return clean_html



def finalize_document_cleanup(text: str) -> str:
    """
    Final generic cleanup before saving.
    1. Standardizes 'Failed Page' markers to '--- PAGE_X_NOT_PROCESSED ---'.
    2. Removes specific internal delimiters like '<<<PAGE_BREAK>>>'.
    """
    cleaned = text
    
    # 1. Transform Error Markers
    # From: [FAILED TO PROCESS PAGE 5]
    # To:   --- PAGE_5_NOT_PROCESSED ---
    error_pattern = re.compile(r'\[FAILED TO PROCESS PAGE\s*(\d+)\]', re.IGNORECASE)
    cleaned = error_pattern.sub(r'\n\n--- PAGE_\1_NOT_PROCESSED ---\n\n', cleaned)
    
    # 2. Remove Page Break Delimiters
    # We remove them entirely to create a seamless document.
    # Note: We replace with \n\n just to be safe about spacing, then rely on markdown normalization.
    # Actually, if the batches were joined with \n\n<<<PAGE_BREAK>>>\n\n, removing the tag leaves \n\n\n\n.
    # We should normalize newlines again.
    
    cleaned = cleaned.replace("<<<PAGE_BREAK>>>", "")
    
    # 3. Normalize whitespace (remove excess empty lines created by deletion)
    cleaned = re.sub(r'\n{4,}', '\n\n\n', cleaned)
    
    return cleaned


