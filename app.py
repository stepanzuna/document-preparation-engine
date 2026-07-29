import streamlit as st
import os
import json
from processor import DocumentProcessor
from database import DatabaseManager
from jina_late_chunker import JinaLateChunker
from dotenv import load_dotenv
from code_editor import code_editor
import time
from embedding_analyzer import EmbeddingCoherenceAnalyzer

# Load environment variables
load_dotenv()

# Page Config
from PIL import Image

# Assets are resolved against this file, not the working directory, so the app
# runs correctly regardless of where it was launched from.
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

try:
    favicon = Image.open(os.path.join(ASSETS_DIR, "favicon.ico"))
except Exception as e:
    print(f"Favicon loading error: {e}")
    favicon = None

st.set_page_config(
    page_title="AI Document Converter",
    page_icon=favicon,
    layout="wide",
    initial_sidebar_state="collapsed"
)

from utils import render_markdown_preview

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Inter:wght@400;600&display=swap');

    :root {
        --primary-color: #2c3e50;
        --accent-color: #34495e;
        --text-color: #2c3e50;
        --bg-color: #f8f9fa;
        --border-color: #bdc3c7;
    }

    .main {
        background-color: var(--bg-color);
        font-family: 'Inter', sans-serif;
        color: var(--text-color);
    }
    .stApp {
        max-width: 1400px;
        margin: 0 auto;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif;
        color: var(--primary-color);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
    h1 {
        border-bottom: 1px solid var(--border-color);
        padding-bottom: 15px;
        font-size: 1.8rem;
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        background-color: var(--primary-color);
        color: #ffffff;
        border: 1px solid var(--primary-color);
        padding: 0.6rem 1rem;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        text-transform: uppercase;
        border-radius: 4px;
        transition: all 0.2s ease;
        font-weight: 500;
    }
    .stButton>button:hover {
        background-color: var(--accent-color);
        border-color: var(--accent-color);
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Inputs */
    .stTextInput>div>div>input {
        font-family: 'JetBrains Mono', monospace;
        border-radius: 4px;
        border: 1px solid var(--border-color);
    }
    .stSelectbox>div>div>div {
        font-family: 'Inter', sans-serif;
    }
    
    /* File Uploader */
    .uploadedFile {
        background-color: #ffffff;
        border: 1px solid var(--border-color);
        padding: 10px;
        border-radius: 4px;
    }
    section[data-testid="stFileUploader"] {
        border: 1px dashed var(--border-color);
        background-color: #ffffff;
        padding: 20px;
        border-radius: 4px;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        background-color: transparent;
        border-bottom: 1px solid var(--border-color);
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        background-color: transparent;
        border: none;
        color: #7f8c8d;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: transparent;
        color: var(--primary-color);
        border-bottom: 2px solid var(--primary-color);
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #080808;
        border-right: 1px solid var(--border-color);
        display: none !important;
    }
    
    /* Alerts */
    .stAlert {
        background-color: #ffffff;
        border: 1px solid var(--border-color);
        color: #000000 !important;
        border-radius: 4px;
    }
    
    /* Force black text in all alert contexts */
    .stAlert p, .stAlert div, .stAlert span,
    [data-testid="stNotification"],
    [data-testid="stNotification"] p,
    [data-testid="stNotification"] div {
        color: #000000 !important;
    }

    /* HIDE CHROME ELEMENTS (User Request) */
    /* Hide Sidebar Collapse Control [>] */
    [data-testid="collapsedControl"] {
        display: none !important;
        visibility: hidden !important;
    }
    section[data-testid="stSidebar"] > div > div:first-child {
        display: none !important;
    }
    
    /* Hide Deploy Button & Toolbar */
    .stDeployButton, [data-testid="stDeployButton"], [data-testid="stToolbar"], header, [data-testid="stHeader"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Additional cleanup if needed */
    section[data-testid="stSidebar"] > div > div:nth-child(2) {
         /* Prevent other top-level sidebar items if they are controls */
        /* display: none; */ 
    }

    .preview-box {
        background-color: white;
        padding: 40px;
        border: 1px solid #ddd;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        color: black;
        font-family: 'Times New Roman', serif;
        line-height: 1.6;
    }
    .preview-box h1, .preview-box h2, .preview-box h3 {
        color: black;
        font-family: 'Arial', sans-serif;
        border-bottom: none;
    }
    .preview-box table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
    }
    .preview-box th, .preview-box td {
        border: 1px solid black;
        padding: 8px;
        text-align: left;
    }
    
    /* Styled Info Box */
    .styled-info-box {
        border: 1px dashed var(--border-color);
        background-color: #ffffff;
        padding: 20px;
        border-radius: 4px;
        margin-bottom: 10px;
        color: var(--text-color);
        font-family: 'Inter', sans-serif;
    }
    
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image(os.path.join(ASSETS_DIR, "logo.png"), width="stretch")
    st.markdown("### CONFIGURATION")
    
    st.markdown("---")
    
    # API Key
    api_key = st.text_input("API KEY", type="password")
    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        st.warning("API Key missing.")
        st.stop()
    
    # Initialize Processor
    try:
        processor = DocumentProcessor(api_key)
        
        # Model Selection
        st.markdown("### MODEL")
        available_models = processor.client.list_models()
        gemini_models = [m for m in available_models if 'gemini' in m]
        if not gemini_models:
            gemini_models = ["models/gemini-2.0-flash", "models/gemini-2.0-pro-exp"]
        
        selected_model = st.selectbox("Select Model", gemini_models, index=0, label_visibility="collapsed")
        processor.client.set_model(selected_model)
        st.caption(f"Active: {selected_model.split('/')[-1]}")
        
    except Exception as e:
        st.error(f"Init Error: {e}")

    st.markdown("---")
    st.caption("SYSTEM STATUS: ONLINE")
    st.caption("VERSION: 1.1.0")

# Initialize Managers
db = DatabaseManager()

# Session State Init
if 'final_md' not in st.session_state:
    st.session_state['final_md'] = None
if 'raw_md' not in st.session_state:
    st.session_state['raw_md'] = None
if 'filename' not in st.session_state:
    st.session_state['filename'] = "document"
if 'current_doc_id' not in st.session_state:
    st.session_state['current_doc_id'] = None
if 'uploader_key' not in st.session_state:
    st.session_state['uploader_key'] = 0
if 'warnings' not in st.session_state:
    st.session_state['warnings'] = []
if 'validation_report' not in st.session_state:
    st.session_state['validation_report'] = None
if 'processing_time' not in st.session_state:
    st.session_state['processing_time'] = 0.0

# Main Content
st.title("DOCUMENT CONVERTER")
st.markdown("INTELLIGENT OCR / MARKDOWN EXTRACTION SYSTEM")

# Tabs
tab_main, tab_chunking, tab_library = st.tabs(["MAIN PROCESSING", "CHUNKING STUDIO", "LIBRARY"])

# --- TAB 1: MAIN PROCESSING ---
with tab_main:
    # Upload Section
    with st.container():
        st.markdown("#### 1. INPUT SOURCE")
        uploaded_files = st.file_uploader(
            "Drop files here", 
            type=['pdf', 'jpg', 'jpeg', 'png', 'heic', 'docx', 'json'], 
            accept_multiple_files=True,
            key=f"uploader_{st.session_state['uploader_key']}"
        )

    if uploaded_files:
        st.markdown(f"**STATUS:** {len(uploaded_files)} FILES QUEUED")
        
        # Action Section
        st.markdown("#### 2. EXECUTION")
        if st.button("INITIALIZE CONVERSION"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                status_text.text("INITIALIZING...")
                progress_bar.progress(10)
                
                # Processing
                with st.spinner("PROCESSING..."):
                    start_time = time.time()
                    
                    # Check for JSON files - use JSON transformer pathway
                    json_files = [f for f in uploaded_files if f.name.lower().endswith('.json')]
                    if json_files:
                        # JSON transformation pathway (no OCR)
                        import json as json_module
                        json_data = json_module.load(json_files[0])
                        raw_md, final_md, warnings, validation_report = processor.process_json_document(json_data)
                    else:
                        # Standard OCR/image processing pathway
                        raw_md, final_md, warnings, validation_report = processor.process_document(uploaded_files)
                    
                    end_time = time.time()
                    st.session_state['processing_time'] = (end_time - start_time) / 60.0 # Minutes
                
                progress_bar.progress(90)
                
                # Auto-Save to DB
                status_text.text("SAVING TO LIBRARY...")
                # Determine filename from first file
                main_filename = uploaded_files[0].name if isinstance(uploaded_files, list) else uploaded_files.name
                # Remove extension for cleaner name
                main_filename = os.path.splitext(main_filename)[0]
                
                doc_id = db.save_document(main_filename, final_md, metadata={"source": "ocr_pipeline"})
                st.session_state['current_doc_id'] = doc_id
                
                # Update Session State
                st.session_state['final_md'] = final_md
                st.session_state['raw_md'] = raw_md
                st.session_state['filename'] = main_filename
                st.session_state['warnings'] = warnings
                st.session_state['validation_report'] = validation_report
                
                # DEBUG: Check if content exists
                if not final_md:
                    st.error("CRITICAL: Final Markdown is EMPTY!")
                    st.write(f"Raw Markdown Length: {len(raw_md) if raw_md else 0}")
                    # Do not rerun if empty, so user can see the error
                else:
                    st.write(f"Debug: Final MD Length: {len(final_md)}")
                    progress_bar.progress(100)
                    status_text.text("COMPLETED & SAVED")
                    st.rerun()
                
            except Exception as e:
                st.error(f"SYSTEM ERROR: {str(e)}")
                st.session_state['warnings'] = [{"category": "ERROR", "message": str(e)}]
                progress_bar.empty()
                status_text.empty()

    # Results Section (Always show if data exists in session)
    if st.session_state['final_md'] is not None:
        st.markdown("---")
        
        # Warnings Panel REMOVED per user request for simpler UI order
        # (Original code removed to clean up View)
        
        if st.session_state.get('validation_report'):
            # processing time logic
            proc_time = st.session_state.get('processing_time', 0.0)
            
            # Header with Time Badge
            st.markdown(f"""
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 20px;">
                <h4 style="margin: 0; padding: 0; border: none;">PROCESSING SUMMARY</h4>
                <div style="background-color: #f3f4f6; padding: 4px 12px; border-radius: 4px; font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; color: #4b5563; border: 1px solid #e5e7eb;">
                    ⏱️ {proc_time:.2f} MIN
                </div>
            </div>
            """, unsafe_allow_html=True)
            report = st.session_state['validation_report']
            
            # --- VISUAL PROCESSING SUMMARY ---
            
            # 1. Skipped Pages (Critical)
            skipped_pages = report.get('skipped_pages', [])
            if skipped_pages:
                st.markdown(f"""
                <div style="background-color: #fee2e2; border-left: 6px solid #ef4444; padding: 15px; border-radius: 8px; margin-bottom: 24px; box-shadow: 0 2px 4px rgba(239,68,68,0.1);">
                    <div style="display: flex; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 1.5rem; margin-right: 12px;">⛔</span>
                        <div>
                            <div style="color: #991b1b; font-weight: 700; font-size: 1.1rem;">CRITICAL ERROR: DATA LOSS DETECTED</div>
                            <div style="color: #b91c1c; font-size: 0.95rem;">Content from {len(skipped_pages)} page(s) was completely skipped during processing.</div>
                        </div>
                    </div>
                    <div style="background-color: white; padding: 10px; border-radius: 6px; border: 1px solid #fca5a5; font-family: 'JetBrains Mono', monospace; color: #dc2626; font-weight: 600;">
                        SKIPPED PAGES: {', '.join(map(str, sorted(skipped_pages)))}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # 2. Syntax Analysis (4-Pillar Grid)
            st.markdown("##### SYNTAX INTEGRITY ANALYSIS")
            
            syntax_warnings = report.get('syntax_warnings', {})
            
            # Helper to render card (Technical Pro Design)
            def render_pillar_card(title, icon, warnings, color_theme):
                if not warnings:
                     # Passed State
                     status_color = "#10b981" # Green
                     status_bg = "#ecfdf5"
                     status_icon = "PASS"
                     status_border = "#10b981"
                     details_html = '<div style="color: #9ca3af; font-size: 0.85rem; font-style: italic; font-family: \'Inter\', sans-serif;">System Nominal. No integrity violations detected.</div>'
                else:
                     # Warning State
                     status_color = color_theme["text"]
                     status_bg = color_theme["bg"]
                     status_icon = f"{len(warnings)} ERR"
                     status_border = color_theme["border"]
                     
                     # Format issues list with monospace font for technical feel (SCROLLABLE UPDATE)
                     issues_list = "".join([f'<li style="margin-bottom: 6px; padding-bottom: 6px; border-bottom: 1px dashed #e5e7eb;">{w}</li>' for w in warnings])
                     
                     # Wrap in scrollable container (One-line string to avoid indentation issues)
                     details_html = f'<div style="max-height: 180px; overflow-y: auto; padding-right: 5px;"><ul style="margin: 0; padding-left: 0; list-style-type: none; color: #374151; font-family: \'JetBrains Mono\', monospace; font-size: 0.8rem;">{issues_list}</ul></div>'

                return f"""
                <div style="background-color: #ffffff; border: 1px solid #e5e7eb; border-left: 4px solid {status_border}; border-radius: 4px; padding: 16px; height: 100%; box-shadow: 0 1px 2px rgba(0,0,0,0.02);">
                    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; border-bottom: 1px solid #f3f4f6; padding-bottom: 10px;">
                        <div style="display: flex; align-items: center;">
                            <div style="color: #4b5563; font-size: 1.1rem; margin-right: 10px; opacity: 0.8;">{icon}</div>
                            <div style="font-weight: 600; color: #111827; letter-spacing: 0.03em; font-family: 'Inter', sans-serif; font-size: 0.9rem;">{title.upper()}</div>
                        </div>
                        <div style="background-color: {status_bg}; color: {status_color}; padding: 2px 8px; border-radius: 2px; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; font-weight: 700; border: 1px solid {status_border};">
                            {status_icon}
                        </div>
                    </div>
                    <div>
                        {details_html}
                    </div>
                </div>
                """

            # Define Themes (Technical Accents)
            # Using standard technical palette: Text=Yellow, Headings=Blue, Tables=Red, Equations=Purple
            themes = {
                "Text": {"bg": "#fffbeb", "border": "#d97706", "text": "#b45309"},      # Amber
                "Headings": {"bg": "#eff6ff", "border": "#2563eb", "text": "#1d4ed8"},  # Blue
                "Tables": {"bg": "#fef2f2", "border": "#dc2626", "text": "#b91c1c"},    # Red
                "Equations": {"bg": "#f5f3ff", "border": "#7c3aed", "text": "#6d28d9"}  # Violet
            }
            
            # Grid Layout
            c1, c2 = st.columns(2)
            
            with c1:
                st.markdown(render_pillar_card("Text & Layout", "TX", syntax_warnings.get('Text', []), themes['Text']), unsafe_allow_html=True)
                st.write("") # Spacer
                st.markdown(render_pillar_card("Headings Logic", "HD", syntax_warnings.get('Headings', []), themes['Headings']), unsafe_allow_html=True)
                
            with c2:
                st.markdown(render_pillar_card("Table Structure", "TB", syntax_warnings.get('Tables', []), themes['Tables']), unsafe_allow_html=True)
                st.write("") # Spacer
                st.markdown(render_pillar_card("Equations", "EQ", syntax_warnings.get('Equations', []), themes['Equations']), unsafe_allow_html=True)
            
            st.markdown("---")

        st.markdown("#### 3. OUTPUT")
        
        # View Toggle
        view_mode = st.radio("View Mode", ["Show Source Code", "Show Rendered Document"], horizontal=True)
        
        if view_mode == "Show Rendered Document":
            clean_html = render_markdown_preview(st.session_state['final_md'])
            st.markdown(f'<div class="preview-box">{clean_html}</div>', unsafe_allow_html=True)
        else:
            # The editor supports inline annotations, but the validator's findings are
            # already surfaced above as the syntax-integrity cards, so none are injected here.
            annotations = []

            # Advanced Code Editor with Annotations
            response_dict = code_editor(
                st.session_state['final_md'],
                lang="markdown",
                height=[20, 30],
                props={"annotations": annotations},
                buttons=[{
                    "name": "Save",
                    "feather": "Save",
                    "hasText": True,
                    "alwaysOn": True,
                    "commands": ["submit"],
                    "style": {"top": "0.46rem", "right": "0.4rem"}
                }],
                options={"showLineNumbers": True, "wrap": True}
            )
            
            if response_dict['type'] == "submit" and len(response_dict['text']) > 0:
                st.session_state['final_md'] = response_dict['text']
                if st.session_state.get('current_doc_id'):
                     db.update_document_content(st.session_state['current_doc_id'], st.session_state['final_md'])
                     st.success("Document updated in Library!")
            
        # Download Button
        st.download_button(
            label="DOWNLOAD .TXT",
            data=st.session_state['final_md'],
            file_name=f"{st.session_state['filename']}_processed.txt",
            mime="text/plain"
        )
        
        st.markdown("---")
        if st.button("🔄 START NEW DOCUMENT"):
            # Reset Session State
            st.session_state['final_md'] = None
            st.session_state['raw_md'] = None
            st.session_state['filename'] = "document"
            st.session_state['current_doc_id'] = None
            # Reset Uploader
            st.session_state['uploader_key'] += 1
            st.rerun()

    elif not uploaded_files:
        # Instructions when empty
        st.markdown("---")
        st.markdown("""
        **SYSTEM CAPABILITIES:**
        1. **INGESTION**: PDF, JPG, PNG, HEIC
        2. **ANALYSIS**: GEMINI VISION AI
        3. **STRUCTURE**: MARKDOWN NORMALIZATION
        4. **OUTPUT**: CLEAN TEXT
        """)

# --- TAB 2: LIBRARY ---
with tab_library:
    st.markdown("### SAVED DOCUMENTS")
    
    # Dialog for editing
    @st.dialog("📝 Edit Document Content", width="large")
    def edit_document_dialog(doc_id, filename, current_content):
        st.markdown(f"**Editing:** `{filename}`")
        
        # Initialize session state for this editor if not present
        editor_key = f"editor_content_{doc_id}"
        if editor_key not in st.session_state:
            st.session_state[editor_key] = current_content
            
        # View Toggle
        view_mode = st.radio("View Mode", ["Edit Source Code", "Preview Document"], horizontal=True, key=f"view_mode_{doc_id}")
        
        if view_mode == "Preview Document":
            clean_html = render_markdown_preview(st.session_state[editor_key])
            st.markdown(f'<div class="preview-box">{clean_html}</div>', unsafe_allow_html=True)
        else:
            new_content = st.text_area("Markdown Content", value=st.session_state[editor_key], height=600, key=f"text_area_{doc_id}")
            # Update session state when text area changes
            if new_content != st.session_state[editor_key]:
                st.session_state[editor_key] = new_content
        
        if st.button("💾 SAVE CHANGES", key=f"save_btn_{doc_id}"):
            db.update_document_content(doc_id, st.session_state[editor_key])
            st.success("Content updated successfully!")
            # Clean up session state
            del st.session_state[editor_key]
            st.rerun()

    # Refresh button (Streamlit re-runs on interaction, so this acts as a refresh)
    if st.button("REFRESH LIBRARY"):
        st.rerun()
        
    docs = db.get_all_documents()
    
    if not docs:
        st.markdown('<div class="styled-info-box">No documents saved in history.</div>', unsafe_allow_html=True)
    else:
        # Header
        cols = st.columns([1, 3, 2, 3])
        cols[0].markdown("**ID**")
        cols[1].markdown("**DATE**")
        cols[2].markdown("**FILENAME**")
        cols[3].markdown("**ACTIONS**")
        st.markdown("---")
        
        for doc in docs:
            cols = st.columns([1, 3, 2, 3])
            cols[0].text(doc['id'])
            cols[1].text(doc['processed_date'])
            cols[2].text(doc['filename'])
            
            with cols[3]:
                c1, c2, c3, c4, c5 = st.columns(5)
                if c1.button("📂", key=f"load_{doc['id']}", help="Load Document"):
                    full_doc = db.get_document(doc['id'])
                    if full_doc:
                        st.session_state['final_md'] = full_doc['markdown_content']
                        st.session_state['filename'] = full_doc['filename']
                        st.session_state['current_doc_id'] = doc['id']
                        st.markdown(f'<div class="styled-info-box">Loaded: {doc["filename"]}</div>', unsafe_allow_html=True)
                
                c2.download_button(
                    label="⬇️",
                    data=db.get_document(doc['id'])['markdown_content'],
                    file_name=f"{doc['filename']}.txt",
                    key=f"dl_{doc['id']}",
                    help="Download Text File"
                )
                
                # In-place Content Editing (Dialog)
                if c3.button("📝", key=f"edit_btn_{doc['id']}", help="Edit Content"):
                    full_doc_edit = db.get_document(doc['id'])
                    if full_doc_edit:
                        edit_document_dialog(doc['id'], doc['filename'], full_doc_edit['markdown_content'])

                # Edit Name Feature
                with c4.popover("✏️", help="Rename Document"):
                    new_name = st.text_input("New Filename", value=doc['filename'], key=f"edit_{doc['id']}")
                    if st.button("SAVE", key=f"save_{doc['id']}"):
                        db.update_document_filename(doc['id'], new_name)
                        st.success("Updated!")
                        st.rerun()
                
                if c5.button("🗑️", key=f"del_{doc['id']}", help="Delete Document"):
                    db.delete_document(doc['id'])
                    st.rerun()

# --- TAB 3: CHUNKING STUDIO ---
with tab_chunking:
    st.markdown("### RAG CHUNKING STUDIO")
    
    # Input Selection
    input_method = st.radio("Input Source", ["Use Current/Loaded Document", "Upload External Markdown File"])
    
    target_text = ""
    source_name = ""
    
    if input_method == "Use Current/Loaded Document":
        if st.session_state['final_md']:
            target_text = st.session_state['final_md']
            source_name = st.session_state['filename']
            st.markdown(f'<div class="styled-info-box">Loaded: {source_name} ({len(target_text)} chars)</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="styled-info-box">No document loaded in session. Go to Library or Main tab.</div>', unsafe_allow_html=True)
    else:
        uploaded_md = st.file_uploader("Upload Markdown", type=['md', 'txt'])
        if uploaded_md:
            target_text = uploaded_md.getvalue().decode("utf-8")
            source_name = os.path.splitext(uploaded_md.name)[0]
            st.markdown(f'<div class="styled-info-box">Uploaded: {source_name} ({len(target_text)} chars)</div>', unsafe_allow_html=True)
            
    st.markdown("---")
    
    # Metadata Input
    st.markdown("#### METADATA CONFIGURATION")
    custom_source_id = st.text_input("Standard ID / Source Name", value=source_name)
    
    if st.button("GENERATE CHUNKS", disabled=not target_text):
        try:
            # Instantiated lazily: the tokenizer is only loaded when chunking is requested.
            chunks = JinaLateChunker().process_document(target_text, custom_source_id)
            
            st.markdown(f"**GENERATED {len(chunks)} CHUNKS**")
            
            # Preview
            st.markdown("#### PREVIEW (First 3 Chunks)")
            st.json(chunks[:3])
            
            # --- EMBEDDING ANALYSIS ---
            st.markdown("---")
            st.markdown("#### EMBEDDING SPACE COHERENCE")
            
            with st.spinner("Analyzing Latent Space..."):
                analyzer = EmbeddingCoherenceAnalyzer(chunks)
                metrics = analyzer.analyze_structure()
                fig = analyzer.visualize()
                
                # Metrics Display
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Local Coherence", f"{metrics['local_coherence_avg']:.3f}", delta_color="inverse")
                m2.metric("Smoothing Ratio", f"{metrics['smoothing_ratio']:.3f}", delta_color="inverse" if metrics['smoothing_ratio'] < 0.85 else "off")
                m3.metric("Global Homogeneity", f"{metrics['global_homogeneity_avg']:.3f}")
                m4.metric("Anisotropy (PCA)", f"{metrics['pca_explained_variance_top3']:.3f}")
                
                # Interpretation Alerts
                if metrics['local_coherence_avg'] > 0.90:
                    st.warning("⚠️ **High Local Coherence:** Potential oversmoothing detected. Chunks are very similar to neighbors.")
                if metrics['smoothing_ratio'] > 0.85:
                    st.error("🚨 **Critical Smoothing:** Local and global context are blending. Distinctiveness is lost.")
                
                # Visualization
                if fig:
                    st.pyplot(fig)
            
            st.markdown("---")
            
            # Download
            json_output = json.dumps(chunks, indent=2, ensure_ascii=False)
            st.download_button(
                label="DOWNLOAD JSON DATASET",
                data=json_output,
                file_name=f"{custom_source_id}_chunks.json",
                mime="application/json"
            )
            
        except Exception as e:
            st.error(f"Chunking Error: {e}")
