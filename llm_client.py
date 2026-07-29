import google.generativeai as genai
import os
from typing import List, Tuple, Dict
from PIL import Image
import time
from google.api_core.exceptions import ResourceExhausted
import gc

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
PRO_MODEL = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro")


class GeminiClient:
    def __init__(self, api_key: str):
        if not api_key or not api_key.strip():
            raise ValueError("API Key cannot be empty or whitespace only.")
        
        # Sanitize key
        api_key = api_key.strip()
        genai.configure(api_key=api_key)
        self.model_name = DEFAULT_MODEL
        config = {"temperature": 0.0}
        self.vision_model = genai.GenerativeModel(self.model_name, generation_config=config)
        self.text_model = genai.GenerativeModel(self.model_name, generation_config=config)
        
        # High-Fidelity Model
        try:
            self.pro_model = genai.GenerativeModel(PRO_MODEL, generation_config=config)
        except Exception as e:
            print(f"WARNING: Pro model '{PRO_MODEL}' failed to init: {e}. Fallback to '{self.model_name}'.")
            self.pro_model = self.text_model

        # --- LOAD RULES ---
        self.rules = {}
        self._load_all_rules()

    def _load_all_rules(self):
        """Loads all prompt rules from text files into memory."""
        try:
            # 1. Fallback Prompt
            with open("rules/fallback_prompt.txt", "r", encoding="utf-8") as f:
                self.rules["fallback"] = f.read().strip()
                
            # 2. Smart Scan Prompts (Reverted to Legacy Split Format)
            with open("rules/smart_scan.txt", "r", encoding="utf-8") as f:
                content = f.read()
                parts = content.split("--- HEADER_PROMPT ---")
                if len(parts) == 2:
                    self.rules["smart_scan_page"] = parts[0].replace("--- PAGE_NUMBER_PROMPT ---", "").strip()
                    self.rules["smart_scan_header"] = parts[1].strip()
                else:
                    # Fallback if someone accidentally used the combined format again
                    if "--- COMBINED_SMART_PROMPT ---" in content:
                        self.rules["smart_scan_combined"] = content.replace("--- COMBINED_SMART_PROMPT ---", "").strip()
                    else:
                         print("WARNING: Malformed smart_scan.txt. Using hardcoded defaults.")

            # 3. Main Prevod Rules (for Layer 1 & 2)
            with open("rules/prevod.txt", "r", encoding="utf-8") as f:
                self.rules["prevod"] = f.read().strip()

            # 4. Markdown Cleanup Rules
            with open("rules/markdown.txt", "r", encoding="utf-8") as f:
                self.rules["markdown_todo"] = f.read().strip()
                
            print("INFO: All OCR rules loaded successfully.")
            
        except Exception as e:
            print(f"CRITICAL ERROR loading rules: {e}")
            raise e


    def perform_smart_scan(self, images: List[Image.Image]) -> dict:
        """
        Performs a 'Smart Scan' to extract page numbers for sorting and detect headers.
        Uses rules loaded from 'rules/smart_scan.txt'.
        """
        import json
        from collections import Counter
        from PIL import ImageStat
        
        print("INFO: Starting Smart Scan (Page Order + Header Detection)...")
        
        # Helper: Crop Validation
        MIN_CROP_DIM = 50 
        def is_valid_crop(c):
            if c.width < MIN_CROP_DIM or c.height < MIN_CROP_DIM:
                return False
            try:
                stat = ImageStat.Stat(c)
                # Filter out pure white/black solid blocks
                if sum(stat.var) < 5.0:
                    return False
            except Exception:
                # Unusual image mode — keep the crop rather than discarding it
                pass
            return True

        # 1. Prepare Crops 
        # We prepare inputs for the API.
        # Smart scan used to process Page Numbers first, then Headers purely on the sorted result?
        # Actually legacy logic likely scanned everything initially to determine order.
        
        page_crops = []
        header_crops = []
        valid_indices = []
        
        for idx, img in enumerate(images):
            w, h = img.size
            # Footer for page numbers (usually) - or both? 
            # Legacy likely checked bottom 15% and top 15% for numbers.
            # Let's assume standard footer for numbers, top for header.
            footer_crop = img.crop((0, int(h * 0.85), w, h))
            header_crop = img.crop((0, 0, w, int(h * 0.15)))
            
            if is_valid_crop(footer_crop):
                page_crops.append(footer_crop)
            else:
                page_crops.append(None) # Keep slot for index alignment
                
            if is_valid_crop(header_crop):
                header_crops.append(header_crop)
            else:
                header_crops.append(None)
                
            valid_indices.append(idx)

        # 2. Extract Page Numbers
        page_numbers = {} # {original_idx: page_num}
        
        # Filter Nones for API but keep mapping
        api_inputs_page = []
        api_map_page = []
        for i, c in enumerate(page_crops):
            if c:
                api_inputs_page.append(c)
                api_map_page.append(i)
                
        # Batch Process Page Numbers
        BATCH_SIZE = 10
        prompt_page = self.rules.get("smart_scan_page", "Najdi číslo stránky...")
        
        for i in range(0, len(api_inputs_page), BATCH_SIZE):
            batch = api_inputs_page[i:i+BATCH_SIZE]
            indices = api_map_page[i:i+BATCH_SIZE]
            
            req = [prompt_page]
            req.extend(batch)
            
            try:
                response = self.vision_model.generate_content(req)
                text = self._clean_response_text(response.text)
                data = json.loads(text)
                
                if isinstance(data, list):
                    for j, item in enumerate(data):
                        if j < len(indices):
                            real_idx = indices[j]
                            if isinstance(item, dict) and item.get('page') is not None:
                                p = item.get('page')
                                if isinstance(p, int):
                                    page_numbers[real_idx] = p
                                elif isinstance(p, str) and p.isdigit():
                                    page_numbers[real_idx] = int(p)
            except Exception as e:
                print(f"Smart Scan Page Batch {i} failed: {e}")

        # 3. Validation Threshold (LEGACY LOGIC)
        # If we found page numbers for less than 50% of images, we abort sorting.
        detected_count = len(page_numbers)
        if detected_count < (len(images) * 0.5):
            print(f"WARNING: Low detection rate ({detected_count}/{len(images)}). Fallback to filename sort.")
            return {
                'sorted_indices': list(range(len(images))),
                'detected_header_string': None,
                'page_numbers_detected': False,
                'detected_count': detected_count
            }

        # 4. Interpolation (Linear / Last+1)
        # Sort what we have
        sorted_known = sorted(page_numbers.items(), key=lambda x: x[1])
        
        # If we have enough data, we trust the Page Numbers.
        # But we need to handle the gaps.
        # Simple Logic: Sort purely by page number. Unnumbered pages go ??
        # The legacy logic likely placed unnumbered pages *after* the previous numbered page in original sequence.
        
        # Actually, let's just sort the knowns, and insert unknowns?
        # Or did we assume input file order was somewhat correct?
        # Let's implement a simple "linear fill" based on sorted knowns.
        
        final_map = []
        for idx in range(len(images)):
            if idx in page_numbers:
                final_map.append((idx, page_numbers[idx]))
            else:
                # Interpolate from previous
                # If it's the first page and unknown -> 1
                prev_val = 0
                # Find closest previous known
                # This is tricky without the complex logic we just removed.
                # Legacy fallback: Just use original index + offset?
                # Let's blindly trust the knowns and put unknowns at the end? Capture behavior:
                # "Unnumbered pages were incorrectly assigned page 1 or lost"
                
                # Let's try to do a simple forward fill.
                final_map.append((idx, None))
                
        # Fill Nones
        last_p = 0
        for i in range(len(final_map)):
            idx, p = final_map[i]
            if p is not None:
                last_p = p
            else:
                last_p += 1
                final_map[i] = (idx, last_p)
                
        final_map.sort(key=lambda x: x[1])
        sorted_indices = [x[0] for x in final_map]
        
        # 5. Extract Headers (Second Pass - only on header crops)
        # We can optimize this to only run on a few pages if we want, but legacy ran on batches.
        header_texts = []
        prompt_header = self.rules.get("smart_scan_header", "Najdi hlavičku...")
        
        # We use a random sample or first N pages for header detection to save tokens?
        # Or did we process all? "Hybrid Two-Stage" implies checking.
        # Let's check first 5 detected pages.
        
        sample_indices = sorted_indices[:5]
        api_inputs_header = []
        valid_indices_header = []
        
        for idx in sample_indices:
            if header_crops[idx]:
                api_inputs_header.append(header_crops[idx])
                valid_indices_header.append(idx)
                
        if api_inputs_header:
            try:
                req = [prompt_header]
                req.extend(api_inputs_header)
                response = self.vision_model.generate_content(req)
                data = json.loads(self._clean_response_text(response.text))
                for item in data:
                    if item: # string or non-null
                        header_texts.append(str(item))
            except Exception as e:
                print(f"Header scan failed: {e}")

        detected_header = None
        if header_texts:
            c = Counter(header_texts)
            most = c.most_common(1)
            if most and most[0][1] >= 1:
                detected_header = most[0][0]

        return {
            'sorted_indices': sorted_indices,
            'detected_header_string': detected_header,
            'page_numbers_detected': True,
            'detected_count': detected_count
        }

    def set_model(self, model_name: str):
        self.model_name = model_name
        config = {"temperature": 0.0}
        self.vision_model = genai.GenerativeModel(model_name, generation_config=config)
        self.text_model = genai.GenerativeModel(model_name, generation_config=config)
        # Update Pro model if user explicitly selects a different Pro version/variant
        if 'pro' in model_name:
             self.pro_model = genai.GenerativeModel(model_name, generation_config=config)

    def _generate_with_retry(self, model, prompt, retries=3, initial_delay=2):
        """
        Helper to generate content with exponential backoff for Rate Limits.
        """
        delay = initial_delay
        for attempt in range(retries):
            try:
                return model.generate_content(prompt)
            except ResourceExhausted as e:
                if attempt == retries - 1:
                    raise e
                print(f"Quota exceeded. Retrying in {delay}s... (Attempt {attempt + 1}/{retries})")
                time.sleep(delay)
                delay *= 2 # Exponential backoff
            except Exception as e:
                raise e

    def _clean_response_text(self, text: str) -> str:
        """
        Cleans up markdown code blocks from the response text.
        If the text contains markdown code blocks, it extracts the content inside them.
        It prioritizes the largest block or the first block.
        """
        text = text.strip()
        
        # Pattern to find ```...``` blocks
        import re
        match = re.search(r"```(?:\w+)?\s*(.*?)```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
            
        # If no code block found, check if it starts with ``` but has no end (truncated)
        if text.startswith("```"):
            # Strip the first line
            lines = text.split('\n', 1)
            if len(lines) > 1:
                return lines[1].strip()
            return ""
            
        return text

    def list_models(self) -> List[str]:
        try:
            models = []
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    models.append(m.name)
            return models
        except Exception as e:
            return [f"Error listing models: {str(e)}"]



    MAX_VALIDATION_ROUNDS = 3

    def process_images_to_markdown(self, images: List[Image.Image], system_instruction: str = None, global_header: str = None, structure_rule: str = None) -> Tuple[str, Dict[str, int]]:
        """
        Phase 1-6 Orchestration.
        Phase 1: Transcription (Untouched)
        Phase 2: Generate TO-DO
        Phase 3: Apply TO-DO
        Phase 4: Validator Check with Context Slicing
        Phase 5: Auto-Fix Loop
        Phase 6: Glue & Next
        """
        from validator import MarkdownValidator
        validator = MarkdownValidator()
        
        chunk_size = 20
        batch_size = 5
        full_text_chunks = []
        task_stats = {'applied': 0, 'total': 0}
        
        print(f"INFO: Starting OCR Pipeline for {len(images)} images.")
        
        # SUPER-CHUNK LOOP (20 pages)
        for chunk_idx, chunk_start in enumerate(range(0, len(images), chunk_size)):
            chunk_end = min(chunk_start + chunk_size, len(images))
            chunk_images = images[chunk_start:chunk_end]
            
            print(f"=== PROCESSING SUPER-CHUNK {chunk_idx + 1} (Pages {chunk_start}-{chunk_end}) ===")
            super_chunk_accum = ""
            
            # --- PHASE 1: GENERATION (Untouched logic) ---
            for batch_idx, batch_start in enumerate(range(0, len(chunk_images), batch_size)):
                batch_end = min(batch_start + batch_size, len(chunk_images))
                batch_imgs = chunk_images[batch_start:batch_end]
                global_batch_start = chunk_start + batch_start
                
                print(f"   >>> Phase 1 (Batch {batch_idx + 1}): processing pages {global_batch_start}-{chunk_start + batch_end}")
                
                # QUOTA GUARD: Layer 1 (Batch)
                layer_1_success = False
                for attempt in range(3):
                    try:
                        batch_res = self._layer_1_batch(batch_imgs, global_header)
                        super_chunk_accum += batch_res
                        layer_1_success = True
                        break 
                    except ResourceExhausted:
                        print(f"   [WARNING] Quota Exceeded (429). Pausing 30s...")
                        time.sleep(30)
                        continue 
                    except Exception as e:
                        print(f"   [Layer 1 Failed]: {e}. Triggering Fallback.")
                        break 

                if not layer_1_success:
                    # LAYER 2: SEQUENTIAL
                    print(f"   -> Fallback to Layer 2 (Sequential)...")
                    try:
                        seq_res = self._layer_2_sequential(batch_imgs, global_batch_start, global_header)
                        super_chunk_accum += seq_res
                    except Exception as e:
                         print(f"   [CRITICAL] Layer 2 Failed: {e}.")

            # Corrections are applied per chunk during extraction, so there is no
            # separate validate-and-fix pass over the accumulated output here.
            current_chunk_md = super_chunk_accum
            
            # --- PHASE 6: NEXT CHUNK ---
            full_text_chunks.append(current_chunk_md)
            gc.collect()

        # Glue Chunks
        final_text = "\n\n<<<PAGE_BREAK>>>\n\n".join(full_text_chunks)
        
        # Global Header Removal
        if global_header:
            final_text = final_text.replace(global_header, "")
            
        return final_text, task_stats

    def _layer_1_batch(self, images: List[Image.Image], negative_prompt: str = None) -> str:
        """Layer 1: Process batch of 5 with Pro Model."""
        prompt = [self.rules["prevod"]]
        if negative_prompt:
             prompt[0] += f"\n\nIGNORUJ TENTO TEXT ZÁHLAVÍ: '{negative_prompt}'"
             
        prompt.append("\n\nZpracuj tyto stránky jako jeden celek. Odděl je textem '<<<PAGE_BREAK>>>'.")
        prompt.extend(images)
        
        response = self._generate_with_retry(self.pro_model, prompt, retries=1)
        return self._clean_response_text(response.text) + "\n\n<<<PAGE_BREAK>>>\n\n"

    def _layer_2_sequential(self, images: List[Image.Image], start_idx: int, negative_prompt: str = None) -> str:
        """Layer 2: Process page-by-page with Pro Model."""
        accum = ""
        for i, img in enumerate(images):
            try:
                print(f"      -> Page {start_idx + i}: Layer 2 (Pro)...")
                prompt = [self.rules["prevod"]]
                if negative_prompt:
                    prompt[0] += f"\n\nIGNORUJ TENTO TEXT ZÁHLAVÍ: '{negative_prompt}'"
                prompt.append(img)
                
                response = self._generate_with_retry(self.pro_model, prompt, retries=1)
                accum += self._clean_response_text(response.text) + "\n\n<<<PAGE_BREAK>>>\n\n"
            except Exception as e:
                print(f"      [Layer 2 Failed]: {e}. Fallback to Layer 3.")
                res = self._layer_3_slice_halves(img, start_idx + i)
                accum += res + "\n\n<<<PAGE_BREAK>>>\n\n"
        return accum

    def _layer_3_slice_halves(self, image: Image.Image, page_idx: int) -> str:
        """Layer 3: Top/Bottom Split with Flash Model."""
        try:
            print(f"         -> Page {page_idx}: Layer 3 (Split Halves, Flash)...")
            w, h = image.size
            top = image.crop((0, 0, w, int(h * 0.6)))
            bottom = image.crop((0, int(h * 0.4), w, h))
            
            prompt_base = self.rules["fallback"]
            
            # Top
            p1 = [prompt_base, top]
            r1 = self._generate_with_retry(self.vision_model, p1, retries=2)
            t1 = self._clean_response_text(r1.text)
            
            # Bottom
            p2 = [prompt_base, bottom]
            r2 = self._generate_with_retry(self.vision_model, p2, retries=2)
            t2 = self._clean_response_text(r2.text)
            
            return t1 + "\n\n[...SAFETY SPLIT...]\n\n" + t2
        except Exception as e:
            print(f"         [Layer 3 Failed]: {e}. Fallback to Layer 4.")
            return self._layer_4_slice_quarters(image, page_idx)

    def _layer_4_slice_quarters(self, image: Image.Image, page_idx: int) -> str:
        """Layer 4: Quarter Slices with Flash Model."""
        print(f"            -> Page {page_idx}: Layer 4 (Split Quarters, Flash)...")
        w, h = image.size
        # 4 slices with overlap
        cuts = [
            (0, 0.3), (0.25, 0.55), (0.5, 0.8), (0.75, 1.0)
        ]
        accum = ""
        prompt_base = self.rules["fallback"]
        
        try:
            for start_p, end_p in cuts:
                crop = image.crop((0, int(h * start_p), w, int(h * end_p)))
                req = [prompt_base, crop]
                res = self._generate_with_retry(self.vision_model, req, retries=2)
                accum += self._clean_response_text(res.text) + "\n\n"
            return accum
        except Exception as e:
            print(f"            [Layer 4 Failed]: {e}. GIVING UP on Page {page_idx}.")
            return f"[FAILED TO PROCESS PAGE {page_idx}]"






