import re
import pdfplumber
import fitz  # PyMuPDF – used to render pages as images for OCR
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import OCR_PAGE_CHAR_THRESHOLD, OCR_MIN_ALPHA_RATIO, OCR_LANGUAGES

# ── Lazy-loaded OCR reader (only initialised when actually needed) ────────────
_ocr_reader = None

def _get_ocr_reader():
    """Lazy-init easyocr.Reader so we never pay the cost on clean digital PDFs."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=False)
        print("EasyOCR reader initialised (first use).")
    return _ocr_reader


# ── Text quality scoring ─────────────────────────────────────────────────────

def _quality_score(text: str) -> float:
    """
    Score a page's extracted text on [0, 1].
    Higher = more likely to be good, readable content.
    Components:
      • word count        more real words is better
      • alpha ratio       high ratio means clean text, low means garbled/symbols
      • whitespace sanity proper spacing between words
    """
    if not text or not text.strip():
        return 0.0

    stripped = text.strip()
    total_chars = len(stripped)

    # --- alpha ratio (letters + digits vs everything) ---
    alpha_chars = sum(1 for c in stripped if c.isalnum())
    alpha_ratio = alpha_chars / total_chars if total_chars else 0.0

    # --- word count (normalised; 200+ words ≈ full score) ---
    words = stripped.split()
    word_score = min(len(words) / 200.0, 1.0)

    # --- whitespace sanity: ratio of spaces to total chars (ideal ~0.15-0.20) ---
    space_count = stripped.count(' ')
    space_ratio = space_count / total_chars if total_chars else 0.0
    # Penalise if no spaces (wall of text) or too many (garbled)
    if space_ratio < 0.05:
        space_score = 0.3
    elif space_ratio > 0.40:
        space_score = 0.4
    else:
        space_score = 1.0

    # Weighted combination
    return (0.40 * word_score) + (0.40 * alpha_ratio) + (0.20 * space_score)


# ── Per-page extraction helpers ──────────────────────────────────────────────

def _ocr_page_image(page_pixmap_bytes: bytes) -> str:
    """Run easyocr on a rendered page image (PNG bytes)."""
    reader = _get_ocr_reader()
    results = reader.readtext(page_pixmap_bytes, detail=0, paragraph=True)
    return "\n".join(results)


def _extract_single_page_pdfplumber(page) -> str:
    """Extract text from a single pdfplumber page."""
    try:
        text = page.extract_text(layout=True)
        return text if text else ""
    except Exception:
        return ""


# ── Main PDF extraction with smart OCR ───────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Smart extraction pipeline:
      1. Extract all pages with pdfplumber (fast, high quality for digital PDFs).
      2. Identify 'weak' pages (< OCR_PAGE_CHAR_THRESHOLD chars).
      3. OCR only those weak pages in parallel via easyocr.
      4. For each weak page, keep whichever result scores higher.
    """

    # ── Step 1: pdfplumber pass ──────────────────────────────────────────────
    plumber_pages: list[str] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                plumber_pages.append(_extract_single_page_pdfplumber(page))
    except Exception as e:
        print(f"[Stage 0] pdfplumber failed entirely for {pdf_path.name}: {e}")

    # If pdfplumber returned nothing at all, get page count from PyMuPDF
    if not plumber_pages:
        doc = fitz.open(pdf_path)
        plumber_pages = [""] * len(doc)
        doc.close()

    # ── Step 2: find weak pages ──────────────────────────────────────────────
    weak_indices = [
        i for i, txt in enumerate(plumber_pages)
        if len(txt.strip()) < OCR_PAGE_CHAR_THRESHOLD
    ]

    # ── Step 3: OCR weak pages in parallel ───────────────────────────────────
    final_pages = list(plumber_pages)  # start from pdfplumber results

    if weak_indices:
        print(
            f"[Stage 0] {len(weak_indices)}/{len(plumber_pages)} page(s) "
            f"below {OCR_PAGE_CHAR_THRESHOLD}-char threshold → running OCR on those."
        )

        # Render weak pages to PNG via PyMuPDF
        doc = fitz.open(pdf_path)
        page_images: dict[int, bytes] = {}
        for idx in weak_indices:
            pix = doc[idx].get_pixmap(dpi=300)
            page_images[idx] = pix.tobytes("png")
        doc.close()

        # OCR in parallel threads (easyocr is CPU-bound but releases GIL in C code)
        def _ocr_task(idx: int) -> tuple[int, str]:
            return idx, _ocr_page_image(page_images[idx])

        with ThreadPoolExecutor(max_workers=min(4, len(weak_indices))) as pool:
            futures = {pool.submit(_ocr_task, idx): idx for idx in weak_indices}
            for future in as_completed(futures):
                idx, ocr_text = future.result()

                plumber_score = _quality_score(plumber_pages[idx])
                ocr_score     = _quality_score(ocr_text)

                # Check OCR alpha ratio meets minimum threshold
                ocr_alpha = (
                    sum(1 for c in ocr_text if c.isalnum()) / max(len(ocr_text), 1)
                    if ocr_text else 0.0
                )

                if ocr_score > plumber_score and ocr_alpha >= OCR_MIN_ALPHA_RATIO:
                    final_pages[idx] = ocr_text
                    print(f"  Page {idx + 1}: OCR wins "
                          f"(score {ocr_score:.2f} vs {plumber_score:.2f})")
                else:
                    print(f"  Page {idx + 1}: pdfplumber kept "
                          f"(score {plumber_score:.2f} vs OCR {ocr_score:.2f})")
    else:
        print(f"[Stage 0] All {len(plumber_pages)} page(s) extracted cleanly — no OCR needed.")

    return "\n".join(final_pages)


# ── Text cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not text:
        return ""
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


# ── Section segmentation ────────────────────────────────────────────────────

def segment_into_sections(text: str, skip_sections: set) -> dict:
    """
    Basic section segmenter based on common JD headers.
    Returns dict: { "section_name": "text chunk..." }
    """
    headers = [
        "responsibilities", "requirements", "qualifications",
        "skills", "about us", "benefits", "what you will do",
        "what you'll do", "who you are", "nice to have", "preferred"
    ]

    sections = {}
    current_section = "unknown"
    current_content = []

    lines = text.split('\n')
    for line in lines:
        cleaned_line = line.strip()
        if not cleaned_line:
            continue

        lower_line = cleaned_line.lower()
        is_header = False

        for h in headers:
            if lower_line.startswith(h) and len(cleaned_line) < len(h) + 10:
                if current_content:
                    if current_section not in sections:
                        sections[current_section] = []
                    sections[current_section].append("\n".join(current_content))

                current_section = h
                current_content = []
                is_header = True
                break

        if not is_header:
            current_content.append(cleaned_line)

    # Add final section
    if current_content:
        if current_section not in sections:
            sections[current_section] = []
        sections[current_section].append("\n".join(current_content))

    # Join lists into strings and filter out skipped sections
    final_sections = {}
    for sec, contents in sections.items():
        if sec.lower() in skip_sections:
            continue
        final_sections[sec] = "\n".join(contents)

    return final_sections


# ── Public entrypoint ────────────────────────────────────────────────────────

def preprocess_jd(file_path: Path, skip_sections: set) -> dict:
    """Main entrypoint for Stage 0."""
    if file_path.suffix.lower() == '.pdf':
        raw_text = extract_text_from_pdf(file_path)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

    raw_text = clean_text(raw_text)
    sectioned_data = segment_into_sections(raw_text, skip_sections)

    if not sectioned_data:
        sectioned_data = {"unknown": raw_text}

    return sectioned_data
