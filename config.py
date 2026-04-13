import os
from pathlib import Path

# ── HuggingFace cache → D: drive ──────────────────────────────────────────────
os.environ["HF_HOME"] = r"D:\hf_cache"

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
INPUT_DIR  = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

ESCO_CSV   = DATA_DIR / "skills_en.csv"
BI_JSON    = DATA_DIR / "Competency_BI_List.json"

# ── Stage 0 – Pre-processing ──────────────────────────────────────────────────
SKIP_SECTIONS = {"about", "why join", "benefits", "perks", "culture", "about us"}
OCR_PAGE_CHAR_THRESHOLD = 50      # pages with fewer chars trigger OCR
OCR_MIN_ALPHA_RATIO     = 0.60    # minimum alphanumeric ratio to trust a result
OCR_LANGUAGES           = ["en"]  # easyocr language list

# ── Stage 1 – Chunking ────────────────────────────────────────────────────────
MIN_CHUNK_WORDS = 4

# ── Stage 2 – LLM extraction (Hugging Face) ────────────────────────────────────────
HF_MODEL_ID         = "Qwen/Qwen2.5-7B-Instruct"
LLM_TIMEOUT_SECONDS = 120
LLM_TEMPERATURE     = 0.0

# ── Stage 3 – Validation & SkillNER ──────────────────────────────────────────
SPACY_MODEL = "en_core_web_sm"
SKILLNER_MODEL = "Nucha/Nucha_SkillNER_BERT"
SKILLNER_MIN_SCORE = 0.80            # minimum NER confidence to keep an entity
SKILLNER_ENTITY_TYPES = {"HSKILL"}   # only keep hard skills; add "SSKILL" to include soft

# ── Stage 4 – Normalization ──────────────────────────────────────────────────
FLASHTEXT_CASE_SENSITIVE = False

# ── Stage 5 – Semantic mapping (FAISS) ────────────────────────────────────────
EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
ESCO_MAP_THRESHOLD = 0.82
ESCO_MAP_TOP_K     = 3
BI_MAP_THRESHOLD   = 0.60
BI_MAP_TOP_K       = 1

# ── Confidence values assigned per stage ─────────────────────────────────────
CONFIDENCE = {
    "llm":       0.90,
    "skillner": 0.85,
    "exact":     1.00,
}

# ── Importance weights by JD section ─────────────────────────────────────────
SECTION_WEIGHTS = {
    "requirements":      1.0,
    "qualifications":    1.0,
    "skills":            0.95,
    "responsibilities":  0.8,
    "nice to have":      0.5,
    "preferred":         0.5,
    "unknown":           0.4,
    "about":             0.0,
}
