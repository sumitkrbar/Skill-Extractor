import re
import string
from typing import List, Dict, Any, Optional
from rapidfuzz import fuzz

# ── Load spaCy for POS filtering ─────────────────────────────────────────────
import spacy
from config import SPACY_MODEL
try:
    _nlp = spacy.load(SPACY_MODEL)
except OSError:
    print(f"spaCy model '{SPACY_MODEL}' not found, downloading...")
    spacy.cli.download(SPACY_MODEL)  # type: ignore[attr-defined]
    _nlp = spacy.load(SPACY_MODEL)

# ── Load SkillNER BERT for missed-skill recovery ────────────────────────────
try:
    from transformers import pipeline as hf_pipeline
    from config import SKILLNER_MODEL, SKILLNER_MIN_SCORE, SKILLNER_ENTITY_TYPES
    skillner_ner = hf_pipeline(
        "ner",
        model=SKILLNER_MODEL,
        aggregation_strategy="first",   # tighter span boundaries vs "simple"
    )
    print(f"SkillNER model loaded: {SKILLNER_MODEL}")
except BaseException as e:
    print(f"Failed to load SkillNER: {e}")
    skillner_ner = None
    SKILLNER_MIN_SCORE = 0.80
    SKILLNER_ENTITY_TYPES = {"HSKILL"}

from config import CONFIDENCE

# ── Blocklist of JD action verbs & generic words that NER models misclassify ─
_ACTION_VERB_BLOCKLIST = {
    # common JD verbs
    "identify", "work", "manage", "ensure", "maintain", "create", "conduct",
    "support", "monitor", "track", "prepare", "follow", "serve", "act",
    "call", "log", "check", "stay", "understand", "pitch", "build",
    "develop", "lead", "drive", "deliver", "achieve", "coordinate",
    "collaborate", "contribute", "participate", "assist", "facilitate",
    "implement", "execute", "oversee", "evaluate", "assess", "review",
    "provide", "handle", "resolve", "perform", "design", "plan",
    # gerunds / present participles
    "calling", "ensuring", "maintaining", "managing", "identifying",
    "designing", "understanding", "tracking", "monitoring", "creating",
    "supporting", "preparing", "following", "conducting", "working",
    "leading", "building", "developing", "driving", "delivering",
    # adverbs
    "proactively", "independently", "consistently", "effectively",
    "efficiently", "actively", "successfully", "accurately",
    # generic nouns that are never standalone skills
    "time", "part", "tasks", "issues", "skills", "work", "ability",
    "experience", "knowledge", "role", "team", "business", "company",
    "candidate", "position", "opportunity", "organization",
}

# POS tags that should be rejected for single-word entities
_REJECT_POS = {"VERB", "AUX", "ADV", "DET", "PRON", "CONJ", "CCONJ",
               "SCONJ", "ADP", "PART", "INTJ", "PUNCT", "SPACE", "X"}


# ═══════════════════════════════════════════════════════════════════════════════
#  Filters
# ═══════════════════════════════════════════════════════════════════════════════

def _is_pos_valid(token_text: str) -> bool:
    """Reject single-word entities that are verbs, adverbs, etc."""
    doc = _nlp(token_text)
    # Only apply strict POS filtering on single-word entities
    if len(doc) == 1:
        return doc[0].pos_ not in _REJECT_POS
    # For multi-word: reject if ALL tokens are in reject-set
    if all(t.pos_ in _REJECT_POS for t in doc):
        return False
    return True


def is_valid_skill_token(token: str, ner_score: float = 1.0) -> bool:
    """
    Multi-layer filter for NER-extracted skill tokens.
    Returns True only if the token looks like a legitimate skill.
    """
    if not token:
        return False

    cleaned = token.strip()

    # ── Layer 1: basic surface checks ──────────────────────────────────────
    if cleaned.startswith("##") or cleaned[0] in string.punctuation:
        return False
    if len(cleaned) <= 2 or cleaned.isdigit():
        return False
    # too much punctuation
    if sum(1 for c in cleaned if c in string.punctuation) > len(cleaned) / 2:
        return False

    words = cleaned.split()
    if len(words) > 5 or len(cleaned) > 50:
        return False

    # ── Layer 2: stopword-start check ──────────────────────────────────────
    bad_starts = {"with", "and", "or", "to", "for", "in", "a", "an", "the",
                  "of", "on", "at", "by", "as", "is", "are", "was", "were",
                  "be", "been", "being", "all", "up", "out"}
    if words[0].lower() in bad_starts:
        return False

    # ── Layer 3: blocklist ─────────────────────────────────────────────────
    if cleaned.lower() in _ACTION_VERB_BLOCKLIST:
        return False

    # ── Layer 4: NER confidence threshold ──────────────────────────────────
    if ner_score < SKILLNER_MIN_SCORE:
        return False

    # ── Layer 5: spaCy POS-tag validation ──────────────────────────────────
    if not _is_pos_valid(cleaned):
        return False

    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  Experience parsing (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def parse_experience(experience_text: str) -> Dict[str, Any]:
    """Parse experience text into min and max years."""
    text = str(experience_text).lower()

    # X-Y years, X to Y years
    match_range = re.search(r'(\d+)\s*[-to]+\s*(\d+)\s*years?', text)
    if match_range:
        return {"min_years": int(match_range.group(1)),
                "max_years": int(match_range.group(2)),
                "source": text}

    # X+ years
    match_plus = re.search(r'(\d+)\+?\s*years?', text)
    if match_plus:
        return {"min_years": int(match_plus.group(1)),
                "max_years": None,
                "source": text}

    return {"min_years": None, "max_years": None, "source": text}


# ═══════════════════════════════════════════════════════════════════════════════
#  LLM skill validation
# ═══════════════════════════════════════════════════════════════════════════════

def validate_skill_presence(skill: str, full_jd_text: str) -> float:
    """Check if skill is present in the text, returns text match score 0-1."""
    if skill.lower() in full_jd_text.lower():
        return 1.0

    # Fuzzy match fallback for slight LLM modifications
    match_score = fuzz.partial_ratio(skill.lower(), full_jd_text.lower())
    return match_score / 100.0


# ═══════════════════════════════════════════════════════════════════════════════
#  SkillNER recovery  (replaces old JobBERT recovery)
# ═══════════════════════════════════════════════════════════════════════════════

def recover_missed_skills(full_jd_text: str) -> List[Dict[str, Any]]:
    """
    Run SkillNER BERT on the text to extract skill entities.
    Returns list of dicts: {word, score, entity_group}.
    """
    if not skillner_ner:
        return []

    try:
        max_chars = 2000
        chunks = [full_jd_text[i:i + max_chars]
                  for i in range(0, len(full_jd_text), max_chars)]

        raw_entities: List[Dict[str, Any]] = []
        for chunk in chunks:
            ner_results = skillner_ner(chunk)
            for res in ner_results:
                word = res.get("word", "").strip()
                score = res.get("score", 0.0)
                entity_group = res.get("entity_group", "")

                # Only keep configured entity types (default: HSKILL only)
                if entity_group not in SKILLNER_ENTITY_TYPES:
                    continue

                if is_valid_skill_token(word, ner_score=score):
                    raw_entities.append({
                        "word": word,
                        "score": score,
                        "entity_group": entity_group,
                    })

        # Deduplicate by lowercase word, keep highest score
        seen: Dict[str, Dict[str, Any]] = {}
        for ent in raw_entities:
            key = ent["word"].lower()
            if key not in seen or seen[key]["score"] < ent["score"]:
                seen[key] = ent

        return list(seen.values())

    except BaseException as e:
        print(f"SkillNER recovery failed: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Stage 3 entry points
# ═══════════════════════════════════════════════════════════════════════════════

def validate_skills(llm_skills: List[str], full_jd_text: str) -> List[Dict[str, Any]]:
    """Stage 3: Validation, Scoring and Missed Skill Recovery."""
    validated = []

    # 1. Validate LLM-extracted skills
    for skill in llm_skills:
        text_score = validate_skill_presence(skill, full_jd_text)
        conf = CONFIDENCE["llm"] * text_score
        validated.append({
            "skill": skill,
            "source": "llm",
            "confidence": round(conf, 2),
            "text_match_score": round(text_score, 2),
        })

    # 2. Recover missed skills via SkillNER BERT
    llm_skills_lower = [s.lower() for s in llm_skills]
    skillner_entities = recover_missed_skills(full_jd_text)

    for entity in skillner_entities:
        word = entity["word"]
        # Check if already found by LLM (fuzzy 85% threshold)
        already_found = any(
            fuzz.ratio(word.lower(), ls) > 85 for ls in llm_skills_lower
        )
        if not already_found:
            validated.append({
                "skill": word,
                "source": "skillner",
                "confidence": CONFIDENCE["skillner"],
                "text_match_score": 1.0,  # extracted directly from text
            })

    return validated


def run_stage3(llm_data: Dict[str, Any], full_jd_text: str) -> Dict[str, Any]:
    """Main function to run Stage 3 validation."""
    validated_skills = validate_skills(
        llm_data.get("skills_explicit", []), full_jd_text
    )
    parsed_exp = parse_experience(
        llm_data.get("experience", {}).get("text", "")
    )

    return {
        "role": llm_data.get("role", ""),
        "experience": parsed_exp,
        "validated_skills": validated_skills,
    }
