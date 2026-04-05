import re
from typing import List, Dict, Any
from rapidfuzz import fuzz

try:
    from transformers import pipeline
    from config import JOBBERT_MODEL
    # Load JobBERT for NER Missed Skill Recovery
    jobbert_ner = pipeline("ner", model=JOBBERT_MODEL, aggregation_strategy="simple")
except BaseException as e:
    print(f"Failed to load JobBERT: {e}")
    jobbert_ner = None

from config import CONFIDENCE

def parse_experience(experience_text: str) -> Dict[str, Any]:
    """Parse experience text into min and max years."""
    text = str(experience_text).lower()
    
    # 1st pattern: X-Y years, X to Y years
    match_range = re.search(r'(\d+)\s*[-to]+\s*(\d+)\s*years?', text)
    if match_range:
        return {"min_years": int(match_range.group(1)), "max_years": int(match_range.group(2)), "source": text}
        
    # 2nd pattern: X+ years
    match_plus = re.search(r'(\d+)\+?\s*years?', text)
    if match_plus:
        return {"min_years": int(match_plus.group(1)), "max_years": None, "source": text}
    return {"min_years": None, "max_years": None, "source": text}

import string
def is_valid_skill_token(token: str) -> bool:
    """Filter out noisy JobBERT sub-tokens and long phrases."""
    if not token or token.startswith("##") or token[0] in string.punctuation:
        return False
    if len(token) <= 2 or token.isdigit():
        return False
    if sum(1 for c in token if c in string.punctuation) > len(token) / 2:
        return False
    
    words = token.split()
    if len(words) > 4 or len(token) > 40:
        return False
        
    bad_starts = {"with", "and", "or", "to", "for", "in", "a", "an", "the", "of", "on"}
    if words[0].lower() in bad_starts:
        return False
        
    return True

def validate_skill_presence(skill: str, full_jd_text: str) -> float:
    """Check if skill is present in the text, returns text match score 0-1."""
    if skill.lower() in full_jd_text.lower():
        return 1.0
        
    # Fuzzy match fallback for slight LLM modifications
    match_score = fuzz.partial_ratio(skill.lower(), full_jd_text.lower())
    return match_score / 100.0

def recover_missed_skills(full_jd_text: str) -> List[str]:
    """Run JobBERT on the text to extract entities (skills)."""
    if not jobbert_ner:
        return []
        
    try:
        # JobBERT max length is 512, split text if needed
        max_len = 2000 # char limit roughly
        chunks = [full_jd_text[i:i+max_len] for i in range(0, len(full_jd_text), max_len)]
        
        entities = []
        for chunk in chunks:
            ner_results = jobbert_ner(chunk)
            for res in ner_results:
                word = res.get('word', '').strip()
                if is_valid_skill_token(word):
                    entities.append(word)
        return list(set(entities))
    except BaseException as e:
        print(f"JobBERT recovery failed: {e}")
        return []

def validate_skills(llm_skills: List[str], full_jd_text: str) -> List[Dict[str, Any]]:
    """Stage 3: Validation, Scoring and Missed Skill Recovery."""
    validated = []
    
    # 1. Validate LLM extracted skills
    for skill in llm_skills:
        text_score = validate_skill_presence(skill, full_jd_text)
        
        conf = CONFIDENCE["llm"] * text_score
        validated.append({
            "skill": skill,
            "source": "llm",
            "confidence": round(conf, 2),
            "text_match_score": round(text_score, 2)
        })
        
    # 2. Recover Missed Skills via JobBERT
    llm_skills_lower = [s.lower() for s in llm_skills]
    jobbert_entities = recover_missed_skills(full_jd_text)
    
    for entity in jobbert_entities:
        # Check if already found by LLM (fuzzy check to avoid near duplicates)
        already_found = False
        for l_skill in llm_skills_lower:
            if fuzz.ratio(entity.lower(), l_skill) > 85:
                already_found = True
                break
                
        if not already_found:
            validated.append({
                "skill": entity,
                "source": "jobbert",
                "confidence": CONFIDENCE["jobbert"],
                "text_match_score": 1.0 # JobBERT extracts directly from text
            })
            
    return validated

def run_stage3(llm_data: Dict[str, Any], full_jd_text: str) -> Dict[str, Any]:
    """Main function to run Stage 3 validation."""
    validated_skills = validate_skills(llm_data.get("skills_explicit", []), full_jd_text)
    parsed_exp = parse_experience(llm_data.get("experience", {}).get("text", ""))
    
    return {
        "role": llm_data.get("role", ""),
        "experience": parsed_exp,
        "validated_skills": validated_skills
    }
