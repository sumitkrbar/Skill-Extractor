import json
import re
import torch
from typing import Dict, Any
from transformers import pipeline
from config import HF_MODEL_ID, LLM_TEMPERATURE

print(f"Loading HuggingFace model '{HF_MODEL_ID}' for Stage 2 Extraction. This may take a moment...")
try:
    llm_pipeline = pipeline(
        "text-generation",
        model=HF_MODEL_ID,
        device_map="auto",
        torch_dtype="auto"
    )
    print("Model loaded successfully.")
except Exception as e:
    print(f"Failed to load HuggingFace pipeline: {e}")
    llm_pipeline = None

def extract_explicit_entities(jd_text: str) -> Dict[str, Any]:
    """
    Stage 2: Strict LLM Extraction
    Forces Qwen to output only explicit skills and role data via HuggingFace transformers locally.
    """
    if llm_pipeline is None:
        print("Model is not loaded. Cannot perform extraction.")
        return {"skills_explicit": [], "role": "", "experience": {"text": ""}}
        
    prompt = f"""You are a strict information extraction system.

Your task is to extract ONLY explicitly mentioned information from a Job Description (JD).
Do NOT infer, assume, or add any information that is not clearly present in the text.

---

### EXTRACTION RULES

1. Extract ONLY information that appears explicitly in the text.
2. DO NOT extract long sentences or descriptive phrases. Extract ONLY the core skill entity (e.g., "JavaScript", "SQL", "APIs").
3. DO NOT add generic skills (e.g., teamwork, leadership) unless explicitly written.
4. Keep skill names concise and normalized.
5. DO NOT expand abbreviations.
6. If unsure, DO NOT include the item.

---

### SKILL EXTRACTION RULES

- Extract ONLY concise, core technical skill names (e.g., "Python", "React", "Docker").
- DO NOT extract full sentences, phrases, or context surrounding the skill.
- Ignore soft skills unless explicitly requested.
- Avoid duplicates.

Examples:
- "Basic hands-on experience with SQL (queries, joins)" → ["SQL"]
- "Understanding of REST APIs" → ["REST APIs"]
- "Strong problem-solving skills" → IGNORE

---

### ROLE EXTRACTION RULES

- Extract the exact job title as written.
- Prefer titles near the top of the JD.
- Do NOT modify or generalize.

---

### EXPERIENCE EXTRACTION RULES

- Extract the FULL experience phrase exactly as written.
- Include ranges, plus signs, and wording.

Examples:
- "3-5 years of experience"
- "Minimum 4 years experience"
- "5+ years"

If multiple are present, return the most relevant requirement (usually under requirements/qualifications).

---

### OUTPUT FORMAT (STRICT JSON)

Return ONLY valid JSON. No explanation.

{{
  "skills_explicit": [],
  "role": "",
  "experience": {{
    "text": ""
  }}
}}
"""
    
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"### JOB DESCRIPTION\n\n{jd_text}"}
    ]
    
    try:
        # Generate the response
        outputs = llm_pipeline(
            messages,
            max_new_tokens=512,
            do_sample=False if LLM_TEMPERATURE == 0.0 else True,
            temperature=None if LLM_TEMPERATURE == 0.0 else LLM_TEMPERATURE,
        )
        
        # HuggingFace pipeline returns the fully formatted conversation, we just want the newly generated text
        if isinstance(outputs[0]["generated_text"], list):
            # Pipeline returns list of dicts with roles if return_full_text=False or dicts out
            generated_text = outputs[0]["generated_text"][-1]["content"]
        else:
            generated_text = outputs[0]["generated_text"]
            
        # Optional: regex to isolate the JSON if there's conversational wrap
        json_match = re.search(r'\{.*\}', generated_text, re.DOTALL)
        if json_match:
            generated_text = json_match.group(0)
            
        output_data = json.loads(generated_text)
        
        # Structure fallback
        if "skills_explicit" not in output_data: output_data["skills_explicit"] = []
        if "role" not in output_data: output_data["role"] = ""
        if "experience" not in output_data: output_data["experience"] = {"text": ""}
        
        return output_data
    except Exception as e:
        print(f"HuggingFace Extraction Error: {e}")
        return {
            "skills_explicit": [],
            "role": "",
            "experience": {"text": ""}
        }
