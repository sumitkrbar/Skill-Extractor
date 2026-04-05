import pandas as pd
import numpy as np
from typing import List, Dict, Any
from rapidfuzz import process, fuzz

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
except BaseException:
    embedder = None
    faiss = None

from config import ESCO_CSV

class ESCONormalizer:
    def __init__(self):
        self.esco_df = pd.read_csv(ESCO_CSV, on_bad_lines='skip', low_memory=False)
        # Ensure we have a string list of skills
        if 'preferredLabel' in self.esco_df.columns:
            self.skills_list = self.esco_df['preferredLabel'].fillna("").astype(str).tolist()
            self.uris = self.esco_df['conceptUri'].fillna("").astype(str).tolist()
        else:
            # Fallback if the csv format is different
            self.skills_list = []
            self.uris = []
            
        self.setup_faiss()

    def setup_faiss(self):
        if not embedder or not faiss or not self.skills_list:
            self.index = None
            return
            
        print("Embedding ESCO taxonomy for Stage 4 fallback...")
        self.embeddings = embedder.encode(self.skills_list, convert_to_numpy=True)
        faiss.normalize_L2(self.embeddings)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings)

    def normalize(self, skill: str) -> Dict[str, Any]:
        """Normalize a skill using Exact -> Fuzzy -> Embedding fallback."""
        if not self.skills_list:
            return {"canonical": skill, "method": "none", "uri": ""}
            
        skill_lower = skill.lower()
        
        # 1. Exact Match
        try:
            exact_idx = [s.lower() for s in self.skills_list].index(skill_lower)
            return {
                "canonical": self.skills_list[exact_idx],
                "method": "exact",
                "uri": self.uris[exact_idx]
            }
        except ValueError:
            pass
            
        # 2. Fuzzy Match
        best_match = process.extractOne(skill_lower, self.skills_list, scorer=fuzz.ratio)
        if best_match and best_match[1] >= 85: # Threshold
            matched_skill = best_match[0]
            matched_idx = self.skills_list.index(matched_skill)
            return {
                "canonical": matched_skill,
                "method": "fuzzy",
                "uri": self.uris[matched_idx]
            }
            
        # 3. FAISS Embedding Match
        if self.index:
            query_emb = embedder.encode([skill], convert_to_numpy=True)
            faiss.normalize_L2(query_emb)
            similarities, indices = self.index.search(query_emb, 1)
            
            if similarities[0][0] >= 0.82: # Adjust based on config ESCO_MAP_THRESHOLD
                matched_idx = indices[0][0]
                return {
                    "canonical": self.skills_list[matched_idx],
                    "method": "embedding",
                    "uri": self.uris[matched_idx]
                }
                
        # 4. Unknown handling
        return {
            "canonical": skill,
            "method": "unknown",
            "uri": ""
        }

# Global loaded instance
normalizer = None

def run_stage4(validated_skills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    global normalizer
    if not normalizer:
        try:
            normalizer = ESCONormalizer()
        except BaseException as e:
            print(f"Failed to load ESCO Normalizer: {e}")
            return validated_skills # Fall-through fallback
            
    normalized_results = []
    for skill_obj in validated_skills:
        skill_text = skill_obj["skill"]
        norm_data = normalizer.normalize(skill_text)
        
        # Merge data
        obj = dict(skill_obj)
        obj["normalized_skill"] = norm_data["canonical"]
        obj["normalization_method"] = norm_data["method"]
        obj["esco_uri"] = norm_data["uri"]
        
        normalized_results.append(obj)
        
    return normalized_results
