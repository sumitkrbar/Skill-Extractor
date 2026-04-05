import json
import numpy as np
from typing import List, Dict, Any

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
except BaseException:
    embedder = None
    faiss = None

from config import BI_JSON, ESCO_CSV

class SemanticMapper:
    def __init__(self):
        self.bi_data = []
        self.load_bi()
        self.setup_faiss_bi()
        
    def load_bi(self):
        try:
            with open(BI_JSON, 'r', encoding='utf-8') as f:
                raw_bi = json.load(f)
                
            # Flatten BI DB
            for comp in raw_bi:
                comp_name = comp["competencyName"]
                for ind in comp["behaviouralIndicator"]:
                    self.bi_data.append({
                        "competency": comp_name,
                        "indicator": ind
                    })
        except BaseException as e:
            print(f"Failed to load BI JSON: {e}")
            
    def setup_faiss_bi(self):
        if not embedder or not faiss or not self.bi_data:
            self.bi_index = None
            return
            
        print("Embedding BI Database for Stage 5A mapping...")
        indicators = [item["indicator"] for item in self.bi_data]
        self.bi_embeddings = embedder.encode(indicators, convert_to_numpy=True)
        dimension = self.bi_embeddings.shape[1]
        
        # We can use cosine similarity by normalizing then Inner Product
        faiss.normalize_L2(self.bi_embeddings)
        self.bi_index = faiss.IndexFlatIP(dimension)
        self.bi_index.add(self.bi_embeddings)

    def map_soft_skills(self, chunks: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """5A: Map chunk texts to Behavioral Competencies."""
        if not self.bi_index or not chunks:
            return []
            
        chunk_texts = [c["text"] for c in chunks]
        query_embs = embedder.encode(chunk_texts, convert_to_numpy=True)
        faiss.normalize_L2(query_embs)
        
        similarities, indices = self.bi_index.search(query_embs, 1) # Top 1 match per chunk
        
        results = []
        threshold = 0.50 # Adjust IP threshold (Cosine similarity)
        
        for i, (sim_array, idx_array) in enumerate(zip(similarities, indices)):
            score = sim_array[0]
            if score >= threshold:
                match_idx = idx_array[0]
                matched_bi = self.bi_data[match_idx]
                
                results.append({
                    "chunk": chunks[i]["text"],
                    "section": chunks[i]["section"],
                    "competency": matched_bi["competency"],
                    "matched_indicator": matched_bi["indicator"],
                    "score": float(round(score, 3))
                })
        return results

# Keep instance globally to avoid re-embedding per JD
mapper = None

def run_stage5(chunks: List[Dict[str, str]]) -> Dict[str, Any]:
    global mapper
    if not mapper:
        try:
            mapper = SemanticMapper()
        except BaseException as e:
            print(f"Failed to init Semantic Mapper: {e}")
            return {"competencies": [], "implicit_skills": []}
            
    # 5A: Soft Skills
    competencies = mapper.map_soft_skills(chunks)
    
    # 5B: Implicit Skills (Skipped for minimal MVP to save memory if Stage 4 is enough, 
    # but theoretically would embed ESCO and do same as above against chunks)
    # Reusing the normalized explicit skills covers the main goal for technical skills.
    
    return {
        "competencies": competencies,
        "implicit_skills": [] # Placeholder for future expanded scope
    }
