import re
import spacy
from typing import List, Dict

try:
    nlp = spacy.load("en_core_web_sm")
except BaseException:
    # If not loaded, we can fallback to simple split or attempt to download during first run.
    pass

def segment_into_bullets_and_sentences(text: str) -> List[str]:
    """Split text into sentences and bullets."""
    chunks = []
    
    # Simple bullet extraction based on newlines and dashes/bullets
    lines = text.split('\n')
    current_chunk = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Check if line looks like a bullet point
        if re.match(r'^[\-\*\•\d\.]+\s', line):
            # If we had accumulated non-bullet text, add it as a chunk
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                
            # Add the bullet as a separate chunk
            chunks.append(line)
        else:
            current_chunk.append(line)
            
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    # Standard sentence boundary detection for non-bullet blobs
    final_chunks = []
    for chunk in chunks:
        # If it's a short bullet, keep it as is
        if len(chunk.split()) < 15 or re.match(r'^[\-\*\•\d\.]+\s', chunk):
            final_chunks.append(chunk)
        else:
            try:
                doc = nlp(chunk)
                for sent in doc.sents:
                    final_chunks.append(sent.text.strip())
            except BaseException:
                # Fallback if spacy fails
                splits = re.split(r'(?<=[.!?]) +', chunk)
                final_chunks.extend(splits)
                
    return final_chunks

def chunk_jd(sectioned_data: Dict[str, str], min_words: int = 4) -> List[Dict[str, str]]:
    """Main entrypoint for Stage 1 Chunking."""
    structured_chunks = []
    
    for section_name, text in sectioned_data.items():
        if not text.strip():
            continue
            
        raw_chunks = segment_into_bullets_and_sentences(text)
        
        # Merge small chunks and filter
        merged_chunk = ""
        for rc in raw_chunks:
            rc = rc.strip()
            if not rc: continue
            
            # Clean up residual bullet chars and numbers
            rc = re.sub(r'^[\-\*\•]+\s*', '', rc)
            rc = re.sub(r'^\d+[\.\)]?\s+', '', rc)
            
            # If current chunk is too small, merge it
            if len(rc.split()) < min_words:
                merged_chunk += " " + rc
            else:
                if merged_chunk:
                    rc = merged_chunk.strip() + " " + rc
                    merged_chunk = ""
                
                structured_chunks.append({
                    "text": rc.strip(),
                    "section": section_name
                })
                
        # Handle trailing merged chunks
        if merged_chunk and len(merged_chunk.split()) >= min_words:
            structured_chunks.append({
                "text": merged_chunk.strip(),
                "section": section_name
            })
            
    return structured_chunks
