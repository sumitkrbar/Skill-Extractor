import sys
import os
import json
from pathlib import Path

# Add project root to sys path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import SKIP_SECTIONS, INPUT_DIR, OUTPUT_DIR
from pipeline.stage0_preprocess import preprocess_jd
from pipeline.stage1_chunking import chunk_jd
from pipeline.stage2_extraction import extract_explicit_entities
from pipeline.stage3_validation import run_stage3
from pipeline.stage4_normalization import run_stage4
from pipeline.stage5_semantic_mapping import run_stage5
from pipeline.stage6_7_aggregation import aggregate_and_format

def process_single_jd(file_path: Path) -> dict:
    print(f"\n--- Processing {file_path.name} ---")
    
    print("Stage 0: Preprocessing...")
    sections = preprocess_jd(file_path, SKIP_SECTIONS)
    print("Stage 1: Chunking...")
    chunks = chunk_jd(sections)
    
    # Recombine stripped chunks to full text for Stage 2 & 3
    full_text = " ".join([c["text"] for c in chunks])
    
    print("Stage 2: Strict LLM Extraction (Ollama Qwen2.5)...")
    llm_output = extract_explicit_entities(full_text)
    print(f"  -> Extracted {len(llm_output.get('skills_explicit', []))} explicit skills. Role: {llm_output.get('role', '')}")
    
    print("Stage 3: Validation & SkillNER Recovery...")
    validated_output = run_stage3(llm_output, full_text)
    print(f"  -> Validated {len(validated_output.get('validated_skills', []))} total skills.")
    
    print("Stage 4: Normalization (ESCO)...")
    normalized_skills = run_stage4(validated_output.get("validated_skills", []))
    print(f"  -> Normalized {len(normalized_skills)} skills.")
    
    print("Stage 5: Parallel Semantic Mapping (BI)...")
    semantic_mapped = run_stage5(chunks)
    print(f"  -> Mapped {len(semantic_mapped.get('competencies', []))} behavioral competencies.")
    
    print("Stage 6 & 7: Aggregation & Evidence Tracking...")
    final_output = aggregate_and_format(file_path, sections, chunks, validated_output, normalized_skills, semantic_mapped)
    
    return final_output

def main():
    import argparse
    parser = argparse.ArgumentParser(description="JD Skills Extraction Pipeline")
    parser.add_argument("jd_file", nargs="?", help="Specific JD file name in input directory to process")
    args = parser.parse_args()
    
    if not INPUT_DIR.exists():
        print(f"Input directory not found: {INPUT_DIR}")
        return
        
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    if args.jd_file:
        target_file = Path(args.jd_file)
        if not target_file.exists() and not target_file.is_absolute():
            # If they just passed the filename, check in INPUT_DIR
            target_file = Path(INPUT_DIR) / target_file.name
        if target_file.exists():
            pdfs = [target_file]
        else:
            print(f"File not found: {target_file}")
            return
    else:
        files = list(INPUT_DIR.glob('*.*'))
        if not files:
            print(f"No files found in {INPUT_DIR}")
            return
        pdfs = [f for f in files if f.suffix.lower() == '.pdf']
        if not pdfs: pdfs = files[:1]
    
    for file_path in pdfs:
        try:
            result = process_single_jd(file_path)
            
            out_file = OUTPUT_DIR / f"{file_path.stem}_result.json"
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
                
            print(f"Success! Saved to {out_file.name}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Failed to process {file_path.name}: {e}")

if __name__ == "__main__":
    main()
