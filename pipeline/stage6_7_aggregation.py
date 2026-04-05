import json
from typing import Dict, Any, List
from pathlib import Path

def aggregate_and_format(
    file_path: Path,
    stage0_sections: Dict[str, str],
    stage1_chunks: List[Dict[str, str]],
    stage3_validated: Dict[str, Any],
    stage4_normalized: List[Dict[str, Any]],
    stage5_mapped: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Stage 6 & 7: Aggregation and Evidence Tracking.
    Merge all pipeline data into a final clean JSON.
    """
    
    # Track evidence back to chunks
    # For MVP, we will just link the competency back to its chunk text natively in Stage 5.
    
    final_output = {
        "metadata": {
            "source_file": file_path.name,
            "parsed_sections": list(stage0_sections.keys()),
            "total_chunks": len(stage1_chunks),
        },
        "role": stage3_validated.get("role", ""),
        "experience": stage3_validated.get("experience", {}),
        "technical_skills": {
            "explicit": stage4_normalized,
            "implicit": stage5_mapped.get("implicit_skills", [])
        },
        "behavioral_competencies": stage5_mapped.get("competencies", [])
    }
    
    # 6. Aggregation & Scoring for Competencies
    # Group by competency name and take the max score
    comp_aggregated = {}
    for comp in final_output["behavioral_competencies"]:
        name = comp["competency"]
        if name not in comp_aggregated or comp_aggregated[name]["score"] < comp["score"]:
            comp_aggregated[name] = comp
            
    final_output["behavioral_competencies"] = list(comp_aggregated.values())
    
    return final_output
