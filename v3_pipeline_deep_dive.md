# V3 Skills Extraction Pipeline — Complete Deep Dive

## Architecture Overview

```mermaid
flowchart TD
    PDF[/"📄 JD File (PDF/Text)"/]
    S0["Stage 0: Preprocessing\n(Text Extraction + OCR + Section Segmentation)"]
    S1["Stage 1: Chunking\n(Bullet/Sentence Splitting)"]
    S2["Stage 2: LLM Extraction\n(Qwen2.5-7B Strict NER)"]
    S3["Stage 3: Validation\n(Text-Match + JobBERT Recovery)"]
    S4["Stage 4: Normalization\n(ESCO Taxonomy Mapping)"]
    S5["Stage 5: Semantic Mapping\n(BI Competency FAISS Search)"]
    S67["Stage 6 & 7: Aggregation\n(Merge + Evidence + Dedup)"]
    OUT[/"📊 Final JSON Output"/]

    PDF --> S0
    S0 --> S1
    S1 -->|"full_text (joined chunks)"| S2
    S1 -->|"chunks list"| S5
    S2 --> S3
    S3 --> S4
    S4 --> S67
    S5 --> S67
    S67 --> OUT

    style S0 fill:#1e3a5f,color:#fff
    style S1 fill:#2d4a6f,color:#fff
    style S2 fill:#c0392b,color:#fff
    style S3 fill:#d4ac0d,color:#000
    style S4 fill:#27ae60,color:#fff
    style S5 fill:#8e44ad,color:#fff
    style S67 fill:#2c3e50,color:#fff
```

> [!NOTE]
> The pipeline has **two parallel paths** after chunking:
> - **Main path** (Stages 2→3→4): Extracts and validates **technical/hard skills**
> - **Parallel path** (Stage 5): Extracts **behavioral/soft competencies** directly from chunks
>
> Both converge at Stage 6/7 for final output.

---

## Stage 0 — Preprocessing

**File**: [stage0_preprocess.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage0_preprocess.py)

### What It Does

Three sub-tasks, executed sequentially:

1. **Text Extraction from PDF** (or plain text read)
2. **Text Cleaning** (whitespace normalization)
3. **Section Segmentation** (split JD into labeled sections like "requirements", "responsibilities", etc.)

### Why It's Required

Raw JD files are messy. They can be:
- **Scanned image PDFs** where `pdfplumber` returns empty strings
- **Digital PDFs** with weird spacing artefacts (layout mode)
- **Unstructured walls of text** with no clear section delineation

Without this stage, every downstream stage would receive garbage input. The principle is: **garbage in → garbage out**. Stage 0 is the "data janitor".

### How It Works — The Smart OCR System

This is the most sophisticated part of Stage 0:

```
┌─────────────────────────────────────────────────┐
│  For each page in the PDF:                      │
│                                                 │
│  1. Try pdfplumber (fast, digital-native)       │
│  2. If page text < 50 chars → mark as "weak"   │
│  3. For weak pages only:                        │
│     a. Render page to 300dpi PNG via PyMuPDF    │
│     b. Run EasyOCR on the image                 │
│     c. Score both results with quality_score()  │
│     d. Keep whichever scores higher             │
└─────────────────────────────────────────────────┘
```

**Quality scoring** evaluates text on three axes:
| Component | Weight | What It Measures |
|-----------|--------|------------------|
| Word count (normalized to 200 words = 1.0) | 40% | Is there substantial content? |
| Alpha ratio (alphanumeric / total chars) | 40% | Is the text readable vs garbled symbols? |
| Whitespace sanity (space ratio ~0.15–0.20 is ideal) | 20% | Is spacing natural? |

**Why this design?**
- OCR is expensive (EasyOCR loads a neural model). Lazy-loading (`_get_ocr_reader()`) ensures it's only initialized if actually needed.
- Threading (`ThreadPoolExecutor`) parallelises OCR across weak pages because EasyOCR's C backend releases the GIL.
- The `OCR_MIN_ALPHA_RATIO = 0.60` guard prevents keeping garbled OCR output that "looks" long but is nonsense.

### How Section Segmentation Works

The text is split line-by-line. Each line is checked against a list of known JD headers (`"responsibilities"`, `"requirements"`, `"qualifications"`, `"skills"`, etc.). When a header is detected, all subsequent lines are grouped under that section until the next header.

**Why headers are length-guarded** (`len(cleaned_line) < len(h) + 10`): To prevent false positives. A line like *"Requirements for this position include a strong background in..."* should trigger on "Requirements", but *"Requirements: Python, Java, SQL..."* (a short header line) should also match. The +10 char slack handles colons, numbering, etc.

**Skip sections** (configured in `config.py`): `{"about", "why join", "benefits", "perks", "culture", "about us"}` are dropped entirely because they contain company marketing, not skills.

### What If This Stage Were Removed?

- **Scanned PDFs** would produce empty input → zero skills extracted
- **All sections treated equally** → "About Us" company description would pollute skill extraction (LLM would hallucinate "company culture" as a skill)
- **No text cleaning** → duplicate whitespace would cause tokenisation and matching failures downstream

---

## Stage 1 — Chunking

**File**: [stage1_chunking.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage1_chunking.py)

### What It Does

Takes the section-segmented text and splits it into individual **atomic text units** — each bullet point or sentence becomes one chunk, tagged with its source section.

### Why It's Required

JD text comes in two forms:
1. **Bullet lists** — `"• 3+ years experience with Python"` (each bullet = one requirement)
2. **Prose paragraphs** — `"The ideal candidate will have excellent communication skills and be proficient in SQL and cloud technologies."` (multiple skills buried in one sentence)

You need fine-grained chunks because:
- **Stage 5** (semantic mapping) compares each chunk to behavioral indicators via FAISS. A full paragraph would match too many things vaguely; a single sentence matches precisely.
- **Evidence tracking** (Stage 6/7) needs to trace each skill back to the specific text that mentioned it.

### How It Works

```
Input (from one section):
  "• Build REST APIs using Python\n• Deploy to AWS\nThe candidate should be familiar with Docker and CI/CD pipelines."

Step 1 — Bullet/Line split:
  ["• Build REST APIs using Python", "• Deploy to AWS", "The candidate should...Docker and CI/CD pipelines."]

Step 2 — Sentence boundary detection (spaCy):
  Bullets kept as-is (short).
  Long prose → split by spaCy's sentence detector:
    ["The candidate should be familiar with Docker and CI/CD pipelines."]

Step 3 — Bullet prefix cleanup:
  "• Build REST APIs using Python" → "Build REST APIs using Python"

Step 4 — Small chunk merging:
  If a chunk has < 4 words (MIN_CHUNK_WORDS), merge it into the next chunk.
  Prevents meaningless fragments like "and more" from becoming standalone chunks.
```

Output:
```json
[
  {"text": "Build REST APIs using Python", "section": "requirements"},
  {"text": "Deploy to AWS", "section": "requirements"},
  {"text": "The candidate should be familiar with Docker and CI/CD pipelines.", "section": "requirements"}
]
```

### What If This Stage Were Removed?

- **Stage 5** (FAISS semantic search) would get entire section blobs. Cosine similarity against behavioral indicators would be diluted — every chunk would weakly match everything, producing noisy competency assignments.
- **No section tags on chunks** → Stage 6/7 couldn't apply `SECTION_WEIGHTS` (e.g., "requirements" section is weighted 1.0 vs "nice to have" at 0.5).
- **Tiny fragments** like "etc." would become standalone chunks, wasting compute on meaningless input.

---

## Stage 2 — LLM Extraction (Qwen2.5-7B)

**File**: [stage2_extraction.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage2_extraction.py)

### What It Does

Sends the **full JD text** (all chunks joined) to a locally-running **Qwen2.5-7B-Instruct** model via HuggingFace Transformers, and asks it to extract:
- `skills_explicit` — list of concise skill names
- `role` — the job title
- `experience` — the experience requirement phrase

### Why It's Required

This is the **primary extraction engine**. No amount of pattern-matching or NER models can match an LLM's ability to:
- Understand context: `"Experience with RESTful services"` → extract `"REST APIs"`, not the entire sentence
- Distinguish skills from noise: `"Strong problem-solving skills"` → IGNORE (soft skill, not a technical entity)
- Handle varied phrasing: `"Proficiency in Python"`, `"Python expertise"`, `"hands-on Python"` → all produce `"Python"`

### How It Works

**Prompt Engineering** (this is critical):

The prompt uses a **strict extraction system prompt** with explicit rules:

| Rule | Purpose |
|------|---------|
| "Extract ONLY explicitly mentioned information" | Prevents hallucination |
| "DO NOT extract long sentences" | Forces concise entity names |
| "DO NOT add generic skills unless explicitly written" | Reduces noise from soft skills |
| "Keep skill names concise and normalized" | Prevents "Advanced knowledge of Python programming language" → just "Python" |
| "DO NOT expand abbreviations" | Keeps `"SQL"` as `"SQL"`, not `"Structured Query Language"` |

**Model configuration**:
- `temperature=0.0` → **greedy decoding** (deterministic, no randomness). This is crucial for extraction — you want the same JD to always produce the same output.
- `max_new_tokens=512` → caps output length to prevent runaway generation
- `do_sample=False` → reinforces deterministic behavior

**JSON extraction safety**: The response is post-processed with a regex `r'\{.*\}'` to isolate JSON from any conversational wrapping the model might add.

### The Full Text vs. Chunks Decision

> [!IMPORTANT]
> Stage 2 receives the **full joined text** (`full_text = " ".join([c["text"] for c in chunks])`), NOT individual chunks. This is a deliberate design choice.

**Why?** An LLM benefits from full context. If you send it `"Deploy to AWS"` alone, it might miss that AWS is a cloud platform skill. But with the full JD, it understands the domain (e.g., cloud engineering) and extracts more accurately. LLMs are also better at deduplication when they see all mentions at once.

### What If This Stage Were Removed?

- **No skill extraction at all** from the main path. The entire pipeline would rely solely on JobBERT (Stage 3), which is a token-level NER model — it labels individual tokens as "skill" or "not skill" but doesn't understand semantics. It would extract noisy tokens like `"identify"`, `"work"`, `"conduct"` (verbs, not skills).
- **No role or experience extraction** — those are only extracted by the LLM.
- You'd essentially fall back to a pure NER-based pipeline, which is Stage 3's recovery mode alone. As the output file shows, when the LLM returns nothing, JobBERT produces results like `"Consistentlyachieve"`, `"up on leads and"` — clearly noisy.

---

## Stage 3 — Validation & JobBERT Recovery

**File**: [stage3_validation.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage3_validation.py)

### What It Does

Two distinct responsibilities:

1. **Validate LLM-extracted skills** — confirm each skill actually appears in the original JD text
2. **Recover missed skills** — run JobBERT NER on the full text to find skills the LLM overlooked

### Why It's Required

**Problem 1: LLM Hallucination**. Even with strict prompting, LLMs can hallucinate skills. If the JD says *"Experience building data pipelines"*, the LLM might output `"Apache Airflow"` because it "knows" that's related — but it was never mentioned. Validation catches this.

**Problem 2: LLM Recall Gaps**. LLMs can miss skills, especially when:
- The skill is mentioned only once in passing
- The skill uses unusual formatting or abbreviations
- The model's attention doesn't focus on every line

JobBERT (a BERT model fine-tuned specifically on job descriptions for skill token recognition) acts as a safety net.

### How Validation Works

For each LLM-extracted skill:

```python
# 1. Exact substring match
if "Python".lower() in full_jd_text.lower():
    text_match_score = 1.0  # confirmed

# 2. Fuzzy match fallback (for slight LLM edits like "REST APIs" vs "RESTful APIs")
else:
    text_match_score = fuzz.partial_ratio("rest apis", full_jd_text.lower()) / 100.0
    # partial_ratio allows substring matching — good for finding "REST APIs" inside
    # "Experience with REST APIs and microservices"
```

**Confidence formula**: `confidence = CONFIDENCE["llm"] (0.90) × text_match_score`

This means:
- A skill confirmed in text: `0.90 × 1.0 = 0.90`
- A skill with fuzzy match of 70%: `0.90 × 0.70 = 0.63` — flagged as lower confidence

### How JobBERT Recovery Works

```
Full JD Text → split into 2000-char chunks → each chunk fed through JobBERT NER
→ collect entities labeled as skills → filter with is_valid_skill_token()
→ fuzzy-deduplicate against LLM skills (85% similarity threshold)
→ add remaining as "jobbert" source with confidence 0.85
```

**The `is_valid_skill_token()` filter** is critical for JobBERT output quality:

| Filter | Why |
|--------|-----|
| Reject sub-tokens starting with `##` | BERT tokeniser artefacts |
| Reject tokens ≤ 2 chars | `"to"`, `"in"` are not skills |
| Reject tokens that are all digits | `"2026"` is not a skill |
| Reject tokens > 4 words or > 40 chars | Prevents entire phrases being labeled as one skill |
| Reject tokens starting with stopwords (`"with"`, `"and"`, `"to"`, ...) | Captures spill-over from adjacent tokens |
| Reject tokens with >50% punctuation | Garbled token boundaries |

### What If This Stage Were Removed?

- **Hallucinated skills would pass through unchecked** → the output would contain skills never mentioned in the JD, destroying trust
- **Missed skills never recovered** → recall drops significantly (especially for domain-specific abbreviations the LLM doesn't prioritize)
- **No confidence scores** → downstream consumers can't distinguish high-confidence from dubious extractions
- **No experience parsing** → the raw LLM experience text wouldn't be structured into `min_years`/`max_years`

---

## Stage 4 — Normalization (ESCO Taxonomy)

**File**: [stage4_normalization.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage4_normalization.py)

### What It Does

Maps each validated skill string to a **canonical form** from the [ESCO taxonomy](http://data.europa.eu/esco/) (European Skills, Competences, Qualifications and Occupations) — a standardized skills database with ~13,500 skills, each with a unique URI.

### Why It's Required

The same skill can appear in dozens of ways across different JDs:

| Raw extraction | Should map to |
|---------------|---------------|
| `"JS"` | JavaScript |
| `"javascript"` | JavaScript |
| `"JavaScript ES6+"` | JavaScript |
| `"Node.js"` | Node.js |
| `"react.js"` / `"ReactJS"` | React |

Without normalization:
- You can't compare skills across JDs (`"JS"` ≠ `"JavaScript"` to a computer)
- You can't aggregate skill demand statistics
- You can't match candidates to jobs consistently

### How It Works — Three-Tier Fallback

```mermaid
flowchart TD
    A["Input: 'javascript'"] --> B{Exact match in ESCO?}
    B -->|Yes| C["✅ canonical: 'JavaScript'\nmethod: exact\nURI: esco/..."]
    B -->|No| D{Fuzzy match ≥ 85%?}
    D -->|Yes| E["✅ canonical: best match\nmethod: fuzzy"]
    D -->|No| F{FAISS embedding ≥ 0.82?}
    F -->|Yes| G["✅ canonical: nearest neighbor\nmethod: embedding"]
    F -->|No| H["⚠️ canonical: original string\nmethod: unknown\nURI: empty"]
```

**Tier 1 — Exact Match**: Case-insensitive lookup. `"python"` → `"Python"` (ESCO label). Fastest, most reliable.

**Tier 2 — Fuzzy Match (RapidFuzz)**: `fuzz.ratio()` computes character-level edit similarity. Threshold: ≥ 85%. Catches typos and minor variations: `"javascrip"` → `"JavaScript"` (96% similar).

**Tier 3 — Embedding Match (FAISS)**: The `all-MiniLM-L6-v2` sentence transformer embeds both the skill and all ESCO labels into a 384-dimensional vector space. FAISS finds the nearest neighbor by cosine similarity. Threshold: ≥ 0.82. This catches semantic equivalents: `"negotiation"` → `"negotiate price"`.

**FAISS setup**: At initialization, all ~13,500 ESCO skill labels are embedded and stored in a FAISS `IndexFlatIP` (Inner Product) index with L2-normalized vectors — making dot product equivalent to cosine similarity. This is a **one-time cost** (amortized across all JDs).

### What If This Stage Were Removed?

- **No canonical skill names** → `"JS"`, `"javascript"`, `"JavaScript"` are treated as 3 different skills
- **No ESCO URIs** → can't link to the European skills taxonomy for interoperability
- **Cross-JD analysis becomes impossible** → you can't answer "how many JDs require Python?" if some call it `"Python3"` and others `"python"`
- The output would contain raw, unstandardized strings — usable by a human reader but not by any automated downstream system

---

## Stage 5 — Semantic Mapping (Behavioral Competencies)

**File**: [stage5_semantic_mapping.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage5_semantic_mapping.py)

### What It Does

Maps each **chunk** to **behavioral/soft competencies** from the Mettl `Competency_BI_List.json` database using FAISS semantic similarity.

> [!IMPORTANT]
> This stage runs **in parallel** with Stages 2→3→4. It takes the chunks directly from Stage 1, not the LLM output. This is by design — behavioral competencies are **inferred from context**, not explicitly named as entities.

### Why It's Required

JDs rarely say *"This role requires Strategic Thinking"*. Instead they say:
- *"Consistently achieve revenue targets in line with team/organizational objectives"*
- This **implies** Strategic Thinking, but no keyword or NER system would catch it.

Behavioral competencies are fundamentally different from technical skills:
- Technical skills are **explicit entities** (`"Python"`, `"SQL"`, `"Docker"`)
- Behavioral competencies are **latent properties** embedded in the phrasing of responsibilities

You need semantic (meaning-based) matching, not keyword matching.

### How It Works

```
1. Load Competency_BI_List.json → flatten to list of behavioral indicators
   Example: { competency: "Customer Centricity", indicator: "Demonstrates an ability to accurately understand and deliver on customer requirements" }

2. Embed all indicators using all-MiniLM-L6-v2 → store in FAISS IndexFlatIP

3. For each JD chunk:
   a. Embed the chunk text
   b. Find the nearest behavioral indicator (top-1)
   c. If cosine similarity ≥ 0.50 → record the match

4. Return: chunk text + matched competency + matched indicator + similarity score
```

**Why threshold = 0.50 (not higher)?** Behavioral indicators are descriptions of human behavior, not exact skill names. The semantic gap between a JD bullet and a competency indicator is naturally larger. A 0.50 threshold balances recall (catch relevant mappings) vs precision (don't match everything).

**Why top-1 per chunk?** Each chunk represents one responsibility or requirement. Mapping it to the single most relevant competency avoids noise from secondary weak matches.

### What If This Stage Were Removed?

- **No behavioral competency extraction at all** → the output would contain only technical skills
- For many roles (sales, management, leadership), behavioral competencies are **more important** than technical skills. A "Business Development Trainee" JD (like in your sample output) has more behavioral requirements than technical ones.
- Assessment design (Mettl's core use case) requires knowing both hard and soft skills to build balanced test plans

---

## Stage 6 & 7 — Aggregation & Evidence Tracking

**File**: [stage6_7_aggregation.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/pipeline/stage6_7_aggregation.py)

### What It Does

Merges all upstream outputs into a single, clean JSON document:

```json
{
  "metadata": { "source_file", "parsed_sections", "total_chunks" },
  "role": "...",
  "experience": { "min_years", "max_years", "source" },
  "technical_skills": {
    "explicit": [ /* Stage 4 normalized skills */ ],
    "implicit": [ /* Stage 5 implicit skills (placeholder) */ ]
  },
  "behavioral_competencies": [ /* Stage 5 deduplicated competencies */ ]
}
```

### Why It's Required

Without aggregation:
- You'd have 5 separate data structures with overlapping and inconsistent formats
- Behavioral competencies would have duplicates (the same competency matched by multiple chunks)
- No metadata for traceability (which file, how many sections, how many chunks)

### How Deduplication Works (Competencies)

```python
comp_aggregated = {}
for comp in final_output["behavioral_competencies"]:
    name = comp["competency"]
    if name not in comp_aggregated or comp_aggregated[name]["score"] < comp["score"]:
        comp_aggregated[name] = comp
```

If 3 different chunks all map to "Customer Centricity", only the **highest-scoring match** is kept. This ensures:
- One entry per competency (no noise from repeated weak matches)
- The best evidence (highest similarity) is preserved

### What If This Stage Were Removed?

- **Raw, fragmented output** from 5 different stages with no unified schema
- **Duplicate competencies** — if 5 chunks map to "Strategic Thinking", you'd see 5 entries instead of 1
- **No metadata** — you lose traceability back to the source file and parsing statistics
- **No clean contract** for downstream consumers (APIs, UIs, reports)

---

## Config — The Control Panel

**File**: [config.py](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/config.py)

Key parameters and their impact:

| Parameter | Value | Stage | Impact of changing |
|-----------|-------|-------|--------------------|
| `SKIP_SECTIONS` | `{"about", "benefits", ...}` | 0 | Adding more sections reduces noise but risks losing relevant content |
| `OCR_PAGE_CHAR_THRESHOLD` | 50 | 0 | Lower = more aggressive OCR trigger; higher = trust pdfplumber more |
| `MIN_CHUNK_WORDS` | 4 | 1 | Higher = merges more aggressively; lower = more fragments |
| `HF_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | 2 | Larger model = better extraction but slower & more memory |
| `LLM_TEMPERATURE` | 0.0 | 2 | >0 = creative/varied output; 0 = deterministic |
| `JOBBERT_MODEL` | `jjzha/jobbert_skill_extraction` | 3 | Different NER model changes recall/precision trade-off |
| `ESCO_MAP_THRESHOLD` | 0.82 | 4 | Lower = matches more skills but with less accuracy |
| `BI_MAP_THRESHOLD` | 0.60 | 5 | Lower = maps more competencies but with weaker evidence |
| `CONFIDENCE["llm"]` | 0.90 | 3 | Assigns base trust level to LLM extractions |
| `CONFIDENCE["jobbert"]` | 0.85 | 3 | Assigns base trust level to JobBERT recoveries |
| `SECTION_WEIGHTS` | varies | 6/7 | (Defined but not yet applied — intended for importance scoring) |

---

## Data Flow Summary

| Stage | Input | Output | Key Technology |
|-------|-------|--------|----------------|
| **0** | PDF/text file | `dict[section_name → text]` | pdfplumber, PyMuPDF, EasyOCR |
| **1** | sections dict | `list[{text, section}]` | spaCy, regex |
| **2** | full_text string | `{skills_explicit, role, experience}` | Qwen2.5-7B (HuggingFace) |
| **3** | LLM output + full_text | `{validated_skills, role, experience}` | RapidFuzz, JobBERT NER |
| **4** | validated_skills list | same list + `normalized_skill`, `esco_uri` | ESCO CSV, RapidFuzz, FAISS, MiniLM |
| **5** | chunks list | `{competencies}` | BI JSON, FAISS, MiniLM |
| **6/7** | all stage outputs | final unified JSON | deduplication logic |

---

## Key Design Decisions & Trade-offs

### Why run LLM on full text but FAISS on chunks?
- **LLM** benefits from global context: seeing the entire JD helps it understand domain, deduplicate, and extract accurately.
- **FAISS** benefits from focused input: a single sentence about "achieving revenue targets" maps cleanly to "Strategic Thinking". A full page would produce vague similarity to everything.

### Why two separate skill extraction systems (LLM + JobBERT)?
- **LLM** has high precision (extracts clean, concise skill names) but can miss edge cases.
- **JobBERT** has high recall (labels every token that looks like a skill) but noisy output.
- Together they achieve better F1 than either alone. This is **ensemble extraction**.

### Why normalize to ESCO specifically?
ESCO is the EU's official skills taxonomy — widely adopted, multilingual, and maintained. It gives the output **interoperability**: the ESCO URI for "Python" is the same worldwide, enabling cross-system data exchange.

### Why is Stage 5 parallel, not sequential?
Behavioral competency mapping doesn't depend on LLM output at all. It works on the raw chunk text's semantics. Running it in parallel with Stages 2→3→4 saves wall-clock time (in theory; in the current sequential `main.py` it runs after Stage 4, but architecturally it's independent).

> [!WARNING]
> Looking at the sample output ([BDT JD-INTELLIPAAT_result.json](file:///d:/Mettl/Mettl%20Task/Skills%20Extraction/v3/output/BDT%20JD-INTELLIPAAT_result.json)), the LLM extracted **0 skills** for this JD (all skills are `"source": "jobbert"`). This suggests the Qwen model may not have loaded successfully, or the JD was a non-technical role where the strict extraction rules filtered everything out. The noisy tokens like `"identify"`, `"work"`, `"Consistentlyachieve"` are classic JobBERT-only output without LLM guidance.
