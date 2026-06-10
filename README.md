# Intelligent Candidate Discovery & Ranking
**Team HackerBoyz | Redrob Hackathon**

**Members:**
- Rohit Raj
- Kartikeya Katiyar

## Project Overview
This repository contains a deterministic **Hybrid Search Ranking Engine** designed to evaluate 100,000 synthetic candidate profiles against a highly specific Engineering Job Description. 

Unlike naive keyword matchers or slow, rate-limited LLM API wrappers, this architecture was built for **production-grade scale, speed, and accuracy**. It successfully processes the dataset and generates a formatted, tie-broken Top 100 CSV in under **15 seconds** during the online evaluation phase.

## Architecture: The Hybrid Math Approach
We bypassed unpredictable LLM APIs and implemented a fusion search system:

1. **Semantic Meaning (Dense Vectors):** We utilize `SentenceTransformers` (`all-MiniLM-L6-v2`) to map candidate narratives and the JD into a 384-dimensional vector space. This captures the *context* and *meaning* of a profile, rather than just exact words.
2. **Hard Skill Verification (Lexical BM25):** To combat "Semantic Bleed" (where dense vectors confuse Docker for Kubernetes), we implemented `BM25Okapi` to mathematically reward exact technical keyword hits.
3. **The Trap Filter:** The dataset contains intentional traps (e.g., Marketing Managers who stuffed their resumes with AI skills). We engineered a strict domain-validation heuristic that slashes the score of non-technical titles and honeypot profiles, ensuring they never reach the Top 100.
4. **Organic Reasoning Engine:** The system dynamically generates context-aware, non-repetitive reasoning strings based on the candidate's actual extracted top skills and experience.

## Execution Pipeline (Sub 5-Minute Constraint)

To respect the strict `< 5 minutes CPU` constraint for Stage 3 evaluation, the pipeline is split into an offline precomputation step and a lightning-fast online search step.

### Step 1: Precomputation (Offline)
Run this once to convert the 100,000 JSON rows into a local NumPy matrix.
```bash
python preprocess.py
```
- Output: precomputed_embeddings.npy

### Step 2:Ranking Engine (Online / Evaluation)
Run the main evaluation script. It loads the matrix instantly, applies the BM25 lexical math, executes the behavioral modifiers, and writes the compliant CSV.
```bash
python main.py
```
- Runtime: ~10-15 seconds.

## 🛠️ Setup & Installation

```bash
# 1. Clone the repository
git clone [https://github.com/rohitraj22/redrob-hackathon](https://github.com/rohitraj22/redrob-hackathon)
cd redrob-hackathon

# 2. Install Dependencies
pip install -r requirements.txt

# 3. Ensure Dataset is present
# Place `candidates.jsonl` and `job_description.docx` in the root directory.

# 4. Run the Pipeline
python preprocess.py
python main.py
```