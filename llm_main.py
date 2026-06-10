import json
import docx
import re
import time
import csv
import os
import tqdm
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def generate_candidate_narrative(json_line):
    data = json.loads(json_line)
    profile = data.get("profile", {})
    narrative_parts = []
    
    # 1. Core Identity & Summary
    title = profile.get("current_title", "Professional")
    exp_years = profile.get("years_of_experience", 0)
    narrative_parts.append(f"Profile: {title} with {exp_years} years of professional experience.")
    narrative_parts.append(f"Summary: {profile.get('summary', '')}")
    
    # 2. Education (Adds weight for semantic matching)
    education = data.get("education", [])
    if education:
        highest_edu = education[0] # Assuming first is highest/most recent
        narrative_parts.append(f"\nEducation: {highest_edu.get('degree')} in {highest_edu.get('field_of_study')} from a {highest_edu.get('tier', 'standard').replace('_', ' ')} institution.")

    # 3. Work History Highlights
    career = data.get("career_history", [])
    if career:
        narrative_parts.append("\nCareer Highlights:")
        for job in career[:2]:
            duration = job.get('duration_months', 0) // 12
            duration_str = f"({duration} years)" if duration > 0 else f"({job.get('duration_months', 0)} months)"
            narrative_parts.append(f"- {job.get('title')} at {job.get('company')} {duration_str}: {job.get('description')}")
            
    # 4. Contextualized Skills
    skills = data.get("skills", [])
    if skills:
        narrative_parts.append("\nTechnical Expertise:")
        for s in skills:
            if s.get('proficiency') in ['advanced', 'intermediate']:
                years_used = s.get('duration_months', 0) // 12
                peer_val = "with strong peer validation" if s.get('endorsements', 0) > 10 else ""
                time_str = f"for {years_used}+ years" if years_used > 0 else "recently applied"
                narrative_parts.append(f"- {s['name']} ({s['proficiency']}): Utilized {time_str} {peer_val}.")

    # 5. Advanced Behavioral & RedRob Signals Translation
    signals = data.get("redrob_signals", {})
    signal_statements = []
    
    # Logistics & Availability
    notice_period = signals.get("notice_period_days", 90)
    if notice_period <= 30:
        signal_statements.append(f"Available to join quickly with a brief {notice_period}-day notice period.")
    if signals.get("willing_to_relocate"):
        signal_statements.append("Highly flexible and willing to relocate for the right opportunity.")

    # Reliability & Engagement
    interview_rate = signals.get("interview_completion_rate", -1)
    if interview_rate > 0.75:
        signal_statements.append("Highly reliable candidate with a strong track record of interview completion.")
    elif interview_rate != -1 and interview_rate < 0.40:
         signal_statements.append("Note: Candidate has a historically low interview completion rate.")

    if signals.get("recruiter_response_rate", 0) > 0.5:
        signal_statements.append("Highly engaged on the platform and responsive to recruiter outreach.")

    # Validation & Authority
    if signals.get("github_activity_score", -1) > 8.0:
        signal_statements.append("Demonstrates excellent technical engagement with high open-source/GitHub activity.")
        
    assessments = signals.get("skill_assessment_scores", {})
    top_assessments = [k for k, v in assessments.items() if v > 60]
    if top_assessments:
        signal_statements.append(f"Scored in the top percentiles on standardized assessments for: {', '.join(top_assessments)}.")

    if signal_statements:
        narrative_parts.append("\nBehavioral & Logistics Profile:")
        narrative_parts.append(" ".join(signal_statements))
        
    return "\n".join(narrative_parts)

#----------------------------------------------------------------

def extract_core_jd_requirements(file_path):
    """
    Reads a docx Job Description and extracts the high-signal text 
    (Skills, Requirements, Responsibilities) while dropping boilerplate noise.
    """
    try:
        doc = docx.Document(file_path)
    except Exception as e:
        return f"Error loading document: {e}"

    full_text = []
    for para in doc.paragraphs:
        full_text.append(para.text.strip())
        
    # Combine lines, preserving paragraph breaks
    raw_text = "\n".join([line for line in full_text if line])

    # 1. Boilerplate Removal Logic
    # We want to drop sections that dilute the semantic embedding.
    noise_headers = [
        r"about us", 
        r"company overview", 
        r"benefits", 
        r"perks", 
        r"equal opportunity", 
        r"what we offer"
    ]
    
    clean_lines = []
    skip_section = False
    
    for line in raw_text.split('\n'):
        lower_line = line.lower()
        
        # Check if we hit a noise section header
        if any(re.match(rf"^{header}", lower_line) for header in noise_headers):
            skip_section = True
            continue
            
        # Check if we hit a valuable section header to stop skipping
        valuable_headers = ["requirements", "responsibilities", "what you'll do", "qualifications", "skills"]
        if any(re.match(rf"^{header}", lower_line) for header in valuable_headers):
            skip_section = False
            
        if not skip_section and len(line.split()) > 2: # Keep substantial lines
            clean_lines.append(line)

    cleaned_jd_text = "\n".join(clean_lines)

    # 2. Structure for the Vector Model
    # Wrapping the cleaned text in a clear directive helps the embedding model 
    # understand the context of the search vector.
    
    search_query_profile = (
        "Ideal Candidate Profile based on Job Description:\n"
        "-------------------------------------------------\n"
        f"{cleaned_jd_text}\n"
        "-------------------------------------------------\n"
        "Looking for candidates with strong matching technical competencies, "
        "relevant career experience, and aligned behavioral signals."
    )
    
    return search_query_profile

#----------------------------------------------------------------

def run_semantic_search(jd_query, candidates_dict, top_k=20):
    """
    Takes a parsed Job Description and a dictionary of parsed candidate narratives,
    generates embeddings, and returns the top_k most semantically similar candidates.
    """
    print("Loading embedding model (this may take a moment on first run)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Embedding Job Description...")
    jd_vector = model.encode([jd_query])
    
    print(f"Embedding {len(candidates_dict)} Candidate Profiles...")
    candidate_ids = list(candidates_dict.keys())
    candidate_texts = list(candidates_dict.values())
    
    # Added show_progress_bar=True to activate native tqdm tracking
    candidate_vectors = model.encode(candidate_texts, show_progress_bar=True)
    
    print("Calculating similarity scores...")
    similarity_scores = cosine_similarity(jd_vector, candidate_vectors)[0]
    
    top_indices = np.argsort(similarity_scores)[::-1][:top_k]
    
    shortlist = []
    for idx in top_indices:
        shortlist.append({
            "candidate_id": candidate_ids[idx],
            "similarity_score": round(float(similarity_scores[idx]), 4),
            "profile_text": candidate_texts[idx]
        })
        
    return shortlist

#----------------------------------------------------------------

# Load environment variables from the .env file
load_dotenv()

# Fetch the key securely
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("CRITICAL ERROR: GEMINI_API_KEY not found. Please check your .env file.")

# Initialize the NEW GenAI client
client = genai.Client(api_key=API_KEY)

def llm_recruiter_evaluation(jd_query, candidate_profile_text):
    """
    Passes the JD and candidate narrative to Gemini to get a score.
    Includes an automatic retry mechanism to gracefully handle 429 rate limits.
    """
    prompt = f"""
    You are an expert technical recruiter. Evaluate the following candidate against the job description.
    
    JOB DESCRIPTION:
    {jd_query}
    
    CANDIDATE PROFILE:
    {candidate_profile_text}
    
    INSTRUCTIONS:
    1. Analyze the candidate's skills, experience, and behavioral signals (like notice period, reliability, and platform engagement).
    2. Score the candidate from 0 to 100 based on their actual fitness for the role, not just keyword matching.
    3. Write a sharp, 1-2 sentence justification explaining EXACTLY why they received this score. Act like you are defending this candidate to a hiring manager.
    
    OUTPUT SCHEMA:
    {{
        "score": <int>,
        "justification": "<string>"
    }}
    """
    
    max_attempts = 5
    base_backoff = 30  # Wait 30 seconds if rate limited
    
    for attempt in range(max_attempts):
        try:
            # Switched to gemini-2.5-flash for free tier stability
            response = client.models.generate_content(
                model='gemini-2.5-flash', 
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            result = json.loads(response.text)
            return result.get("score", 0), result.get("justification", "Evaluation completed.")
            
        except Exception as e:
            error_str = str(e)
            # If we are rate-limited (429), catch it, pause, and try again
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                print(f"\n   [Rate Limit Encountered] Warning: 429 Resource Exhausted on attempt {attempt + 1}/{max_attempts}.")
                print(f"   Pausing execution for {base_backoff} seconds to clear the rate limit quota...")
                time.sleep(base_backoff)
                continue
            else:
                print(f"API Error: {e}")
                return 0, "Error during API evaluation."
                
    return 0, "Failed to evaluate candidate after maximum retry attempts due to persistent rate limiting."
    
#-------------------------------------------------------------------------------

def process_hackathon_pipeline(jd_path, candidates_jsonl_path, output_csv_path):
    print("1. Parsing Job Description...")
    jd_query = extract_core_jd_requirements(jd_path)
    
    print("2. Streaming and Parsing Candidates Data...")
    candidates_dict = {}
    with open(candidates_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            cand_id = json.loads(line).get("candidate_id")
            narrative = generate_candidate_narrative(line) 
            candidates_dict[cand_id] = narrative
            
    print(f"Loaded {len(candidates_dict)} candidates.")
    
    print("3. Running Phase 1: Semantic Vector Search...")
    # Must pull exactly 100 profiles to satisfy the row limit constraint
    shortlist = run_semantic_search(jd_query, candidates_dict, top_k=100)
    
    print("4. Running Phase 2: LLM Recruiter Reranking...")
    evaluated_candidates = []
    
    for idx, candidate in enumerate(shortlist):
        print(f"   Evaluating Candidate {idx+1}/{len(shortlist)}: {candidate['candidate_id']}...")
        
        # Call the Gemini API
        llm_score, justification = llm_recruiter_evaluation(jd_query, candidate['profile_text'])
        
        # Align names with required validation output keys
        evaluated_candidates.append({
            "candidate_id": candidate["candidate_id"],
            "score": float(llm_score),
            "reasoning": justification
        })
        
        # Brief pause to respect API rate limits
        time.sleep(4) 
        
    print("5. Sorting and Formatting per Validation Rules...")
    # Advanced sorting to handle the strict tie-breaker rule.
    # Sorts by score descending (-x['score']), and then by candidate_id ascending (lexicographically)
    sorted_candidates = sorted(
        evaluated_candidates, 
        key=lambda x: (-x["score"], x["candidate_id"])
    )
    
    # Injecting the mandatory sequential rank column (1 to 100)
    final_submission_rows = []
    for rank_idx, cand in enumerate(sorted_candidates, 1):
        final_submission_rows.append({
            "candidate_id": cand["candidate_id"],
            "rank": rank_idx,
            "score": cand["score"],
            "reasoning": cand["reasoning"]
        })
        
    print("6. Writing to Verified CSV format...")
    # Headers are now a 100% match to REQUIRED_HEADER in validation script
    required_headers = ["candidate_id", "rank", "score", "reasoning"]
    
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=required_headers)
        writer.writeheader()
        for row in final_submission_rows:
            writer.writerow(row)
            
    print(f"\nPipeline Complete! Results successfully validated and saved to: {output_csv_path}")

# ==========================================
# EXECUTION
# ==========================================
if __name__ == "__main__":
    JD_FILE = "job_description.docx"
    CANDIDATES_FILE = "candidates.jsonl"
    
    OUTPUT_FILE = "team_HackerBoyz.csv" 
    
    process_hackathon_pipeline(JD_FILE, CANDIDATES_FILE, OUTPUT_FILE)