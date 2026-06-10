import json
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

def generate_candidate_narrative(json_line):
    data = json.loads(json_line)
    profile = data.get("profile", {})
    narrative_parts = [
        f"Profile: {profile.get('current_title', 'Professional')} with {profile.get('years_of_experience', 0)} years experience.",
        f"Summary: {profile.get('summary', '')}"
    ]
    career = data.get("career_history", [])
    for job in career[:2]:
        narrative_parts.append(f"Role: {job.get('title')} at {job.get('company')}: {job.get('description')}")
    return " ".join(narrative_parts)

print("Loading model and computing candidate vectors...")
model = SentenceTransformer('all-MiniLM-L6-v2')

candidate_texts = []
with open("candidates.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            candidate_texts.append(generate_candidate_narrative(line))

print(f"Embedding {len(candidate_texts)} profiles...")
embeddings = model.encode(candidate_texts, show_progress_bar=True, batch_size=256)

# Save vectors locally so main.py can read them instantly
np.save("precomputed_embeddings.npy", embeddings)
print("Saved precomputed_embeddings.npy successfully!")