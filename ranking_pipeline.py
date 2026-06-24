import json
import numpy as np
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# 1. LOAD DATA
# ============================================================
candidates = []
with open('sample_inputs/candidates.jsonl', 'r', encoding='utf-8') as f:
    for line_num, line in enumerate(f, start=1):

        try:
            candidates.append(json.loads(line))

        except json.JSONDecodeError:
            print(f"Skipping corrupted candidate at line {line_num}")
            continue

print("Loaded:", len(candidates))

with open('sample_inputs/job_description.txt', 'r', encoding='utf-8') as f:
    job_description = f.read()

print(f"Loaded {len(candidates)} candidates")
print("Sample redrob_signals:", candidates[0].get('redrob_signals'))
print("Sample career_history[0]:", candidates[0]['career_history'][0])


# ============================================================
# DATASET INSPECTION — run before relying on any field
# ============================================================
print("\n--- DATASET INSPECTION ---")
print("candidates[0].keys()         :", candidates[0].keys())
print("candidates[0]['profile'].keys():", candidates[0]['profile'].keys())
print("candidates[0]['redrob_signals']:", candidates[0]['redrob_signals'])
print("candidates[0]['career_history'][0]:", candidates[0]['career_history'][0])
print("candidates[0]['profile']      :", candidates[0]['profile'])
print("--- END INSPECTION ---\n")


# ============================================================
# 2. PRE-FILTER: KEEP ONLY TECHNICALLY-RELEVANT CANDIDATES
#    (check last 2 roles, not 4)
# ============================================================
ai_relevant_terms = [
    'ai engineer', 'ml engineer', 'machine learning', 'data scientist',
    'nlp', 'search engineer', 'recommendation', 'ranking',
    'retrieval', 'applied scientist', 'computer vision', 'deep learning',
    'research scientist', 'software engineer', 'backend engineer',
    'data engineer', 'ai specialist', 'applied ml'
]

def is_technically_relevant(candidate):
    career = candidate.get('career_history', [])
    recent_titles = [job.get('title', '').lower() for job in career[:2]]
    return any(
        any(term in title for term in ai_relevant_terms)
        for title in recent_titles
    )

filtered_candidates = [c for c in candidates if is_technically_relevant(c)]
print(f"Filtered from {len(candidates)} to {len(filtered_candidates)}")


# ============================================================
# 3. EMBEDDINGS — bge-base (T4-friendly)
# ============================================================
def create_candidate_text(candidate):
    skills = " ".join(skill['name'] for skill in candidate.get('skills', []))
    experience = " ".join(job.get('description', '') for job in candidate.get('career_history', []))
    headline = candidate['profile'].get('headline', '')
    return f"{headline}\n\nSKILLS: {skills}\n\nEXPERIENCE: {experience}"

candidate_texts = [create_candidate_text(c) for c in filtered_candidates]

model = SentenceTransformer('BAAI/bge-base-en-v1.5')
print("BGE-base model loaded!")

query_instruction = "Represent this job description for retrieving relevant candidate profiles: "
job_embedding = model.encode(query_instruction + job_description, normalize_embeddings=True)

candidate_embeddings = model.encode(
    candidate_texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True
)

similarities = cosine_similarity([job_embedding], candidate_embeddings)[0]
print("Similarity range:", similarities.min(), "to", similarities.max())


# ============================================================
# 4. KEYWORD / TITLE DICTIONARIES
# ============================================================
retrieval_ranking_titles = [
    'search engineer', 'recommendation', 'ranking', 'retrieval',
    'information retrieval', 'search & discovery', 'search and discovery'
]

applied_ml_titles = [
    'ml engineer', 'machine learning engineer', 'ai engineer', 'data scientist',
    'applied scientist', 'applied ml', 'nlp engineer', 'ai research engineer'
]

product_companies_hint = [
    'swiggy', 'zomato', 'flipkart', 'paytm', 'ola', 'uber', 'meesho', 'nykaa',
    'cred', 'razorpay', 'phonepe', 'google', 'amazon', 'apple', 'microsoft',
    'adobe', 'salesforce', 'glance', 'unacademy', "byju's", 'dream11',
    'inmobi', 'freshworks', 'observe.ai', 'sarvam ai', 'krutrim', 'vedantu',
    'verloop.io', 'wysa', 'pharmeasy', 'haptik', 'aganitha', 'rephrase.ai',
    'niramai', 'upgrad', 'mad street den', 'genpact ai', 'locobuzz',
    'policybazaar', 'saarthi.ai', 'hcl'
]

services_firms = ['tcs', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini']

tier1_cities = ['bangalore', 'bengaluru', 'hyderabad', 'mumbai', 'delhi', 'gurgaon', 'gurugram', 'chennai']

# Critical vs secondary vector-DB terms
critical_vectordb_terms = ['faiss', 'qdrant', 'pinecone', 'milvus', 'weaviate', 'opensearch']
secondary_vectordb_terms = ['embeddings', 'embedding', 'hybrid search', 'bm25', 'vector search',
                             'vector database', 'sentence-transformers', 'sentence transformers',
                             'bge', 'e5']

# Strong vs weak eval terms
strong_eval_terms = ['ndcg', 'mrr', 'map']
weak_eval_terms = ['ctr', 'click-through rate', 'a/b test', 'a/b testing', 'ab test',
                    'offline evaluation', 'online evaluation', 'evaluation framework',
                    'precision@', 'recall@', 'offline-to-online']

llm_finetune_terms = [
    'lora', 'qlora', 'peft', 'fine-tun', 'finetun', 'rlhf', 'llm', 'large language model',
    'prompt engineering', 'rag', 'retrieval augmented generation'
]

hrtech_marketplace_terms = [
    'hr-tech', 'hrtech', 'recruiting', 'recruitment', 'hiring platform',
    'marketplace', 'job platform', 'talent', 'ats'
]

no_code_titles = ['manager', 'director', 'head of', 'vp', 'vice president', 'chief']
title_inflation_titles = ['principal', 'staff', 'distinguished', 'fellow']
research_only_titles = ['research scientist', 'researcher']

# CV disqualifier terms
cv_terms = ['computer vision', 'object detection', 'segmentation', 'image classification',
            'speech recognition', 'robotics']
search_terms = ['retrieval', 'ranking', 'search', 'recommendation', 'matching']

# Open-source / visibility terms
# NOTE: GitHub account alone is NOT a strong signal — removed bare 'github'
open_source_terms = [
    'open-source',
    'open source',
    'oss',
    'oss contributor',
    'maintainer',
    'contributor',
    'published paper',
    'arxiv',
    'conference',
    'speaker',
    'tech talk'
]


# ============================================================
# 5. FEATURE EXTRACTION
# ============================================================
def get_full_text(candidate):
    profile = candidate.get('profile', {})
    headline = profile.get('headline', '')
    summary = profile.get('summary', '')
    career = candidate.get('career_history', [])
    descs = " ".join(j.get('description', '') for j in career)
    skills = " ".join(s.get('name', '') for s in candidate.get('skills', []))
    return (headline + " " + summary + " " + descs + " " + skills).lower()


def factor1_retrieval_ranking(candidate):
    """30% — check title OR description for retrieval/ranking signal."""
    career = candidate.get('career_history', [])
    prod_keywords = ['deployed', 'production', 'shipped', 'launched', 'scaled', 'live']

    relevant_roles = 0
    prod_evidence = 0
    for job in career:
        title = job.get('title', '').lower()
        desc = job.get('description', '').lower()
        if (any(t in title for t in retrieval_ranking_titles)
                or any(t in desc for t in retrieval_ranking_titles)):
            relevant_roles += 1
            if any(k in desc for k in prod_keywords):
                prod_evidence += 1

    raw = relevant_roles * 0.3 + prod_evidence * 0.3
    return min(raw, 1.0), relevant_roles


def factor2_applied_ml_product(candidate):
    """20% — Applied ML at product companies."""
    career = candidate.get('career_history', [])
    if not career:
        return 0.0

    applied_count = 0
    product_company_count = 0
    services_only = True

    for job in career:
        title = job.get('title', '').lower()
        company = job.get('company', '').lower()
        if any(t in title for t in applied_ml_titles):
            applied_count += 1
        if any(p in company for p in product_companies_hint):
            product_company_count += 1
        if not any(s in company for s in services_firms):
            services_only = False

    if services_only:
        return 0.0

    raw = applied_count * 0.25 + product_company_count * 0.15
    return min(raw, 1.0)


def factor3_embeddings_vectordb(candidate):
    """15% — critical vector-DB terms weighted much higher than generic ones."""
    text = get_full_text(candidate)
    critical_hits = sum(1 for t in critical_vectordb_terms if t in text)
    secondary_hits = sum(1 for t in secondary_vectordb_terms if t in text)

    score = critical_hits * 0.5 + secondary_hits * 0.15
    return min(score, 1.0)


def factor4_eval_frameworks(candidate):
    """10% — strong eval terms (NDCG/MRR/MAP) weighted much higher than weak (CTR/AB)."""
    text = get_full_text(candidate)
    strong_hits = sum(1 for t in strong_eval_terms if t in text)
    weak_hits = sum(1 for t in weak_eval_terms if t in text)

    score = strong_hits * 0.5 + weak_hits * 0.15
    return min(score, 1.0)


def factor5_recent_coding(candidate):
    """8% — Python + production coding in last 18 months."""
    career = candidate.get('career_history', [])
    if not career:
        return 0.0
    latest_title = career[0].get('title', '').lower()

    if any(t in latest_title for t in no_code_titles + title_inflation_titles):
        return 0.0

    skills_text = " ".join(s.get('name','').lower() for s in candidate.get('skills', []))
    if 'python' in skills_text:
        return 1.0
    return 0.6


def factor6_behavioral_availability(candidate):
    """7% — use last_active_date / days_since_last_active + notice_period_days from redrob_signals."""
    signals = candidate.get('redrob_signals', {})
    response_rate = signals.get('recruiter_response_rate', 0.5)
    actively_looking = signals.get('open_to_opportunities', False)

    score = response_rate

    # Prefer days_since_last_active if present; fall back to computing from last_active_date
    days_inactive = signals.get('days_since_last_active', None)
    if days_inactive is None:
        last_active = signals.get('last_active_date')
        if last_active:
            try:
                days_inactive = (datetime.now() - datetime.strptime(last_active, "%Y-%m-%d")).days
            except (ValueError, TypeError):
                days_inactive = 0
        else:
            days_inactive = 0

    if days_inactive > 180:
        score *= 0.3
    elif days_inactive > 90:
        score *= 0.6

    if actively_looking:
        score = min(score + 0.2, 1.0)

    # Notice period bonus/penalty — only applied if field exists in dataset
    notice = signals.get('notice_period_days')
    if notice is not None:
        if notice <= 30:
            score += 0.03
        elif notice <= 60:
            score += 0.01
        else:
            score -= 0.02

    return max(min(score, 1.0), 0.0)


def factor7_career_stability(candidate):
    """5% — 3+ year intent, not a title-chaser."""
    career = candidate.get('career_history', [])
    if not career:
        return 0.5

    durations = [job.get('duration_months', 12) for job in career]
    avg_tenure = sum(durations) / len(durations)

    titles = [job.get('title', '').lower() for job in career]
    escalating = any(t in titles[0] for t in title_inflation_titles) and avg_tenure < 18

    if escalating:
        return 0.0
    if avg_tenure >= 24:
        return 1.0
    elif avg_tenure >= 18:
        return 0.7
    elif avg_tenure >= 12:
        return 0.4
    else:
        return 0.1


def factor8_llm_finetuning(candidate):
    """3% — LLM/fine-tuning experience."""
    text = get_full_text(candidate)
    hits = sum(1 for t in llm_finetune_terms if t in text)
    return min(hits / 2.0, 1.0)


def factor9_hrtech_marketplace(candidate):
    """2% — HR-tech / marketplace exposure."""
    text = get_full_text(candidate)
    career = candidate.get('career_history', [])
    companies = [j.get('company','').lower() for j in career]

    hits = sum(1 for t in hrtech_marketplace_terms if t in text)
    marketplace_company = any(c in ['naukri', 'indeed', 'linkedin', 'monster', 'redrob'] for c in companies)

    if marketplace_company:
        return 1.0
    return min(hits / 2.0, 1.0)


def factor_location(candidate):
    """Bonus for Pune/Noida (office locations), Tier-1 cities, or open-to-relocate.
    Only active if 'location' exists in profile AND 'open_to_relocate' exists in redrob_signals.
    Check DATASET INSPECTION output before relying on this factor."""
    profile = candidate.get('profile', {})
    location = profile.get('location', '').lower()

    signals = candidate.get('redrob_signals', {})
    open_to_relocate = signals.get('open_to_relocate', False)

    if 'pune' in location or 'noida' in location:
        return 0.10

    elif any(city in location for city in tier1_cities):
        return 0.05

    elif open_to_relocate:
        return 0.03

    return 0.0


# ============================================================
# 6. HARD DISQUALIFIERS
# ============================================================
def is_disqualified(candidate):
    career = candidate.get('career_history', [])
    if not career:
        return True

    profile = candidate.get('profile', {})
    headline = profile.get('headline', '').lower()
    companies = [job.get('company', '').lower() for job in career]
    text = get_full_text(candidate)

    # All-services-firm career
    if all(any(s in c for s in services_firms) for c in companies):
        return True

    # Pure research with zero applied/product signal
    if any(t in headline for t in research_only_titles):
        if factor2_applied_ml_product(candidate) == 0.0:
            return True

    # CV/speech/robotics with NO search/retrieval/ranking signal anywhere
    if any(t in text for t in cv_terms) and not any(t in text for t in search_terms):
        return True

    return False


# ============================================================
# 7. FINAL WEIGHTED SCORE
# ============================================================
WEIGHTS = {
    'f1': 0.30, 'f2': 0.20, 'f3': 0.15, 'f4': 0.10,
    'f5': 0.08, 'f6': 0.07, 'f7': 0.05, 'f8': 0.03, 'f9': 0.02,
}

def compute_score(candidate, semantic_sim):
    if is_disqualified(candidate):
        return -999.0, {}

    f1, relevant_roles = factor1_retrieval_ranking(candidate)
    f2 = factor2_applied_ml_product(candidate)
    f3 = factor3_embeddings_vectordb(candidate)
    f4 = factor4_eval_frameworks(candidate)
    f5 = factor5_recent_coding(candidate)
    f6 = factor6_behavioral_availability(candidate)
    f7 = factor7_career_stability(candidate)
    f8 = factor8_llm_finetuning(candidate)
    f9 = factor9_hrtech_marketplace(candidate)
    floc = factor_location(candidate)

    score = (
        f1 * WEIGHTS['f1'] + f2 * WEIGHTS['f2'] + f3 * WEIGHTS['f3'] +
        f4 * WEIGHTS['f4'] + f5 * WEIGHTS['f5'] + f6 * WEIGHTS['f6'] +
        f7 * WEIGHTS['f7'] + f8 * WEIGHTS['f8'] + f9 * WEIGHTS['f9']
    )

    # Reduced semantic weight
    score += semantic_sim * 0.03

    # Location bonus (safe: returns 0.0 if fields are missing)
    score += floc

    # Penalize "research" latest title with weak retrieval/ranking signal
    career = candidate.get('career_history', [])
    latest_title = career[0].get('title', '').lower() if career else ''
    if 'research' in latest_title and f1 < 0.5:
        score -= 0.08

    breakdown = {
        'f1_retrieval_ranking': round(f1, 3),
        'f2_applied_ml_product': round(f2, 3),
        'f3_embeddings_vectordb': round(f3, 3),
        'f4_eval_frameworks': round(f4, 3),
        'f5_recent_coding': round(f5, 3),
        'f6_behavioral': round(f6, 3),
        'f7_stability': round(f7, 3),
        'f8_llm_finetune': round(f8, 3),
        'f9_hrtech_marketplace': round(f9, 3),
        'f_location': round(floc, 3),
        'relevant_roles': relevant_roles,
        'semantic_sim': round(float(semantic_sim), 3),
    }
    return score, breakdown


# ============================================================
# 8. RUN SCORING
# ============================================================
final_scores = []
breakdowns = []

for i, candidate in enumerate(filtered_candidates):
    score, breakdown = compute_score(candidate, similarities[i])
    final_scores.append(score)
    breakdowns.append(breakdown)

top_indices = np.argsort(final_scores)[::-1][:30]

print("\n" + "=" * 80)
print("TOP 30 CANDIDATES (bge-base + tuned factor scoring)")
print("=" * 80)

for rank, idx in enumerate(top_indices, start=1):
    c = filtered_candidates[idx]
    b = breakdowns[idx]
    career_str = [(j.get('title'), j.get('company')) for j in c['career_history']]

    print(f"\n#{rank}")
    print(f"ID: {c['candidate_id']}")
    print(f"Headline: {c['profile']['headline']}")
    print(f"Score: {final_scores[idx]:.3f}")
    print(f"Breakdown: {b}")
    print(f"Career: {career_str}")
    print("-" * 60)
import pandas as pd

results = []
for rank, idx in enumerate(top_indices, start=1):
    c = filtered_candidates[idx]
    b = breakdowns[idx]
    results.append({
        'rank': rank,
        'candidate_id': c['candidate_id'],
        'name': c['profile'].get('name', ''),
        'headline': c['profile'].get('headline', ''),
        'score': round(final_scores[idx], 4),
        **b
    })

df = pd.DataFrame(results)
df.to_csv('ranked_candidates.csv', index=False)
print("Saved!")
df.head()