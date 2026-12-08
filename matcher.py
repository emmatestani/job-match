"""matcher.py: the "brain" of Job Match (no Streamlit in here).

Model:   sentence-transformers/all-MiniLM-L6-v2   (turns text into number vectors)
Dataset: keerthanshetty/resume-skill-extractor-dataset   (3,050 job postings with skills)

Idea: embed every posting's required skills once. To recommend a job, embed the
user's skills the same way and find the postings whose vectors are closest.
"""

import re

import numpy as np
import pandas as pd

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DATASET_ID = "keerthanshetty/resume-skill-extractor-dataset"

# Job titles in the data are messy ("Sr Staff Data Scientist Growth"), so we group
# them into a few broad "role families" using keywords. First match wins.
FAMILIES = [
    ("Data Scientist", ["data scientist", "data science"]),
    ("Data Engineer", ["data engineer", "etl", "big data"]),
    ("Machine Learning / AI", ["machine learning", "ml engineer", "ai engineer", "deep learning",
                               "nlp", "generative", "research scientist", "applied scientist"]),
    ("Data / Business Analyst", ["analyst", "analytics", "business intelligence"]),
    ("DevOps / Cloud", ["devops", "cloud", "sre", "site reliability", "infrastructure",
                        "platform engineer"]),
    ("Security", ["security", "cyber"]),
    ("Software Engineer", ["software", "developer", "backend", "back-end", "frontend",
                           "front-end", "full stack", "full-stack", "programmer"]),
]


def role_family(title):
    t = str(title).lower()
    for family, keywords in FAMILIES:
        if any(k in t for k in keywords):
            return family
    return "Other"


def load_model():
    from sentence_transformers import SentenceTransformer  # imported here so tests stay light

    return SentenceTransformer(MODEL_ID, device="cpu")


def load_jobs(model):
    """Download the dataset, clean it, and embed each posting's skills.

    Returns (dataframe, embeddings). Row i of the embeddings matches row i of the dataframe.
    """
    from datasets import load_dataset

    df = load_dataset(DATASET_ID, split="train").to_pandas()
    df["skills"] = df["required_skills"].map(
        lambda s: [str(x).strip() for x in list(s) if str(x).strip()]
    )
    df = df[df["skills"].map(len) > 0].reset_index(drop=True)
    df["skills_text"] = df["skills"].map(", ".join)
    df["family"] = df["title"].map(role_family)
    emb = model.encode(
        df["skills_text"].tolist(), batch_size=64,
        normalize_embeddings=True, show_progress_bar=False,
    )
    return df, emb


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def parse_skills(text):
    """'Python, SQL (newline) Docker' -> ['python', 'sql', 'docker']"""
    parts = [p.strip().lower() for line in text.splitlines() for p in line.split(",")]
    return [p for p in parts if p]


def mentions(haystack, needle):
    """True if `needle` appears in `haystack` as a whole word (so 'r' doesn't match 'pytorch')."""
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack, flags=re.I) is not None


def split_skills(job_skills, mine):
    """Split a posting's skills into (ones you have, ones you'd need to learn)."""
    have, missing = [], []
    for skill in job_skills:
        if any(mentions(skill, m) or mentions(m, skill) for m in mine):
            have.append(skill)
        else:
            missing.append(skill)
    return have, missing


def vote(sims, families, k=15):
    """Look at the k most similar postings; each votes for its role family,
    weighted by similarity. Returns ([(family, share), ...] best first, top_indices)."""
    top_idx = np.argsort(-sims)[:k]
    totals = {}
    for j in top_idx:
        totals[families[j]] = totals.get(families[j], 0.0) + max(float(sims[j]), 0.0)
    total = sum(totals.values()) or 1.0
    ranking = sorted(((f, v / total) for f, v in totals.items()), key=lambda x: -x[1])
    return ranking, top_idx


def leave_one_out(emb, families, idx, k=15):
    """For each posting in idx: hide it, predict its role family from its skills alone.

    Returns (predictions from the k-vote, predictions from the single nearest posting)."""
    sims = emb[idx] @ emb.T
    sims[np.arange(len(idx)), idx] = -np.inf  # a posting may not match itself
    vote_preds, top1_preds = [], []
    for row in sims:
        ranking, top_idx = vote(row, families, k)
        vote_preds.append(ranking[0][0])
        top1_preds.append(families[top_idx[0]])
    return vote_preds, top1_preds