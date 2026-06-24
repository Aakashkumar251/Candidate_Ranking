# AI-Powered Candidate Discovery & Intelligent Ranking System

## Overview

An AI-powered candidate ranking system that intelligently matches candidate profiles with job descriptions using semantic embeddings, feature engineering, and weighted scoring.

Instead of relying only on keyword matching, the system combines semantic similarity with multiple hiring signals such as retrieval experience, applied ML expertise, vector database knowledge, recruiter behavior, career stability, and HR-tech exposure.

This project was developed as part of the Redrob AI Intelligent Candidate Discovery & Ranking Challenge.

---

## Features

- Semantic candidate-job matching using BGE embeddings
- Cosine similarity based retrieval
- Multi-factor weighted ranking engine
- Production retrieval/ranking detection
- Applied ML and product company scoring
- Vector database and hybrid search expertise detection
- Evaluation framework detection (NDCG, MRR, MAP)
- Behavioral scoring using recruiter response rate and activity
- Career stability analysis
- Hard disqualification rules
- CSV export of Top Ranked Candidates

---

## Tech Stack

- Python
- Sentence Transformers
- BGE-base-en-v1.5
- Scikit-learn
- NumPy
- Pandas

---

## Ranking Pipeline

Job Description
        │
        ▼
Semantic Embedding (BGE)
        │
        ▼
Cosine Similarity
        │
        ▼
Feature Engineering
        │
        ├── Retrieval Experience
        ├── Applied ML
        ├── Vector Database
        ├── Evaluation Frameworks
        ├── Python Coding
        ├── Behavioral Signals
        ├── Career Stability
        ├── LLM Experience
        └── HR-Tech Experience
        │
        ▼
Weighted Ranking Score
        │
        ▼
Top Candidate Ranking

---

## Output

The pipeline generates

- Ranked Top Candidates
- Score Breakdown
- ranked_candidates.csv

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python ranking_pipeline.py
```

---

## Project Structure

```
AI-Candidate-Ranking-System
│
├── ranking_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
└── ranked_candidates.csv
```

---
    
## Dataset

The original dataset used for the hackathon is proprietary and is not included in this repository.

A small sample dataset is provided for demonstration purposes.


## Future Improvements

- Cross Encoder Re-ranking
- Learning-to-Rank Models
- XGBoost Ranker
- LightGBM Ranker
- FAISS Indexing
- Vector Database Integration
- Streamlit Dashboard

---

## Author

Aakash Kumar