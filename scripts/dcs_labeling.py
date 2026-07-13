"""
Delta-Consistent Scoring (DCS) for self-supervised stance labeling.

Based on Tang & Yang (AAAI 2026) "Mind the Shift" methodology.
Uses temporal structure of consecutive MPS documents to infer
hawkish/dovish labels without manual annotation.
"""

import os
import csv
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
LABELED_DIR = Path(__file__).parent.parent / "data" / "labeled"

# Stance keywords (monetary policy domain)
HAWKISH_KEYWORDS = [
    "tightening", "tighten", "restrictive", "curb", "control inflation",
    "inflationary pressure", "price stability", "reduce liquidity",
    "higher interest rate", "policy rate increase", "contain inflation",
    "monetary restraint", "hawkish", " contractionary", "absorb liquidity",
    "manage inflation expectation", "inflation targeting", "anchor inflation"
]

DOVISH_KEYWORDS = [
    "easing", "loosening", "accommodative", "stimulate", "support growth",
    "lower interest rate", "policy rate decrease", "inject liquidity",
    "expansionary", "accommodate", "growth support", "credit expansion",
    "dovish", "support recovery", "boost investment", "facilitate credit",
    "economic stimulus", "lower reserve requirement"
]

NEUTRAL_KEYWORDS = [
    "monitor", "assess", "review", "evaluate", "observation",
    "outlook", "projection", "forecast", "data", "statistics"
]


def load_sentences() -> pd.DataFrame:
    """Load extracted sentences."""
    df = pd.read_csv(PROCESSED_DIR / "sentences.csv")
    # Filter to English only (Bengali summaries too thin)
    df = df[df["language"] == "en"].copy()
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} English sentences from {df['source_document'].nunique()} documents")
    return df


def get_document_chronology(df: pd.DataFrame) -> List[str]:
    """Get documents in chronological order."""
    # Extract period info and sort
    doc_periods = df.groupby("source_document").agg({
        "period": "first",
        "page": "max"  # rough proxy for document order within same period
    }).reset_index()
    
    # Manual chronological mapping for robustness
    period_to_year = {
        "Jan_2006": 2006.0, "Jul_2006": 2006.5,
        "Jan_2007": 2007.0, "Jul_2007": 2007.5,
        "Jan_2008": 2008.0, "Jul_2008": 2008.5,
        "Jan_2009": 2009.0, "JulDec_2009": 2009.5,
        "JanJun_2010": 2010.25, "JulDec_2010": 2010.75,
        "JanJun_2011": 2011.25, "JulDec_2011": 2011.75,
        "JanJun_2012": 2012.25, "JulDec_2012": 2012.75,
        "JanJun_2013": 2013.25, "JulDec_2013": 2013.75,
        "JanJun_2014": 2014.25, "JulDec_2014": 2014.75,
        "JanJun_2015": 2015.25, "JulDec_2015": 2015.75,
        "JanJun_2016": 2016.25, "JulDec_2016": 2016.75,
        "JanJun_2017": 2017.25, "JulDec_2017": 2017.75,
        "JanJun_2018": 2018.25, "JulDec_2018": 2018.75,
        "JanJun_2019": 2019.25,
        "FY_201920": 2019.75, "FY_202021": 2020.75,
        "FY_202122": 2021.75, "FY_202223": 2022.75,
        "JanJun_2023": 2023.25, "JulDec_2023": 2023.75,
        "JanJun_2024": 2024.25, "JulDec_2024": 2024.75,
        "JanJun_2025": 2025.25, "JulDec_2025": 2025.75,
        "JanJun_2026": 2026.25, "JulDec_2026": 2026.75,
    }
    
    doc_periods["year"] = doc_periods["period"].map(period_to_year)
    doc_periods = doc_periods.sort_values("year")
    
    return doc_periods["source_document"].tolist()


def compute_embeddings(df: pd.DataFrame, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> np.ndarray:
    """Compute sentence embeddings."""
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    sentences = df["text"].tolist()
    print(f"Computing embeddings for {len(sentences)} sentences...")
    
    embeddings = model.encode(
        sentences,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings


def keyword_stance_score(text: str) -> float:
    """Compute a keyword-based stance score as auxiliary signal."""
    text_lower = text.lower()
    
    hawkish_count = sum(1 for kw in HAWKISH_KEYWORDS if kw in text_lower)
    dovish_count = sum(1 for kw in DOVISH_KEYWORDS if kw in text_lower)
    
    total = hawkish_count + dovish_count
    if total == 0:
        return 0.0
    
    # Score: -1 (hawkish) to +1 (dovish)
    return (dovish_count - hawkish_count) / total


def compute_dcs_scores(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    doc_order: List[str],
    top_k: int = 20
) -> pd.DataFrame:
    """
    Delta-Consistent Scoring (DCS).
    
    For each consecutive document pair:
    1. Find top-k most similar sentences across documents
    2. Compute embedding deltas
    3. Use delta direction to infer stance shift
    """
    print("\n=== Running DCS Algorithm ===")
    
    # Group sentences by document
    doc_groups = {}
    for doc_name in doc_order:
        mask = df["source_document"] == doc_name
        indices = df.index[mask].tolist()
        doc_groups[doc_name] = indices
    
    # Initialize stance scores
    stance_scores = np.zeros(len(df))
    stance_labels = ["NEUTRAL"] * len(df)
    
    # Process consecutive document pairs
    valid_pairs = 0
    for i in range(len(doc_order) - 1):
        doc_t = doc_order[i]
        doc_t1 = doc_order[i + 1]
        
        idx_t = doc_groups.get(doc_t, [])
        idx_t1 = doc_groups.get(doc_t1, [])
        
        if not idx_t or not idx_t1:
            continue
        
        emb_t = embeddings[idx_t]
        emb_t1 = embeddings[idx_t1]
        
        # Compute cross-document similarity
        sim_matrix = cosine_similarity(emb_t, emb_t1)
        
        # Find top-k most similar sentence pairs
        for j in range(min(top_k, len(idx_t))):
            best_match_idx = np.argmax(sim_matrix[j])
            sim_score = sim_matrix[j, best_match_idx]
            
            if sim_score < 0.5:  # Skip low-similarity pairs
                continue
            
            # Compute embedding delta
            delta = emb_t1[best_match_idx] - emb_t[j]
            delta_magnitude = np.linalg.norm(delta)
            
            if delta_magnitude < 0.01:  # Skip negligible changes
                continue
            
            # Use keyword scoring as auxiliary signal
            text_t = df.loc[idx_t[j], "text"]
            text_t1 = df.loc[idx_t1[best_match_idx], "text"]
            
            score_t = keyword_stance_score(text_t)
            score_t1 = keyword_stance_score(text_t1)
            
            # Delta stance signal
            delta_stance = score_t1 - score_t
            
            # Update scores for changed sentences
            if abs(delta_stance) > 0.1:
                # Boost score for sentences that changed
                stance_scores[idx_t[j]] = delta_stance * 0.3
                stance_scores[idx_t1[best_match_idx]] = delta_stance * 0.5
                valid_pairs += 1
    
    print(f"Processed {valid_pairs} significant document transitions")
    
    # Add keyword-based scores as base signal
    keyword_scores = np.array([keyword_stance_score(t) for t in df["text"]])
    
    # Combine signals (keyword + DCS)
    combined_scores = 0.4 * keyword_scores + 0.6 * stance_scores
    
    # Clamp to [-1, 1]
    combined_scores = np.clip(combined_scores, -1.0, 1.0)
    
    # Assign labels based on thresholds
    labels = []
    for score in combined_scores:
        if score < -0.15:
            labels.append("HAWKISH")
        elif score > 0.15:
            labels.append("DOVISH")
        else:
            labels.append("NEUTRAL")
    
    df = df.copy()
    df["stance_score"] = combined_scores
    df["stance_label"] = labels
    
    # Statistics
    label_counts = pd.Series(labels).value_counts()
    print(f"\nLabel distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count} ({count/len(df)*100:.1f}%)")
    
    return df


def save_labeled_data(df: pd.DataFrame):
    """Save labeled sentences."""
    LABELED_DIR.mkdir(parents=True, exist_ok=True)
    
    output_path = LABELED_DIR / "sentences_labeled_dcs.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nSaved labeled data: {output_path}")
    
    # Also save a summary
    summary = {
        "total_sentences": len(df),
        "label_distribution": df["stance_label"].value_counts().to_dict(),
        "score_statistics": {
            "mean": float(df["stance_score"].mean()),
            "std": float(df["stance_score"].std()),
            "min": float(df["stance_score"].min()),
            "max": float(df["stance_score"].max())
        },
        "documents": df["source_document"].nunique()
    }
    
    summary_path = LABELED_DIR / "dcs_labeling_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")


def main():
    # Load data
    df = load_sentences()
    
    # Get document chronology
    doc_order = get_document_chronology(df)
    print(f"\nDocument chronology ({len(doc_order)} docs):")
    for i, doc in enumerate(doc_order[:5]):
        print(f"  {i+1}. {doc}")
    print("  ...")
    
    # Compute embeddings
    embeddings = compute_embeddings(df)
    
    # Run DCS
    labeled_df = compute_dcs_scores(df, embeddings, doc_order)
    
    # Save
    save_labeled_data(labeled_df)
    
    print("\n=== DCS Labeling Complete ===")


if __name__ == "__main__":
    main()
