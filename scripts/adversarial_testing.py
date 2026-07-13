#!/usr/bin/env python3
"""
Adversarial Testing — Stress Test on Hard Examples
===================================================
Creates sentences with mixed signals and tests DistilBERT vs FinBERT.
Reveals linguistic limitations without needing human labels.
"""

import json
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
BASE_DIR = SCRIPT_DIR.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "labeled"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# Adversarial Sentence Templates
# ──────────────────────────────────────────────

# Type 1: Mixed H/D signals in same sentence
MIXED_SIGNAL_SENTENCES = [
    # "inflation elevated" (H) + "growth slowing" (D)
    "While inflation remains elevated at 7.5 percent, GDP growth has slowed to 5.2 percent, reflecting weakening domestic demand.",
    "Core inflation continues to overshoot the target, yet the output gap has widened significantly, suggesting persistent slack in the economy.",
    "Price stability concerns persist due to supply-side factors, but private investment growth has decelerated sharply, raising downside risks.",
    "The committee remains vigilant against inflationary pressures, though the slowdown in credit growth indicates accommodative conditions may be warranted.",
    "Inflation expectations remain unanchored despite the disinflationary trend in global commodity prices and weakening consumer confidence.",
    "Although headline inflation has moderated, underlying price pressures remain firm, coinciding with a marked deterioration in business sentiment.",
    "The economy faces simultaneous challenges of above-target inflation and rising unemployment, creating a complex policy environment.",
    "Wage growth continues to outpace productivity gains, yet industrial production has contracted for three consecutive months.",
    "Food price inflation remains stubbornly high, while the trade deficit has widened on account of declining export competitiveness.",
    "Foreign exchange reserves have come under pressure from elevated import bills, even as domestic demand conditions point to slack.",
]

# Type 2: Negation and hedging
NEGATION_SENTENCES = [
    "The committee does not believe that tightening is necessary at this juncture, given the evolving growth-inflation dynamics.",
    "It would be premature to withdraw accommodation given the uncertain outlook, although inflation remains above the tolerance band.",
    "The stance is not intended to be accommodative, but rather to maintain adequate liquidity while containing price pressures.",
    "While we acknowledge that inflation has not yet returned to target, the committee sees no reason for additional tightening.",
    "The policy rate is not expected to change in the near term, unless upside risks to inflation materialize more forcefully.",
    "We are not yet in a position to declare victory on inflation, though the trajectory is moving in the right direction.",
    "The committee is not considering rate cuts at this stage, despite the moderation in economic activity.",
    "Although the inflation forecast has been revised upward, this does not necessarily imply a need for immediate policy action.",
    "The risks to the inflation outlook are not clearly tilted to either side, warranting a balanced approach.",
    "The committee does not see evidence of persistent demand-pull inflation, even as cost-push pressures remain elevated.",
]

# Type 3: Implicit stance (no explicit keywords)
IMPLICIT_STANCE_SENTENCES = [
    "The committee will continue to monitor developments closely and take appropriate action as needed to ensure price stability.",
    "The monetary policy stance remains consistent with the objective of maintaining macroeconomic stability.",
    "Liquidity conditions in the banking system are being closely monitored to ensure orderly market functioning.",
    "The committee reaffirms its commitment to the medium-term inflation target of 5 percent within a band of plus/minus 1 percent.",
    "Credit growth to the private sector has remained within the monetary program target, reflecting balanced demand-supply conditions.",
    "The external account position has improved moderately, supported by robust remittance inflows and a recovery in export earnings.",
    "The banking sector's capacity to absorb shocks has been strengthened through recent regulatory measures.",
    "The committee notes the gradual normalization of global financial conditions and their potential spillover effects.",
    "Domestic financial conditions remain supportive of economic activity, with the weighted average lending rate broadly stable.",
    "The committee will maintain its data-dependent approach to policy decisions, ensuring flexibility in response to evolving conditions.",
]

# Type 4: Historical context shift (same words, different meaning over time)
TEMPORAL_SHIFT_SENTENCES = [
    # These are real patterns from central bank communication
    "The committee decided to maintain the policy rate at its current level, reflecting the current macroeconomic outlook.",
    "In light of the evolving situation, the committee will continue to assess the balance of risks.",
    "The monetary policy stance will remain accommodative as long as the output gap persists.",
    "The committee will withdraw the extraordinary support measures introduced during the crisis in a gradual and orderly manner.",
    "Price stability remains the overriding objective of monetary policy, and the committee will take all necessary actions.",
    "The committee recognizes the trade-off between supporting growth and containing inflation.",
    "Liquidity management operations will be calibrated to ensure adequate credit flow to productive sectors.",
    "The committee will maintain its forward guidance to anchor inflation expectations at the target level.",
    "The external sector outlook has improved, but risks from geopolitical developments remain.",
    "The committee will closely monitor the pass-through of exchange rate movements to domestic prices.",
]

# Type 5: Adversarial with numerical anchors
NUMERICAL_SENTENCES = [
    "Inflation at 7.5 percent is significantly above the 5 percent target, while GDP growth at 5.2 percent is below the 7 percent potential.",
    "The output gap is estimated at -1.2 percent of GDP, while core inflation remains elevated at 6.8 percent.",
    "Credit growth has decelerated to 8.5 percent from 12.3 percent a year ago, while headline inflation has moderated from 9.1 percent to 7.5 percent.",
    "Foreign exchange reserves have declined by 15 percent year-on-year, while the current account deficit has widened to 2.1 percent of GDP.",
    "The unemployment rate has risen to 5.3 percent from 4.2 percent, while wage growth remains elevated at 9.8 percent.",
    "The real effective exchange rate has appreciated by 5.2 percent, while export growth has slowed to 3.1 percent.",
    "Private sector credit growth at 9.2 percent is below the program target of 12 percent, while inflation at 7.5 percent exceeds the 5 percent target.",
    "The fiscal deficit has widened to 4.8 percent of GDP, while public debt has risen to 38 percent of GDP.",
    "Inflation expectations have risen to 8.2 percent from 6.5 percent, while the policy rate remains at 6.0 percent.",
    "The current account deficit has narrowed to 1.5 percent of GDP, while capital flows have strengthened by 20 percent.",
]

ALL_ADVERSARIAL = (
    MIXED_SIGNAL_SENTENCES
    + NEGATION_SENTENCES
    + IMPLICIT_STANCE_SENTENCES
    + TEMPORAL_SHIFT_SENTENCES
    + NUMERICAL_SENTENCES
)

CATEGORY_LABELS = {
    "mixed": "Mixed H/D Signals",
    "negation": "Negation & Hedging",
    "implicit": "Implicit Stance",
    "temporal": "Temporal Shift",
    "numerical": "Numerical Anchors",
}


def get_category(idx: int) -> str:
    """Map sentence index to category."""
    n = len(MIXED_SIGNAL_SENTENCES)
    if idx < n:
        return "mixed"
    idx -= n
    n = len(NEGATION_SENTENCES)
    if idx < n:
        return "negation"
    idx -= n
    n = len(IMPLICIT_STANCE_SENTENCES)
    if idx < n:
        return "implicit"
    idx -= n
    n = len(TEMPORAL_SHIFT_SENTENCES)
    if idx < n:
        return "temporal"
    return "numerical"


# ──────────────────────────────────────────────
# DCS Keyword Classifier (reference)
# ──────────────────────────────────────────────
HAWKISH_KEYWORDS = [
    "tightening", "tighten", "restrictive", "elevated inflation",
    "inflationary pressures", "rate hike", "raise rates", "increase rates",
    "hawkish", "overheating", "price stability", "inflation expectations",
    "anchor inflation", "withdrawal of accommodation", "normalize policy",
    "policy normalization", "reduce accommodation", "less accommodative",
    "persistent inflation", "core inflation", "upside risks to inflation",
    "inflation above target", "gradual tightening", "further rate increases",
    "additional tightening", "resolute", "vigilant", "remain vigilant",
    "strong vigilance", "inflation remains above", "above tolerance",
    "above target", "calibrated monetary policy action",
    "contain inflationary pressures",
]

DOVISH_KEYWORDS = [
    "accommodative", "accommodate", "easing", "stimulus", "support growth",
    "support the economy", "dovish", "rate cut", "cut rates", "lower rates",
    "reduce rates", "policy support", "economic support", "downside risks",
    "growth slowdown", "weak growth", "recession", "deflation",
    "below target", "undershoot target", "slack", "output gap",
    "accommodate growth", "revive growth", "support recovery",
    "continue with accommodative", "remain accommodative", "extraordinary",
    "unprecedented support", "maintain accommodation", "policy levers",
    "stimulate", "spur growth", "boost growth", "growth supportive",
    "benign inflation", "inflation below target", "well below target",
    "change stance to accommodative", "easing cycle", "policy pivot",
]


def classify_dcs(sentence: str) -> tuple[str, int, int]:
    """Classify using DCS keywords. Returns (label, hawk_count, dove_count)."""
    lower = sentence.lower()
    hawk = sum(1 for kw in HAWKISH_KEYWORDS if kw.lower() in lower)
    dove = sum(1 for kw in DOVISH_KEYWORDS if kw.lower() in lower)
    if hawk > dove:
        return "HAWKISH", hawk, dove
    elif dove > hawk:
        return "DOVISH", dove, hawk
    return "NEUTRAL", hawk, dove


# ──────────────────────────────────────────────
# DistilBERT Inference (local model)
# ──────────────────────────────────────────────
def load_distilbert():
    """Load the trained DistilBERT model if available."""
    model_path = BASE_DIR / "models" / "best_model"
    if not model_path.exists():
        print("  Warning: DistilBERT model not found at", model_path)
        return None, None

    try:
        import torch
        from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_path))
        model = DistilBertForSequenceClassification.from_pretrained(str(model_path))
        model = model.to(device)
        model.eval()
        return model, tokenizer, device
    except Exception as e:
        print(f"  Warning: could not load DistilBERT: {e}")
        return None, None, None


def predict_distilbert(texts, model, tokenizer, device, batch_size=32):
    """Run DistilBERT inference on a list of texts."""
    import torch

    all_preds = []
    all_probs = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    label_map = {0: "HAWKISH", 1: "DOVISH", 2: "NEUTRAL"}
    return [label_map[p] for p in all_preds], all_probs


# ──────────────────────────────────────────────
# FinBERT Inference (if available)
# ──────────────────────────────────────────────
def load_finbert():
    """Try to load FinBERT from HuggingFace cache."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        model = model.to(device)
        model.eval()
        return model, tokenizer, device
    except Exception as e:
        print(f"  Warning: could not load FinBERT: {e}")
        return None, None, None


def predict_finbert(texts, model, tokenizer, device, batch_size=32):
    """Run FinBERT inference (3-class: positive/negative/neutral → H/D/N mapping)."""
    import torch

    all_preds = []
    all_probs = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    # FinBERT labels: 0=positive, 1=negative, 2=neutral
    # Map: positive→HAWKISH (hawkish is "positive" for rates), negative→DOVISH, neutral→NEUTRAL
    label_map = {0: "HAWKISH", 1: "DOVISH", 2: "NEUTRAL"}
    return [label_map[p] for p in all_preds], all_probs


# ──────────────────────────────────────────────
# Analysis
# ──────────────────────────────────────────────
def analyze_keyword_patterns():
    """Analyze which keywords fire on adversarial sentences."""
    results = []
    for idx, sent in enumerate(ALL_ADVERSARIAL):
        cat = get_category(idx)
        lower = sent.lower()
        hawk_hits = [kw for kw in HAWKISH_KEYWORDS if kw.lower() in lower]
        dove_hits = [kw for kw in DOVISH_KEYWORDS if kw.lower() in lower]
        label, h, d = classify_dcs(sent)
        results.append({
            "index": idx,
            "category": cat,
            "sentence": sent[:120] + "..." if len(sent) > 120 else sent,
            "dcs_label": label,
            "hawk_keywords": hawk_hits,
            "dove_keywords": dove_hits,
            "hawk_count": h,
            "dove_count": d,
        })
    return results


def main():
    print("=" * 70)
    print("  Adversarial Testing — Stress Test on Hard Examples")
    print("=" * 70)
    print()

    # ── 1. DCS keyword analysis ──
    print("[1/4] Analyzing DCS keyword patterns on adversarial sentences …")
    keyword_results = analyze_keyword_patterns()

    # Summary by category
    cat_counts = {}
    for r in keyword_results:
        cat = r["category"]
        if cat not in cat_counts:
            cat_counts[cat] = {"total": 0, "neutral": 0, "hawkish": 0, "dovish": 0}
        cat_counts[cat]["total"] += 1
        cat_counts[cat][r["dcs_label"].lower()] += 1

    print("\n  DCS Classification of Adversarial Sentences:")
    print(f"  {'Category':<25s} {'Total':>5s} {'H':>5s} {'D':>5s} {'N':>5s}")
    print("  " + "-" * 50)
    for cat, counts in cat_counts.items():
        print(f"  {CATEGORY_LABELS.get(cat, cat):<25s} {counts['total']:>5d} "
              f"{counts['hawkish']:>5d} {counts['dovish']:>5d} {counts['neutral']:>5d}")

    # ── 2. DistilBERT analysis ──
    print("\n[2/4] Running DistilBERT on adversarial sentences …")
    dbert_model, dbert_tokenizer, dbert_device = load_distilbert()

    dbert_results = []
    if dbert_model is not None:
        texts = [s for s in ALL_ADVERSARIAL]
        preds, probs = predict_distilbert(texts, dbert_model, dbert_tokenizer, dbert_device)

        cat_dbert = {}
        for idx, (sent, pred) in enumerate(zip(ALL_ADVERSARIAL, preds)):
            cat = get_category(idx)
            if cat not in cat_dbert:
                cat_dbert[cat] = {"total": 0, "H": 0, "D": 0, "N": 0}
            cat_dbert[cat]["total"] += 1
            cat_dbert[cat][pred[0]] += 1

            dbert_results.append({
                "index": idx,
                "category": cat,
                "sentence": sent[:120] + "..." if len(sent) > 120 else sent,
                "distilbert_pred": pred,
                "dcs_label": keyword_results[idx]["dcs_label"],
            })

        print("\n  DistilBERT Predictions on Adversarial Sentences:")
        print(f"  {'Category':<25s} {'Total':>5s} {'H':>5s} {'D':>5s} {'N':>5s}")
        print("  " + "-" * 50)
        for cat, counts in cat_dbert.items():
            print(f"  {CATEGORY_LABELS.get(cat, cat):<25s} {counts['total']:>5d} "
                  f"{counts['H']:>5d} {counts['D']:>5d} {counts['N']:>5d}")
    else:
        print("  Skipped (model not found)")

    # ── 3. FinBERT analysis ──
    print("\n[3/4] Running FinBERT on adversarial sentences …")
    fbert_model, fbert_tokenizer, fbert_device = load_finbert()

    fbert_results = []
    if fbert_model is not None:
        texts = [s for s in ALL_ADVERSARIAL]
        preds, probs = predict_finbert(texts, fbert_model, fbert_tokenizer, fbert_device)

        cat_fbert = {}
        for idx, (sent, pred) in enumerate(zip(ALL_ADVERSARIAL, preds)):
            cat = get_category(idx)
            if cat not in cat_fbert:
                cat_fbert[cat] = {"total": 0, "H": 0, "D": 0, "N": 0}
            cat_fbert[cat]["total"] += 1
            cat_fbert[cat][pred[0]] += 1

            fbert_results.append({
                "index": idx,
                "category": cat,
                "sentence": sent[:120] + "..." if len(sent) > 120 else sent,
                "finbert_pred": pred,
                "dcs_label": keyword_results[idx]["dcs_label"],
            })

        print("\n  FinBERT Predictions on Adversarial Sentences:")
        print(f"  {'Category':<25s} {'Total':>5s} {'H':>5s} {'D':>5s} {'N':>5s}")
        print("  " + "-" * 50)
        for cat, counts in cat_fbert.items():
            print(f"  {CATEGORY_LABELS.get(cat, cat):<25s} {counts['total']:>5d} "
                  f"{counts['H']:>5d} {counts['D']:>5d} {counts['N']:>5d}")
    else:
        print("  Skipped (model not available)")

    # ── 4. Comparison and visualization ──
    print("\n[4/4] Generating comparison analysis …")

    # Build comparison data
    comparison = {
        "n_adversarial_sentences": len(ALL_ADVERSARIAL),
        "categories": {},
        "keyword_analysis": keyword_results,
        "distilbert_results": dbert_results,
        "finbert_results": fbert_results,
    }

    for cat, cat_label in CATEGORY_LABELS.items():
        cat_kws = [r for r in keyword_results if r["category"] == cat]
        cat_dbert = [r for r in dbert_results if r["category"] == cat] if dbert_results else []
        cat_fbert = [r for r in fbert_results if r["category"] == cat] if fbert_results else []

        # DCS majority label
        dcs_labels = [r["dcs_label"] for r in cat_kws]
        dcs_majority = max(set(dcs_labels), key=dcs_labels.count) if dcs_labels else "N/A"

        # DistilBERT majority label
        dbert_labels = [r["distilbert_pred"] for r in cat_dbert] if cat_dbert else []
        dbert_majority = max(set(dbert_labels), key=dbert_labels.count) if dbert_labels else "N/A"

        # FinBERT majority label
        fbert_labels = [r["finbert_pred"] for r in cat_fbert] if cat_fbert else []
        fbert_majority = max(set(fbert_labels), key=fbert_labels.count) if fbert_labels else "N/A"

        comparison["categories"][cat] = {
            "label": cat_label,
            "n_sentences": len(cat_kws),
            "dcs_majority": dcs_majority,
            "distilbert_majority": dbert_majority,
            "finbert_majority": fbert_majority,
            "dcs_label_distribution": {l: dcs_labels.count(l) for l in ["HAWKISH", "DOVISH", "NEUTRAL"]},
            "distilbert_distribution": {l: dbert_labels.count(l) for l in ["HAWKISH", "DOVISH", "NEUTRAL"]} if dbert_labels else {},
            "finbert_distribution": {l: fbert_labels.count(l) for l in ["HAWKISH", "DOVISH", "NEUTRAL"]} if fbert_labels else {},
        }

    # ── Visualization ──
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    cats = list(CATEGORY_LABELS.values())
    cat_keys = list(CATEGORY_LABELS.keys())

    # DCS distribution
    ax = axes[0]
    dcs_h = [comparison["categories"][c]["dcs_label_distribution"].get("HAWKISH", 0) for c in cat_keys]
    dcs_d = [comparison["categories"][c]["dcs_label_distribution"].get("DOVISH", 0) for c in cat_keys]
    dcs_n = [comparison["categories"][c]["dcs_label_distribution"].get("NEUTRAL", 0) for c in cat_keys]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, dcs_h, w, label="HAWKISH", color="#D6604D", alpha=0.85)
    ax.bar(x, dcs_n, w, label="NEUTRAL", color="#BABABA", alpha=0.85)
    ax.bar(x + w, dcs_d, w, label="DOVISH", color="#4393C3", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("DCS Keyword Classifier")
    ax.legend(fontsize=9)

    # DistilBERT distribution
    if dbert_results:
        ax = axes[1]
        db_h = [comparison["categories"][c]["distilbert_distribution"].get("HAWKISH", 0) for c in cat_keys]
        db_d = [comparison["categories"][c]["distilbert_distribution"].get("DOVISH", 0) for c in cat_keys]
        db_n = [comparison["categories"][c]["distilbert_distribution"].get("NEUTRAL", 0) for c in cat_keys]
        ax.bar(x - w, db_h, w, label="HAWKISH", color="#D6604D", alpha=0.85)
        ax.bar(x, db_n, w, label="NEUTRAL", color="#BABABA", alpha=0.85)
        ax.bar(x + w, db_d, w, label="DOVISH", color="#4393C3", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Count")
        ax.set_title("DistilBERT Predictions")
        ax.legend(fontsize=9)
    else:
        axes[1].text(0.5, 0.5, "DistilBERT\nnot available", ha="center", va="center", fontsize=14)
        axes[1].set_title("DistilBERT Predictions")

    # FinBERT distribution
    if fbert_results:
        ax = axes[2]
        fb_h = [comparison["categories"][c]["finbert_distribution"].get("HAWKISH", 0) for c in cat_keys]
        fb_d = [comparison["categories"][c]["finbert_distribution"].get("DOVISH", 0) for c in cat_keys]
        fb_n = [comparison["categories"][c]["finbert_distribution"].get("NEUTRAL", 0) for c in cat_keys]
        ax.bar(x - w, fb_h, w, label="HAWKISH", color="#D6604D", alpha=0.85)
        ax.bar(x, fb_n, w, label="NEUTRAL", color="#BABABA", alpha=0.85)
        ax.bar(x + w, fb_d, w, label="DOVISH", color="#4393C3", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Count")
        ax.set_title("FinBERT Predictions")
        ax.legend(fontsize=9)
    else:
        axes[2].text(0.5, 0.5, "FinBERT\nnot available", ha="center", va="center", fontsize=14)
        axes[2].set_title("FinBERT Predictions")

    fig.suptitle("Adversarial Testing — Model Behavior on Hard Sentences", fontsize=14, y=1.02)
    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_adversarial_testing.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fig_path}")

    # Save results
    out_path = OUTPUT_DIR / "adversarial_testing.json"
    with open(out_path, "w") as fh:
        json.dump(comparison, fh, indent=2, default=str)
    print(f"  Saved {out_path}")

    print()
    print("=" * 70)
    print("  Analysis complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
