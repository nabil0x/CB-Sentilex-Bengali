"""
Temporal Stability Analysis
===========================
Verify that the DCS labeling + DistilBERT classifier is stable across time
periods, not overfitting to a specific era.

Four analyses:
  1. Temporal Train/Test Split      — early (2006-2015) vs recent (2016-2026)
  2. Rolling Window Stability        — train on data before Y, test on Y
  3. Keyword Stability Over Time     — DCS keyword counts per half-decade
  4. Document-Level Stability        — per-doc agreement between DCS & predicted

Usage:
    python3 src/temporal_stability.py

Outputs:
    data/labeled/temporal_stability.json   — full results as JSON
    figures/fig_temporal_stability.png     — 3-panel publication figure
"""

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    plt.style.use("ggplot")

# ──────────────────────────────────────────────
# Paths — resolve project root from script location
# ──────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).parent.resolve()
BASE_DIR = _SCRIPT_DIR.parent  # project root
DATA_DIR = BASE_DIR / "data" / "labeled"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
LABEL2ID = {"HAWKISH": 0, "DOVISH": 1, "NEUTRAL": 2}
ID2LABEL = {0: "HAWKISH", 1: "DOVISH", 2: "NEUTRAL"}
TARGET_NAMES = ["HAWKISH", "DOVISH", "NEUTRAL"]
SEED = 42


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy numeric types."""

    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)

# DCS Keyword Lexicon (matches cross_bank_analysis.py)
HAWKISH_KEYWORDS = [
    "tightening",
    "tighten",
    "restrictive",
    "elevated inflation",
    "inflationary pressures",
    "rate hike",
    "raise rates",
    "increase rates",
    "hawkish",
    "overheating",
    "price stability",
    "inflation expectations",
    "anchor inflation",
    "withdrawal of accommodation",
    "normalize policy",
    "policy normalization",
    "reduce accommodation",
    "less accommodative",
    "persistent inflation",
    "core inflation",
    "upside risks to inflation",
    "inflation above target",
    "gradual tightening",
    "further rate increases",
    "additional tightening",
    "resolute",
    "vigilant",
    "remain vigilant",
    "strong vigilance",
    "inflation remains above",
    "above tolerance",
    "above target",
    "calibrated monetary policy action",
    "contain inflationary pressures",
]

DOVISH_KEYWORDS = [
    "accommodative",
    "accommodate",
    "easing",
    "stimulus",
    "support growth",
    "support the economy",
    "dovish",
    "rate cut",
    "cut rates",
    "lower rates",
    "reduce rates",
    "policy support",
    "economic support",
    "downside risks",
    "growth slowdown",
    "weak growth",
    "recession",
    "deflation",
    "below target",
    "undershoot target",
    "slack",
    "output gap",
    "accommodate growth",
    "revive growth",
    "support recovery",
    "continue with accommodative",
    "remain accommodative",
    "extraordinary",
    "unprecedented support",
    "maintain accommodation",
    "policy levers",
    "stimulate",
    "spur growth",
    "boost growth",
    "growth supportive",
    "benign inflation",
    "inflation below target",
    "well below target",
    "change stance to accommodative",
    "easing cycle",
    "policy pivot",
]

HALF_DECADES = [
    ("2006-2010", 2006, 2010),
    ("2011-2015", 2011, 2015),
    ("2016-2020", 2016, 2020),
    ("2021-2026", 2021, 2026),
]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def extract_year(source_document: str) -> int | None:
    """Extract the first 4-digit year from a source_document filename."""
    m = re.search(r"(\d{4})", str(source_document))
    return int(m.group(1)) if m else None


def train_tfidf_lr(X_train, y_train, X_test, y_test, class_weight="balanced"):
    """Train a TF-IDF + LogisticRegression classifier and return metrics."""
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    X_train_vec = vec.fit_transform(X_train)
    X_test_vec = vec.transform(X_test)

    lr = LogisticRegression(
        max_iter=1000, class_weight=class_weight, random_state=SEED, n_jobs=-1
    )
    lr.fit(X_train_vec, y_train)
    y_pred = lr.predict(X_test_vec)

    report = classification_report(
        y_test, y_pred, target_names=TARGET_NAMES, output_dict=True, zero_division=0
    )
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "hawkish_f1": report.get("HAWKISH", {}).get("f1-score", 0),
        "dovish_f1": report.get("DOVISH", {}).get("f1-score", 0),
        "neutral_f1": report.get("NEUTRAL", {}).get("f1-score", 0),
        "confusion_matrix": cm,
        "support_test": len(y_test),
    }


def count_keyword_matches(texts: pd.Series, keywords: list[str]) -> np.ndarray:
    """For each text, count how many of the given keywords appear (case-insensitive)."""
    counts = np.zeros(len(texts), dtype=int)
    for kw in keywords:
        kw_lower = kw.lower()
        counts += texts.str.lower().str.contains(kw_lower, regex=False).to_numpy()
    return counts


# ──────────────────────────────────────────────
# Load & Prepare Data
# ──────────────────────────────────────────────
def load_and_prepare() -> pd.DataFrame:
    """Load sentences_classified.csv, parse years, return clean dataframe."""
    df = pd.read_csv(DATA_DIR / "sentences_classified.csv")

    # Parse year from source_document filename
    df["year"] = df["source_document"].apply(extract_year)

    # Drop rows with missing critical fields
    before = len(df)
    df = df.dropna(subset=["year", "text", "stance_label"])
    df = df[df["stance_label"].isin(LABEL2ID)]
    df["year"] = df["year"].astype(int)
    df["label_id"] = df["stance_label"].map(LABEL2ID)

    print(f"Loaded {len(df)} sentences (dropped {before - len(df)} invalid rows)")
    print(f"  Year range: {df['year'].min()}–{df['year'].max()}")
    print(
        f"  Label distribution: {df['stance_label'].value_counts().to_dict()}"
    )
    return df


# ──────────────────────────────────────────────
# Analysis 1: Temporal Train/Test Split
# ──────────────────────────────────────────────
def analysis_temporal_split(
    df: pd.DataFrame,
) -> dict:
    """Train on 2006-2015, test on 2016-2026. Compare with full-data CV."""
    print("\n" + "=" * 70)
    print("ANALYSIS 1: Temporal Train/Test Split")
    print("=" * 70)

    train_mask = df["year"] <= 2015
    test_mask = df["year"] >= 2016

    X_train = df.loc[train_mask, "text"].values
    y_train = df.loc[train_mask, "label_id"].values
    X_test = df.loc[test_mask, "text"].values
    y_test = df.loc[test_mask, "label_id"].values

    print(f"\n  Train period (2006-2015): {len(X_train)} sentences")
    print(f"    Labels: {pd.Series(y_train).map(ID2LABEL).value_counts().to_dict()}")
    print(f"  Test period  (2016-2026): {len(X_test)} sentences")
    print(f"    Labels: {pd.Series(y_test).map(ID2LABEL).value_counts().to_dict()}")

    # Temporal split evaluation
    temporal = train_tfidf_lr(X_train, y_train, X_test, y_test)
    temporal["train_size"] = len(X_train)
    temporal["test_size"] = len(X_test)
    temporal["train_period"] = "2006-2015"
    temporal["test_period"] = "2016-2026"

    print("\n  Temporal Split Results:")
    print(f"    Accuracy:  {temporal['accuracy']:.4f}")
    print(f"    Macro F1:  {temporal['macro_f1']:.4f}")
    print(f"    Hawkish F1: {temporal['hawkish_f1']:.4f}")
    print(f"    Dovish F1:  {temporal['dovish_f1']:.4f}")
    print(f"    Neutral F1: {temporal['neutral_f1']:.4f}")

    # Full-data cross-validation for comparison
    all_texts = df["text"].values
    all_labels = df["label_id"].values

    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2)
    X_all = vec.fit_transform(all_texts)

    lr = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=SEED, n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(lr, X_all, all_labels, cv=cv, scoring="f1_macro")
    cv_acc_scores = cross_val_score(
        lr, X_all, all_labels, cv=cv, scoring="accuracy"
    )

    cv_result = {
        "macro_f1_mean": float(cv_scores.mean()),
        "macro_f1_std": float(cv_scores.std()),
        "accuracy_mean": float(cv_acc_scores.mean()),
        "accuracy_std": float(cv_acc_scores.std()),
        "n_splits": 5,
    }

    print("\n  Full-Data 5-Fold CV (for comparison):")
    print(f"    Macro F1:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    Accuracy:  {cv_acc_scores.mean():.4f} ± {cv_acc_scores.std():.4f}")

    return {"temporal_split": temporal, "full_data_cv": cv_result}


# ──────────────────────────────────────────────
# Analysis 2: Rolling Window Stability
# ──────────────────────────────────────────────
def analysis_rolling_window(
    df: pd.DataFrame,
) -> dict:
    """Train on all data before year Y, test on year Y, for Y in 2008..2024."""
    print("\n" + "=" * 70)
    print("ANALYSIS 2: Rolling Window Stability")
    print("=" * 70)

    years = sorted(df["year"].unique())
    # Only test years that have a reasonable train set before them
    test_years = [y for y in years if 2008 <= y <= 2024 and y > years[0]]

    results = []
    for test_year in test_years:
        train_mask = df["year"] < test_year
        test_mask = df["year"] == test_year

        X_train = df.loc[train_mask, "text"].values
        y_train = df.loc[train_mask, "label_id"].values
        X_test = df.loc[test_mask, "text"].values
        y_test = df.loc[test_mask, "label_id"].values

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            # Skip years where test set has only one class
            print(
                f"  {test_year}: Skipped (insufficient class variety — "
                f"train={len(np.unique(y_train))}, test={len(np.unique(y_test))})"
            )
            continue

        metrics = train_tfidf_lr(X_train, y_train, X_test, y_test)
        metrics["test_year"] = test_year
        metrics["train_size"] = int(len(X_train))
        metrics["test_size"] = int(len(X_test))
        results.append(metrics)

        print(
            f"  {test_year}: Acc={metrics['accuracy']:.4f}  "
            f"F1={metrics['macro_f1']:.4f}  "
            f"(H={metrics['hawkish_f1']:.3f} "
            f"D={metrics['dovish_f1']:.3f} "
            f"N={metrics['neutral_f1']:.3f})  "
            f"|train|={len(X_train):,}  |test|={len(X_test):,}"
        )

    return {"rolling_window": results}


# ──────────────────────────────────────────────
# Analysis 3: Keyword Stability Over Time
# ──────────────────────────────────────────────
def analysis_keyword_stability(
    df: pd.DataFrame,
) -> dict:
    """Count DCS keyword frequency and stance score distribution per half-decade."""
    print("\n" + "=" * 70)
    print("ANALYSIS 3: Keyword Stability Over Time")
    print("=" * 70)

    periods = []

    for period_name, start, end in HALF_DECADES:
        mask = (df["year"] >= start) & (df["year"] <= end)
        subset = df.loc[mask]

        if len(subset) == 0:
            continue

        # Count keyword hits
        hawkish_counts = count_keyword_matches(subset["text"], HAWKISH_KEYWORDS)
        dovish_counts = count_keyword_matches(subset["text"], DOVISH_KEYWORDS)

        n_sentences = len(subset)
        n_hawkish_kw = int((hawkish_counts > 0).sum())
        n_dovish_kw = int((dovish_counts > 0).sum())
        n_any_kw = int(((hawkish_counts > 0) | (dovish_counts > 0)).sum())

        # Stance label distribution
        label_dist = subset["stance_label"].value_counts().to_dict()

        # Mean stance score
        mean_stance = float(subset["stance_score"].mean())

        # Predicted label distribution
        pred_dist = subset["predicted_label"].value_counts().to_dict()

        period_info = {
            "period": period_name,
            "start": start,
            "end": end,
            "n_sentences": n_sentences,
            "n_hawkish_keyword_sentences": n_hawkish_kw,
            "n_dovish_keyword_sentences": n_dovish_kw,
            "n_any_keyword_sentences": n_any_kw,
            "pct_hawkish_keyword": round(n_hawkish_kw / n_sentences * 100, 2),
            "pct_dovish_keyword": round(n_dovish_kw / n_sentences * 100, 2),
            "pct_any_keyword": round(n_any_kw / n_sentences * 100, 2),
            "stance_label_distribution": {
                k: int(v) for k, v in label_dist.items()
            },
            "predicted_label_distribution": {
                k: int(v) for k, v in pred_dist.items()
            },
            "mean_stance_score": mean_stance,
        }
        periods.append(period_info)

        print(f"\n  {period_name} ({n_sentences} sentences):")
        print(f"    Hawkish keywords:   {n_hawkish_kw:5d} ({n_hawkish_kw/n_sentences*100:5.1f}%)")
        print(f"    Dovish keywords:    {n_dovish_kw:5d} ({n_dovish_kw/n_sentences*100:5.1f}%)")
        print(f"    Any keyword:        {n_any_kw:5d} ({n_any_kw/n_sentences*100:5.1f}%)")
        print(
            f"    Stance labels:      H={label_dist.get('HAWKISH', 0)} "
            f"D={label_dist.get('DOVISH', 0)} "
            f"N={label_dist.get('NEUTRAL', 0)}"
        )
        print(f"    Mean stance score:  {mean_stance:.4f}")

    return {"keyword_stability": periods}


# ──────────────────────────────────────────────
# Analysis 4: Document-Level Stability
# ──────────────────────────────────────────────
def analysis_doc_level(
    df: pd.DataFrame,
) -> dict:
    """Per-document agreement between DCS labels and predicted labels over time."""
    print("\n" + "=" * 70)
    print("ANALYSIS 4: Document-Level Stability")
    print("=" * 70)

    # Document-level agreement: for each doc, what fraction of sentences have
    # predicted_label == stance_label?
    doc_agreements = []
    for doc_name, group in df.groupby("source_document"):
        year = group["year"].iloc[0]
        n_total = len(group)
        n_agree = int((group["stance_label"] == group["predicted_label"]).sum())
        agreement_rate = n_agree / n_total if n_total > 0 else 0.0

        # Also compute DCS stance direction from per-doc average score
        mean_stance = float(group["stance_score"].mean())

        # Majority predicted label
        majority_pred = group["predicted_label"].mode().iloc[0]

        doc_agreements.append(
            {
                "source_document": doc_name,
                "year": int(year),
                "total_sentences": int(n_total),
                "n_agree": n_agree,
                "n_disagree": int(n_total - n_agree),
                "agreement_rate": agreement_rate,
                "mean_stance_score": mean_stance,
                "majority_predicted_label": majority_pred,
            }
        )

    doc_df = pd.DataFrame(doc_agreements)
    doc_df = doc_df.sort_values("year")

    # Overall stats
    overall_agreement = doc_df["agreement_rate"].mean()
    weighted_agreement = (
        (doc_df["agreement_rate"] * doc_df["total_sentences"]).sum()
        / doc_df["total_sentences"].sum()
    )

    print(f"\n  Overall agreement rate (unweighted): {overall_agreement:.4f}")
    print(f"  Overall agreement rate (weighted):   {weighted_agreement:.4f}")
    print(f"  Per-doc agreement range:             "
          f"{doc_df['agreement_rate'].min():.4f} – {doc_df['agreement_rate'].max():.4f}")
    print(f"  Std dev across docs:                 {doc_df['agreement_rate'].std():.4f}")

    # Trend: correlation between year and agreement
    if len(doc_df) > 2:
        from scipy.stats import pearsonr

        r, p = pearsonr(doc_df["year"], doc_df["agreement_rate"])
        print(f"\n  Agreement × Year correlation: r={r:.4f}, p={p:.4f}")
        trend = {"pearson_r": r, "p_value": p}
    else:
        trend = {"pearson_r": None, "p_value": None}

    return {
        "doc_level_stability": {
            "per_doc": doc_df.to_dict(orient="records"),
            "overall_agreement_rate": overall_agreement,
            "weighted_agreement_rate": weighted_agreement,
            "agreement_std": float(doc_df["agreement_rate"].std()),
            "agreement_min": float(doc_df["agreement_rate"].min()),
            "agreement_max": float(doc_df["agreement_rate"].max()),
            "trend": trend,
        }
    }


# ──────────────────────────────────────────────
# Visualization
# ──────────────────────────────────────────────
def create_figure(
    rolling_results: list[dict],
    keyword_periods: list[dict],
    temporal_result: dict,
    cv_result: dict,
) -> None:
    """Create 3-panel figure summarizing temporal stability."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))

    # ── Panel A: Rolling Window F1 over time ───────────────────────────
    ax = axes[0]
    if rolling_results:
        years_r = [r["test_year"] for r in rolling_results]
        f1s = [r["macro_f1"] for r in rolling_results]
        hawk_f1s = [r["hawkish_f1"] for r in rolling_results]
        dovi_f1s = [r["dovish_f1"] for r in rolling_results]
        neut_f1s = [r["neutral_f1"] for r in rolling_results]

        ax.plot(years_r, f1s, "o-", color="black", linewidth=2, label="Macro F1", markersize=6)
        ax.plot(years_r, hawk_f1s, "s--", color="#d62728", alpha=0.7, label="Hawkish F1", markersize=5)
        ax.plot(years_r, dovi_f1s, "s--", color="#2ca02c", alpha=0.7, label="Dovish F1", markersize=5)
        ax.plot(years_r, neut_f1s, "s--", color="#1f77b4", alpha=0.7, label="Neutral F1", markersize=5)
        ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)

    ax.set_xlabel("Test Year", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("(a) Rolling Window — F1 Over Time", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower left", ncol=2)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(min(years_r) - 0.5, max(years_r) + 0.5) if rolling_results else None

    # ── Panel B: Keyword Frequency by Half-Decade ──────────────────────
    ax = axes[1]
    if keyword_periods:
        labels = [p["period"] for p in keyword_periods]
        pct_h = [p["pct_hawkish_keyword"] for p in keyword_periods]
        pct_d = [p["pct_dovish_keyword"] for p in keyword_periods]
        n_sent = [p["n_sentences"] for p in keyword_periods]

        x = np.arange(len(labels))
        width = 0.35
        bars_h = ax.bar(x - width / 2, pct_h, width, label="Hawkish kw",
                        color="#d62728", alpha=0.85)
        ax.bar(x + width / 2, pct_d, width, label="Dovish kw",
               color="#2ca02c", alpha=0.85)

        # Annotate total sentence count above bars
        for i, (bar, n) in enumerate(zip(bars_h, n_sent)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"n={n}", ha="center", va="bottom", fontsize=7, rotation=45)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel("% of Sentences with Keyword", fontsize=12)
        ax.set_title("(b) Keyword Frequency by Half-Decade", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)

    # ── Panel C: Train/Test Comparison ─────────────────────────────────
    ax = axes[2]
    metrics_names = ["Accuracy", "Macro F1", "Hawkish F1", "Dovish F1", "Neutral F1"]
    temporal_vals = [
        temporal_result["accuracy"],
        temporal_result["macro_f1"],
        temporal_result["hawkish_f1"],
        temporal_result["dovish_f1"],
        temporal_result["neutral_f1"],
    ]
    cv_val = cv_result["macro_f1_mean"]
    cv_err = cv_result["macro_f1_std"]

    x = np.arange(len(metrics_names))
    width = 0.4
    bars_t = ax.bar(x, temporal_vals, width, label="Temporal Split\n(2006–15 vs 2016–26)",
                    color="#ff7f0e", alpha=0.9)

    # CV comparison line
    ax.axhline(y=cv_val, color="black", linestyle="--", linewidth=1.5,
               label=f"Full CV Macro F1 = {cv_val:.3f} ± {cv_err:.3f}")
    ax.fill_between(x, cv_val - cv_err, cv_val + cv_err, alpha=0.15, color="gray")

    # Value annotations on bars
    for bar, val in zip(bars_t, temporal_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("(c) Temporal Split vs Full CV", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_temporal_stability.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved → {fig_path}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main() -> None:
    print("=" * 70)
    print("TEMPORAL STABILITY ANALYSIS")
    print("=" * 70)

    df = load_and_prepare()

    # Analysis 1
    split_results = analysis_temporal_split(df)

    # Analysis 2
    rolling_results = analysis_rolling_window(df)

    # Analysis 3
    keyword_results = analysis_keyword_stability(df)

    # Analysis 4
    doc_results = analysis_doc_level(df)

    # Merge all results
    all_results = {}
    all_results.update(split_results)
    all_results.update(rolling_results)
    all_results.update(keyword_results)
    all_results.update(doc_results)

    # Save JSON
    out_path = DATA_DIR / "temporal_stability.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, cls=NumpyEncoder)
    print(f"\nResults saved → {out_path}")

    # Create figure (needs data from analyses 1, 2, 3)
    rolling_data = all_results.get("rolling_window", [])
    keyword_data = all_results.get("keyword_stability", [])
    temporal_data = all_results.get("temporal_split", {})
    cv_data = all_results.get("full_data_cv", {})

    create_figure(rolling_data, keyword_data, temporal_data, cv_data)


if __name__ == "__main__":
    main()
