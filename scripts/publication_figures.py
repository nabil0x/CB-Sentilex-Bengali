#!/usr/bin/env python3
"""
Publication-Quality Figures for BB Stance Detection
=====================================================
Generates the 6 orphaned publication-quality figures that had no corresponding
script after Phase 5d was removed.  Reads from existing data files (CSV/JSON)
produced by the other pipeline stages.

Figures:
  1. fig_per_document_stance.png   — Horizontal bar: stance score per MPS document
  2. fig_stance_composition.png    — Stacked bar: H/D/N proportion per year
  3. fig_keyword_frequency.png     — Top hawkish/dovish keyword frequencies
  4. fig_correlation_heatmap.png   — Correlation matrix of stance features
  5. fig_model_comparison.png      — Grouped bar: all models side-by-side
  6. fig_training_curves.png       — DistilBERT training metrics dashboard

Usage:
    python3 src/publication_figures.py

Dependencies:
    matplotlib, seaborn, pandas, numpy, json (all standard in this env)

Output:
    figures/fig_*.png  (6 files, 300 DPI, publication-ready)
"""

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
_SCRIPT_DIR = Path(__file__).parent
BASE_DIR = _SCRIPT_DIR.parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LABELED_DIR = DATA_DIR / "labeled"
MODELS_DIR = BASE_DIR / "models"
FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
HAWKISH_COLOR = "#d62728"
DOVISH_COLOR = "#1f77b4"
NEUTRAL_COLOR = "#7f7f7f"
COLORS = {"HAWKISH": HAWKISH_COLOR, "DOVISH": DOVISH_COLOR, "NEUTRAL": NEUTRAL_COLOR}
DPI = 300
FONT_FAMILY = "serif"

# DCS keyword lists (mirrored from cross_bank_analysis.py for keyword frequency)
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


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────


def _load_dataframe(path: Path) -> pd.DataFrame | None:
    """Load a CSV; return None if missing."""
    if not path.exists():
        print(f"  ⚠  File not found: {path}")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"  ⚠  Error reading {path}: {e}")
        return None


def _load_json(path: Path) -> dict | None:
    """Load a JSON file; return None if missing."""
    if not path.exists():
        print(f"  ⚠  File not found: {path}")
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  ⚠  Error reading {path}: {e}")
        return None


def _set_publication_style(ax: plt.Axes) -> None:
    """Apply consistent publication styling to an axis."""
    ax.tick_params(labelsize=9)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_family(FONT_FAMILY)
    ax.set_xlabel(ax.get_xlabel(), fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_ylabel(ax.get_ylabel(), fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_title(ax.get_title(), fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)


# ──────────────────────────────────────────────
# Figure 1: Per-Document Stance Bar Chart
# ──────────────────────────────────────────────


def fig_per_document_stance() -> bool:
    """
    Horizontal bar chart: each MPS document's stance score.
    Bars colored by hawkish (red), dovish (blue), neutral (gray).
    """
    df = _load_dataframe(LABELED_DIR / "document_stance_scores.csv")
    if df is None:
        return False

    # Sort by stance score
    df = df.sort_values("stance_score", ascending=True)

    # Color mapping
    def _bar_color(score: float) -> str:
        if score > 0.025:
            return HAWKISH_COLOR
        elif score < -0.025:
            return DOVISH_COLOR
        return NEUTRAL_COLOR

    colors = [_bar_color(s) for s in df["stance_score"]]

    # Create short labels from period
    labels = [p.replace("_", " ").replace("bb_mps_", "").replace("en_mps", "") for p in df["period"]]

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(df))
    bars = ax.barh(y_pos, df["stance_score"], color=colors, edgecolor="white", linewidth=0.5, height=0.7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7, fontfamily=FONT_FAMILY)
    ax.set_xlabel("Stance Score (Hawkish →)", fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_ylabel("Document", fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_title("Bangladesh Bank — Per-Document Stance Score", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlim(-0.15, 0.15)

    # Add value annotations
    for bar, score in zip(bars, df["stance_score"]):
        label_x = bar.get_width() + 0.003 if score >= 0 else bar.get_width() - 0.018
        ax.text(
            label_x,
            bar.get_y() + bar.get_height() / 2,
            f"{score:+.4f}",
            va="center",
            fontsize=6,
            fontfamily=FONT_FAMILY,
        )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=HAWKISH_COLOR, label="Hawkish (score > 0.025)"),
        Patch(facecolor=NEUTRAL_COLOR, label="Neutral"),
        Patch(facecolor=DOVISH_COLOR, label="Dovish (score < -0.025)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    _set_publication_style(ax)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_per_document_stance.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Figure 2: Stance Composition (per year)
# ──────────────────────────────────────────────


def fig_stance_composition() -> bool:
    """
    Stacked bar chart showing hawkish / dovish / neutral proportions per year.
    Reads from yearly_stance_summary.csv or computes from sentences_labeled_dcs.csv.
    """
    # Try yearly_stance_summary first
    summary_path = LABELED_DIR / "yearly_stance_summary.csv"
    df_csv = _load_dataframe(summary_path)

    if df_csv is not None:
        # Use pre-computed summary
        years = df_csv["year"].values
        hawkish_pct = df_csv["hawkish_pct"].values
        dovish_pct = df_csv["dovish_pct"].values
    else:
        # Compute from sentences_labeled_dcs.csv
        df = _load_dataframe(LABELED_DIR / "sentences_labeled_dcs.csv")
        if df is None:
            return False

        # Extract year from period
        df["year"] = df["period"].str.extract(r"(\d{4})").astype(int)
        yearly = df.groupby("year")["stance_label"].value_counts().unstack(fill_value=0)
        total = yearly.sum(axis=1)
        hawkish_pct = (yearly.get("HAWKISH", 0) / total * 100).values
        dovish_pct = (yearly.get("DOVISH", 0) / total * 100).values
        neutral_pct = (yearly.get("NEUTRAL", 0) / total * 100).values
        years = yearly.index.values

        # Use neutral_pct
        _ = neutral_pct  # not directly plotted since bars sum to 100

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(years))
    width = 0.6

    # Stacked: neutral at bottom, then hawkish, then dovish
    # Actually for stance composition, we want hawkish above axis, dovish below if we do diverging
    # But stacked is cleaner: neutral (gray) + hawkish (red) + dovish (blue) = 100%
    # Since this is COMPOSITION, show all three summing to 100%

    # Bottom: neutral (or we can do the typical academic: diverge from neutral)
    # Use diverging stacked approach: center at 50-50
    # Or straightforward: stacked to 100%
    # Let's do straightforward stacked bars showing all three

    neutral_stacked = (100 - hawkish_pct - dovish_pct)
    ax.bar(x, neutral_stacked, width, label="NEUTRAL", color=NEUTRAL_COLOR, edgecolor="white", linewidth=0.3)
    ax.bar(x, dovish_pct, width, bottom=neutral_stacked, label="DOVISH", color=DOVISH_COLOR, edgecolor="white", linewidth=0.3)
    ax.bar(x, hawkish_pct, width, bottom=neutral_stacked + dovish_pct, label="HAWKISH", color=HAWKISH_COLOR, edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Proportion of Sentences (%)", fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_xlabel("Year", fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_title("Stance Composition Over Time", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=9)

    # Add total sentence count annotations
    if df_csv is not None:
        totals = df_csv["total_sentences"].values
    else:
        df = _load_dataframe(LABELED_DIR / "sentences_labeled_dcs.csv")
        if df is not None:
            df["year"] = df["period"].str.extract(r"(\d{4})").astype(int)
            totals = df.groupby("year").size().values
        else:
            totals = None

    if totals is not None:
        for i, (yi, total) in enumerate(zip(years, totals)):
            ax.text(i, 101, f"n={total}", ha="center", va="bottom", fontsize=6, fontfamily=FONT_FAMILY, rotation=90)

    _set_publication_style(ax)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_stance_composition.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Figure 3: Keyword Frequency
# ──────────────────────────────────────────────


def fig_keyword_frequency() -> bool:
    """
    Top N hawkish and dovish keywords by frequency in the corpus.
    Reads sentences_labeled_dcs.csv and counts DCS keyword occurrences.
    """
    df = _load_dataframe(LABELED_DIR / "sentences_labeled_dcs.csv")
    if df is None:
        return False

    texts = df["text"].astype(str).str.lower()

    def _count_keywords(keyword_list: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for kw in keyword_list:
            # Escape special regex chars in keyword
            pattern = re.compile(re.escape(kw), re.IGNORECASE)
            count = sum(len(pattern.findall(t)) for t in texts)
            if count > 0:
                counts[kw] = count
        return counts

    hawkish_counts = _count_keywords(HAWKISH_KEYWORDS)
    dovish_counts = _count_keywords(DOVISH_KEYWORDS)

    # Top 12 each
    top_hawkish = sorted(hawkish_counts.items(), key=lambda x: -x[1])[:12]
    top_dovish = sorted(dovish_counts.items(), key=lambda x: -x[1])[:12]

    if not top_hawkish and not top_dovish:
        print("  ⚠  No keyword matches found in corpus")
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # ── Hawkish keywords ────────────────────────────────────────────────
    if top_hawkish:
        kw_names_h, kw_counts_h = zip(*top_hawkish)
        kw_names_h = [n.capitalize() for n in kw_names_h]
        bars1 = ax1.barh(range(len(kw_names_h)), kw_counts_h, color=HAWKISH_COLOR, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax1.set_yticks(range(len(kw_names_h)))
        ax1.set_yticklabels(kw_names_h, fontsize=8, fontfamily=FONT_FAMILY)
        for bar, count in zip(bars1, kw_counts_h):
            ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     str(count), va="center", fontsize=7, fontfamily=FONT_FAMILY)
    ax1.set_xlabel("Frequency", fontsize=11, fontfamily=FONT_FAMILY)
    ax1.set_title("Top Hawkish Keywords", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY, color=HAWKISH_COLOR)

    # ── Dovish keywords ─────────────────────────────────────────────────
    if top_dovish:
        kw_names_d, kw_counts_d = zip(*top_dovish)
        kw_names_d = [n.capitalize() for n in kw_names_d]
        bars2 = ax2.barh(range(len(kw_names_d)), kw_counts_d, color=DOVISH_COLOR, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax2.set_yticks(range(len(kw_names_d)))
        ax2.set_yticklabels(kw_names_d, fontsize=8, fontfamily=FONT_FAMILY)
        for bar, count in zip(bars2, kw_counts_d):
            ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     str(count), va="center", fontsize=7, fontfamily=FONT_FAMILY)
    ax2.set_xlabel("Frequency", fontsize=11, fontfamily=FONT_FAMILY)
    ax2.set_title("Top Dovish Keywords", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY, color=DOVISH_COLOR)

    for ax in (ax1, ax2):
        ax.invert_yaxis()
        ax.margins(y=0.1)
        _set_publication_style(ax)

    plt.suptitle("DCS Keyword Frequency in BB MPS Corpus (8,647 sentences, 2006–2026)",
                 fontsize=13, fontweight="bold", fontfamily=FONT_FAMILY, y=1.02)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_keyword_frequency.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Figure 4: Correlation Heatmap
# ──────────────────────────────────────────────


def fig_correlation_heatmap() -> bool:
    """
    Correlation matrix between stance features (hawkish_count, dovish_count,
    neutral_count, stance_score, intensity, and derived metrics).
    """
    df = _load_dataframe(LABELED_DIR / "document_stance_scores.csv")
    if df is None:
        return False

    # Select numeric stance features for correlation
    feature_cols = [
        "total_sentences", "hawkish_count", "dovish_count", "neutral_count",
        "hawkish_ratio", "dovish_ratio", "neutral_ratio",
        "stance_score", "weighted_stance_score", "intensity",
    ]
    available = [c for c in feature_cols if c in df.columns]
    if len(available) < 3:
        print("  ⚠  Not enough feature columns in document_stance_scores.csv")
        return False

    corr_df = df[available].corr(method="pearson")

    # Also try to add economic data correlation
    # Load correlation_analysis.json for additional context
    corr_json = _load_json(LABELED_DIR / "correlation_analysis.json")

    fig, ax = plt.subplots(figsize=(9, 8))

    # Publication heatmap
    cmap = plt.cm.RdBu_r  # diverging colormap

    im = ax.imshow(corr_df.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    # Annotate cells
    n_vars = len(corr_df.columns)
    for i in range(n_vars):
        for j in range(n_vars):
            val = corr_df.values[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color, fontfamily=FONT_FAMILY)

    ax.set_xticks(range(n_vars))
    ax.set_yticks(range(n_vars))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=9, fontfamily=FONT_FAMILY)
    ax.set_yticklabels(corr_df.columns, fontsize=9, fontfamily=FONT_FAMILY)

    # Add correlation with repo rate as annotation if available
    annotation = ""
    if corr_json:
        r_pearson = corr_json.get("pearson_r", 0)
        r_spearman = corr_json.get("spearman_rho", 0)
        annotation = (
            f"\nCorrelation with Policy Repo Rate:"
            f"\n  Pearson r = {r_pearson:+.4f}  (p = {corr_json.get('pearson_p', 1):.4f})"
            f"\n  Spearman ρ = {r_spearman:+.4f}  (p = {corr_json.get('spearman_p', 1):.4f})"
        )

    ax.set_title("Stance Feature Correlation Matrix" + annotation,
                 fontsize=11, fontweight="bold", fontfamily=FONT_FAMILY, pad=20 if annotation else 10)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Pearson Correlation", fontsize=10, fontfamily=FONT_FAMILY)
    cbar.ax.tick_params(labelsize=8)

    # Apply mask overlay
    for i in range(n_vars):
        for j in range(n_vars):
            if j > i:  # upper triangle
                ax.text(j, i, "", ha="center", va="center",
                        fontsize=8, color="white")

    _set_publication_style(ax)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_correlation_heatmap.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Figure 5: Model Comparison
# ──────────────────────────────────────────────


def fig_model_comparison() -> bool:
    """
    Grouped bar chart comparing all models side by side.
    Reads from baselines_comparison.json comparison_table.
    """
    data = _load_json(LABELED_DIR / "baselines_comparison.json")
    if data is None:
        # Try loading from the JSON file directly
        print("  ⚠  baselines_comparison.json not found. Falling back to training_results.json")
        return _fig_model_comparison_fallback()

    table = data.get("comparison_table", [])
    if not table:
        print("  ⚠  comparison_table not found in baselines_comparison.json")
        return _fig_model_comparison_fallback()

    model_names = [row["model"] for row in table]
    accuracies = [row["accuracy"] for row in table]
    macro_f1s = [row["macro_f1"] for row in table]
    hawkish_f1s = [row.get("hawkish_f1", 0) for row in table]
    dovish_f1s = [row.get("dovish_f1", 0) for row in table]
    neutral_f1s = [row.get("neutral_f1", 0) for row in table]

    # Color per model
    model_colors = ["#e6550d", "#2ca02c", "#9467bd", "#1f77b4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    x = np.arange(len(model_names))
    bar_width = 0.35

    # ── Left: Accuracy and Macro F1 ─────────────────────────────────────
    bars_acc = ax1.bar(x - bar_width / 2, accuracies, bar_width,
                       label="Accuracy", color=model_colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    bars_f1 = ax1.bar(x + bar_width / 2, macro_f1s, bar_width,
                      label="Macro F1", color=model_colors, alpha=0.45, edgecolor="white", linewidth=0.5, hatch="//")

    # Annotate
    for bar, v in zip(bars_acc, accuracies):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=7, fontfamily=FONT_FAMILY)
    for bar, v in zip(bars_f1, macro_f1s):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=7, fontfamily=FONT_FAMILY)

    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, fontsize=9, fontfamily=FONT_FAMILY, rotation=15, ha="right")
    ax1.set_ylabel("Score", fontsize=11, fontfamily=FONT_FAMILY)
    ax1.set_title("Overall Performance", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
    ax1.set_ylim(0.7, 1.0)
    ax1.legend(fontsize=9, loc="lower right")
    ax1.axhline(y=0.8, color="gray", linestyle="--", linewidth=0.6, alpha=0.4)

    # ── Right: Per-class F1 ─────────────────────────────────────────────
    x2 = np.arange(len(model_names))
    bar_w2 = 0.25

    # Offset for each class
    for idx, (vals, label, color) in enumerate(zip(
        [hawkish_f1s, dovish_f1s, neutral_f1s],
        ["HAWKISH F1", "DOVISH F1", "NEUTRAL F1"],
        [HAWKISH_COLOR, DOVISH_COLOR, NEUTRAL_COLOR],
    )):
        offset = (idx - 1) * bar_w2
        bars = ax2.bar(x2 + offset, vals, bar_w2, label=label, color=color,
                       alpha=0.8, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=6, fontfamily=FONT_FAMILY, rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(model_names, fontsize=9, fontfamily=FONT_FAMILY, rotation=15, ha="right")
    ax2.set_ylabel("F1 Score", fontsize=11, fontfamily=FONT_FAMILY)
    ax2.set_title("Per-Class F1 Score", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
    ax2.set_ylim(0.5, 1.0)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.axhline(y=0.7, color="gray", linestyle="--", linewidth=0.6, alpha=0.4)

    # Also add cv std error bars if available
    cv_std = {}
    for bank_key in ("distilbert", "finbert"):
        if bank_key in data and "cv_macro_f1_std" in data.get(bank_key, {}):
            cv_std[bank_key] = data[bank_key]["cv_macro_f1_std"]

    _set_publication_style(ax1)
    _set_publication_style(ax2)

    plt.suptitle("Model Comparison — BB Stance Detection",
                 fontsize=13, fontweight="bold", fontfamily=FONT_FAMILY, y=1.02)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_model_comparison.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


def _fig_model_comparison_fallback() -> bool:
    """
    Fallback model comparison using only training_results.json
    when baselines_comparison.json is not available.
    """
    data = _load_json(MODELS_DIR / "training_results.json")
    if data is None:
        print("  ⚠  No model data available for comparison figure")
        return False

    # Single model dashboard
    fig, ax = plt.subplots(figsize=(8, 5))

    metrics = {
        "Accuracy": data.get("test_accuracy", 0),
        "Macro F1": data.get("test_macro_f1", 0),
    }
    for label, score in data.get("classification_report", {}).items():
        if isinstance(score, dict) and "f1-score" in score:
            metrics[f"{label} F1"] = score["f1-score"]

    names = list(metrics.keys())
    values = list(metrics.values())
    bar_colors = [HAWKISH_COLOR if "HAWKISH" in n else DOVISH_COLOR if "DOVISH" in n
                  else NEUTRAL_COLOR if "NEUTRAL" in n else "#2ca02c" for n in names]

    bars = ax.bar(names, values, color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontfamily=FONT_FAMILY)

    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Score", fontsize=11, fontfamily=FONT_FAMILY)
    ax.set_title("DistilBERT Performance (fallback — no full comparison data)",
                 fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
    ax.axhline(y=0.8, color="gray", linestyle="--", linewidth=0.6, alpha=0.4)

    _set_publication_style(ax)
    plt.tight_layout()
    path = FIGURES_DIR / "fig_model_comparison.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved (fallback): {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Figure 6: Training Curves
# ──────────────────────────────────────────────


def fig_training_curves() -> bool:
    """
    DistilBERT training dashboard.
    Shows final metrics, confusion matrix heatmap, and classification report.

    Note: Per-epoch training history is not persisted in training_results.json
    (the train_classifier.py script tracks it in-memory but does not save it).
    We visualize the available data: confusion matrix + classification report.
    """
    data = _load_json(MODELS_DIR / "training_results.json")
    if data is None:
        print("  ⚠  No training results found")
        return False

    # Also try baselines_comparison for RoBERTa history
    bl_data = _load_json(LABELED_DIR / "baselines_comparison.json")

    n_subplots = 0
    has_confusion = bool(data.get("confusion_matrix"))
    has_history = False
    has_report = bool(data.get("classification_report"))

    # Check if we have training history from baselines_comparison
    roberta_history = None
    if bl_data and "roberta" in bl_data and "history" in bl_data["roberta"]:
        roberta_history = bl_data["roberta"]["history"]
        has_history = True

    if has_confusion:
        n_subplots += 1
    if has_history:
        n_subplots += 1
    if has_report:
        n_subplots += 1

    if n_subplots == 0:
        print("  ⚠  No training metrics to plot")
        return False

    fig = plt.figure(figsize=(14, 5 * max(1, n_subplots // 2 + n_subplots % 2)))

    # We'll use a flexible layout
    if n_subplots == 1:
        axes = [fig.add_subplot(1, 1, 1)]
    elif n_subplots == 2:
        axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]
    else:
        axes = [fig.add_subplot(2, 2, 1), fig.add_subplot(2, 2, 2), fig.add_subplot(2, 2, 3)]

    plot_idx = 0

    # ── Panel 1: Confusion Matrix Heatmap ──────────────────────────────
    if has_confusion and plot_idx < len(axes):
        ax = axes[plot_idx]
        cm = np.array(data["confusion_matrix"])
        labels = ["HAWKISH", "DOVISH", "NEUTRAL"]

        im = ax.imshow(cm, cmap="Blues", aspect="auto")

        # Annotate cells
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=14, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(labels, fontsize=9, fontfamily=FONT_FAMILY)
        ax.set_yticklabels(labels, fontsize=9, fontfamily=FONT_FAMILY)
        ax.set_xlabel("Predicted", fontsize=11, fontfamily=FONT_FAMILY)
        ax.set_ylabel("True", fontsize=11, fontfamily=FONT_FAMILY)
        ax.set_title("DistilBERT Confusion Matrix", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Count", fontsize=9)

        plot_idx += 1

    # ── Panel 2: Training History (RoBERTa from baselines_comparison) ──
    if has_history and plot_idx < len(axes):
        ax = axes[plot_idx]
        hist_df = pd.DataFrame(roberta_history)

        epochs = hist_df["epoch"].values

        # Plot training loss
        if "train_loss" in hist_df.columns:
            color_loss = "#d62728"
            ax.plot(epochs, hist_df["train_loss"].values, "o-", color=color_loss,
                    linewidth=2, markersize=6, label="Train Loss")
            ax.set_ylabel("Loss", fontsize=11, fontfamily=FONT_FAMILY, color=color_loss)
            ax.tick_params(axis="y", labelcolor=color_loss)

        # Test accuracy on secondary axis
        ax2 = ax.twinx()
        color_acc = "#1f77b4"
        ax2.plot(epochs, hist_df["test_acc"].values, "s--", color=color_acc,
                 linewidth=2, markersize=6, label="Test Accuracy")
        ax2.set_ylabel("Accuracy", fontsize=11, fontfamily=FONT_FAMILY, color=color_acc)
        ax2.tick_params(axis="y", labelcolor=color_acc)

        # Test F1 on tertiary (use same axis)
        if "test_f1" in hist_df.columns:
            ax2.plot(epochs, hist_df["test_f1"].values, "D-.", color="#2ca02c",
                     linewidth=2, markersize=6, label="Test F1")

        ax.set_xlabel("Epoch", fontsize=11, fontfamily=FONT_FAMILY)
        ax.set_xticks(epochs)
        ax.set_title("RoBERTa Training History (proxy for DistilBERT behavior)",
                     fontsize=11, fontweight="bold", fontfamily=FONT_FAMILY)

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

        plot_idx += 1

    # ── Panel 3: Classification Report Bar Chart ────────────────────────
    if has_report and plot_idx < len(axes):
        ax = axes[plot_idx]
        report = data["classification_report"]

        classes = [k for k in ("HAWKISH", "DOVISH", "NEUTRAL") if k in report]
        metrics_data = {m: [] for m in ("precision", "recall", "f1-score")}

        for cls in classes:
            for m in metrics_data:
                metrics_data[m].append(report[cls].get(m, 0))

        x = np.arange(len(classes))
        bar_width = 0.25

        for idx, (metric, color) in enumerate(zip(
            ["precision", "recall", "f1-score"],
            ["#e6550d", "#2ca02c", "#1f77b4"],
        )):
            offset = (idx - 1) * bar_width
            bars = ax.bar(x + offset, metrics_data[metric], bar_width,
                          label=metric.capitalize(), color=color, alpha=0.8,
                          edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, metrics_data[metric]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7,
                        fontfamily=FONT_FAMILY, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(classes, fontsize=10, fontfamily=FONT_FAMILY)
        ax.set_ylabel("Score", fontsize=11, fontfamily=FONT_FAMILY)
        ax.set_ylim(0.5, 1.05)
        ax.set_title("Per-Class Metrics", fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY)
        ax.legend(fontsize=8, loc="lower right")
        ax.axhline(y=0.7, color="gray", linestyle="--", linewidth=0.6, alpha=0.4)

        # Add support count annotations
        support_counts = {cls: int(report[cls].get("support", 0)) for cls in classes}
        support_text = ", ".join(f"{k}: n={v}" for k, v in support_counts.items())
        ax.text(0.5, -0.15, f"Test samples: {support_text}",
                transform=ax.transAxes, ha="center", fontsize=8,
                fontfamily=FONT_FAMILY, fontstyle="italic")

        plot_idx += 1

    # Add overall training info as subtitle
    model_name = data.get("model", "distilbert-base-uncased")
    params = data.get("params", {})
    info_text = (
        f"Model: {model_name}  |  "
        f"Test Acc: {data.get('test_accuracy', 0):.4f}  |  "
        f"Macro F1: {data.get('test_macro_f1', 0):.4f}  |  "
        f"Epochs: {params.get('epochs', '?')}  |  "
        f"Batch: {params.get('batch_size', '?')}  |  "
        f"LR: {params.get('lr', '?'):.0e}"
    )
    fig.suptitle(f"DistilBERT Training Summary\n{info_text}",
                 fontsize=12, fontweight="bold", fontfamily=FONT_FAMILY, y=1.02 if n_subplots <= 3 else 1.01)

    plt.tight_layout()
    path = FIGURES_DIR / "fig_training_curves.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved: {path} ({path.stat().st_size / 1024:.1f} KB)")
    return True


# ──────────────────────────────────────────────
# Main Controller
# ──────────────────────────────────────────────


def main() -> None:
    print("=" * 70)
    print("  PUBLICATION FIGURES — BB Stance Detection")
    print(f"  Output: {FIGURES_DIR}/")
    print("  Corpus: 8,647 labeled sentences, 46 documents")
    print("=" * 70)
    print()

    figure_generators = [
        ("fig_per_document_stance.png", fig_per_document_stance),
        ("fig_stance_composition.png", fig_stance_composition),
        ("fig_keyword_frequency.png", fig_keyword_frequency),
        ("fig_correlation_heatmap.png", fig_correlation_heatmap),
        ("fig_model_comparison.png", fig_model_comparison),
        ("fig_training_curves.png", fig_training_curves),
    ]

    success_count = 0
    fail_count = 0

    for fig_name, gen_fn in figure_generators:
        print(f"─── {fig_name} ───")
        try:
            if gen_fn():
                success_count += 1
            else:
                fail_count += 1
        except Exception as e:
            print(f"  ✗ Error generating {fig_name}: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
        print()

    print("=" * 70)
    print(f"  RESULTS: {success_count} generated, {fail_count} failed")
    print("=" * 70)


if __name__ == "__main__":
    main()
