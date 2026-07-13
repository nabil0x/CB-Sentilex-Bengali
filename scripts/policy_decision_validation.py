#!/usr/bin/env python3
"""
Policy-decision validation for zero-label stance scores.

This script evaluates whether document-level stance scores align with external
policy-rate directions. It does not use human annotation. Instead, it converts
rate changes into HAWKISH / DOVISH / NEUTRAL labels and compares those labels
against stance-score signs under several neutral-band thresholds.

Outputs:
    data/labeled/policy_decision_validation.csv
    data/labeled/policy_decision_validation.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from downstream_prediction import RATE_MAP, _date_to_year_quarter, _next_quarter


BASE_DIR = Path(__file__).resolve().parent.parent
STANCE_CSV = BASE_DIR / "data" / "labeled" / "cross_bank_doc_stance.csv"
OUTPUT_CSV = BASE_DIR / "data" / "labeled" / "policy_decision_validation.csv"
OUTPUT_JSON = BASE_DIR / "data" / "labeled" / "policy_decision_validation.json"

LABELS = ["DOVISH", "NEUTRAL", "HAWKISH"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
RATE_CHANGE_THRESHOLD = 0.25
NEUTRAL_BANDS = [0.0, 0.01, 0.02, 0.03, 0.05]
N_PLACEBO = 2000
RANDOM_SEED = 42


def previous_quarter(yq: tuple[int, int]) -> tuple[int, int]:
    year, quarter = yq
    if quarter == 1:
        return year - 1, 4
    return year, quarter - 1


def rate_change_to_label(change: float, threshold: float = RATE_CHANGE_THRESHOLD) -> str:
    if pd.isna(change):
        return ""
    if change >= threshold:
        return "HAWKISH"
    if change <= -threshold:
        return "DOVISH"
    return "NEUTRAL"


def stance_to_label(stance_score: float, neutral_band: float) -> str:
    if stance_score > neutral_band:
        return "HAWKISH"
    if stance_score < -neutral_band:
        return "DOVISH"
    return "NEUTRAL"


def safe_spearman(x: pd.Series, y: pd.Series) -> dict[str, float | None]:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 3 or valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
        return {"rho": None, "p_value": None}
    rho, p_value = stats.spearmanr(valid["x"], valid["y"])
    return {"rho": float(rho), "p_value": float(p_value)}


def metric_block(y_true: list[str], y_pred: list[str]) -> dict[str, object]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "labels": LABELS,
    }


def macro_f1_ids(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1_values = []
    for label_id in range(len(LABELS)):
        true_pos = np.sum((y_true == label_id) & (y_pred == label_id))
        false_pos = np.sum((y_true != label_id) & (y_pred == label_id))
        false_neg = np.sum((y_true == label_id) & (y_pred != label_id))
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1_values.append(f1)
    return float(np.mean(f1_values))


def placebo_p_value(y_true: list[str], y_pred: list[str], observed_f1: float) -> dict[str, object]:
    rng = np.random.default_rng(RANDOM_SEED)
    null_scores = []
    y_true_arr = np.array([LABEL_TO_ID[label] for label in y_true], dtype=int)
    y_pred_arr = np.array([LABEL_TO_ID[label] for label in y_pred], dtype=int)
    for _ in range(N_PLACEBO):
        shuffled = rng.permutation(y_true_arr)
        null_scores.append(macro_f1_ids(shuffled, y_pred_arr))
    null = np.array(null_scores)
    return {
        "n_permutations": N_PLACEBO,
        "null_mean_macro_f1": float(null.mean()),
        "null_p95_macro_f1": float(np.quantile(null, 0.95)),
        "p_value": float((np.sum(null >= observed_f1) + 1) / (N_PLACEBO + 1)),
    }


def build_validation_frame() -> pd.DataFrame:
    df = pd.read_csv(STANCE_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["bank", "date"]).copy()

    rows = []
    for _, row in df.iterrows():
        bank = row["bank"]
        yq = _date_to_year_quarter(row["date"].strftime("%Y-%m-%d"))
        rate_dict = RATE_MAP.get(bank, {})

        current_rate = rate_dict.get(yq)
        previous_rate = rate_dict.get(previous_quarter(yq))
        next_rate = rate_dict.get(_next_quarter(yq))

        contemporaneous_change = None
        if current_rate is not None and previous_rate is not None:
            contemporaneous_change = current_rate - previous_rate

        forward_change = None
        if current_rate is not None and next_rate is not None:
            forward_change = next_rate - current_rate

        rows.append(
            {
                **row.to_dict(),
                "policy_rate": current_rate,
                "previous_policy_rate": previous_rate,
                "next_policy_rate": next_rate,
                "contemporaneous_rate_change": contemporaneous_change,
                "forward_rate_change": forward_change,
                "contemporaneous_label": rate_change_to_label(contemporaneous_change),
                "forward_label": rate_change_to_label(forward_change),
            }
        )

    out = pd.DataFrame(rows)
    for band in NEUTRAL_BANDS:
        col = f"stance_label_band_{band:.2f}"
        out[col] = out["stance_score"].apply(lambda score: stance_to_label(score, band))
    return out


def evaluate_horizon(df: pd.DataFrame, actual_col: str, change_col: str) -> dict[str, object]:
    horizon_df = df[df[actual_col].isin(LABELS)].copy()
    results: dict[str, object] = {
        "n_documents": int(len(horizon_df)),
        "actual_distribution": horizon_df[actual_col].value_counts().reindex(LABELS, fill_value=0).to_dict(),
        "spearman_stance_vs_rate_change": safe_spearman(horizon_df["stance_score"], horizon_df[change_col]),
        "neutral_band_results": {},
    }

    best_band = None
    best_f1 = -1.0
    for band in NEUTRAL_BANDS:
        pred_col = f"stance_label_band_{band:.2f}"
        y_true = horizon_df[actual_col].tolist()
        y_pred = horizon_df[pred_col].tolist()
        metrics = metric_block(y_true, y_pred)
        metrics["placebo"] = placebo_p_value(y_true, y_pred, metrics["macro_f1"])
        results["neutral_band_results"][f"{band:.2f}"] = metrics
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_band = band

    results["best_neutral_band"] = f"{best_band:.2f}" if best_band is not None else None
    return results


def main() -> None:
    validation_df = build_validation_frame()
    validation_df.to_csv(OUTPUT_CSV, index=False)

    results: dict[str, object] = {
        "rate_change_threshold_pp": RATE_CHANGE_THRESHOLD,
        "neutral_bands": NEUTRAL_BANDS,
        "banks": {},
    }

    for bank, bank_df in validation_df.groupby("bank"):
        bank_df = bank_df.copy()
        results["banks"][bank] = {
            "contemporaneous": evaluate_horizon(
                bank_df,
                actual_col="contemporaneous_label",
                change_col="contemporaneous_rate_change",
            ),
            "forward_next_quarter": evaluate_horizon(
                bank_df,
                actual_col="forward_label",
                change_col="forward_rate_change",
            ),
        }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    for bank in sorted(results["banks"]):
        bank_result = results["banks"][bank]
        for horizon in ["contemporaneous", "forward_next_quarter"]:
            block = bank_result[horizon]
            best_band = block["best_neutral_band"]
            best = block["neutral_band_results"][best_band]
            print(
                f"{bank} {horizon}: n={block['n_documents']}, "
                f"best_band={best_band}, macro_f1={best['macro_f1']:.3f}, "
                f"balanced_acc={best['balanced_accuracy']:.3f}"
            )


if __name__ == "__main__":
    main()
