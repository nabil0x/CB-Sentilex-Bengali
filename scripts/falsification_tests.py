#!/usr/bin/env python3
"""
Falsification tests for zero-label stance validation.

The tests here ask whether the observed stance/rate-change relationship survives
simple placebo checks:
  1. Shuffle stance scores across statement dates within each bank.
  2. Replace stance with the neutral-sentence ratio.
  3. Replace stance with document length.

Outputs:
    data/labeled/falsification_tests.csv
    data/labeled/falsification_tests.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent
VALIDATION_CSV = BASE_DIR / "data" / "labeled" / "policy_decision_validation.csv"
OUTPUT_CSV = BASE_DIR / "data" / "labeled" / "falsification_tests.csv"
OUTPUT_JSON = BASE_DIR / "data" / "labeled" / "falsification_tests.json"

HORIZONS = {
    "same_quarter": {
        "change_col": "contemporaneous_rate_change",
        "label_col": "contemporaneous_label",
    },
    "next_quarter": {
        "change_col": "forward_rate_change",
        "label_col": "forward_label",
    },
}
N_PERMUTATIONS = 5000
RANDOM_SEED = 123


def safe_spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[float | None, float | None]:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return None, None
    rho, p_value = stats.spearmanr(frame["x"], frame["y"])
    return float(rho), float(p_value)


def shuffle_placebo(
    predictor: np.ndarray,
    outcome: np.ndarray,
    observed_rho: float | None,
    rng: np.random.Generator,
) -> dict[str, float | int | None]:
    if observed_rho is None:
        return {
            "n_permutations": N_PERMUTATIONS,
            "null_mean_rho": None,
            "null_p95_rho": None,
            "one_sided_p_value": None,
        }

    null_scores = []
    for _ in range(N_PERMUTATIONS):
        shuffled = rng.permutation(predictor)
        rho, _ = safe_spearman(shuffled, outcome)
        if rho is not None:
            null_scores.append(rho)

    null = np.array(null_scores, dtype=float)
    if len(null) == 0:
        return {
            "n_permutations": N_PERMUTATIONS,
            "null_mean_rho": None,
            "null_p95_rho": None,
            "one_sided_p_value": None,
        }

    if observed_rho >= 0:
        p_value = (np.sum(null >= observed_rho) + 1) / (len(null) + 1)
    else:
        p_value = (np.sum(null <= observed_rho) + 1) / (len(null) + 1)

    return {
        "n_permutations": int(len(null)),
        "null_mean_rho": float(null.mean()),
        "null_p95_rho": float(np.quantile(null, 0.95)),
        "one_sided_p_value": float(p_value),
    }


def evaluate_bank_horizon(
    df: pd.DataFrame,
    bank: str,
    horizon: str,
    change_col: str,
    label_col: str,
    rng: np.random.Generator,
) -> dict[str, object]:
    valid = df[(df["bank"] == bank) & df[label_col].isin(["DOVISH", "NEUTRAL", "HAWKISH"])].copy()
    valid = valid.dropna(subset=[change_col, "stance_score", "neutral_count", "total_sentences"])
    valid["neutral_ratio"] = valid["neutral_count"] / valid["total_sentences"]

    observed_rho, observed_p = safe_spearman(valid["stance_score"], valid[change_col])
    neutral_rho, neutral_p = safe_spearman(valid["neutral_ratio"], valid[change_col])
    length_rho, length_p = safe_spearman(valid["total_sentences"], valid[change_col])
    shuffle = shuffle_placebo(
        valid["stance_score"].to_numpy(),
        valid[change_col].to_numpy(),
        observed_rho,
        rng,
    )

    return {
        "bank": bank,
        "horizon": horizon,
        "n_documents": int(len(valid)),
        "observed_stance_rho": observed_rho,
        "observed_stance_p": observed_p,
        "shuffled_date_p": shuffle["one_sided_p_value"],
        "shuffled_null_mean_rho": shuffle["null_mean_rho"],
        "shuffled_null_p95_rho": shuffle["null_p95_rho"],
        "neutral_ratio_rho": neutral_rho,
        "neutral_ratio_p": neutral_p,
        "document_length_rho": length_rho,
        "document_length_p": length_p,
    }


def main() -> None:
    df = pd.read_csv(VALIDATION_CSV)
    rng = np.random.default_rng(RANDOM_SEED)

    rows = []
    for bank in sorted(df["bank"].dropna().unique()):
        for horizon, cfg in HORIZONS.items():
            rows.append(
                evaluate_bank_horizon(
                    df=df,
                    bank=bank,
                    horizon=horizon,
                    change_col=cfg["change_col"],
                    label_col=cfg["label_col"],
                    rng=rng,
                )
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_permutations": N_PERMUTATIONS,
                "random_seed": RANDOM_SEED,
                "tests": rows,
            },
            fh,
            indent=2,
        )

    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    for row in rows:
        print(
            f"{row['bank']} {row['horizon']}: "
            f"rho={row['observed_stance_rho']:.3f} "
            f"shuffle_p={row['shuffled_date_p']:.4f} "
            f"neutral_rho={row['neutral_ratio_rho']:.3f} "
            f"length_rho={row['document_length_rho']:.3f}"
        )


if __name__ == "__main__":
    main()

