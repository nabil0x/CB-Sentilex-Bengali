#!/usr/bin/env python3
"""
Bootstrap confidence intervals for external validation metrics.

This script adds a consistent uncertainty layer for policy-decision validation,
falsification controls, annual macro validation, and monthly FX validation.

Outputs:
    data/labeled/external_validation_bootstrap_cis.csv
    data/labeled/external_validation_bootstrap_cis.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score


BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_CSV = BASE_DIR / "data" / "labeled" / "policy_decision_validation.csv"
POLICY_JSON = BASE_DIR / "data" / "labeled" / "policy_decision_validation.json"
ANNUAL_MACRO_CSV = BASE_DIR / "data" / "labeled" / "forward_macro_validation.csv"
MONTHLY_FX_CSV = BASE_DIR / "data" / "labeled" / "monthly_fx_validation.csv"
OUTPUT_CSV = BASE_DIR / "data" / "labeled" / "external_validation_bootstrap_cis.csv"
OUTPUT_JSON = BASE_DIR / "data" / "labeled" / "external_validation_bootstrap_cis.json"

LABELS = ["DOVISH", "NEUTRAL", "HAWKISH"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
N_BOOTSTRAPS = 2000
RANDOM_SEED = 2028

POLICY_HORIZONS = {
    "same_quarter": {
        "label_col": "contemporaneous_label",
        "change_col": "contemporaneous_rate_change",
        "json_key": "contemporaneous",
        "display": "Same quarter",
    },
    "next_quarter": {
        "label_col": "forward_label",
        "change_col": "forward_rate_change",
        "json_key": "forward_next_quarter",
        "display": "Next quarter",
    },
}

ANNUAL_OUTCOMES = {
    "Inflation level": "inflation_annual_pct_next_year",
    "Inflation change": "inflation_annual_pct_change_next_year",
    "FX depreciation": "fx_depreciation_next_year_pct",
}

MONTHLY_FX_OUTCOMES = {
    "1 month": "fx_depreciation_1m_pct",
    "3 months": "fx_depreciation_3m_pct",
    "6 months": "fx_depreciation_6m_pct",
}


def clean_pair(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_arr = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y_arr = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    return x_arr[valid], y_arr[valid]


def spearman_arrays(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 4 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    x_rank = stats.rankdata(x)
    y_rank = stats.rankdata(y)
    rho = np.corrcoef(x_rank, y_rank)[0, 1]
    if not np.isfinite(rho):
        return None
    return float(rho)


def safe_spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float | None:
    x_arr, y_arr = clean_pair(x, y)
    return spearman_arrays(x_arr, y_arr)


def bootstrap_spearman_ci(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float | int | None]:
    x_arr, y_arr = clean_pair(x, y)
    if len(x_arr) < 4:
        return empty_ci(0)

    estimates = []
    for _ in range(N_BOOTSTRAPS):
        idx = rng.integers(0, len(x_arr), size=len(x_arr))
        value = spearman_arrays(x_arr[idx], y_arr[idx])
        if value is not None:
            estimates.append(value)
    return percentile_ci(estimates)


def labels_to_ids(y_true: pd.Series, y_pred: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"true": y_true, "pred": y_pred}).dropna()
    frame = frame[frame["true"].isin(LABELS) & frame["pred"].isin(LABELS)]
    true_ids = frame["true"].map(LABEL_TO_ID).to_numpy(dtype=int)
    pred_ids = frame["pred"].map(LABEL_TO_ID).to_numpy(dtype=int)
    return true_ids, pred_ids


def macro_f1_ids(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 4:
        return None
    return float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average="macro", zero_division=0))


def balanced_accuracy_ids(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 4:
        return None
    recalls = []
    for label_id in range(len(LABELS)):
        mask = y_true == label_id
        denom = int(mask.sum())
        if denom == 0:
            recalls.append(0.0)
        else:
            recalls.append(float(((y_pred == label_id) & mask).sum() / denom))
    return float(np.mean(recalls))


def bootstrap_label_ci(
    y_true: pd.Series,
    y_pred: pd.Series,
    metric: str,
    rng: np.random.Generator,
) -> dict[str, float | int | None]:
    true_ids, pred_ids = labels_to_ids(y_true, y_pred)
    if len(true_ids) < 4:
        return empty_ci(0)

    metric_fn = macro_f1_ids if metric == "macro_f1" else balanced_accuracy_ids
    estimates = []
    for _ in range(N_BOOTSTRAPS):
        idx = rng.integers(0, len(true_ids), size=len(true_ids))
        value = metric_fn(true_ids[idx], pred_ids[idx])
        if value is not None and np.isfinite(value):
            estimates.append(value)
    return percentile_ci(estimates)


def empty_ci(n_valid: int) -> dict[str, float | int | None]:
    return {
        "n_bootstraps": N_BOOTSTRAPS,
        "n_valid_bootstraps": int(n_valid),
        "ci_low": None,
        "ci_high": None,
    }


def percentile_ci(estimates: list[float]) -> dict[str, float | int | None]:
    if len(estimates) < 100:
        return empty_ci(len(estimates))
    arr = np.array(estimates, dtype=float)
    return {
        "n_bootstraps": N_BOOTSTRAPS,
        "n_valid_bootstraps": int(len(arr)),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
    }


def row(
    validation_layer: str,
    bank: str,
    horizon_or_outcome: str,
    metric: str,
    n_observations: int,
    estimate: float | None,
    ci: dict[str, float | int | None],
    notes: str = "",
) -> dict[str, object]:
    return {
        "validation_layer": validation_layer,
        "bank": bank,
        "horizon_or_outcome": horizon_or_outcome,
        "metric": metric,
        "n_observations": int(n_observations),
        "estimate": estimate,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n_bootstraps": ci["n_bootstraps"],
        "n_valid_bootstraps": ci["n_valid_bootstraps"],
        "notes": notes,
    }


def add_policy_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    policy_df = pd.read_csv(POLICY_CSV)
    with open(POLICY_JSON, "r", encoding="utf-8") as fh:
        policy_json = json.load(fh)

    rows = []
    for bank, bank_df in policy_df.groupby("bank"):
        for cfg in POLICY_HORIZONS.values():
            valid = bank_df[bank_df[cfg["label_col"]].isin(LABELS)].dropna(
                subset=["stance_score", cfg["change_col"]]
            )
            if valid.empty:
                continue

            json_block = policy_json["banks"][bank][cfg["json_key"]]
            best_band = json_block["best_neutral_band"]
            pred_col = f"stance_label_band_{float(best_band):.2f}"
            best_metrics = json_block["neutral_band_results"][best_band]
            notes = f"Best neutral band = {best_band}"

            rows.append(
                row(
                    "policy_decision",
                    bank,
                    cfg["display"],
                    "spearman_rho",
                    len(valid),
                    safe_spearman(valid["stance_score"], valid[cfg["change_col"]]),
                    bootstrap_spearman_ci(valid["stance_score"], valid[cfg["change_col"]], rng),
                    notes,
                )
            )
            rows.append(
                row(
                    "policy_decision",
                    bank,
                    cfg["display"],
                    "macro_f1",
                    len(valid),
                    float(best_metrics["macro_f1"]),
                    bootstrap_label_ci(valid[cfg["label_col"]], valid[pred_col], "macro_f1", rng),
                    notes,
                )
            )
            rows.append(
                row(
                    "policy_decision",
                    bank,
                    cfg["display"],
                    "balanced_accuracy",
                    len(valid),
                    float(best_metrics["balanced_accuracy"]),
                    bootstrap_label_ci(valid[cfg["label_col"]], valid[pred_col], "balanced_accuracy", rng),
                    notes,
                )
            )
    return rows


def add_falsification_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    df = pd.read_csv(POLICY_CSV)
    df["neutral_ratio"] = df["neutral_count"] / df["total_sentences"]
    predictors = {
        "observed_stance_rho": "stance_score",
        "neutral_ratio_rho": "neutral_ratio",
        "document_length_rho": "total_sentences",
    }

    rows = []
    for bank, bank_df in df.groupby("bank"):
        for cfg in POLICY_HORIZONS.values():
            valid = bank_df[bank_df[cfg["label_col"]].isin(LABELS)].dropna(
                subset=[cfg["change_col"], "stance_score", "neutral_ratio", "total_sentences"]
            )
            if valid.empty:
                continue
            for metric_name, predictor_col in predictors.items():
                rows.append(
                    row(
                        "falsification",
                        bank,
                        cfg["display"],
                        metric_name,
                        len(valid),
                        safe_spearman(valid[predictor_col], valid[cfg["change_col"]]),
                        bootstrap_spearman_ci(valid[predictor_col], valid[cfg["change_col"]], rng),
                    )
                )
    return rows


def add_annual_macro_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    df = pd.read_csv(ANNUAL_MACRO_CSV)
    rows = []
    for bank, bank_df in df.groupby("bank"):
        for outcome_name, outcome_col in ANNUAL_OUTCOMES.items():
            valid = bank_df.dropna(subset=["annual_stance_score", outcome_col])
            if valid.empty:
                continue
            rows.append(
                row(
                    "annual_macro",
                    bank,
                    outcome_name,
                    "spearman_rho",
                    len(valid),
                    safe_spearman(valid["annual_stance_score"], valid[outcome_col]),
                    bootstrap_spearman_ci(valid["annual_stance_score"], valid[outcome_col], rng),
                )
            )
    return rows


def add_monthly_fx_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    df = pd.read_csv(MONTHLY_FX_CSV)
    rows = []
    for bank, bank_df in df.groupby("bank"):
        for window_name, outcome_col in MONTHLY_FX_OUTCOMES.items():
            valid = bank_df.dropna(subset=["stance_score", outcome_col])
            if valid.empty:
                continue
            rows.append(
                row(
                    "monthly_fx",
                    bank,
                    window_name,
                    "spearman_rho",
                    len(valid),
                    safe_spearman(valid["stance_score"], valid[outcome_col]),
                    bootstrap_spearman_ci(valid["stance_score"], valid[outcome_col], rng),
                )
            )
    return rows


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    rows.extend(add_policy_rows(rng))
    rows.extend(add_falsification_rows(rng))
    rows.extend(add_annual_macro_rows(rng))
    rows.extend(add_monthly_fx_rows(rng))

    out = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)

    payload = {
        "n_bootstraps": N_BOOTSTRAPS,
        "random_seed": RANDOM_SEED,
        "method": "Percentile bootstrap over documents or annual observations within each bank/horizon/outcome.",
        "results": rows,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    for item in rows:
        estimate = item["estimate"]
        ci_low = item["ci_low"]
        ci_high = item["ci_high"]
        estimate_text = "NA" if estimate is None else f"{estimate:.3f}"
        ci_text = "NA" if ci_low is None else f"[{ci_low:.3f}, {ci_high:.3f}]"
        print(
            f"{item['validation_layer']} | {item['bank']} | "
            f"{item['horizon_or_outcome']} | {item['metric']}: "
            f"{estimate_text} {ci_text}"
        )


if __name__ == "__main__":
    main()
