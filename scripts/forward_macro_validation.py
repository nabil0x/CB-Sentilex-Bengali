#!/usr/bin/env python3
"""
Forward macro validation for zero-label stance scores.

This script fetches annual World Bank macro series and evaluates whether
annual average central-bank stance at year t is associated with year t+1
inflation and exchange-rate outcomes.

Outputs:
    data/raw/macro/world_bank_annual_macro.csv
    data/labeled/forward_macro_validation.csv
    data/labeled/forward_macro_validation.json
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent
STANCE_CSV = BASE_DIR / "data" / "labeled" / "cross_bank_doc_stance.csv"
RAW_MACRO_CSV = BASE_DIR / "data" / "raw" / "macro" / "world_bank_annual_macro.csv"
OUTPUT_CSV = BASE_DIR / "data" / "labeled" / "forward_macro_validation.csv"
OUTPUT_JSON = BASE_DIR / "data" / "labeled" / "forward_macro_validation.json"

BANK_COUNTRY = {
    "BB": "BGD",
    "RBI": "IND",
    "Fed": "USA",
}
INDICATORS = {
    "inflation_annual_pct": "FP.CPI.TOTL.ZG",
    "exchange_rate_lcu_per_usd": "PA.NUS.FCRF",
}
WORLD_BANK_ENDPOINT = "https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
N_PERMUTATIONS = 5000
RANDOM_SEED = 2026


def fetch_world_bank_indicator(country: str, indicator: str) -> list[dict[str, object]]:
    params = urlencode({"format": "json", "per_page": 20000})
    url = f"{WORLD_BANK_ENDPOINT.format(country=country, indicator=indicator)}?{params}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        return []
    return payload[1]


def build_macro_frame() -> pd.DataFrame:
    rows = []
    for bank, country in BANK_COUNTRY.items():
        for series_name, indicator in INDICATORS.items():
            records = fetch_world_bank_indicator(country, indicator)
            for record in records:
                value = record.get("value")
                if value is None:
                    continue
                rows.append(
                    {
                        "bank": bank,
                        "country": country,
                        "year": int(record["date"]),
                        "series": series_name,
                        "indicator": indicator,
                        "value": float(value),
                        "source": "World Bank API",
                        "last_updated": record.get("lastupdated", ""),
                    }
                )

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        raise RuntimeError("No World Bank macro records were fetched.")

    wide = (
        long_df.pivot_table(
            index=["bank", "country", "year"],
            columns="series",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .sort_values(["bank", "year"])
    )
    wide.columns.name = None
    return wide


def build_annual_validation_frame(macro_df: pd.DataFrame) -> pd.DataFrame:
    stance = pd.read_csv(STANCE_CSV)
    annual_stance = (
        stance.groupby(["bank", "year"], as_index=False)
        .agg(
            annual_stance_score=("stance_score", "mean"),
            last_stance_score=("stance_score", "last"),
            n_documents=("doc_id", "count"),
            annual_hawkish_count=("hawkish_count", "sum"),
            annual_dovish_count=("dovish_count", "sum"),
            annual_neutral_count=("neutral_count", "sum"),
            annual_total_sentences=("total_sentences", "sum"),
        )
        .sort_values(["bank", "year"])
    )

    merged = annual_stance.merge(macro_df, on=["bank", "year"], how="left")
    merged = merged.sort_values(["bank", "year"]).copy()

    for col in ["inflation_annual_pct", "exchange_rate_lcu_per_usd"]:
        merged[f"{col}_next_year"] = merged.groupby("bank")[col].shift(-1)
        merged[f"{col}_change_next_year"] = merged[f"{col}_next_year"] - merged[col]

    merged["fx_depreciation_next_year_pct"] = (
        merged["exchange_rate_lcu_per_usd_change_next_year"]
        / merged["exchange_rate_lcu_per_usd"]
        * 100.0
    )
    return merged


def safe_spearman(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None, int]:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 4 or valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
        return None, None, int(len(valid))
    rho, p_value = stats.spearmanr(valid["x"], valid["y"])
    return float(rho), float(p_value), int(len(valid))


def permutation_p_value(x: pd.Series, y: pd.Series, observed_rho: float | None) -> dict[str, float | int | None]:
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if observed_rho is None or len(valid) < 4:
        return {
            "n_permutations": N_PERMUTATIONS,
            "null_mean_abs_rho": None,
            "null_p95_abs_rho": None,
            "two_sided_p_value": None,
        }

    rng = np.random.default_rng(RANDOM_SEED)
    x_values = valid["x"].to_numpy()
    y_values = valid["y"].to_numpy()
    null_abs = []
    for _ in range(N_PERMUTATIONS):
        shuffled_x = rng.permutation(x_values)
        rho, _ = stats.spearmanr(shuffled_x, y_values)
        if not np.isnan(rho):
            null_abs.append(abs(float(rho)))

    null = np.array(null_abs)
    if len(null) == 0:
        return {
            "n_permutations": N_PERMUTATIONS,
            "null_mean_abs_rho": None,
            "null_p95_abs_rho": None,
            "two_sided_p_value": None,
        }

    return {
        "n_permutations": int(len(null)),
        "null_mean_abs_rho": float(null.mean()),
        "null_p95_abs_rho": float(np.quantile(null, 0.95)),
        "two_sided_p_value": float((np.sum(null >= abs(observed_rho)) + 1) / (len(null) + 1)),
    }


def evaluate_outcomes(validation_df: pd.DataFrame) -> dict[str, object]:
    outcomes = {
        "next_year_inflation_level": "inflation_annual_pct_next_year",
        "next_year_inflation_change": "inflation_annual_pct_change_next_year",
        "next_year_fx_depreciation_pct": "fx_depreciation_next_year_pct",
    }

    results: dict[str, object] = {}
    for bank, bank_df in validation_df.groupby("bank"):
        bank_results: dict[str, object] = {}
        for outcome_name, outcome_col in outcomes.items():
            rho, p_value, n_obs = safe_spearman(bank_df["annual_stance_score"], bank_df[outcome_col])
            bank_results[outcome_name] = {
                "n_observations": n_obs,
                "spearman_rho": rho,
                "spearman_p_value": p_value,
                "permutation": permutation_p_value(
                    bank_df["annual_stance_score"],
                    bank_df[outcome_col],
                    rho,
                ),
            }
        results[bank] = bank_results
    return results


def main() -> None:
    RAW_MACRO_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    macro_df = build_macro_frame()
    macro_df.to_csv(RAW_MACRO_CSV, index=False)

    validation_df = build_annual_validation_frame(macro_df)
    validation_df.to_csv(OUTPUT_CSV, index=False)

    results = {
        "source": {
            "name": "World Bank API",
            "indicators": INDICATORS,
            "country_mapping": BANK_COUNTRY,
            "raw_macro_csv": str(RAW_MACRO_CSV.relative_to(BASE_DIR)),
        },
        "n_permutations": N_PERMUTATIONS,
        "results": evaluate_outcomes(validation_df),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"Saved {RAW_MACRO_CSV}")
    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    for bank, bank_results in results["results"].items():
        for outcome, metrics in bank_results.items():
            rho = metrics["spearman_rho"]
            p_value = metrics["spearman_p_value"]
            n_obs = metrics["n_observations"]
            rho_text = "NA" if rho is None else f"{rho:.3f}"
            p_text = "NA" if p_value is None else f"{p_value:.4f}"
            print(f"{bank} {outcome}: n={n_obs}, rho={rho_text}, p={p_text}")


if __name__ == "__main__":
    main()

