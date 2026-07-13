#!/usr/bin/env python3
"""
Monthly FX validation for zero-label stance scores.

This script fetches monthly end-of-period BIS exchange rates against the USD
and evaluates whether document-level stance scores are associated with future
currency depreciation over 1-, 3-, and 6-month windows.

Positive FX changes mean local currency depreciation because the series are
local currency units per US dollar.

Outputs:
    data/raw/macro/bis_monthly_fx.csv
    data/labeled/monthly_fx_validation.csv
    data/labeled/monthly_fx_validation.json
"""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent.parent
STANCE_CSV = BASE_DIR / "data" / "labeled" / "cross_bank_doc_stance.csv"
RAW_FX_CSV = BASE_DIR / "data" / "raw" / "macro" / "bis_monthly_fx.csv"
OUTPUT_CSV = BASE_DIR / "data" / "labeled" / "monthly_fx_validation.csv"
OUTPUT_JSON = BASE_DIR / "data" / "labeled" / "monthly_fx_validation.json"

BIS_ENDPOINT = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/{key}"
BANK_FX_SERIES = {
    "BB": {"key": "M.BD.BDT.E", "currency": "BDT", "country": "Bangladesh"},
    "RBI": {"key": "M.IN.INR.E", "currency": "INR", "country": "India"},
}
WINDOWS = [1, 3, 6]
N_PERMUTATIONS = 5000
RANDOM_SEED = 2027


def fetch_bis_fx_series(bank: str, series_cfg: dict[str, str]) -> pd.DataFrame:
    params = urlencode({"format": "csvfile"})
    url = f"{BIS_ENDPOINT.format(key=series_cfg['key'])}?{params}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))
    expected_cols = {"TIME_PERIOD", "OBS_VALUE"}
    if not expected_cols.issubset(df.columns):
        raise RuntimeError(f"BIS response for {bank} did not include expected columns.")

    out = df[["TIME_PERIOD", "OBS_VALUE", "OBS_STATUS", "TITLE"]].copy()
    out["bank"] = bank
    out["country"] = series_cfg["country"]
    out["currency"] = series_cfg["currency"]
    out["source"] = "BIS WS_XRU monthly exchange rates"
    out["month"] = pd.PeriodIndex(out["TIME_PERIOD"], freq="M")
    out["fx_lcu_per_usd"] = pd.to_numeric(out["OBS_VALUE"], errors="coerce")
    out = out.dropna(subset=["fx_lcu_per_usd"])
    return out[
        [
            "bank",
            "country",
            "currency",
            "month",
            "fx_lcu_per_usd",
            "OBS_STATUS",
            "TITLE",
            "source",
        ]
    ]


def build_fx_frame() -> pd.DataFrame:
    frames = [fetch_bis_fx_series(bank, cfg) for bank, cfg in BANK_FX_SERIES.items()]
    return pd.concat(frames, ignore_index=True).sort_values(["bank", "month"])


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
    return {
        "n_permutations": int(len(null)),
        "null_mean_abs_rho": float(null.mean()),
        "null_p95_abs_rho": float(np.quantile(null, 0.95)),
        "two_sided_p_value": float((np.sum(null >= abs(observed_rho)) + 1) / (len(null) + 1)),
    }


def build_validation_frame(fx_df: pd.DataFrame) -> pd.DataFrame:
    stance = pd.read_csv(STANCE_CSV)
    stance["date"] = pd.to_datetime(stance["date"])
    stance = stance[stance["bank"].isin(BANK_FX_SERIES)].copy()
    stance["statement_month"] = stance["date"].dt.to_period("M")
    stance["pre_month"] = stance["statement_month"] - 1

    fx_lookup = {
        (row.bank, row.month): row.fx_lcu_per_usd
        for row in fx_df.itertuples(index=False)
    }

    rows = []
    for row in stance.itertuples(index=False):
        base = row._asdict()
        pre_fx = fx_lookup.get((row.bank, row.pre_month))
        base["pre_month"] = str(row.pre_month)
        base["pre_fx_lcu_per_usd"] = pre_fx

        for window in WINDOWS:
            post_month = row.statement_month + (window - 1)
            post_fx = fx_lookup.get((row.bank, post_month))
            base[f"post_{window}m_month"] = str(post_month)
            base[f"post_{window}m_fx_lcu_per_usd"] = post_fx
            if pre_fx is not None and post_fx is not None and pre_fx != 0:
                base[f"fx_depreciation_{window}m_pct"] = (post_fx - pre_fx) / pre_fx * 100.0
            else:
                base[f"fx_depreciation_{window}m_pct"] = np.nan
        rows.append(base)

    return pd.DataFrame(rows)


def evaluate(validation_df: pd.DataFrame) -> dict[str, object]:
    results: dict[str, object] = {}
    for bank, bank_df in validation_df.groupby("bank"):
        bank_results: dict[str, object] = {}
        for window in WINDOWS:
            outcome = f"fx_depreciation_{window}m_pct"
            rho, p_value, n_obs = safe_spearman(bank_df["stance_score"], bank_df[outcome])
            bank_results[f"{window}m"] = {
                "n_observations": n_obs,
                "spearman_rho": rho,
                "spearman_p_value": p_value,
                "permutation": permutation_p_value(bank_df["stance_score"], bank_df[outcome], rho),
            }
        results[bank] = bank_results
    return results


def main() -> None:
    RAW_FX_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    fx_df = build_fx_frame()
    fx_df.to_csv(RAW_FX_CSV, index=False)

    validation_df = build_validation_frame(fx_df)
    validation_df.to_csv(OUTPUT_CSV, index=False)

    results = {
        "source": {
            "name": "Bank for International Settlements",
            "dataset": "WS_XRU monthly exchange rates against USD",
            "raw_fx_csv": str(RAW_FX_CSV.relative_to(BASE_DIR)),
            "bank_series": BANK_FX_SERIES,
        },
        "timing_convention": (
            "pre_fx is previous month-end. 1m uses statement month-end; "
            "3m and 6m use the corresponding future month-end."
        ),
        "n_permutations": N_PERMUTATIONS,
        "results": evaluate(validation_df),
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"Saved {RAW_FX_CSV}")
    print(f"Saved {OUTPUT_CSV}")
    print(f"Saved {OUTPUT_JSON}")
    for bank, bank_results in results["results"].items():
        for window, metrics in bank_results.items():
            rho = metrics["spearman_rho"]
            p_value = metrics["spearman_p_value"]
            n_obs = metrics["n_observations"]
            rho_text = "NA" if rho is None else f"{rho:.3f}"
            p_text = "NA" if p_value is None else f"{p_value:.4f}"
            print(f"{bank} {window}: n={n_obs}, rho={rho_text}, p={p_text}")


if __name__ == "__main__":
    main()

