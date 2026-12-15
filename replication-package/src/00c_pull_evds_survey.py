"""
Pull CBRT Survey of Market Participants (Piyasa Katilimcilar Anketi)
1-week repo rate expectations from official CBRT EVDS3 API.

Series pulled:
    TP.PKAUO.S04.A.U: Expectation of One-Week CBRT Repo Auction Interest Rate
                      by the End of the Current Month (%)
    TP.PKAUO.S04.B.U: Expectation of 3 Months Ahead One-Week CBRT Repo Auction
                      Interest Rate (%)

Usage:
    $env:EVDS_API_KEY="YOUR_KEY"; python src/00c_pull_evds_survey.py

Output:
    data/cbrt_evds_survey_expectations.csv
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    api_key = os.environ.get("EVDS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("EVDS_API_KEY environment variable is required.")

    url = (
        "https://evds3.tcmb.gov.tr/igmevdsms-dis/"
        "series=TP.PKAUO.S04.A.U-TP.PKAUO.S04.C.U-TP.PKAUO.S04.B.U"
        "&startDate=01-01-2018&endDate=31-12-2026&type=json"
    )
    resp = requests.get(url, headers={"key": api_key}, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    items = payload.get("items", [])
    if not items:
        raise RuntimeError(f"Empty EVDS response: {payload}")

    df = pd.DataFrame(items)
    # Normalize EVDS 'YYYY-M' -> 'YYYY-MM'
    parts = df["Tarih"].astype(str).str.split("-", expand=True)
    df["YearMonth"] = parts[0].str.zfill(4) + "-" + parts[1].str.zfill(2)
    df["EVDS_Exp_Repo_CurrMonth"] = pd.to_numeric(df.get("TP_PKAUO_S04_A_U"), errors="coerce")
    df["EVDS_Exp_Repo_FirstMtg"] = pd.to_numeric(df.get("TP_PKAUO_S04_C_U"), errors="coerce")
    df["EVDS_Exp_Repo_3M"] = pd.to_numeric(df.get("TP_PKAUO_S04_B_U"), errors="coerce")
    # Splice S04.A.U (2018-01 to 2025-05) with S04.C.U (2025-06 onward, when CBRT renamed current-month to first-meeting)
    df["EVDS_Exp_Repo"] = df["EVDS_Exp_Repo_CurrMonth"].fillna(df["EVDS_Exp_Repo_FirstMtg"])
    df = df[["YearMonth", "EVDS_Exp_Repo", "EVDS_Exp_Repo_CurrMonth", "EVDS_Exp_Repo_FirstMtg", "EVDS_Exp_Repo_3M"]].copy()

    # Merge with end-of-month actual CBRT policy rate from data/cbrt_macro.csv
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).sort_values("Date")
    macro["YearMonth"] = macro["Date"].dt.strftime("%Y-%m")
    eom = (
        macro.groupby("YearMonth", as_index=False)["CBRT_PolicyRate"]
        .last()
        .rename(columns={"CBRT_PolicyRate": "Actual_Repo_EOM"})
    )
    merged = df.merge(eom, on="YearMonth", how="left")
    merged["Quarter"] = pd.PeriodIndex(merged["YearMonth"], freq="M").asfreq("Q").astype(str)
    merged["Survey_Surprise_pp"] = merged["Actual_Repo_EOM"] - merged["EVDS_Exp_Repo"]

    out_path = DATA_DIR / "cbrt_evds_survey_expectations.csv"
    merged.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(merged)} monthly rows).")
    print("Date range:", merged["YearMonth"].min(), "to", merged["YearMonth"].max())
    print("Non-null spliced survey rows:", merged["EVDS_Exp_Repo"].notna().sum())
    print("Non-null surprise rows:", merged["Survey_Surprise_pp"].notna().sum())
    print("\nLargest absolute monthly CBRT survey surprises:")
    top = merged.dropna(subset=["Survey_Surprise_pp"]).reindex(
        merged["Survey_Surprise_pp"].abs().sort_values(ascending=False).index
    ).head(12)
    print(top[["YearMonth", "EVDS_Exp_Repo", "Actual_Repo_EOM", "Survey_Surprise_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
