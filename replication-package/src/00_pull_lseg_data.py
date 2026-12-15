"""
Stage 0: Pull Borsa Istanbul (BIST) equity universe, daily prices, quarterly
fundamentals, and Turkish macro controls from LSEG Workspace (`lseg-data`).

Outputs:
    data/bist_universe.csv
    data/bist_daily_prices.csv
    data/bist_quarterly_fundamentals.csv
    data/cbrt_macro.csv
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import lseg.data as ld

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2018-01-01"
END_DATE = "2026-12-09"
FUND_START_DATE = "2017-10-01"  # include 2017Q4 for lag/growth calculations

# Balanced 36-firm BIST liquid universe (all active & listed by 2018-01-02)
UNIVERSE_GROUPS: dict[str, list[str]] = {
    "Bank": [
        "GARAN.IS",  # Turkiye Garanti Bankasi
        "AKBNK.IS",  # Akbank
        "ISCTR.IS",  # Turkiye Is Bankasi
        "YKBNK.IS",  # Yapi ve Kredi Bankasi
        "VAKBN.IS",  # Turkiye Vakiflar Bankasi (state)
        "HALKB.IS",  # Turkiye Halk Bankasi (state)
        "TSKB.IS",   # Industrial Development Bank of Turkey
        "ALBRK.IS",  # Albaraka Turk Katilim Bankasi (participation)
        "SKBNK.IS",  # Sekerbank
    ],
    "FinTech_Brokerage": [
        "ISMEN.IS",  # Is Yatirim Menkul Degerler (brokerage)
        "GEDIK.IS",  # Gedik Yatirim Menkul Degerler (brokerage)
        "INFO.IS",   # Info Yatirim Menkul Degerler (brokerage)
        "GLBMD.IS",  # Global Menkul Degerler (brokerage)
        "INVEO.IS",  # Inveo Yatirim Holding (brokerage/fintech VC)
        "ISFIN.IS",  # Is Finansal Kiralama (non-bank financial)
        "GARFA.IS",  # Garanti Faktoring (non-bank financial)
        "LOGO.IS",   # Logo Yazilim (enterprise/e-invoice/fintech software)
        "ARENA.IS",  # Arena Bilgisayar (Paynet payment-tech & IT)
        "PKART.IS",  # Plastikkart Akilli Kart (payment/EMV smart cards)
        "LINK.IS",   # Link Bilgisayar (ERP/accounting software)
        "KRONT.IS",  # Kron Teknoloji (cybersecurity/financial software)
    ],
    "Corporate": [
        "THYAO.IS",  # Turk Hava Yollari
        "TUPRS.IS",  # Tupras
        "BIMAS.IS",  # BIM Birlesik Magazalar
        "EREGL.IS",  # Eregli Demir ve Celik
        "FROTO.IS",  # Ford Otosan
        "TOASO.IS",  # Tofas
        "ASELS.IS",  # Aselsan
        "TCELL.IS",  # Turkcell
        "TTKOM.IS",  # Turk Telekom
        "SISE.IS",   # Sisecam
        "ENKAI.IS",  # Enka Insaat
        "MGROS.IS",  # Migros
        "AEFES.IS",  # Anadolu Efes
        "TAVHL.IS",  # TAV Havalimanlari
        "PGSUS.IS",  # Pegasus
    ],
}


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def pull_universe(all_rics: list[str], ric_to_group: dict[str, str]) -> pd.DataFrame:
    print("Pulling static universe metadata...")
    fields = [
        "TR.RIC",
        "TR.CommonName",
        "TR.TRBCIndustry",
        "TR.TRBCBusinessSector",
        "TR.TRBCActivity",
        "TR.FirstTradeDate",
        "TR.CompanyMarketCap",
    ]
    df = ld.get_data(all_rics, fields, parameters={"Curn": "TRY"})
    df["Group"] = df["Instrument"].map(ric_to_group)
    df["TR.RIC"] = df["RIC"].fillna(df["Instrument"])
    # Standardize clean column names while preserving spec fields
    df = df.rename(
        columns={
            "RIC": "TR_RIC",
            "Company Common Name": "CommonName",
            "TRBC Industry Name": "TRBCIndustry",
            "TRBC Business Sector Name": "TRBCBusinessSector",
            "TRBC Activity Name": "TRBCActivity",
            "First Trade Date": "FirstTradeDate",
            "Company Market Cap": "MarketCap_TRY",
        }
    )
    cols = [
        "Instrument",
        "TR_RIC",
        "Group",
        "CommonName",
        "TRBCIndustry",
        "TRBCBusinessSector",
        "TRBCActivity",
        "FirstTradeDate",
        "MarketCap_TRY",
    ]
    df = df[[c for c in cols if c in df.columns]]
    out_path = DATA_DIR / "bist_universe.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df)} firms).")
    return df


def pull_daily_prices(all_rics: list[str]) -> pd.DataFrame:
    print("Pulling daily prices, volume, and market cap...")
    frames = []
    for batch in chunked(all_rics, 12):
        d = ld.get_data(
            batch,
            [
                "TR.PriceClose.date",
                "TR.PriceClose",
                "TR.Volume",
                "TR.CompanyMarketCap",
            ],
            parameters={
                "SDate": START_DATE,
                "EDate": END_DATE,
                "Frq": "D",
                "Curn": "TRY",
            },
        )
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "Price Close": "PriceClose",
            "Company Market Cap": "CompanyMarketCap",
        }
    )
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["PriceClose", "Volume", "CompanyMarketCap"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "PriceClose"]).sort_values(["Instrument", "Date"])
    df = df.drop_duplicates(subset=["Instrument", "Date"])
    out_path = DATA_DIR / "bist_daily_prices.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df):,} rows, {df['Instrument'].nunique()} firms).")
    return df


def pull_quarterly_fundamentals(all_rics: list[str]) -> pd.DataFrame:
    print("Pulling quarterly fundamentals (FQ0)...")
    frames = []
    fields = [
        "TR.TotalAssets.date",
        "TR.TotalAssets.periodenddate",
        "TR.TotalAssets",
        "TR.TotalDebtOutstanding",
        "TR.NetIncome",
        "TR.NetInterestIncome",
        "TR.TotalOperatingExpense",
        "TR.OperatingExpenses",
        "TR.TotalRevenue",
        "TR.F.TotShHoldEq",
        "TR.CompanyMarketCap",
    ]
    for batch in chunked(all_rics, 10):
        d = ld.get_data(
            batch,
            fields,
            parameters={
                "SDate": FUND_START_DATE,
                "EDate": END_DATE,
                "Frq": "FQ",
                "Period": "FQ0",
                "Curn": "TRY",
            },
        )
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    rename_map = {
        "Period End Date": "PeriodEndDate",
        "Total Assets": "TotalAssets",
        "Total Debt": "TotalDebtOutstanding",
        "Net Income Incl Extra Before Distributions": "NetIncome",
        "Net Interest Income": "NetInterestIncome",
        "Total Operating Expense": "TotalOperatingExpense",
        "Operating Expenses": "OperatingExpenses",
        "Total Revenue": "TotalRevenue",
        "Total Shareholders' Equity incl Minority Intr & Hybrid Debt": "TotalEquity",
        "Company Market Cap": "CompanyMarketCap",
    }
    df = df.rename(columns=rename_map)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if "PeriodEndDate" in df.columns:
        df["PeriodEndDate"] = pd.to_datetime(df["PeriodEndDate"], errors="coerce")
    num_cols = [
        "TotalAssets",
        "TotalDebtOutstanding",
        "NetIncome",
        "NetInterestIncome",
        "TotalOperatingExpense",
        "OperatingExpenses",
        "TotalRevenue",
        "TotalEquity",
        "CompanyMarketCap",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Unify operating expense: use TotalOperatingExpense for corporates/fintechs, OperatingExpenses for banks
    if "TotalOperatingExpense" in df.columns and "OperatingExpenses" in df.columns:
        df["UnifiedOperatingExpense"] = df["TotalOperatingExpense"].fillna(df["OperatingExpenses"])
    elif "TotalOperatingExpense" in df.columns:
        df["UnifiedOperatingExpense"] = df["TotalOperatingExpense"]

    df = df.dropna(subset=["Date"]).sort_values(["Instrument", "Date"])
    df = df.drop_duplicates(subset=["Instrument", "Date"])
    df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)
    out_path = DATA_DIR / "bist_quarterly_fundamentals.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df):,} rows, {df['Instrument'].nunique()} firms).")
    return df


def pull_macro_controls() -> pd.DataFrame:
    print("Pulling Turkish macro series (USD/TRY, CBRT policy rate, CPI YoY)...")
    # 1. Daily USD/TRY
    fx = ld.get_history("TRY=", start=START_DATE, end=END_DATE, interval="1D")
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx_mid = pd.to_numeric(fx["MID_PRICE"], errors="coerce").fillna(
        pd.to_numeric(fx["BID"], errors="coerce")
    )
    macro = pd.DataFrame({"USDTRY": fx_mid})
    macro["USDTRY_LogRet"] = np.log(macro["USDTRY"]).diff()
    macro["USDTRY_Vol20d"] = macro["USDTRY_LogRet"].rolling(20).std() * np.sqrt(252)

    # 2. CBRT 1-week repo policy rate (event dates daily + monthly anchor)
    repo_d = ld.get_history("aTRCBLR", start="2017-01-01", end=END_DATE, interval="1D")
    repo_d.index = pd.to_datetime(repo_d.index).tz_localize(None)
    repo_s = pd.to_numeric(repo_d.iloc[:, 0], errors="coerce").dropna()

    # Combine index and forward-fill policy rate onto daily business calendar
    full_idx = macro.index.union(repo_s.index).sort_values()
    repo_ffill = repo_s.reindex(full_idx).ffill().reindex(macro.index)
    macro["CBRT_PolicyRate"] = repo_ffill

    # 3. Headline CPI YoY (monthly) -> reindexed & forward-filled to daily
    cpi = ld.get_history("TRCPIY=ECI", start="2017-10-01", end=END_DATE, interval="1M")
    cpi.index = pd.to_datetime(cpi.index).tz_localize(None)
    cpi_s = pd.to_numeric(cpi.iloc[:, 0], errors="coerce").dropna()
    cpi_idx = macro.index.union(cpi_s.index).sort_values()
    macro["CPI_YoY"] = cpi_s.reindex(cpi_idx).ffill().reindex(macro.index)

    # 4. BIST-100 & BIST Bank & BIST Tech benchmarks for reference
    for ric, col in [(".XU100", "XU100"), (".XBANK", "XBANK"), (".XUTEK", "XUTEK")]:
        idx_h = ld.get_history(ric, start=START_DATE, end=END_DATE, interval="1D")
        idx_h.index = pd.to_datetime(idx_h.index).tz_localize(None)
        macro[col] = pd.to_numeric(idx_h["TRDPRC_1"], errors="coerce").reindex(macro.index)

    macro = macro.reset_index().rename(columns={"index": "Date", "Date": "Date"})
    macro["Quarter"] = pd.to_datetime(macro["Date"]).dt.to_period("Q").astype(str)
    out_path = DATA_DIR / "cbrt_macro.csv"
    macro.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(macro):,} daily rows).")
    return macro


def main() -> None:
    all_rics = [r for grp in UNIVERSE_GROUPS.values() for r in grp]
    ric_to_group = {r: g for g, lst in UNIVERSE_GROUPS.items() for r in lst}

    session = ld.open_session()
    print(f"LSEG session state: {session.open_state}")
    try:
        uni = pull_universe(all_rics, ric_to_group)
        prices = pull_daily_prices(all_rics)
        funds = pull_quarterly_fundamentals(all_rics)
        macro = pull_macro_controls()
    finally:
        ld.close_session()

    print("\n=== Data Pull Summary ===")
    print("Universe counts by Group:\n", uni["Group"].value_counts())
    print("Price date range:", prices["Date"].min().date(), "to", prices["Date"].max().date())
    print("Fundamentals quarter range:", funds["Quarter"].min(), "to", funds["Quarter"].max())
    print("Macro missing counts:\n", macro[["USDTRY", "CBRT_PolicyRate", "CPI_YoY", "XU100"]].isna().sum())


if __name__ == "__main__":
    main()
