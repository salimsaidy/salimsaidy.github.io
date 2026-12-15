# Data Directory Guide

Raw market prices and quarterly financial statement files licensed from **LSEG Workspace** are excluded from this public repository in accordance with LSEG data licensing terms. All non-proprietary public inputs and sample universe definitions are included below.

## Included Public & Non-Proprietary Files

| File | Source | Description |
| :--- | :--- | :--- |
| `bist_universe.csv` | Curated Universe | Core 36 Borsa Istanbul equity tickers, company names, sectors, and TRBC industry classifications |
| `bist_fintech_2021_universe.csv` | Curated Universe | Expanded 45-firm cohort adding nine 2018-2021 brokerage, software, and FinTech IPOs |
| `free_prices_2012_2026.csv` | Yahoo Finance | Daily closing prices (2012-2026) for pre-2018 core equities and out-of-sample brokerage `OSMEN.IS` |
| `tspb/AIM_veri_Spozet_2026_11_.xlsx` | TSPB (`tspb.org.tr`) | Monthly equity investor counts (*Pay Senedi*, 2011 through November 2026) |
| `tspb/BTVY_Veriler_ak_faaliyet_202512_2.xls` | TSPB (`tspb.org.tr`) | Cumulative quarterly equity trading turnover by investor category and online channel (through 2025Q4) |
| `tspb/BTVY_Veriler_ak_karsilastirmali_202512.xlsx` | TSPB (`tspb.org.tr`) | Non-inflation-adjusted brokerage financial statements and client activity metrics (through 2025Q4) |

## Omitted Proprietary / Regenerable Files (`.gitignore`)

If you hold an active **LSEG Workspace** desktop session and a **CBRT EVDS3** API key (`EVDS_API_KEY`), running `src/00_pull_lseg_data.py` through `src/00d_pull_lseg_extensions.py` reconstructs:

- `bist_daily_prices.csv` (36 core equities, daily 2018-2026)
- `bist_fintech_2021_prices.csv` (9 expanded IPOs, daily 2021-2026)
- `bist_quarterly_fundamentals.csv` (quarterly fiscal balance sheet and income items, `FQ0`)
- `bist_corp_debt_fx.csv` (corporate short-term debt, total debt, cash holdings)
- `bist_corp_geo_rev.csv` & `bist_ownership_meta.csv` (segment shares and business-group ownership links)
- `cbrt_macro.csv` (XU100, USD/TRY, CBRT 1-week repo policy rate, headline CPI, realized vol)
- `global_controls_daily.csv` (FRED VIX, US 2Y yield, MSCI Emerging Markets index)
- `turkey_cds_5y.csv` (5-year Turkish sovereign USD CDS spreads)
- `cbrt_evds_survey_expectations.csv` (CBRT Survey of Market Participants policy-rate expectations via `EVDS_API_KEY`)
