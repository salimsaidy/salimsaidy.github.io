# Digital Finance, Financial Inclusion and the Downside Risk of Brokerage Firms: Evidence from Türkiye

**Author:** Salim Saidy  
**Affiliation:** PhD Candidate, Department of Economics, School of Business, Ibn Haldun University, Istanbul, Türkiye  
**Email:** salim.saidy@stu.ihu.edu.tr  
**Website:** https://salimsaidy.github.io/  
**Paper PDF:** [`paper/Saidy_Salim_JMP_Digital_Finance_Brokerage_Risk.pdf`](paper/Saidy_Salim_JMP_Digital_Finance_Brokerage_Risk.pdf)

---

## Overview

This repository provides the full econometric, machine-learning, robustness, verification, and figure-rendering replication package for my Job Market Paper studying how widening digital capital-market access and steep monetary tightening affected listed equity brokerages and cross-sector tail-risk connectedness on Borsa Istanbul (2014-2026).

### Key Empirical Findings

1. **Pre-Tightening Structural Integration:** Listed brokerages experienced their primary shift in equity market risk between 2019 and 2021Q2-2022Q4 alongside surging retail participation and online trading, before monetary tightening began. Bilateral corporate left-tail sensitivity ($\Delta\text{CoVaR}$) rose from 0.85 to 1.98 percentage points (1.22 points above peer firms, $p < 0.001$), surviving thin-trading corrections, price limits, crash-day exclusions, 2014-2019 baselines, ordinary-day comparisons, and out-of-sample replication on `OSMEN.IS`.
2. **Tightening-Era Sensitivity & Aggregate Rotation:** Corporate-to-brokerage QVAR variance share differentials during the 2023Q2-2025Q1 tightening are sensitive to an affiliated conglomerate pair (`INVEO.IS` / `GEDIK.IS`) and mirrored at the conditional median, while direct bilateral $\Delta\text{CoVaR}$ tests are inconclusive ($p = 0.469$). Across the broader market, apparent bank-to-corporate rotation reflects pre-2023 convergence and early-2023 crisis volatility, and policy-rate shocks compress gross outward connectedness across both banks and corporates.
3. **Out-of-Sample Machine Learning & Portfolio Pricing:** While XGBoost outperforms Ridge across recurring firms on balance-sheet ratios, 6-fold held-out-firm cross-validation collapses within-sector accuracy (`0.068` vs. `0.101` for Ridge), showing that flexible trees mainly fit recurring firm identities. Downstream hub-sorted portfolio tail gaps disappear once market beta is hedged.

---

## Repository Structure

```text
.
├── README.md                  # Replication instructions & empirical overview
├── requirements.txt           # Python 3.11+ package dependencies
├── LICENSE                    # MIT code license & third-party data disclaimer
├── paper/
│   └── Saidy_Salim_JMP_Digital_Finance_Brokerage_Risk.pdf   # Final Job Market Paper (51 pages)
├── data/
│   ├── README_DATA.md         # Public vs. proprietary data access guide
│   ├── bist_universe.csv      # Core 36 equity tickers & classifications
│   ├── bist_fintech_2021_universe.csv
│   ├── free_prices_2012_2026.csv        # Yahoo Finance pre-2018 & OSMEN.IS daily closes
│   └── tspb/                  # Public administrative TSPB Excel workbooks
├── src/                       # Data extraction, QVAR, CoVaR, ML/SHAP, LP, & figure scripts
└── outputs/                   # 12 publication figures, JSON metrics, & derived timeseries
```

---

## Data Access and Licensing Note

1. **Proprietary LSEG Workspace Data (Excluded from GitHub):** Raw daily prices and quarterly accounting statements extracted from LSEG Workspace cannot be redistributed publicly under license (`data/bist_*.csv` prices/fundamentals, `data/cbrt_macro.csv`, `data/global_controls_daily.csv`, `data/turkey_cds_5y.csv`, and `outputs/ml_merged_panel.csv` are omitted and listed in `.gitignore`). Licensed LSEG users can regenerate them locally via `src/00_pull_lseg_data.py`, `src/00b_pull_extended_data.py`, and `src/00d_pull_lseg_extensions.py`.
2. **CBRT EVDS3 API:** `src/00c_pull_evds_survey.py` requires an official CBRT EVDS3 key passed via environment variable:
   ```powershell
   $env:EVDS_API_KEY="YOUR_EVDS3_API_KEY"
   python src/00c_pull_evds_survey.py
   ```
3. **Included Public Data & Reproducible Estimation Outputs:** Public TSPB workbooks (`data/tspb/`), Yahoo Finance 2012-2026 closing prices (`data/free_prices_2012_2026.csv`), universe metadata, derived QVAR/CoVaR/TSPB time-series CSVs, 15-seed portfolio returns, and all 12 publication figures are included directly in the repository so every robustness and figure-inspection result can be verified immediately.

---

## Execution Order

Install Python 3.11+ dependencies:

```bash
pip install -r requirements.txt
```

Run scripts from the repository root in the following sequence:

1. **Data Extraction** *(requires active LSEG Workspace session & `EVDS_API_KEY` for steps 00-00d)*:
   - `python src/00_pull_lseg_data.py` — 36 core equities, macro series, sovereign CDS
   - `python src/00b_pull_extended_data.py` — 9 IPO cohort equities, ownership, 2026 refresh
   - `python src/00c_pull_evds_survey.py` — CBRT EVDS3 monthly policy expectations
   - `python src/00d_pull_lseg_extensions.py` — FRED `VIXCLS`, `US2YT=RR`, `.MSCIEF`, corporate debt/cash
   - `python src/00e_pull_tspb_data.py` — public TSPB investor, online-trading, and brokerage income workbooks

2. **Stage 1: Quantile VAR Connectedness & Robustness:**
   - `python src/01_qvar_connectedness.py` — rolling 220-day QVAR(1) TCI, sector spillovers, pairwise matrices
   - `python src/01b_qvar_robustness.py` — 45-firm panel, tail-weighted, USD, volatility, `W = 180/260`, `H = 5`

3. **Stage 2: Machine Learning & TreeSHAP Attribution:**
   - `python src/02_ml_shap_attribution.py` — expanding-window XGBoost/Ridge & TreeSHAP (`2022Q1-2026Q3`)
   - `python src/02b_ml_within_sector_shap.py` — within-sector demeaned predictions, 6-fold held-out-firm CV, `t+4` embargo

4. **Stage 3: Mechanisms, Local Projections, & Downstream Portfolios:**
   - `python src/03_mechanism_and_downstream.py` — TWFE panel regressions, HAC local projections, sovereign CDS, 15-seed portfolio tests
   - `python src/04_polish_and_tables.py` — descriptive stats, Diebold-Mariano tests, frequency decompositions

5. **Audit, Brokerage Mechanisms, & Extended Checks:**
   - `python src/07_referee_robustness.py`, `src/07b_asymmetric_lp_and_appendix_tables.py`, `src/07c_micro_tests.py`
   - `python src/08_journal_extensions.py`
   - `python src/09_referee_audit_fixes.py`, `src/09b_round2_audit_updates.py`, `src/09c_round3_redesign.py`, `src/09d_round4_tspb_and_tests.py`
   - `python src/09e_broker_checks.py` — brokerage pre-tightening & digital-access integration checks (`Tables 2-4`, `Table A8`, `Figures 1-4`, `outputs/broker_checks_log.txt`)

6. **Publication Figures (All 12 Manuscript Figures):**
   - `python src/09e_broker_checks.py` — generates **Figures 1-4**
   - `python src/05_make_publication_figures.py` — generates **Figures 5, 6, 7, 8, 10, 11, and 12**
   - `python src/05c_make_appendix_event_study.py` — generates **Figure 9** (TWFE event study)

---

## Derived Outputs Dictionary (`outputs/`)

| File | Description |
| :--- | :--- |
| `outputs/broker_checks_log.txt` | Full printed tables and exact statistics verified against Section 5 & Appendix Tables A8-A10 |
| `outputs/exposure_2014_2026.npy` | Weekly bilateral tail exposure of 36 core firms to corporates and banks (2014-2026, pp and own SD) |
| `outputs/bilateral_broker_timeseries.csv` | Weekly 405-window bilateral QVAR variance shares received from corporates and banks by sector |
| `outputs/broker_covar_timeseries.csv` | Rolling left-tail and median bilateral $\Delta\text{CoVaR}$ series |
| `outputs/broker_all_sources_timeseries.csv` | Four mutually exclusive brokerage variance shares (`Own`, `Corporates`, `Banks`, `Other non-bank`) |
| `outputs/tspb_macro_retail.csv` | Quarterly TSPB equity investor counts, active accounts, and online trading shares |
| `outputs/tspb_broker_panel.csv` | Firm-quarter brokerage panel merging CoVaR/variance shares with deflated volume, margin interest, and commissions |
| `outputs/portfolio_15seed_daily.csv` | Fixed-thread 15-seed expanding-window High-Hub vs. Low-Hub daily portfolio returns (USD/TRY) and MKT/SMB factors |
| `outputs/referee_audit_results.json` | Consolidated metrics from robustness, Round 2-4 audit checks, permutation tests, and publication-lag ML |

---

## Citation

```bibtex
@unpublished{Saidy2026DigitalFinanceBrokerageRisk,
  author  = {Saidy, Salim},
  title   = {Digital Finance, Financial Inclusion and the Downside Risk of Brokerage Firms: Evidence from T{\"u}rkiye},
  year    = {2026},
  month   = {December},
  note    = {Job Market Paper, Department of Economics, Ibn Haldun University},
  url     = {https://salimsaidy.github.io/}
}
```
