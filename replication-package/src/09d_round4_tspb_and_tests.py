"""
Stage 9D: Round 4 Referee Verification & Public TSPB Digital Finance Tests.

Computes and merges into outputs/referee_audit_results.json under "round4_checks_and_tspb"
(and patches round3_option_b.bilateral_covar.xu100_dcovar_* to forward-filled values):
  Block A:
    - All 4 sources of Core Brokers' (N=5) variance: Own, Corporates, Banks, Other Non-Bank
      across Pre-Tightening, Tightening, Post-Tightening -> outputs/broker_all_sources_timeseries.csv
    - Corporate-to-broker DiD & C(36, 5) permutation at q=0.05, q=0.50, and plain corr (Phi=0)
    - Inveo-Gedik (81.87% ownership) correlation (0.54) & sensitivity: GEDIK+INVEO averaged
      as 1 unit, and dropping both (for q=0.05, q=0.50, plain corr)
    - Within-tightening timing: share of window days >= 2023-06-22 (first pure window 2024-05-13),
      early 2023Q2-2024Q1 vs late 2024Q3-2025Q1 (5 brokers & pair merged)
    - Relative broker-minus-others trend (0.14 pp/qtr) & firm-detrended permutation
    - Unweighted q=0.05 vs q=0.50 full-sample cross-sector matrix comparison
    - Forward-filled XU100 firm-to-market Delta-CoVaR trend deviations (-0.028 / 0.250)
  Block B:
    - Expanded bilateral Delta-CoVaR (Corporates & Banks, raw & own-SD units, joint)
      across 405 core windows and 221 45-firm windows; corporate MDE (80% power) and
      daily return SD comparison for FinTech IPOs vs core 36 firms
  Block C:
    - Pre-tightening digitalization shift: 2019 vs 2021Q2-2022Q4 (excluding 12 Mar 2020 crash windows)
      for all 5 brokers and excluding GEDIK+INVEO
  Block D:
    - Public TSPB extraction: monthly equity investor/account counts (2018-2026/11),
      quarterly internet share of equity trading (2019Q1-2025Q4), and broker-level
      quarterly client equity trading volume, commissions, and client margin-lending
      interest income (standalone Q flows deflated to constant 2019Q1 TRY) ->
      outputs/tspb_macro_retail.csv, outputs/tspb_broker_panel.csv
    - Pre-specified firm + quarter FE broker-panel regressions and Newey-West HAC
      aggregate retail-digitalization time-series tests.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as t_dist
from sklearn.linear_model import QuantileRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TSPB_DIR = DATA_DIR / "tspb"
OUT_DIR = PROJECT_ROOT / "outputs"

SUBGROUP_MAP = {
    **dict.fromkeys("ISMEN.IS GEDIK.IS INFO.IS GLBMD.IS INVEO.IS".split(), "Brokers"),
    **dict.fromkeys("ISFIN.IS GARFA.IS".split(), "Leasing"),
    **dict.fromkeys("LOGO.IS ARENA.IS PKART.IS LINK.IS KRONT.IS".split(), "Tech"),
}
NEW_BROKERS = {"OYYAT.IS", "UNLU.IS"}
ALL_CONTROLS = ["Banks", "Corporates", "Leasing", "Tech"]

TSPB_BROKER_MATCH = {
    "ISMEN.IS": ["İŞ YATIRIM"],
    "GEDIK.IS": ["GEDİK YATIRIM"],
    "INFO.IS": ["İNFO YATIRIM"],
    "GLBMD.IS": ["GLOBAL MENKUL"],
    "OYYAT.IS": ["OYAK YATIRIM"],
    "UNLU.IS": ["ÜNLÜ MENKUL"],
}


def _qstr(d) -> np.ndarray:
    return pd.PeriodIndex(pd.to_datetime(d), freq="Q").strftime("%YQ%q").to_numpy()


def _twoway_cluster(y: np.ndarray, X: pd.DataFrame, g1: pd.Series, g2: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fit = sm.OLS(y, X).fit()
    c1 = pd.factorize(g1)[0]
    c2 = pd.factorize(g2)[0]
    c12 = pd.factorize(g1.astype(str) + "_" + g2.astype(str))[0]
    v1 = fit.get_robustcov_results(cov_type="cluster", groups=c1).cov_params()
    v2 = fit.get_robustcov_results(cov_type="cluster", groups=c2).cov_params()
    v12 = fit.get_robustcov_results(cov_type="cluster", groups=c12).cov_params()
    V = v1 + v2 - v12
    se = np.sqrt(np.maximum(np.diag(V), np.maximum(np.diag(v1), np.diag(v2))))
    df_t = max(min(int(g1.nunique()), int(g2.nunique())) - 1, 10)
    pval = 2.0 * t_dist.sf(np.abs(fit.params.values / se), df=df_t)
    return fit.params.values, se, pval, df_t


def _did(d: pd.DataFrame, ctrl: list[str], lo: str, hi: str, post: str | None = None, trend: bool = False, treat: tuple[str, ...] = ("Brokers",)) -> dict:
    sub = d[d["R"].isin(list(treat) + list(ctrl))].reset_index(drop=True)
    B = sub["R"].isin(treat).astype(float)
    regs = {"b": B * ((sub["Quarter"] >= lo) & (sub["Quarter"] <= hi)).astype(float)}
    if post:
        regs["p"] = B * (sub["Quarter"] >= post).astype(float)
    if trend:
        qmap = {q: i for i, q in enumerate(sorted(sub["Quarter"].unique()))}
        regs["t"] = B * sub["Quarter"].map(qmap).astype(float)
    X = pd.concat(
        [
            pd.DataFrame(regs, index=sub.index),
            pd.get_dummies(sub["Instrument"], prefix="F", dtype=float),
            pd.get_dummies(sub["Quarter"], prefix="Q", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    p, s, v, df_t = _twoway_cluster(sub["y"].values, X, sub["Instrument"], sub["Quarter"])
    crit = float(t_dist.ppf(0.975, df_t))
    return {
        "b": round(float(p[0]), 2),
        "se": round(float(s[0]), 2),
        "p": round(float(v[0]), 4),
        "ci95": [round(float(p[0] - crit * s[0]), 2), round(float(p[0] + crit * s[0]), 2)],
        "n_obs": int(len(sub)),
    }


def _perm(d: pd.DataFrame, names: np.ndarray, treat: list[str], a: str = "2019Q1", pre: str = "2023Q1", lo: str = "2023Q2", hi: str = "2025Q1", draws: int | None = None) -> dict:
    W = d.pivot(index="Instrument", columns="Quarter", values="y").loc[names]
    v = (W.loc[:, lo:hi].mean(axis=1) - W.loc[:, a:pre].mean(axis=1)).values
    k = np.isin(names, treat)
    n, m, T = len(names), int(k.sum()), float(v.sum())
    obs = float(v[k].mean() - v[~k].mean())
    if draws is None:
        S = np.array([v[list(it)].sum() for it in combinations(range(n), m)], dtype=np.float64)
    else:
        rng = np.random.default_rng(1)
        S = np.array([v[rng.permutation(n)[:m]].sum() for _ in range(draws)], dtype=np.float64)
    u = S / m - (T - S) / (n - m)
    return {"obs": round(obs, 2), "p_perm": round(float(np.mean(np.abs(u) >= abs(obs) - 1e-9)), 4)}


def _shares_worker(task: tuple) -> np.ndarray:
    Y, q = task
    if q is None:
        C = np.corrcoef(Y.T) ** 2
        return 100.0 * C / C.sum(axis=1, keepdims=True)
    sd = np.where(Y.std(0) < 1e-8, 1.0, Y.std(0))
    Z = (Y - Y.mean(0)) / sd
    L, R = Z[:-1], Z[1:]
    N = Z.shape[1]
    P = np.zeros((N, N), dtype=np.float64)
    c = np.zeros(N, dtype=np.float64)
    for i in range(N):
        m = QuantileRegressor(quantile=q, alpha=0.012, solver="highs").fit(L, R[:, i])
        P[i], c[i] = m.coef_, m.intercept_
    U = R - c - L @ P.T
    U -= U.mean(0)
    S = U.T @ U / max(len(U) - N - 1, 1) + 1e-8 * np.eye(N)
    A = np.eye(N)
    num = np.zeros((N, N), dtype=np.float64)
    den = np.zeros(N, dtype=np.float64)
    for _ in range(10):
        B = A @ S
        num += B ** 2
        den += (B * A).sum(axis=1)
        A = P @ A
    th = num / (den[:, None] * np.diag(S)[None])
    return 100.0 * th / th.sum(axis=1, keepdims=True)


COV_COLS = ["corp", "bank", "corp_std", "bank_std", "corp_given_bank_std", "bank_given_corp_std", "b05", "b50", "corp_mid_std"]


def _covar_worker(task: tuple) -> np.ndarray:
    Y, C, B = task
    N = Y.shape[1]
    out = np.empty((N, len(COV_COLS)), dtype=np.float64)
    qr = lambda X, y, q: QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X, y).coef_
    for i in range(N):
        k = np.arange(N) != i
        c, b, y = Y[:, C & k].mean(axis=1), Y[:, B & k].mean(axis=1), Y[:, i]
        s = float(y.std())
        dc = float(np.quantile(c, 0.05) - np.median(c))
        db = float(np.quantile(b, 0.05) - np.median(b))
        b5 = float(qr(c[:, None], y, 0.05)[0])
        b50 = float(qr(c[:, None], y, 0.50)[0])
        k5 = float(qr(b[:, None], y, 0.05)[0])
        j = qr(np.column_stack([c, b]), y, 0.05)
        out[i] = [
            -b5 * dc,
            -k5 * db,
            -b5 * dc / s,
            -k5 * db / s,
            -float(j[0]) * dc / s,
            -float(j[1]) * db / s,
            b5,
            b50,
            -b50 * dc / s,
        ]
    return out


def _mkt_covar_worker(task: tuple) -> np.ndarray:
    Y, m = task
    out = np.empty(Y.shape[1], dtype=np.float64)
    for j in range(Y.shape[1]):
        rj = Y[:, j]
        bq = float(QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(rj[:, None], m).coef_[0])
        out[j] = -bq * (float(np.quantile(rj, 0.05)) - float(np.median(rj)))
    return out


def _to_panel(arr: np.ndarray, dates: pd.DatetimeIndex, names: np.ndarray, lab: np.ndarray, min_q: str = "2019Q1") -> pd.DataFrame:
    df = pd.DataFrame(arr, columns=names)
    df["Quarter"] = _qstr(dates)
    df = df.groupby("Quarter").mean().stack().rename("y").rename_axis(["Quarter", "Instrument"]).reset_index()
    df["R"] = df["Instrument"].map(dict(zip(names, lab)))
    df["Regime"] = np.where(df["Quarter"] < "2023Q2", "Pre", np.where(df["Quarter"] <= "2025Q1", "Tight", "Post"))
    return df[df["Quarter"] >= min_q].reset_index(drop=True)


def _battery(d: pd.DataFrame, names: np.ndarray, treat: list[str], dx: pd.DataFrame | None = None) -> dict:
    PL = [("2021Q2", "2023Q1", "2021Q1"), ("2021Q1", "2022Q4", "2020Q4"), ("2020Q4", "2022Q3", "2020Q3")]
    out = {
        "regime_means": d.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "full": {**_did(d, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(d, names, treat, "2019Q1")},
        "ref_2022Q1": {**_did(d[d["Quarter"] >= "2022Q1"], ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(d, names, treat, "2022Q1")},
        "own_trend": _did(d, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2", trend=True),
        "placebos": {f"{a}-{h}": {**_did(d[d["Quarter"] <= h], ALL_CONTROLS, a, h), **_perm(d, names, treat, "2019Q1", pre, a, h)} for a, h, pre in PL},
    }
    if dx is not None:
        out["no_event_days"] = {
            "full": _did(dx, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"),
            "ref_2022Q1": {**_did(dx[dx["Quarter"] >= "2022Q1"], ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(dx, names, treat, "2022Q1")},
        }
    return out


def extract_and_test_tspb(firm_panel_36: pd.DataFrame, firm_panel_45: pd.DataFrame) -> dict:
    # 1. Monthly retail equity investor/account counts (AIM_veri_Spozet_2026_11_.xlsx)
    inv_rows = []
    aim_path = TSPB_DIR / "AIM_veri_Spozet_2026_11_.xlsx"
    for yr in [str(y) for y in range(2018, 2027)]:
        df = pd.read_excel(aim_path, sheet_name=yr, header=None)
        # Find header row matching YYYY/MM
        hdr_idx = None
        for idx, r in df.iterrows():
            if any(isinstance(v, str) and re.fullmatch(rf"{yr}/\d{{2}}", v.strip()) for v in r.values):
                hdr_idx = idx
                break
        if hdr_idx is None:
            continue
        col_months = {}
        for c_i, val in enumerate(df.iloc[hdr_idx].values):
            if isinstance(val, str) and re.fullmatch(rf"{yr}/\d{{2}}", val.strip()):
                col_months[c_i] = val.strip().replace("/", "-")

        # Find "Yatırımcı ve Mudi Sayısı" / "No. of Investors" section first
        inv_sec_start = 0
        for idx, r in df.iterrows():
            txt0 = " ".join(str(x) for x in r.values if pd.notna(x)).lower()
            if "yatırımcı" in txt0 or "no. of investors" in txt0:
                inv_sec_start = idx
                break

        eq_row, act_row = None, None
        for idx in range(inv_sec_start, len(df)):
            c0 = str(df.iloc[idx, 0]).strip() if pd.notna(df.iloc[idx, 0]) else ""
            row_all = " ".join(str(x) for x in df.iloc[idx].values if pd.notna(x)).lower()
            if eq_row is None and (c0 == "Pay Senedi" or ("pay senedi" in c0.lower() and "işlem" not in c0.lower() and "equity" in row_all)):
                eq_row = idx
            if act_row is None and ("ay içinde işlem yapan" in c0.lower() and "pay" in c0.lower()):
                act_row = idx

        for c_i, ym in col_months.items():
            eq_val = pd.to_numeric(df.iloc[eq_row, c_i], errors="coerce") if eq_row is not None else np.nan
            act_val = pd.to_numeric(df.iloc[act_row, c_i], errors="coerce") if act_row is not None else np.nan
            if pd.notna(eq_val):
                inv_rows.append({"YearMonth": ym, "Date": pd.to_datetime(ym + "-01") + pd.offsets.MonthEnd(0), "Equity_Investors": float(eq_val), "Active_Equity_Investors": float(act_val) if pd.notna(act_val) else np.nan})

    inv_df = pd.DataFrame(inv_rows).sort_values("YearMonth").drop_duplicates("YearMonth").reset_index(drop=True)
    inv_df["Quarter"] = _qstr(inv_df["Date"])
    inv_q = inv_df.groupby("Quarter")[["Equity_Investors", "Active_Equity_Investors"]].mean().reset_index()

    # 2. Quarterly internet share of equity trading (BTVY_Veriler_ak_faaliyet_202512_2.xls)
    df_fa = pd.read_excel(TSPB_DIR / "BTVY_Veriler_ak_faaliyet_202512_2.xls", sheet_name="1-Pay Piyasası", header=None)
    hdr_fa = [str(v).strip() if pd.notna(v) else "" for v in df_fa.iloc[1].values]
    q_cols_fa = {i: v.replace("/", "-") for i, v in enumerate(hdr_fa) if re.fullmatch(r"20(?:19|2[0-5])/(?:03|06|09|12)", v)}
    inet_r = [i for i, v in enumerate(df_fa.iloc[:, 1].values) if str(v).strip() == "İnternet"][-1]
    tot_r = [i for i, v in enumerate(df_fa.iloc[:, 1].values) if str(v).strip() == "TOPLAM"][-1]
    ytd_rows = []
    for c_i, ym in sorted(q_cols_fa.items(), key=lambda x: x[1]):
        yr_num, mo_num = map(int, ym.split("-"))
        q_lbl = f"{yr_num}Q{mo_num // 3}"
        ytd_rows.append({"Quarter": q_lbl, "Year": yr_num, "Qtr": mo_num // 3, "Internet_YTD": float(df_fa.iloc[inet_r, c_i]), "Total_YTD": float(df_fa.iloc[tot_r, c_i])})
    fa_df = pd.DataFrame(ytd_rows).sort_values("Quarter").reset_index(drop=True)
    # Differencing YTD within year to get standalone quarterly volumes
    fa_df["Internet_Qtr"] = fa_df.groupby("Year")["Internet_YTD"].diff().fillna(fa_df["Internet_YTD"])
    fa_df["Total_Qtr"] = fa_df.groupby("Year")["Total_YTD"].diff().fillna(fa_df["Total_YTD"])
    fa_df["Internet_Share_YTD_Pct"] = 100.0 * fa_df["Internet_YTD"] / fa_df["Total_YTD"]
    fa_df["Internet_Share_Qtr_Pct"] = 100.0 * fa_df["Internet_Qtr"] / fa_df["Total_Qtr"]

    macro_retail = pd.merge(inv_q, fa_df[["Quarter", "Internet_Share_Qtr_Pct", "Internet_Share_YTD_Pct", "Internet_Qtr", "Total_Qtr"]], on="Quarter", how="outer").sort_values("Quarter")
    macro_retail.to_csv(OUT_DIR / "tspb_macro_retail.csv", index=False)

    # Quarterly CPI deflator from cbrt_macro.csv (cumulative CPI index normalized to 2019Q1 = 1.0)
    cbrt = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    cbrt["Quarter"] = _qstr(cbrt["Date"])
    cpi_q = cbrt.groupby("Quarter")["CPI_YoY"].mean().sort_index()
    cpi_q = cpi_q[(cpi_q.index >= "2019Q1") & (cpi_q.index <= "2026Q4")]
    cpi_idx = {}
    lvl = 1.0
    for q_i, yoy in cpi_q.items():
        if q_i == "2019Q1":
            cpi_idx[q_i] = 1.0
        else:
            lvl *= (1.0 + float(yoy) / 100.0) ** 0.25
            cpi_idx[q_i] = lvl

    # 3. Broker-level quarterly client volume, stock commissions, and customer margin interest
    wb_k = openpyxl.load_workbook(TSPB_DIR / "BTVY_Veriler_ak_karsilastirmali_202512.xlsx", read_only=True, data_only=True)
    non_tms_sheets = {}
    for s in wb_k.sheetnames:
        m = re.fullmatch(r"(20(?:19|2[0-5])-(?:03|06|09|12))\s*", s)
        if m:
            non_tms_sheets[m.group(1)] = s
    wb_k.close()

    brk_rows = []
    for ym, sh_name in sorted(non_tms_sheets.items()):
        df_s = pd.read_excel(TSPB_DIR / "BTVY_Veriler_ak_karsilastirmali_202512.xlsx", sheet_name=sh_name, header=None)
        hdr = [str(v).upper() if pd.notna(v) else "" for v in df_s.iloc[0].values]
        # Locate columns for each broker
        b_cols = {}
        for ric, patterns in TSPB_BROKER_MATCH.items():
            for c_i, htxt in enumerate(hdr):
                if any(pat in htxt for pat in patterns):
                    b_cols[ric] = c_i
                    break
        # Locate target rows dynamically
        r_comm, r_margin, r_vol, r_gross = None, None, None, None
        for idx, r in df_s.iterrows():
            lbl = str(r.iloc[0]).strip() if pd.notna(r.iloc[0]) else ""
            if r_comm is None and "Hisse Senedi Aracılık" in lbl:
                r_comm = idx
            if r_gross is None and "Toplam Brüt Aracılık" in lbl:
                r_gross = idx
            if r_margin is None and "Müşterilerden Alınan Faiz" in lbl:
                r_margin = idx
            if r_vol is None and "Pay İşlem Hacmi" in lbl:
                r_vol = idx

        yr_n, mo_n = map(int, ym.split("-"))
        q_str = f"{yr_n}Q{mo_n // 3}"
        for ric, c_i in b_cols.items():
            brk_rows.append({
                "Instrument": ric,
                "Quarter": q_str,
                "Year": yr_n,
                "Stock_Comm_YTD": pd.to_numeric(df_s.iloc[r_comm, c_i], errors="coerce") if r_comm is not None else np.nan,
                "Gross_Comm_YTD": pd.to_numeric(df_s.iloc[r_gross, c_i], errors="coerce") if r_gross is not None else np.nan,
                "Margin_Int_YTD": pd.to_numeric(df_s.iloc[r_margin, c_i], errors="coerce") if r_margin is not None else np.nan,
                "Equity_Vol_YTD": pd.to_numeric(df_s.iloc[r_vol, c_i], errors="coerce") if r_vol is not None else np.nan,
            })

    brk_df = pd.DataFrame(brk_rows).sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    for col in ["Stock_Comm", "Gross_Comm", "Margin_Int", "Equity_Vol"]:
        ytd_c = f"{col}_YTD"
        qtr_vals = brk_df.groupby(["Instrument", "Year"])[ytd_c].diff()
        brk_df[f"{col}_Qtr"] = qtr_vals.fillna(brk_df[ytd_c])
    brk_df["CPI_Index"] = brk_df["Quarter"].map(cpi_idx)
    for col in ["Stock_Comm", "Margin_Int", "Equity_Vol"]:
        real_v = brk_df[f"{col}_Qtr"] / brk_df["CPI_Index"]
        brk_df[f"Log_Real_{col}"] = np.where(real_v > 0, np.log(real_v), np.nan)
    brk_df["Log_Margin_Int_Share"] = np.where(
        (brk_df["Margin_Int_Qtr"] > 0) & (brk_df["Equity_Vol_Qtr"] > 0),
        np.log(brk_df["Margin_Int_Qtr"] / brk_df["Equity_Vol_Qtr"]),
        np.nan,
    )

    # Merge firm-quarter risk metrics
    p36 = firm_panel_36.merge(brk_df, on=["Instrument", "Quarter"], how="inner").sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    p45 = firm_panel_45.merge(brk_df, on=["Instrument", "Quarter"], how="inner").sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    p45.to_csv(OUT_DIR / "tspb_broker_panel.csv", index=False)

    def _run_fe_panel(df_in: pd.DataFrame, dep: str, rhs: list[str], lag_rhs: bool = False) -> dict:
        w = df_in.sort_values(["Instrument", "Quarter"]).copy()
        cols = list(rhs)
        if lag_rhs:
            for c in rhs:
                w[f"{c}_lag1"] = w.groupby("Instrument")[c].shift(1)
            cols = [f"{c}_lag1" for c in rhs]
        w = w.dropna(subset=[dep] + cols).reset_index(drop=True)
        X = pd.concat(
            [
                w[cols],
                pd.get_dummies(w["Instrument"], prefix="F", dtype=float),
                pd.get_dummies(w["Quarter"], prefix="Q", drop_first=True, dtype=float),
            ],
            axis=1,
        )
        fit = sm.OLS(w[dep].values, X).fit()
        hc3 = fit.get_robustcov_results(cov_type="HC3")
        _, se2, p2, df_t = _twoway_cluster(w[dep].values, X, w["Instrument"], w["Quarter"])
        res_out = {"n_obs": int(len(w)), "n_firms": int(w["Instrument"].nunique()), "r2": round(float(fit.rsquared), 3)}
        for k_i, cname in enumerate(cols):
            b = float(fit.params.iloc[k_i])
            res_out[cname] = {
                "b": round(b, 3),
                "se_hc3": round(float(hc3.bse[k_i]), 3),
                "p_hc3": round(float(hc3.pvalues[k_i]), 4),
                "se_2way": round(float(se2[k_i]), 3),
                "p_2way": round(float(p2[k_i]), 4),
            }
        return res_out

    panel_tests = {}
    for dep in ["corp_std", "bank_std", "own_share", "corp_share"]:
        panel_tests[dep] = {
            "core4_vol": _run_fe_panel(p36, dep, ["Log_Real_Equity_Vol"]),
            "core4_margin": _run_fe_panel(p36, dep, ["Log_Real_Margin_Int"]),
            "core4_comm": _run_fe_panel(p36, dep, ["Log_Real_Stock_Comm"]),
            "core4_joint": _run_fe_panel(p36, dep, ["Log_Real_Equity_Vol", "Log_Real_Margin_Int", "Log_Real_Stock_Comm"]),
            "core4_joint_lag1": _run_fe_panel(p36, dep, ["Log_Real_Equity_Vol", "Log_Real_Margin_Int", "Log_Real_Stock_Comm"], lag_rhs=True),
            "all6_45f_vol": _run_fe_panel(p45, dep, ["Log_Real_Equity_Vol"]),
            "all6_45f_margin": _run_fe_panel(p45, dep, ["Log_Real_Margin_Int"]),
            "all6_45f_joint": _run_fe_panel(p45, dep, ["Log_Real_Equity_Vol", "Log_Real_Margin_Int", "Log_Real_Stock_Comm"]),
        }

    # Aggregate time-series HAC regressions of Core Brokers mean metrics on Log(Investors) and Internet Share
    brk_ts = firm_panel_36[firm_panel_36["R"] == "Brokers"].groupby("Quarter")[["corp_std", "bank_std", "own_share", "corp_share"]].mean().reset_index()
    agg = brk_ts.merge(macro_retail, on="Quarter", how="inner").sort_values("Quarter").reset_index(drop=True)
    agg["Log_Investors"] = np.log(agg["Equity_Investors"])
    agg_tests = {}
    for dep in ["corp_std", "bank_std", "own_share", "corp_share"]:
        sub_inv = agg.dropna(subset=[dep, "Log_Investors"])
        m_inv = sm.OLS(sub_inv[dep].values, sm.add_constant(sub_inv["Log_Investors"].values)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        sub_net = agg.dropna(subset=[dep, "Internet_Share_Qtr_Pct"])
        m_net = sm.OLS(sub_net[dep].values, sm.add_constant(sub_net["Internet_Share_Qtr_Pct"].values)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        sub_both = agg.dropna(subset=[dep, "Log_Investors", "Internet_Share_Qtr_Pct"])
        m_both = sm.OLS(sub_both[dep].values, sm.add_constant(sub_both[["Log_Investors", "Internet_Share_Qtr_Pct"]].values)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        agg_tests[dep] = {
            "log_investors_only": {"b": round(float(m_inv.params[1]), 3), "se_hac": round(float(m_inv.bse[1]), 3), "p": round(float(m_inv.pvalues[1]), 4), "n": int(len(sub_inv)), "r2": round(float(m_inv.rsquared), 3)},
            "internet_share_only": {"b": round(float(m_net.params[1]), 4), "se_hac": round(float(m_net.bse[1]), 4), "p": round(float(m_net.pvalues[1]), 4), "n": int(len(sub_net)), "r2": round(float(m_net.rsquared), 3)},
            "joint": {
                "b_log_inv": round(float(m_both.params[1]), 3), "p_log_inv": round(float(m_both.pvalues[1]), 4),
                "b_inet": round(float(m_both.params[2]), 4), "p_inet": round(float(m_both.pvalues[2]), 4),
                "n": int(len(sub_both)), "r2": round(float(m_both.rsquared), 3),
            },
        }

    # Exact Dec snapshots from monthly investor sheet
    dec_pts = {ym: round(float(v) / 1e6, 2) for ym, v in zip(inv_df["YearMonth"], inv_df["Equity_Investors"]) if ym in ("2019-12", "2020-12", "2021-12", "2022-12", "2023-12", "2024-12", "2025-12", "2026-11")}
    fa_pts = {r["Quarter"]: round(float(r["Internet_Share_YTD_Pct"]), 1) for _, r in fa_df.iterrows() if r["Quarter"] in ("2019Q4", "2020Q4", "2021Q4", "2022Q4", "2023Q4", "2024Q4", "2025Q4")}

    return {
        "investor_millions_milestones": dec_pts,
        "internet_share_annual_pct": fa_pts,
        "panel_fe_tests": panel_tests,
        "aggregate_hac_tests": agg_tests,
    }


def main() -> None:
    print("Stage 9D: Round 4 Referee Verification & Public TSPB Tests...")
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics = np.array(uni["Instrument"].tolist())
    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    lab = np.array([SUBGROUP_MAP[r] if r in SUBGROUP_MAP else {"Bank": "Banks", "Corporate": "Corporates"}[grp_map[r]] for r in rics])
    BRK = list(rics[lab == "Brokers"])
    C, B = lab == "Corporates", lab == "Banks"

    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[list(rics)]
    ret = 100.0 * np.log(px).diff().dropna()
    ev_mask = ((ret.index >= "2023-02-06") & (ret.index <= "2023-02-28")) | ((ret.index >= "2023-05-12") & (ret.index <= "2023-05-31"))
    rex = ret[~ev_mask]
    step = lambda n, w: sorted(set(range(w - 1, n, 5)) | {n - 1})
    idx36 = step(len(ret), 220)
    dts36 = ret.index[idx36]
    hit_idx = [k for k, d in enumerate(dts36) if pd.Timestamp("2022-12-31") < d <= pd.Timestamp("2024-06-30")]

    # Expanded 45-firm returns
    px_ipo = pd.read_csv(DATA_DIR / "bist_fintech_2021_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index()
    px45 = px.join(px_ipo, how="inner").ffill()
    ret45 = 100.0 * np.log(px45).diff().dropna()
    idx45 = step(len(ret45), 160)
    dts45 = ret45.index[idx45]
    n45 = np.array(ret45.columns)
    l45 = np.array([dict(zip(rics, lab)).get(r, "New_Brokers" if r in NEW_BROKERS else "FinTech_IPOs") for r in n45])
    r45x = ret45[~((ret45.index >= "2023-02-06") & (ret45.index <= "2023-02-28")) & ~((ret45.index >= "2023-05-12") & (ret45.index <= "2023-05-31"))]
    hit45 = [k for k, d in enumerate(dts45) if d <= pd.Timestamp("2024-03-31")]
    C5, B5 = l45 == "Corporates", l45 == "Banks"

    # Forward-filled XU100
    raw_xu = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date")["XU100"]
    xu_ff = 100.0 * np.log(raw_xu.reindex(px.index).ffill().bfill()).diff().reindex(ret.index)

    W36 = [ret.values[i - 219 : i + 1] for i in idx36]
    n_workers = max(1, min((os.cpu_count() or 4) - 2, 12))
    print(f"Estimating rolling QVAR (q=0.05, q=0.50, corr) & bilateral CoVaR across {n_workers} workers...")
    with ProcessPoolExecutor(n_workers) as ex:
        G05 = np.array(list(ex.map(_shares_worker, [(w, 0.05) for w in W36], chunksize=4)))
        G50 = np.array(list(ex.map(_shares_worker, [(w, 0.50) for w in W36], chunksize=4)))
        Gcr = np.array(list(ex.map(_shares_worker, [(w, None) for w in W36], chunksize=8)))
        G45 = np.array(list(ex.map(_shares_worker, [(ret45.values[i - 159 : i + 1], 0.05) for i in idx45], chunksize=4)))

        V36 = np.array(list(ex.map(_covar_worker, [(w, C, B) for w in W36], chunksize=4)))
        VX36 = V36.copy()
        VX_hit = np.array(list(ex.map(_covar_worker, [(rex.loc[: dts36[k]].values[-220:], C, B) for k in hit_idx], chunksize=2)))
        for pk, k in enumerate(hit_idx):
            VX36[k] = VX_hit[pk]

        V45 = np.array(list(ex.map(_covar_worker, [(ret45.values[i - 159 : i + 1], C5, B5) for i in idx45], chunksize=4)))
        VX45 = V45.copy()
        VX45_hit = np.array(list(ex.map(_covar_worker, [(r45x.loc[: dts45[k]].values[-160:], C5, B5) for k in hit45], chunksize=2)))
        for pk, k in enumerate(hit45):
            VX45[k] = VX45_hit[pk]

        mkt_ff = np.array(list(ex.map(_mkt_covar_worker, [(W36[j], xu_ff.values[i - 219 : i + 1]) for j, i in enumerate(idx36)], chunksize=4)))

    # === Block A: 4-Source Variance Decomposition, Median/Corr, Inveo-Gedik, Timing ===
    def _decompose(G: np.ndarray):
        z = G.copy()
        own = np.array([np.diag(x) for x in G])
        for x in z:
            np.fill_diagonal(x, 0.0)
        return z, own

    Z05, own05 = _decompose(G05)
    Z50, own50 = _decompose(G50)
    Zcr, owncr = _decompose(Gcr)
    Z45, own45 = _decompose(G45)

    p_own05 = _to_panel(own05, dts36, rics, lab)
    p_corp05 = _to_panel(Z05[:, :, C].sum(axis=2), dts36, rics, lab)
    p_bank05 = _to_panel(Z05[:, :, B].sum(axis=2), dts36, rics, lab)
    p_other05 = _to_panel(Z05[:, :, ~(B | C)].sum(axis=2), dts36, rics, lab)
    p_corp50 = _to_panel(Z50[:, :, C].sum(axis=2), dts36, rics, lab)
    p_corpcr = _to_panel(Zcr[:, :, C].sum(axis=2), dts36, rics, lab)

    # Save 4-source Core Brokers quarterly time series + SD-unit CoVaR
    P36 = lambda col_nm, arr=V36: _to_panel(arr[:, :, COV_COLS.index(col_nm)], dts36, rics, lab)
    p_cstd = P36("corp_std")
    p_bstd = P36("bank_std")
    ts_all = pd.concat(
        [
            p_own05[p_own05["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_own"),
            p_corp05[p_corp05["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_corp"),
            p_bank05[p_bank05["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_bank"),
            p_other05[p_other05["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_other"),
            p_cstd[p_cstd["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_covar_corp_std"),
            p_bstd[p_bstd["R"] == "Brokers"].groupby("Quarter")["y"].mean().rename("brk_covar_bank_std"),
            p_cstd[p_cstd["R"] != "Brokers"].groupby("Quarter")["y"].mean().rename("oth_covar_corp_std"),
            p_bstd[p_bstd["R"] != "Brokers"].groupby("Quarter")["y"].mean().rename("oth_covar_bank_std"),
        ],
        axis=1,
    ).reset_index()
    ts_all.to_csv(OUT_DIR / "broker_all_sources_timeseries.csv", index=False)

    # 4 sources means for Brokers vs All 31 Others
    four_sources = {}
    for s_nm, df_s in [("own", p_own05), ("corporates", p_corp05), ("banks", p_bank05), ("other_nonbank", p_other05)]:
        b_m = df_s[df_s["R"] == "Brokers"].groupby("Regime")["y"].mean().round(1).to_dict()
        o_m = df_s[df_s["R"] != "Brokers"].groupby("Regime")["y"].mean().round(1).to_dict()
        four_sources[s_nm] = {"brokers": b_m, "others": o_m}

    # Unweighted q=0.05 vs q=0.50 full-sample cross-sector comparison (Banks, Non-Bank FinTech, Corporates)
    unw_rows = {}
    for lbl_q, df_own_q, G_q in [("q05", own05, Z05), ("q50", own50, Z50)]:
        fr_mat = pd.DataFrame(G_q.sum(axis=2), columns=rics)
        own_mat = pd.DataFrame(df_own_q, columns=rics)
        to_mat = pd.DataFrame(G_q.sum(axis=1), columns=rics)
        grp_s = pd.Series(grp_map)
        fr_m = fr_mat.mean().groupby(grp_s).mean().round(2).to_dict()
        own_m = own_mat.mean().groupby(grp_s).mean().round(2).to_dict()
        to_m = to_mat.mean().groupby(grp_s).mean().round(2).to_dict()
        unw_rows[lbl_q] = {"FROM": fr_m, "Own": own_m, "TO": to_m}

    # Inveo-Gedik correlation and merged/dropped sensitivity
    brk_corr = ret[BRK].corr().round(2).to_dict()
    pair = ["GEDIK.IS", "INVEO.IS"]
    def _pair_checks(df_src: pd.DataFrame) -> dict:
        avg_pair = df_src[df_src["Instrument"].isin(pair)].groupby(["Quarter", "Regime"])["y"].mean().reset_index().assign(Instrument="PAIR", R="Brokers")
        d_merged = pd.concat([df_src[~df_src["Instrument"].isin(pair)], avg_pair], ignore_index=True)
        r_merged = np.array([x for x in rics if x not in pair] + ["PAIR"])
        b_merged = [x for x in BRK if x not in pair] + ["PAIR"]
        d_drop = df_src[~df_src["Instrument"].isin(pair)]
        r_drop = np.array([x for x in rics if x not in pair])
        b_drop = [x for x in BRK if x not in pair]
        return {
            "five_brokers": {**_did(df_src, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(df_src, rics, BRK)},
            "pair_merged": {**_did(d_merged, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(d_merged, r_merged, b_merged)},
            "without_pair": {**_did(d_drop, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2"), **_perm(d_drop, r_drop, b_drop)},
        }

    # Within-tightening timing & relative trend
    hike_dt = pd.Timestamp("2023-06-22")
    frac_post_hike = pd.Series([(ret.index[i - 219 : i + 1] >= hike_dt).mean() for i in idx36], index=dts36)
    first_pure_hike_date = str(frac_post_hike[frac_post_hike == 1.0].index[0].date())
    share_post_hike_q = frac_post_hike.groupby(_qstr(dts36)).mean().loc["2023Q1":"2024Q4"].round(2).to_dict()

    timing_tests = {}
    avg_pair_base = p_corp05[p_corp05["Instrument"].isin(pair)].groupby(["Quarter", "Regime"])["y"].mean().reset_index().assign(Instrument="PAIR", R="Brokers")
    c_merged = pd.concat([p_corp05[~p_corp05["Instrument"].isin(pair)], avg_pair_base], ignore_index=True)
    r_m = np.array([x for x in rics if x not in pair] + ["PAIR"])
    b_m = [x for x in BRK if x not in pair] + ["PAIR"]
    for t_nm, df_t, r_t, b_t in [("five_brokers", p_corp05, rics, BRK), ("pair_merged", c_merged, r_m, b_m), ("without_pair", p_corp05[~p_corp05["Instrument"].isin(pair)], np.array([x for x in rics if x not in pair]), [x for x in BRK if x not in pair])]:
        timing_tests[t_nm] = {}
        for lo, hi in [("2023Q2", "2024Q1"), ("2024Q3", "2025Q1")]:
            w_sub = df_t[(df_t["Quarter"] <= "2023Q1") | ((df_t["Quarter"] >= lo) & (df_t["Quarter"] <= hi))]
            timing_tests[t_nm][f"{lo}-{hi}"] = {**_did(w_sub, ALL_CONTROLS, lo, hi), **_perm(w_sub, r_t, b_t, "2019Q1", "2023Q1", lo, hi)}

    # Relative gap trend (2019Q1-2023Q1) & firm-detrended permutation
    s_brk = p_corp05[p_corp05["R"] == "Brokers"].groupby("Quarter")["y"].mean()
    s_oth = p_corp05[p_corp05["R"] != "Brokers"].groupby("Quarter")["y"].mean()
    gap_bo = s_brk - s_oth
    k_pre = int((gap_bo.index <= "2023Q1").sum())
    t_arr = np.arange(len(gap_bo))
    ols_g = sm.OLS(gap_bo.values[:k_pre], sm.add_constant(t_arr[:k_pre])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    dev_bo = gap_bo - (ols_g.params[0] + ols_g.params[1] * t_arr)
    W_piv = p_corp05.pivot(index="Instrument", columns="Quarter", values="y").loc[rics]
    detrend_df = pd.DataFrame(
        W_piv.values - np.array([np.polyval(np.polyfit(t_arr[:k_pre], r_val[:k_pre], 1), t_arr) for r_val in W_piv.values]),
        index=W_piv.index, columns=W_piv.columns,
    ).stack().rename("y").rename_axis(["Instrument", "Quarter"]).reset_index()

    # Forward-filled XU100 firm-to-market CoVaR trend deviation
    mk_p = pd.DataFrame(mkt_ff, columns=rics)
    mk_p["Quarter"] = _qstr(dts36)
    mk_q = mk_p.groupby("Quarter").mean().stack().rename("dc").rename_axis(["Quarter", "Instrument"]).reset_index()
    mk_q["Group"] = mk_q["Instrument"].map(grp_map)
    mk_q = mk_q[mk_q["Quarter"] >= "2019Q1"]
    mg = mk_q.groupby(["Quarter", "Group"])["dc"].mean().unstack()
    m_gap = mg["Corporate"] - mg["Bank"]
    n_pm = int((m_gap.index <= "2023Q1").sum())
    xm = np.arange(len(m_gap))
    m_dev = m_gap - np.polyval(np.polyfit(xm[:n_pm], m_gap.values[:n_pm], 1), xm)

    block_a = {
        "four_sources_of_brokers_variance": four_sources,
        "unweighted_sector_matrix_q05_vs_q50": unw_rows,
        "q05_vs_q50_vs_corr_corp_inflow": {
            "q05": _pair_checks(p_corp05),
            "q50": _pair_checks(p_corp50),
            "plain_corr": _pair_checks(p_corpcr),
        },
        "five_brokers_daily_corr": brk_corr,
        "timing_within_tightening": {
            "share_post_hike_by_qtr": share_post_hike_q,
            "first_pure_post_hike_window": first_pure_hike_date,
            "estimates": timing_tests,
        },
        "relative_trend": {
            "brokers_minus_others_pre_slope": round(float(ols_g.params[1]), 2),
            "brokers_minus_others_pre_slope_p": round(float(ols_g.pvalues[1]), 4),
            "tightening_dev_above_rel_trend": round(float(dev_bo.loc["2023Q2":"2025Q1"].mean()), 2),
            "late_24q3_25q1_dev": round(float(dev_bo.loc["2024Q3":"2025Q1"].mean()), 2),
            "firm_detrended_perm": _perm(detrend_df, rics, BRK),
        },
        "xu100_dcovar_ffill": {
            "tight_23q2_25q1_dev_vs_trend": round(float(m_dev.loc["2023Q2":"2025Q1"].mean()), 3),
            "sub_23q3_24q2_dev_vs_trend": round(float(m_dev.loc["2023Q3":"2024Q2"].mean()), 3),
        },
    }

    # === Block B: Expanded Bilateral Delta-CoVaR (Corp & Bank, Raw & SD-Units, 36 & 45 firms) ===
    PX36 = lambda col_nm: _to_panel(VX36[:, :, COV_COLS.index(col_nm)], dts36, rics, lab)
    corp_raw_p = P36("corp")
    b_raw_0, se_raw_0, _ = None, None, None
    did_c0 = _did(corp_raw_p, ALL_CONTROLS, "2023Q2", "2025Q1", "2025Q2")
    mde_corp_raw = round(2.8 * did_c0["se"], 2)

    bilat_36 = {}
    for col_nm in ["corp", "bank", "corp_std", "bank_std", "corp_given_bank_std", "bank_given_corp_std", "corp_mid_std"]:
        bilat_36[col_nm] = _battery(P36(col_nm), rics, BRK, dx=PX36(col_nm))

    # 45-firm bilateral CoVaR raw & SD units
    P45 = lambda col_nm, arr=V45: _to_panel(arr[:, :, COV_COLS.index(col_nm)], dts45, n45, l45, min_q="2022Q3")
    PX45 = lambda col_nm: P45(col_nm, VX45)
    bilat_45 = {}
    for col_nm in ["corp", "corp_std", "bank", "bank_std", "corp_given_bank_std", "bank_given_corp_std"]:
        d_col = P45(col_nm)
        dx_col = PX45(col_nm)
        g_res = {"regime_means": d_col.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(), "groups": {}}
        for t_grp in ["Brokers", "New_Brokers", "FinTech_IPOs"]:
            other_45 = sorted(set(l45) - {t_grp})
            t_rics = list(n45[l45 == t_grp])
            g_res["groups"][t_grp] = {
                "all_days": {**_did(d_col, other_45, "2023Q2", "2025Q1", "2025Q2", treat=(t_grp,)), **_perm(d_col, n45, t_rics, "2022Q3", draws=100000)},
                "no_event_days": {**_did(dx_col, other_45, "2023Q2", "2025Q1", "2025Q2", treat=(t_grp,)), **_perm(dx_col, n45, t_rics, "2022Q3", draws=100000)},
            }
        bilat_45[col_nm] = g_res

    f_ipo_rics = list(n45[l45 == "FinTech_IPOs"])
    v5_win = ret[ret.index >= "2022-07-01"].join(ret45[f_ipo_rics], how="inner")
    daily_sd_comp = {
        "fintech_ipos_7_pre": round(float(v5_win.loc["2022-07-01":"2023-03-31", f_ipo_rics].std().mean()), 2),
        "fintech_ipos_7_tight": round(float(v5_win.loc["2023-04-01":"2025-03-31", f_ipo_rics].std().mean()), 2),
        "core_36_pre": round(float(v5_win.loc["2022-07-01":"2023-03-31", list(rics)].std().mean()), 2),
        "core_36_tight": round(float(v5_win.loc["2023-04-01":"2025-03-31", list(rics)].std().mean()), 2),
    }

    block_b = {
        "mde_corp_raw_80pct": mde_corp_raw,
        "core_36": bilat_36,
        "expanded_45": bilat_45,
        "daily_sd_comparison": daily_sd_comp,
    }

    # === Block C: Pre-Tightening Digitalization Shift (2019 vs 2021Q2-2022Q4, excluding 12 Mar 2020) ===
    pre_metrics = {
        "own_share": p_own05,
        "corp_share": p_corp05,
        "bank_share": p_bank05,
        "corp_raw": P36("corp"),
        "bank_raw": P36("bank"),
        "corp_std": P36("corp_std"),
        "bank_std": P36("bank_std"),
    }
    block_c = {}
    r_nopair = np.array([x for x in rics if x not in pair])
    b_nopair = [x for x in BRK if x not in pair]
    for m_nm, d_src in pre_metrics.items():
        block_c[m_nm] = {}
        for s_lbl, e_df, r_arr, b_lst in [("five_brokers", d_src, rics, BRK), ("without_gedik_inveo", d_src[~d_src["Instrument"].isin(pair)], r_nopair, b_nopair)]:
            w_pre = e_df[(e_df["Quarter"] <= "2019Q4") | ((e_df["Quarter"] >= "2021Q2") & (e_df["Quarter"] <= "2022Q4"))]
            block_c[m_nm][s_lbl] = {
                **_did(w_pre, ALL_CONTROLS, "2021Q2", "2022Q4"),
                **_perm(w_pre, r_arr, b_lst, "2019Q1", "2019Q4", "2021Q2", "2022Q4"),
            }

    # === Block D: Public TSPB Data Extraction & Pre-Specified Panel Tests ===
    firm_p36 = p_own05[["Quarter", "Instrument", "R"]].copy()
    firm_p36["own_share"] = p_own05["y"].values
    firm_p36["corp_share"] = p_corp05["y"].values
    firm_p36["corp_std"] = P36("corp_std")["y"].values
    firm_p36["bank_std"] = P36("bank_std")["y"].values

    firm_p45 = P45("corp_std")[["Quarter", "Instrument", "R"]].copy()
    firm_p45["corp_std"] = P45("corp_std")["y"].values
    firm_p45["bank_std"] = P45("bank_std")["y"].values
    firm_p45["own_share"] = _to_panel(own45, dts45, n45, l45, min_q="2022Q3")["y"].values
    firm_p45["corp_share"] = _to_panel(Z45[:, :, C5].sum(axis=2), dts45, n45, l45, min_q="2022Q3")["y"].values

    print("Extracting public TSPB datasets and running client-activity tests...")
    block_d = extract_and_test_tspb(firm_p36, firm_p45)

    # Save & patch JSON cleanly
    audit_path = OUT_DIR / "referee_audit_results.json"
    j = json.loads(audit_path.read_text(encoding="utf-8"))
    if "round3_option_b" in j and "bilateral_covar" in j["round3_option_b"]:
        j["round3_option_b"]["bilateral_covar"]["xu100_dcovar_tight_full_dev_vs_trend"] = block_a["xu100_dcovar_ffill"]["tight_23q2_25q1_dev_vs_trend"]
        j["round3_option_b"]["bilateral_covar"]["xu100_dcovar_23q3_24q2_dev_vs_trend"] = block_a["xu100_dcovar_ffill"]["sub_23q3_24q2_dev_vs_trend"]

    j["round4_checks_and_tspb"] = {
        "block_a_variance_and_timing": block_a,
        "block_b_covar_and_45f": block_b,
        "block_c_pre_tightening_2019_2022": block_c,
        "block_d_tspb_digital_finance": block_d,
    }
    audit_path.write_text(json.dumps(j, indent=2), encoding="utf-8")
    print(f"Saved Round 4 checks & TSPB results to {audit_path}")


if __name__ == "__main__":
    main()
