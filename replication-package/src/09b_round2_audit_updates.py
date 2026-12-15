"""
Stage 9B: Round 2 Referee Audit Verification & 15-Seed Ensemble Portfolio Run.

Computes and merges into outputs/referee_audit_results.json (plus saves
outputs/portfolio_15seed_daily.csv for Figure 9 Panel C):
  1. portfolio_15seed_ensemble: Reproducible 15-seed XGBoost ensemble daily USD/TRY
     log and simple returns (pooled and within-sector median splits), CAPM & 2F (MKT+SMB)
     alphas, XU100 market betas, market-hedged 5% ES, volatility-scaled ES, and
     2,000-rep 10-day moving-block bootstrap p-values.
  2. round2_event_days_and_covar: Weekly 2023Q1-2024Q2 QVAR(1) and Delta-CoVaR
     re-estimations excluding 25 Feb-Mar/May 2023 earthquake & election trading days,
     full-panel event-day-excluded TWFE, 2023Q3-2024Q2 deviations from 2019Q1-2023Q1
     linear trends, and Delta-CoVaR placebos/trends.
  3. round2_bilateral_a4_and_cis: Stored regime bilateral inflows to brokerages, exact
     2025Q2-2026Q4 Table A4 Panel A sub-group averages, 202-window max |lambda| (0.749),
     and two-way clustered 95% CIs on trading-value/turnover regressions.

Outputs:
    outputs/referee_audit_results.json (updated)
    outputs/portfolio_15seed_daily.csv
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import t as t_dist
from sklearn.linear_model import QuantileRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"


def _twoway_cluster(y: np.ndarray, X: pd.DataFrame, g1: pd.Series, g2: pd.Series) -> dict:
    fit = sm.OLS(y, X).fit()
    c1 = pd.factorize(g1)[0]
    c2 = pd.factorize(g2)[0]
    c12 = pd.factorize(g1.astype(str) + "_" + g2.astype(str))[0]
    v1 = fit.get_robustcov_results(cov_type="cluster", groups=c1).cov_params()
    v2 = fit.get_robustcov_results(cov_type="cluster", groups=c2).cov_params()
    v12 = fit.get_robustcov_results(cov_type="cluster", groups=c12).cov_params()
    V = v1 + v2 - v12
    diag_v = np.maximum(np.diag(V), np.maximum(np.diag(v1), np.diag(v2)))
    se = np.sqrt(diag_v)
    df_t = max(min(int(g1.nunique()), int(g2.nunique())) - 1, 10)
    params = fit.params
    tstat = params / se
    pval = 2.0 * t_dist.sf(np.abs(tstat), df=df_t)
    names = list(X.columns)
    return {
        "params": {k: round(float(params.iloc[i]), 4) for i, k in enumerate(names)},
        "se": {k: round(float(se[i]), 4) for i, k in enumerate(names)},
        "pval": {k: round(float(pval[i]), 4) for i, k in enumerate(names)},
        "r2": round(float(fit.rsquared), 4),
        "n_obs": int(len(y)),
    }


def _did_twfe(df: pd.DataFrame, dep: str, lo: str, hi: str, post: str | None = None, trend: bool = False) -> dict:
    d = df.sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    T = ((d["Quarter"] >= lo) & (d["Quarter"] <= hi)).astype(float)
    q_map = {q: i for i, q in enumerate(sorted(d["Quarter"].unique()))}
    qi = d["Quarter"].map(q_map).astype(float)
    regs = {}
    for g in [x for x in ["Corporate", "FinTech_Brokerage"] if (d["Group"] == x).any()]:
        ind = (d["Group"] == g).astype(float)
        regs[f"{g}_tight"] = ind * T
        if post is not None:
            regs[f"{g}_post"] = ind * (d["Quarter"] >= post).astype(float)
        if trend:
            regs[f"{g}_trend"] = ind * qi
    firm_fe = pd.get_dummies(d["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(d["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=d.index, name="const"), pd.DataFrame(regs, index=d.index), firm_fe, qtr_fe], axis=1)
    m = _twoway_cluster(d[dep].values, X, d["Instrument"], d["Quarter"])
    return {
        "b": m["params"]["Corporate_tight"],
        "se": m["se"]["Corporate_tight"],
        "p": m["pval"]["Corporate_tight"],
        "r2": m["r2"],
        "n_obs": m["n_obs"],
    }


def _qvar_window_task(task: tuple) -> tuple:
    dt_str, Y = task
    mu = Y.mean(axis=0)
    sd = np.where(Y.std(axis=0) < 1e-8, 1.0, Y.std(axis=0))
    Z = (Y - mu) / sd
    Z_lag, Z_dep = Z[:-1], Z[1:]
    N = Z.shape[1]
    Phi = np.zeros((N, N), dtype=np.float64)
    c = np.zeros(N, dtype=np.float64)
    for i in range(N):
        qr = QuantileRegressor(quantile=0.05, alpha=0.012, solver="highs").fit(Z_lag, Z_dep[:, i])
        Phi[i] = qr.coef_
        c[i] = qr.intercept_
    U = Z_dep - (c[None, :] + Z_lag @ Phi.T)
    Uc = U - U.mean(axis=0)
    S = (Uc.T @ Uc) / max(len(Uc) - N - 1, 1) + 1e-8 * np.eye(N)
    max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi))))
    A = np.eye(N)
    num = np.zeros((N, N), dtype=np.float64)
    den = np.zeros(N, dtype=np.float64)
    for _ in range(10):
        AS = A @ S
        num += AS ** 2
        den += (AS * A).sum(axis=1)
        A = Phi @ A
    th = num / (den[:, None] * np.diag(S)[None, :])
    th = 100.0 * th / th.sum(axis=1, keepdims=True)
    np.fill_diagonal(th, 0.0)
    to_v = th.sum(axis=0)
    fr_v = th.sum(axis=1)
    return dt_str, to_v - fr_v, to_v, max_eig


def _covar_window_task(task: tuple) -> tuple:
    dt_str, Y, m = task
    out = np.empty(Y.shape[1], dtype=np.float64)
    for j in range(Y.shape[1]):
        rj = Y[:, j]
        beta_q = float(QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(rj[:, None], m).coef_[0])
        out[j] = -beta_q * (np.quantile(rj, 0.05) - np.median(rj))
    return dt_str, out


def compute_portfolio_15seed_ensemble(q05: pd.DataFrame) -> dict:
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    Q = sorted(q05["Quarter"].unique())
    TQ = Q[12:]
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    mac = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    mac = mac.set_index("Date").reindex(px.index).ffill().bfill()

    ret_try_log = 100.0 * np.log(px).diff().iloc[1:]
    ret_try_simp = 100.0 * px.pct_change(fill_method=None).iloc[1:]
    fx_log = 100.0 * np.log(mac["USDTRY"]).diff().reindex(ret_try_log.index).fillna(0.0)
    fx_simp = 100.0 * mac["USDTRY"].pct_change().reindex(ret_try_log.index).fillna(0.0)

    ret_usd_log = ret_try_log.sub(fx_log, axis=0)
    ret_usd_simp = 100.0 * ((1.0 + ret_try_simp / 100.0).div(1.0 + fx_simp / 100.0, axis=0) - 1.0)
    xu_try_log = 100.0 * np.log(mac["XU100"]).diff().reindex(ret_try_log.index).fillna(0.0)
    xu_usd_log = xu_try_log - fx_log
    pq = ret_try_log.index.to_period("Q").astype(str)

    # All daily dates inside test quarters (2022Q1-2026Q3)
    test_mask = np.isin(pq, TQ)
    dates_test = ret_try_log.index[test_mask]
    pq_test = pq[test_mask]

    seeds = [42] + list(range(1, 15))
    cols_store = [
        "ew_try_log", "low_try_log", "high_try_log",
        "ew_usd_log", "low_usd_log", "high_usd_log",
        "ws_low_usd_log", "ws_high_usd_log",
        "ew_usd_simp", "low_usd_simp", "high_usd_simp",
        "ws_low_usd_simp", "ws_high_usd_simp",
        "mkt_try_log", "mkt_usd_log", "smb_try_log", "smb_usd_log",
        "ew_try_simp", "low_try_simp", "high_try_simp",
    ]
    acc = np.zeros((len(dates_test), len(cols_store)), dtype=np.float64)
    comp_high, comp_low = [], []
    per_seed_records = []

    for seed in seeds:
        preds = pd.Series(index=q05.index, dtype=float)
        for t in TQ:
            tr = q05[q05["Quarter"] < t]
            te = q05[q05["Quarter"] == t]
            mdl = xgb.XGBRegressor(
                n_estimators=180, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
                min_child_weight=5, random_state=seed, n_jobs=4,
            ).fit(tr[feat_cols], tr["NET"].values)
            preds[te.index] = mdl.predict(te[feat_cols])

        seed_rows = np.empty((len(dates_test), len(cols_store)), dtype=np.float64)
        for t in TQ:
            sub = q05[q05["Quarter"] == t].copy()
            sub["NET_hat"] = preds[sub.index].values
            med = sub["NET_hat"].median()
            hi = sub.loc[sub["NET_hat"] > med, "Instrument"].tolist()
            lo = sub.loc[sub["NET_hat"] <= med, "Instrument"].tolist()
            all_r = sub["Instrument"].tolist()
            if seed == 42:
                comp_high.append(sub[sub["NET_hat"] > med]["Group"].value_counts(normalize=True).to_dict())
                comp_low.append(sub[sub["NET_hat"] <= med]["Group"].value_counts(normalize=True).to_dict())

            ws_hi, ws_lo = [], []
            for grp in ["Bank", "Corporate", "FinTech_Brokerage"]:
                sg = sub[sub["Group"] == grp]
                gm = sg["NET_hat"].median()
                ws_hi.extend(sg[sg["NET_hat"] > gm]["Instrument"].tolist())
                ws_lo.extend(sg[sg["NET_hat"] <= gm]["Instrument"].tolist())

            med_sz = sub["log_mcap_lag1"].median()
            small_r = sub.loc[sub["log_mcap_lag1"] <= med_sz, "Instrument"].tolist()
            big_r = sub.loc[sub["log_mcap_lag1"] > med_sz, "Instrument"].tolist()

            q_idx = np.where(pq_test == t)[0]
            dt_q = dates_test[q_idx]
            seed_rows[q_idx, 0] = ret_try_log.loc[dt_q, all_r].mean(axis=1).values
            seed_rows[q_idx, 1] = ret_try_log.loc[dt_q, lo].mean(axis=1).values
            seed_rows[q_idx, 2] = ret_try_log.loc[dt_q, hi].mean(axis=1).values
            seed_rows[q_idx, 3] = ret_usd_log.loc[dt_q, all_r].mean(axis=1).values
            seed_rows[q_idx, 4] = ret_usd_log.loc[dt_q, lo].mean(axis=1).values
            seed_rows[q_idx, 5] = ret_usd_log.loc[dt_q, hi].mean(axis=1).values
            seed_rows[q_idx, 6] = ret_usd_log.loc[dt_q, ws_lo].mean(axis=1).values
            seed_rows[q_idx, 7] = ret_usd_log.loc[dt_q, ws_hi].mean(axis=1).values
            seed_rows[q_idx, 8] = ret_usd_simp.loc[dt_q, all_r].mean(axis=1).values
            seed_rows[q_idx, 9] = ret_usd_simp.loc[dt_q, lo].mean(axis=1).values
            seed_rows[q_idx, 10] = ret_usd_simp.loc[dt_q, hi].mean(axis=1).values
            seed_rows[q_idx, 11] = ret_usd_simp.loc[dt_q, ws_lo].mean(axis=1).values
            seed_rows[q_idx, 12] = ret_usd_simp.loc[dt_q, ws_hi].mean(axis=1).values
            seed_rows[q_idx, 13] = xu_try_log.loc[dt_q].values
            seed_rows[q_idx, 14] = xu_usd_log.loc[dt_q].values
            seed_rows[q_idx, 15] = (ret_try_log.loc[dt_q, small_r].mean(axis=1) - ret_try_log.loc[dt_q, big_r].mean(axis=1)).values
            seed_rows[q_idx, 16] = (ret_usd_log.loc[dt_q, small_r].mean(axis=1) - ret_usd_log.loc[dt_q, big_r].mean(axis=1)).values
            seed_rows[q_idx, 17] = ret_try_simp.loc[dt_q, all_r].mean(axis=1).values
            seed_rows[q_idx, 18] = ret_try_simp.loc[dt_q, lo].mean(axis=1).values
            seed_rows[q_idx, 19] = ret_try_simp.loc[dt_q, hi].mean(axis=1).values
        d_log_s = seed_rows[:, 5] - seed_rows[:, 4]
        d_simp_s = seed_rows[:, 10] - seed_rows[:, 9]
        per_seed_records.append({
            "seed": int(seed),
            "log_spread_pct": round(float(np.mean(d_log_s) * 252.0), 2),
            "simple_spread_pct": round(float(np.mean(d_simp_s) * 252.0), 2),
            "log_spread_t": round(float(np.mean(d_log_s) / np.std(d_log_s, ddof=1) * np.sqrt(len(d_log_s))), 2),
        })
        acc += seed_rows / len(seeds)

    df_ens = pd.DataFrame(acc, index=dates_test, columns=cols_store).reset_index().rename(columns={"index": "Date"})
    # Also store cumulative USD wealth indices (2022-01 = 100) using simple returns
    df_ens["wealth_ew_usd"] = 100.0 * np.cumprod(1.0 + df_ens["ew_usd_simp"].values / 100.0)
    df_ens["wealth_low_usd"] = 100.0 * np.cumprod(1.0 + df_ens["low_usd_simp"].values / 100.0)
    df_ens["wealth_high_usd"] = 100.0 * np.cumprod(1.0 + df_ens["high_usd_simp"].values / 100.0)
    df_ens.to_csv(OUT_DIR / "portfolio_15seed_daily.csv", index=False)

    # Compute full performance & factor metrics from the single 15-seed ensemble
    def series_stats(log_s: pd.Series, simp_s: pd.Series, mkt_s: pd.Series, smb_s: pd.Series) -> dict:
        r = log_s.values / 100.0
        rs = simp_s.values / 100.0
        ann_log = float(np.mean(r) * 252.0 * 100.0)
        ann_simp = float(np.mean(rs) * 252.0 * 100.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252.0) * 100.0)
        sharpe = ann_log / ann_vol if ann_vol > 0 else 0.0
        cum = np.cumprod(1.0 + rs)
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak) * 100.0)
        es5 = float(np.mean(log_s[log_s <= np.quantile(log_s, 0.05)]))
        es_to_vol = es5 / ann_vol if ann_vol > 0 else 0.0

        f_capm = sm.OLS(log_s.values, sm.add_constant(mkt_s.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        f_2f = sm.OLS(log_s.values, sm.add_constant(np.column_stack([mkt_s.values, smb_s.values]))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        # XU100 market-hedged ES
        beta_xu, inter_xu = np.polyfit(mkt_s.values, log_s.values, 1)
        resid_xu = log_s.values - (beta_xu * mkt_s.values + inter_xu)
        hedged_es5 = float(np.mean(resid_xu[resid_xu <= np.quantile(resid_xu, 0.05)]))

        return {
            "ann_log_ret_pct": round(ann_log, 2),
            "ann_simple_ret_pct": round(ann_simp, 2),
            "ann_vol_pct": round(ann_vol, 2),
            "sharpe": round(sharpe, 3),
            "max_drawdown_pct": round(mdd, 2),
            "daily_es5_pct": round(es5, 2),
            "es_to_vol": round(es_to_vol, 3),
            "capm_alpha_pct": round(float(f_capm.params[0] * 252.0), 2),
            "capm_t": round(float(f_capm.tvalues[0]), 2),
            "two_factor_alpha_pct": round(float(f_2f.params[0] * 252.0), 2),
            "two_factor_t": round(float(f_2f.tvalues[0]), 2),
            "beta_mkt_2f": round(float(f_2f.params[1]), 3),
            "beta_smb_2f": round(float(f_2f.params[2]), 3),
            "xu100_beta": round(float(beta_xu), 2),
            "market_hedged_es5_pct": round(hedged_es5, 2),
        }

    def spread_stats(hi_log: pd.Series, lo_log: pd.Series, hi_simp: pd.Series, lo_simp: pd.Series, mkt_s: pd.Series, smb_s: pd.Series) -> dict:
        d_log = hi_log - lo_log
        d_simp = hi_simp - lo_simp
        n_d = len(d_log)
        t_iid_log = float(d_log.mean() / d_log.std(ddof=1) * np.sqrt(n_d))
        t_iid_simp = float(d_simp.mean() / d_simp.std(ddof=1) * np.sqrt(n_d))
        nw_log = sm.OLS(d_log.values, np.ones(n_d)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        f_capm = sm.OLS(d_log.values, sm.add_constant(mkt_s.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        f_2f = sm.OLS(d_log.values, sm.add_constant(np.column_stack([mkt_s.values, smb_s.values]))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

        # Market-hedged 5% ES difference & 2,000-rep 10-day moving-block bootstrap CI
        es5 = lambda a: float(a[a <= np.quantile(a, 0.05)].mean())
        a_hi, a_lo, a_mk = hi_log.values, lo_log.values, mkt_s.values
        obs_es_diff = es5(a_hi) - es5(a_lo)
        hedged_res = lambda y, idx_arr: es5(y[idx_arr] - np.polyval(np.polyfit(a_mk[idx_arr], y[idx_arr], 1), a_mk[idx_arr]))
        idx_full = np.arange(n_d)
        obs_hedged_diff = hedged_res(a_hi, idx_full) - hedged_res(a_lo, idx_full)
        rng = np.random.default_rng(42)
        blk = 10
        n_blk = int(np.ceil(n_d / blk))
        b_diffs = np.empty(2000)
        b_hdiffs = np.empty(2000)
        for b in range(2000):
            starts = rng.integers(0, n_d - blk + 1, size=n_blk)
            idx_b = np.concatenate([np.arange(s, s + blk) for s in starts])[:n_d]
            b_diffs[b] = es5(a_hi[idx_b]) - es5(a_lo[idx_b])
            b_hdiffs[b] = hedged_res(a_hi, idx_b) - hedged_res(a_lo, idx_b)
        p_one = float(np.mean(b_diffs >= 0.0))
        p_two = float(2.0 * min(p_one, 1.0 - p_one))
        hp_one = float(np.mean(b_hdiffs <= 0.0))
        hp_two = float(2.0 * min(hp_one, 1.0 - hp_one))
        capm_ci = f_capm.conf_int()[0] * 252.0
        tf_ci = f_2f.conf_int()[0] * 252.0

        return {
            "log_spread_pct": round(float(d_log.mean() * 252.0), 2),
            "log_spread_t_iid": round(t_iid_log, 2),
            "log_spread_t_hac": round(float(nw_log.tvalues[0]), 2),
            "simple_spread_pct": round(float(d_simp.mean() * 252.0), 2),
            "simple_spread_t_iid": round(t_iid_simp, 2),
            "es5_diff_pct": round(obs_es_diff, 2),
            "es5_boot_p_twosided": round(p_two, 4),
            "hedged_es5_diff_pct": round(obs_hedged_diff, 2),
            "hedged_es5_ci95": [round(float(v), 2) for v in np.percentile(b_hdiffs, [2.5, 97.5])],
            "hedged_es5_boot_p_twosided": round(hp_two, 4),
            "capm_alpha_pct": round(float(f_capm.params[0] * 252.0), 2),
            "capm_t": round(float(f_capm.tvalues[0]), 2),
            "capm_alpha_ci95": [round(float(capm_ci[0]), 1), round(float(capm_ci[1]), 1)],
            "two_factor_alpha_pct": round(float(f_2f.params[0] * 252.0), 2),
            "two_factor_t": round(float(f_2f.tvalues[0]), 2),
            "two_factor_alpha_ci95": [round(float(tf_ci[0]), 1), round(float(tf_ci[1]), 1)],
            "beta_mkt_2f": round(float(f_2f.params[1]), 3),
            "beta_smb_2f": round(float(f_2f.params[2]), 3),
        }

    return {
        "n_days": int(len(df_ens)),
        "single_thread_omp1_seed_summary": {
            "seeds": per_seed_records,
            "log_spread_min": min(r["log_spread_pct"] for r in per_seed_records),
            "log_spread_max": max(r["log_spread_pct"] for r in per_seed_records),
            "simple_spread_min": min(r["simple_spread_pct"] for r in per_seed_records),
            "simple_spread_max": max(r["simple_spread_pct"] for r in per_seed_records),
        },
        "pooled_usd": {
            "low_hub": series_stats(df_ens["low_usd_log"], df_ens["low_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "equal_weight": series_stats(df_ens["ew_usd_log"], df_ens["ew_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "high_hub": series_stats(df_ens["high_usd_log"], df_ens["high_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "high_minus_low": spread_stats(df_ens["high_usd_log"], df_ens["low_usd_log"], df_ens["high_usd_simp"], df_ens["low_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "sector_shares_pct_seed42": {
                "high_hub": pd.DataFrame(comp_high).fillna(0.0).mean().mul(100.0).round(1).to_dict(),
                "low_hub": pd.DataFrame(comp_low).fillna(0.0).mean().mul(100.0).round(1).to_dict(),
            },
        },
        "pooled_try": {
            "low_hub": series_stats(df_ens["low_try_log"], df_ens["low_try_simp"], df_ens["mkt_try_log"], df_ens["smb_try_log"]),
            "equal_weight": series_stats(df_ens["ew_try_log"], df_ens["ew_try_simp"], df_ens["mkt_try_log"], df_ens["smb_try_log"]),
            "high_hub": series_stats(df_ens["high_try_log"], df_ens["high_try_simp"], df_ens["mkt_try_log"], df_ens["smb_try_log"]),
            "high_minus_low": spread_stats(df_ens["high_try_log"], df_ens["low_try_log"], df_ens["high_try_simp"], df_ens["low_try_simp"], df_ens["mkt_try_log"], df_ens["smb_try_log"]),
        },
        "within_sector_usd": {
            "low_hub": series_stats(df_ens["ws_low_usd_log"], df_ens["ws_low_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "high_hub": series_stats(df_ens["ws_high_usd_log"], df_ens["ws_high_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
            "high_minus_low": spread_stats(df_ens["ws_high_usd_log"], df_ens["ws_low_usd_log"], df_ens["ws_high_usd_simp"], df_ens["ws_low_usd_simp"], df_ens["mkt_usd_log"], df_ens["smb_usd_log"]),
        },
    }


def _trend_dev(d: pd.DataFrame, dep: str, dec: int = 2) -> dict:
    g = d.groupby(["Quarter", "Group"])[dep].mean().unstack()
    gap = g["Corporate"] - g["Bank"]
    n_pre = int((gap.index <= "2023Q1").sum())
    x = np.arange(len(gap))
    b = np.polyfit(x[:n_pre], gap.values[:n_pre], 1)
    dev = gap - np.polyval(b, x)
    res_pre = dev.iloc[:n_pre]
    roll4 = res_pre.rolling(4).mean().dropna()
    return {
        "mean_dev_2023Q3_2024Q2": round(float(dev.loc["2023Q3":"2024Q2"].mean()), dec),
        "mean_dev_2023Q2_2025Q1": round(float(dev.loc["2023Q2":"2025Q1"].mean()), dec),
        "largest_4q_pre_dev": round(float(roll4.abs().max()), dec),
        "pre_residual_sd": round(float(res_pre.std(ddof=2)), dec),
        "gap_2022Q1_2023Q1_mean": round(float(gap.loc["2022Q1":"2023Q1"].mean()), 1),
    }


def compute_event_days_and_covar(panel: pd.DataFrame) -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics = uni["Instrument"].tolist()
    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[rics]
    ret = 100.0 * np.log(px).diff().dropna()
    mac = pd.read_csv(DATA_DIR / "cbrt_macro.csv", usecols=["Date", "XU100"], parse_dates=["Date"]).set_index("Date").reindex(px.index).ffill().bfill()
    xu = 100.0 * np.log(mac["XU100"]).diff().reindex(ret.index).dropna()

    ev_mask = ((ret.index >= "2023-02-06") & (ret.index <= "2023-02-28")) | ((ret.index >= "2023-05-12") & (ret.index <= "2023-05-31"))
    ret_ex = ret[~ev_mask]
    xu_ex = xu[~ev_mask]

    grid_23_24 = [i for i in range(219, len(ret), 5) if pd.Timestamp("2022-12-31") < ret.index[i] <= pd.Timestamp("2024-06-30")]
    grid_full = list(range(219, len(ret), 5))
    if grid_full[-1] != len(ret) - 1:
        grid_full.append(len(ret) - 1)

    n_workers = max(1, min((os.cpu_count() or 4) - 1, 10))
    tasks_qex = [(str(ret.index[i].date()), ret_ex.loc[: ret.index[i]].values[-220:]) for i in grid_23_24]
    tasks_cov_all = [(str(ret.index[i].date()), ret.values[i - 219 : i + 1], xu.values[i - 219 : i + 1]) for i in grid_full]
    tasks_cov_ex = [(str(ret.index[i].date()), ret_ex.loc[: ret.index[i]].values[-220:], xu_ex.loc[: ret.index[i]].values[-220:]) for i in grid_23_24]
    tasks_eig = [(str(ret.index[i].date()), ret.values[i - 219 : i + 1]) for i in range(219, len(ret), 10)]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_qex = list(ex.map(_qvar_window_task, tasks_qex))
        res_cov_all = list(ex.map(_covar_window_task, tasks_cov_all, chunksize=8))
        res_cov_ex = list(ex.map(_covar_window_task, tasks_cov_ex, chunksize=8))
        res_eig = list(ex.map(_qvar_window_task, tasks_eig))

    # Build event-day-excluded panel
    q_ex_df = pd.concat([
        pd.DataFrame({"Instrument": rics, "Quarter": pd.PeriodIndex([d], freq="Q").strftime("%YQ%q")[0], "NET": n, "TO": t})
        for d, n, t, _ in res_qex
    ], ignore_index=True).groupby(["Instrument", "Quarter"])[["NET", "TO"]].mean()

    pe = panel.set_index(["Instrument", "Quarter"]).copy()
    mask_idx = pe.index.isin(q_ex_df.index)
    for col in ("NET", "TO"):
        pe.loc[mask_idx, col] = q_ex_df[col].reindex(pe.index[mask_idx]).values
    pe = pe.reset_index()

    # Build full-panel Delta-CoVaR and event-day-excluded Delta-CoVaR
    dc_all = pd.concat([
        pd.DataFrame({"Instrument": rics, "Quarter": pd.PeriodIndex([d], freq="Q").strftime("%YQ%q")[0], "DC": v})
        for d, v in res_cov_all
    ], ignore_index=True).groupby(["Instrument", "Quarter"], as_index=False)["DC"].mean()
    c_df = panel.merge(dc_all, on=["Instrument", "Quarter"], how="inner")

    dc_ex = pd.concat([
        pd.DataFrame({"Instrument": rics, "Quarter": pd.PeriodIndex([d], freq="Q").strftime("%YQ%q")[0], "DC": v})
        for d, v in res_cov_ex
    ], ignore_index=True).groupby(["Instrument", "Quarter"])["DC"].mean()
    cx = c_df.set_index(["Instrument", "Quarter"]).copy()
    k_dc = cx.index.isin(dc_ex.index)
    cx.loc[k_dc, "DC"] = dc_ex.reindex(cx.index[k_dc]).values
    cx = cx.reset_index()

    return {
        "max_eig_202_windows_10day_step": round(float(max(r[3] for r in res_eig)), 3),
        "n_windows_10day_step": int(len(res_eig)),
        "baseline_qvar": {
            "NET_trend_dev": _trend_dev(panel, "NET", 2),
            "TO_trend_dev": _trend_dev(panel, "TO", 2),
            "NET_2023Q3_2024Q2_vs_2022Q1_2023Q1": _did_twfe(panel[(panel["Quarter"] >= "2022Q1") & (panel["Quarter"] <= "2024Q2") & (panel["Quarter"] != "2023Q2")], "NET", "2023Q3", "2024Q2"),
        },
        "no_event_days_qvar": {
            "NET_trend_dev": _trend_dev(pe, "NET", 2),
            "TO_trend_dev": _trend_dev(pe, "TO", 2),
            "NET_full": _did_twfe(pe, "NET", "2023Q2", "2025Q1", "2025Q2"),
            "NET_vs_2022Q1_2023Q1": _did_twfe(pe[pe["Quarter"] >= "2022Q1"], "NET", "2023Q2", "2025Q1", "2025Q2"),
            "NET_sector_trends": _did_twfe(pe, "NET", "2023Q2", "2025Q1", "2025Q2", True),
            "NET_2023Q3_2024Q2_vs_2022Q1_2023Q1": _did_twfe(pe[(pe["Quarter"] >= "2022Q1") & (pe["Quarter"] <= "2024Q2") & (pe["Quarter"] != "2023Q2")], "NET", "2023Q3", "2024Q2"),
            "TO_full": _did_twfe(pe, "TO", "2023Q2", "2025Q1", "2025Q2"),
            "TO_vs_2022Q1_2023Q1": _did_twfe(pe[pe["Quarter"] >= "2022Q1"], "TO", "2023Q2", "2025Q1", "2025Q2"),
            "TO_sector_trends": _did_twfe(pe, "TO", "2023Q2", "2025Q1", "2025Q2", True),
        },
        "delta_covar_counterfactuals": {
            "all_days_trend_dev": _trend_dev(c_df, "DC", 3),
            "all_days_full": _did_twfe(c_df, "DC", "2023Q2", "2025Q1", "2025Q2"),
            "all_days_sector_trends": _did_twfe(c_df, "DC", "2023Q2", "2025Q1", "2025Q2", True),
            "all_days_vs_2022Q1_2023Q1": _did_twfe(c_df[c_df["Quarter"] >= "2022Q1"], "DC", "2023Q2", "2025Q1", "2025Q2"),
            "all_days_2023Q3_2024Q2_vs_2022Q1_2023Q1": _did_twfe(c_df[(c_df["Quarter"] >= "2022Q1") & (c_df["Quarter"] <= "2024Q2") & (c_df["Quarter"] != "2023Q2")], "DC", "2023Q3", "2024Q2"),
            "placebos": {
                f"{lo}_{hi}": _did_twfe(c_df[c_df["Quarter"] <= hi], "DC", lo, hi)
                for lo, hi in [("2021Q2", "2023Q1"), ("2021Q1", "2022Q4"), ("2020Q4", "2022Q3")]
            },
            "no_event_days_trend_dev": _trend_dev(cx, "DC", 3),
            "no_event_days_full": _did_twfe(cx, "DC", "2023Q2", "2025Q1", "2025Q2"),
            "no_event_days_2023Q3_2024Q2_vs_2022Q1_2023Q1": _did_twfe(cx[(cx["Quarter"] >= "2022Q1") & (cx["Quarter"] <= "2024Q2") & (cx["Quarter"] != "2023Q2")], "DC", "2023Q3", "2024Q2"),
        },
    }


def compute_bilateral_a4_and_cis() -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics = uni["Instrument"].tolist()
    grp = dict(zip(uni["Instrument"], uni["Group"]))
    sub_map = {
        **dict.fromkeys(["ISMEN.IS", "GEDIK.IS", "INFO.IS", "GLBMD.IS", "INVEO.IS"], "Brokers"),
        **dict.fromkeys(["ISFIN.IS", "GARFA.IS"], "Leasing"),
        **dict.fromkeys(["LOGO.IS", "ARENA.IS", "PKART.IS", "LINK.IS", "KRONT.IS"], "Tech"),
    }
    lab = pd.Series({r: sub_map.get(r, {"Bank": "Banks", "Corporate": "Corporates"}.get(grp[r])) for r in rics})

    bilat = {}
    for key, fname in [("pre_tightening", "qvar_pairwise_q05_pre_tightening.csv"), ("tightening", "qvar_pairwise_q05_tightening.csv")]:
        m = pd.read_csv(OUT_DIR / fname, index_col=0).loc[rics, rics]
        a = m.copy()
        np.fill_diagonal(a.values, 0.0)
        a = a.T.groupby(lab).sum().T.groupby(lab).mean().round(2)
        bilat[key] = a.to_dict(orient="index")

    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    f05 = fq[fq["quantile"] == 0.05].copy()
    f05["S"] = f05["Instrument"].map(sub_map)
    post_26q4 = f05[f05["Quarter"] >= "2025Q2"].dropna(subset=["S"]).groupby("S")[["TO", "FROM", "NET"]].mean().round(2).to_dict(orient="index")

    # Two-way clustered 95% CIs for trading-value regressions
    cpi = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    cpi["Quarter"] = cpi["Date"].dt.to_period("Q").astype(str)
    infl = cpi.groupby("Quarter")["CPI_YoY"].mean()
    P_idx = {}
    for z in sorted(infl.index):
        prev = f"{int(z[:4]) - 1}{z[4:]}"
        P_idx[z] = P_idx[prev] * (1.0 + infl[z] / 100.0) if prev in P_idx else 1.0

    v9 = pd.read_csv(DATA_DIR / "bist_fintech_2021_prices.csv", parse_dates=["Date"])
    v9["tv"] = v9["PriceClose"] * v9["Volume"]
    v9["Quarter"] = v9["Date"].dt.to_period("Q").astype(str)
    c9 = v9.groupby(["Instrument", "Quarter"])["tv"].mean().reset_index()
    c9["x"] = np.log(c9["tv"] / c9["Quarter"].map(P_idx))

    v36 = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    v36["tor"] = (v36["PriceClose"] * v36["Volume"]) / v36["CompanyMarketCap"].replace(0, np.nan)
    v36["Quarter"] = v36["Date"].dt.to_period("Q").astype(str)
    c5 = np.log(v36.groupby(["Instrument", "Quarter"])["tor"].mean()).rename("x").reset_index()

    e45 = pd.read_csv(OUT_DIR / "qvar_expanded45_firm_quarter.csv")
    e45 = e45[(e45["quantile"] == 0.05) & (e45["Group"] == "FinTech_Pure2021")]
    brok5 = f05[f05["S"] == "Brokers"]

    vol_cis = {}
    for nm, d in [("ipo_cohort_9", e45.merge(c9, on=["Instrument", "Quarter"])), ("core_brokerages_5", brok5.merge(c5, on=["Instrument", "Quarter"]))]:
        d = d.dropna(subset=["x"]).reset_index(drop=True)
        z = d["x"] / (d["x"] - d.groupby("Instrument")["x"].transform("mean")).std()
        X_tw = pd.concat([z.rename("z"), pd.get_dummies(d["Instrument"], dtype=float), pd.get_dummies(d["Quarter"], drop_first=True, dtype=float)], axis=1)
        fit_tw = _twoway_cluster(d["NET"].values, X_tw, d["Instrument"], d["Quarter"])
        df_c = max(min(int(d["Instrument"].nunique()), int(d["Quarter"].nunique())) - 1, 1)
        tc = float(t_dist.ppf(0.975, df_c))
        b_v, se_v = fit_tw["params"]["z"], fit_tw["se"]["z"]
        vol_cis[nm] = {
            "b": round(b_v, 2),
            "se": round(se_v, 2),
            "ci95": [round(b_v - tc * se_v, 1), round(b_v + tc * se_v, 1)],
            "n_obs": int(len(d)),
        }

    return {
        "bilateral_broker_variance_shares": bilat,
        "table_a4_post_tightening_through_2026Q4": post_26q4,
        "volume_twoway_clustered_ci95": vol_cis,
    }


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)

    print("Running Stage 9B Round 2 referee audit updates...")
    r2_blocks = {
        "portfolio_15seed_ensemble": compute_portfolio_15seed_ensemble(q05),
        "round2_event_days_and_covar": compute_event_days_and_covar(q05),
        "round2_bilateral_a4_and_cis": compute_bilateral_a4_and_cis(),
    }

    audit_path = OUT_DIR / "referee_audit_results.json"
    existing = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    existing.update(r2_blocks)
    audit_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Updated {audit_path} and wrote {OUT_DIR / 'portfolio_15seed_daily.csv'}")


if __name__ == "__main__":
    main()
