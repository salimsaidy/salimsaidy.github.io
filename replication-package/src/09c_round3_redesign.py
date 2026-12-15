"""
Stage 9C: Option B Structural Redesign & Round 3 Referee Verification.

Computes and merges into outputs/referee_audit_results.json under "round3_option_b",
and saves quarterly CSVs for figures:
  1. Weekly 405-window bilateral QVAR(1) inflows (Corporates->Receiver & Banks->Receiver,
     36 core firms, W=220, 5-day step, all days & excluding 25 earthquake/election days):
       - Three-regime means, per-sending-firm shares, annual trajectory (2019-2026),
         individual 5-broker breakdown, pre-tightening linear trend & tightening deviation
       - Two-way clustered DiD for Brokers (N=5) vs All 31 Peers, Banks, Corporates, Tech
         across Full sample, 2022Q1-2023Q1 ref, No 25 event days, Own linear trend,
         and three pre-tightening placebos
       - Exact permutation over all C(36, 5) = 376,992 five-firm combinations + LOO range
  2. Expanded 45-firm bilateral QVAR(1) inflows (W=160, 5-day step, 2022Q3-2026Q4):
       - Disaggregates 9 IPO entrants into 2 new brokerages (OYYAT, UNLU) and 7 software/FinTech
         firms; tests Core 5 Brokers, All 7 Brokerages, 2 New Brokerages, 7 Software/FinTech,
         and All 9 IPOs via DiD & 100,000-draw permutation tests.
  3. Tail-specific bilateral Delta-CoVaR_{i | Corp}^{0.05} & Delta-CoVaR_{i | Bank}^{0.05}
     and tail-beta asymmetry (beta_05 vs beta_50) across 405 core windows and 45-firm panel:
       - Exact DiD battery, placebos, no-event-days, own-trend, and 376,992-group permutation.
       - Also checks full-tightening Delta-CoVaR_{i | XU100} deviation vs pre-trend (-0.028)
         and exact last date with |log return| > 10.6% (2020-03-12).
  4. Strict publication-lag ML & 15-seed portfolio ensemble (OMP_NUM_THREADS=1):
       - Baseline vs lagged macro (t-1) vs strict publication lag (t-1 macro & t-2 accounting).

Outputs:
    outputs/bilateral_broker_timeseries.csv
    outputs/broker_covar_timeseries.csv
    outputs/referee_audit_results.json (updated)
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import t as t_dist, ttest_1samp
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"

SUBGROUP_MAP = {
    **dict.fromkeys("ISMEN.IS GEDIK.IS INFO.IS GLBMD.IS INVEO.IS".split(), "Brokers"),
    **dict.fromkeys("ISFIN.IS GARFA.IS".split(), "Leasing"),
    **dict.fromkeys("LOGO.IS ARENA.IS PKART.IS LINK.IS KRONT.IS".split(), "Tech"),
}
NEW_BROKERS = {"OYYAT.IS", "UNLU.IS"}


def _qstr(d) -> np.ndarray:
    return pd.PeriodIndex(pd.to_datetime(d), freq="Q").strftime("%YQ%q").to_numpy()


def _twoway_cluster(y: np.ndarray, X: pd.DataFrame, g1: pd.Series, g2: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    tstat = fit.params.values / se
    pval = 2.0 * t_dist.sf(np.abs(tstat), df=df_t)
    return fit.params.values, se, pval


def _did_bilateral(
    df: pd.DataFrame,
    ctrl_groups: list[str],
    lo: str,
    hi: str,
    post: str | None = None,
    trend: bool = False,
    treat: str | list[str] = "Brokers",
    val_col: str = "y",
) -> dict:
    treat_set = {treat} if isinstance(treat, str) else set(treat)
    d = df[df["R"].isin(list(treat_set) + ctrl_groups)].sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    B = d["R"].isin(treat_set).astype(float)
    regs = {"treat_tight": B * ((d["Quarter"] >= lo) & (d["Quarter"] <= hi)).astype(float)}
    if post is not None:
        regs["treat_post"] = B * (d["Quarter"] >= post).astype(float)
    if trend:
        qmap = {q: i for i, q in enumerate(sorted(d["Quarter"].unique()))}
        regs["treat_trend"] = B * d["Quarter"].map(qmap).astype(float)
    X = pd.concat(
        [
            pd.DataFrame(regs, index=d.index),
            pd.get_dummies(d["Instrument"], prefix="F", dtype=float),
            pd.get_dummies(d["Quarter"], prefix="Q", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    params, se, pval = _twoway_cluster(d[val_col].values, X, d["Instrument"], d["Quarter"])
    b0, s0, p0 = float(params[0]), float(se[0]), float(pval[0])
    df_t = max(min(int(d["Instrument"].nunique()), int(d["Quarter"].nunique())) - 1, 10)
    crit = float(t_dist.ppf(0.975, df_t))
    return {
        "b": round(b0, 2),
        "se": round(s0, 2),
        "p": round(p0, 4),
        "ci95": [round(b0 - crit * s0, 2), round(b0 + crit * s0, 2)],
        "n_obs": int(len(d)),
    }


def _gfevd_window(Y: np.ndarray) -> np.ndarray:
    sd = np.where(Y.std(0) < 1e-8, 1.0, Y.std(0))
    Z = (Y - Y.mean(0)) / sd
    L, R = Z[:-1], Z[1:]
    N = Z.shape[1]
    P = np.zeros((N, N), dtype=np.float64)
    c = np.zeros(N, dtype=np.float64)
    for i in range(N):
        m = QuantileRegressor(quantile=0.05, alpha=0.012, solver="highs").fit(L, R[:, i])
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
        den += (B * A).sum(1)
        A = P @ A
    th = num / (den[:, None] * np.diag(S)[None])
    return 100.0 * th / th.sum(1, keepdims=True)


def _bilateral_covar_window(task: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Y, is_corp, is_bank = task
    N = Y.shape[1]
    n_corp = int(is_corp.sum())
    n_bank = int(is_bank.sum())
    corp_sum = Y[:, is_corp].sum(axis=1)
    bank_sum = Y[:, is_bank].sum(axis=1)

    cov_c = np.empty(N, dtype=np.float64)
    cov_b = np.empty(N, dtype=np.float64)
    b05_c = np.empty(N, dtype=np.float64)
    b50_c = np.empty(N, dtype=np.float64)
    b05_b = np.empty(N, dtype=np.float64)
    b50_b = np.empty(N, dtype=np.float64)

    for i in range(N):
        r_corp = (corp_sum - Y[:, i]) / max(n_corp - 1, 1) if is_corp[i] else corp_sum / n_corp
        r_bank = (bank_sum - Y[:, i]) / max(n_bank - 1, 1) if is_bank[i] else bank_sum / n_bank
        yi = Y[:, i]

        qc05 = QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(r_corp[:, None], yi)
        qc50 = QuantileRegressor(quantile=0.50, alpha=0.0, solver="highs").fit(r_corp[:, None], yi)
        qb05 = QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(r_bank[:, None], yi)
        qb50 = QuantileRegressor(quantile=0.50, alpha=0.0, solver="highs").fit(r_bank[:, None], yi)

        b05_c[i] = float(qc05.coef_[0])
        b50_c[i] = float(qc50.coef_[0])
        b05_b[i] = float(qb05.coef_[0])
        b50_b[i] = float(qb50.coef_[0])

        dq_c = float(np.quantile(r_corp, 0.05) - np.median(r_corp))
        dq_b = float(np.quantile(r_bank, 0.05) - np.median(r_bank))
        cov_c[i] = -b05_c[i] * dq_c
        cov_b[i] = -b05_b[i] * dq_b

    return cov_c, cov_b, b05_c, b50_c, b05_b, b50_b


def _market_covar_window(task: tuple) -> np.ndarray:
    Y, m = task
    N = Y.shape[1]
    out = np.empty(N, dtype=np.float64)
    for j in range(N):
        rj = Y[:, j]
        bq = float(QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(rj[:, None], m).coef_[0])
        out[j] = -bq * (float(np.quantile(rj, 0.05)) - float(np.median(rj)))
    return out


def _inflow_panel(M: np.ndarray, dates: pd.DatetimeIndex, names: np.ndarray, lab: np.ndarray, src: str) -> pd.DataFrame:
    M0 = M.copy()
    for m in M0:
        np.fill_diagonal(m, 0.0)
    x = pd.DataFrame(M0[:, :, lab == src].sum(axis=2), columns=names)
    x["Quarter"] = _qstr(dates)
    x = x.groupby("Quarter").mean().stack().rename("y").rename_axis(["Quarter", "Instrument"]).reset_index()
    x["R"] = x["Instrument"].map(dict(zip(names, lab)))
    x["Regime"] = np.where(x["Quarter"] < "2023Q2", "Pre", np.where(x["Quarter"] <= "2025Q1", "Tight", "Post"))
    return x[x["Quarter"] >= "2019Q1"].reset_index(drop=True)


def _metric_panel(arr: np.ndarray, dates: pd.DatetimeIndex, names: np.ndarray, lab: np.ndarray, col_name: str = "y") -> pd.DataFrame:
    df = pd.DataFrame(arr, columns=names)
    df["Quarter"] = _qstr(dates)
    df = df.groupby("Quarter").mean().stack().rename(col_name).rename_axis(["Quarter", "Instrument"]).reset_index()
    df["R"] = df["Instrument"].map(dict(zip(names, lab)))
    df["Regime"] = np.where(df["Quarter"] < "2023Q2", "Pre", np.where(df["Quarter"] <= "2025Q1", "Tight", "Post"))
    return df[df["Quarter"] >= "2019Q1"].reset_index(drop=True)


def _exact_perm_36(df: pd.DataFrame, rics: np.ndarray, lab: np.ndarray, ref_start: str, val_col: str = "y") -> dict:
    W = df.pivot(index="Instrument", columns="Quarter", values=val_col).loc[rics]
    v = (W.loc[:, "2023Q2":"2025Q1"].mean(axis=1) - W.loc[:, ref_start:"2023Q1"].mean(axis=1)).values
    T = float(v.sum())
    o = v[lab == "Brokers"]
    obs = float(o.mean() - (T - o.sum()) / 31.0)
    idx_tuples = list(combinations(range(len(rics)), 5))
    S = np.array([v[list(it)].sum() for it in idx_tuples], dtype=np.float64)
    u = S / 5.0 - (T - S) / 31.0
    p_perm = float(np.mean(np.abs(u) >= abs(obs) - 1e-9))
    loo = [(float(o.sum()) - float(w)) / 4.0 - (T - float(o.sum())) / 31.0 for w in o]
    return {
        "obs_diff": round(obs, 2),
        "p_perm": round(p_perm, 4),
        "n_combos": len(idx_tuples),
        "loo_min": round(min(loo), 2),
        "loo_max": round(max(loo), 2),
    }


def _battery_36(d_all: pd.DataFrame, d_noev: pd.DataFrame, rics: np.ndarray, lab: np.ndarray, val_col: str = "y") -> dict:
    ALL = ["Banks", "Corporates", "Leasing", "Tech"]
    out = {}
    for nm, d in [("all_days", d_all), ("no_event_days", d_noev)]:
        out[nm] = {}
        for ctrl_nm, ctrl in [("all_others", ALL), ("banks", ["Banks"]), ("corporates", ["Corporates"]), ("tech", ["Tech"])]:
            res = {
                "full": _did_bilateral(d, ctrl, "2023Q2", "2025Q1", "2025Q2", trend=False, val_col=val_col),
                "ref_2022Q1": _did_bilateral(d[d["Quarter"] >= "2022Q1"], ctrl, "2023Q2", "2025Q1", "2025Q2", trend=False, val_col=val_col),
                "own_trend": _did_bilateral(d, ctrl, "2023Q2", "2025Q1", "2025Q2", trend=True, val_col=val_col),
            }
            if nm == "all_days":
                res["placebos"] = {
                    f"{a}-{h}": _did_bilateral(d[d["Quarter"] <= h], ctrl, a, h, trend=False, val_col=val_col)
                    for a, h in [("2021Q2", "2023Q1"), ("2021Q1", "2022Q4"), ("2020Q4", "2022Q3")]
                }
            out[nm][ctrl_nm] = res
        out[nm]["perm_ref_2019Q1"] = _exact_perm_36(d, rics, lab, "2019Q1", val_col=val_col)
        out[nm]["perm_ref_2022Q1"] = _exact_perm_36(d, rics, lab, "2022Q1", val_col=val_col)
    return out


def run_strict_pub_lag_ml() -> dict:
    d = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    d = d[d["quantile"] == 0.05].sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    mac_df = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date").reindex(px.index).ffill().bfill()

    ret_try_log = 100.0 * np.log(px).diff().iloc[1:]
    ret_try_simp = 100.0 * px.pct_change(fill_method=None).iloc[1:]
    fx_log = 100.0 * np.log(mac_df["USDTRY"]).diff().reindex(ret_try_log.index).fillna(0.0)
    fx_simp = 100.0 * mac_df["USDTRY"].pct_change().reindex(ret_try_log.index).fillna(0.0)
    ret_usd_log = ret_try_log.sub(fx_log, axis=0)
    ret_usd_simp = 100.0 * ((1.0 + ret_try_simp / 100.0).div(1.0 + fx_simp / 100.0, axis=0) - 1.0)
    pq = _qstr(ret_usd_log.index)
    Q = sorted(d["Quarter"].unique())
    TQ = Q[12:]

    F0 = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1",
        "q_turnover_lag1", "q_realized_vol_lag1", "q_return_pct_lag1",
    ]
    MAC = ["cbrt_policy_rate", "usdtry_vol", "cpi_yoy", "usdtry_q_ret"]
    ACC = ["log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1", "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1"]

    lag_mac = d.groupby("Quarter")[MAC].first().shift(1).bfill().reset_index()
    d_mac_lag = d.drop(columns=MAC).merge(lag_mac, on="Quarter").sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    d_strict = d_mac_lag.copy()
    d_strict[ACC] = d_strict.groupby("Instrument")[ACC].shift(1).fillna(d_strict[ACC])

    feats_pool = F0 + MAC + ["is_bank", "is_fintech"]
    feats_ws = F0 + MAC
    seeds = [42] + list(range(1, 15))
    results = {}

    for spec_name, df_s in [
        ("baseline_contemp_macro", d),
        ("macro_lagged_1q", d_mac_lag),
        ("strict_pub_lag_macro1_acc2", d_strict),
    ]:
        # Within-sector demeaned frame
        ws = df_s.copy()
        ws["NET_ws"] = ws["NET"] - ws.groupby(["Quarter", "Group"])["NET"].transform("mean")
        for col in F0:
            ws[col] = ws[col] - ws.groupby(["Quarter", "Group"])[col].transform("mean")

        seed_log_sp, seed_simp_sp = [], []
        seed_r2_pool, seed_r2_ws = [], []
        ridge_pool_p, ridge_pool_y = [], []
        ridge_ws_p, ridge_ws_y = [], []

        ens_log = pd.Series(0.0, index=ret_usd_log.index[np.isin(pq, TQ)], dtype=float)
        ens_simp = pd.Series(0.0, index=ret_usd_log.index[np.isin(pq, TQ)], dtype=float)

        for idx_s, s in enumerate(seeds):
            yp_xgb, yt_xgb, yp_ws, yt_ws = [], [], [], []
            hl_log_chunks, hl_simp_chunks = [], []
            for t in TQ:
                tr, te = df_s[df_s["Quarter"] < t], df_s[df_s["Quarter"] == t]
                m_x = xgb.XGBRegressor(
                    n_estimators=180, max_depth=3, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
                    min_child_weight=5, random_state=s, n_jobs=4,
                ).fit(tr[feats_pool], tr["NET"].values)
                pred_t = m_x.predict(te[feats_pool])
                yp_xgb.extend(pred_t)
                yt_xgb.extend(te["NET"].values)

                # Within-sector XGBoost
                tr_w, te_w = ws[ws["Quarter"] < t], ws[ws["Quarter"] == t]
                m_w = xgb.XGBRegressor(
                    n_estimators=180, max_depth=3, learning_rate=0.04,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
                    min_child_weight=5, random_state=s, n_jobs=4,
                ).fit(tr_w[feats_ws], tr_w["NET_ws"].values)
                pred_w = m_w.predict(te_w[feats_ws])
                yp_ws.extend(pred_w)
                yt_ws.extend(te_w["NET_ws"].values)

                if idx_s == 0:
                    sc_p = StandardScaler().fit(tr[feats_pool])
                    m_rp = Ridge(alpha=10.0).fit(sc_p.transform(tr[feats_pool]), tr["NET"].values)
                    ridge_pool_p.extend(m_rp.predict(sc_p.transform(te[feats_pool])))
                    ridge_pool_y.extend(te["NET"].values)

                    sc_w = StandardScaler().fit(tr_w[feats_ws])
                    m_rw = Ridge(alpha=10.0).fit(sc_w.transform(tr_w[feats_ws]), tr_w["NET_ws"].values)
                    ridge_ws_p.extend(m_rw.predict(sc_w.transform(te_w[feats_ws])))
                    ridge_ws_y.extend(te_w["NET_ws"].values)

                med = np.median(pred_t)
                hi_r = te.loc[pred_t > med, "Instrument"].tolist()
                lo_r = te.loc[pred_t <= med, "Instrument"].tolist()
                mask_t = pq == t
                hl_log_chunks.append(ret_usd_log.loc[mask_t, hi_r].mean(axis=1) - ret_usd_log.loc[mask_t, lo_r].mean(axis=1))
                hl_simp_chunks.append(ret_usd_simp.loc[mask_t, hi_r].mean(axis=1) - ret_usd_simp.loc[mask_t, lo_r].mean(axis=1))

            hl_l = pd.concat(hl_log_chunks)
            hl_s = pd.concat(hl_simp_chunks)
            ens_log += hl_l / len(seeds)
            ens_simp += hl_s / len(seeds)
            seed_log_sp.append(float(hl_l.mean() * 252.0))
            seed_simp_sp.append(float(hl_s.mean() * 252.0))

            yp_a, yt_a = np.array(yp_xgb), np.array(yt_xgb)
            seed_r2_pool.append(float(1.0 - np.sum((yt_a - yp_a) ** 2) / np.sum((yt_a - yt_a.mean()) ** 2)))
            yw_a, ywt_a = np.array(yp_ws), np.array(yt_ws)
            seed_r2_ws.append(float(1.0 - np.sum((ywt_a - yw_a) ** 2) / np.sum((ywt_a - ywt_a.mean()) ** 2)))

        rp_p, rp_y = np.array(ridge_pool_p), np.array(ridge_pool_y)
        rw_p, rw_y = np.array(ridge_ws_p), np.array(ridge_ws_y)
        r2_ridge_pool = float(1.0 - np.sum((rp_y - rp_p) ** 2) / np.sum((rp_y - rp_y.mean()) ** 2))
        r2_ridge_ws = float(1.0 - np.sum((rw_y - rw_p) ** 2) / np.sum((rw_y - rw_y.mean()) ** 2))

        t_log = float(ens_log.mean() / ens_log.std(ddof=1) * np.sqrt(len(ens_log)))
        t_simp = float(ens_simp.mean() / ens_simp.std(ddof=1) * np.sqrt(len(ens_simp)))
        nw_log = sm.OLS(ens_log.values, np.ones(len(ens_log))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

        results[spec_name] = {
            "xgb_pooled_r2_mean": round(float(np.mean(seed_r2_pool)), 3),
            "xgb_ws_r2_mean": round(float(np.mean(seed_r2_ws)), 3),
            "ridge_pooled_r2": round(r2_ridge_pool, 3),
            "ridge_ws_r2": round(r2_ridge_ws, 3),
            "ens_usd_log_spread_pct": round(float(ens_log.mean() * 252.0), 2),
            "ens_usd_log_t_iid": round(t_log, 2),
            "ens_usd_log_t_hac": round(float(nw_log.tvalues[0]), 2),
            "ens_usd_simp_spread_pct": round(float(ens_simp.mean() * 252.0), 2),
            "ens_usd_simp_t_iid": round(t_simp, 2),
            "seed_log_spread_min": round(min(seed_log_sp), 2),
            "seed_log_spread_max": round(max(seed_log_sp), 2),
        }
    return results


def main() -> None:
    print("Stage 9C: Option B Core Empirics & Verification...")
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics = np.array(uni["Instrument"].tolist())
    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    lab = np.array([SUBGROUP_MAP[r] if r in SUBGROUP_MAP else {"Bank": "Banks", "Corporate": "Corporates"}[grp_map[r]] for r in rics])
    is_corp = lab == "Corporates"
    is_bank = lab == "Banks"

    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[list(rics)]
    ret = 100.0 * np.log(px).diff().dropna()
    abs_max = ret.abs().max(axis=1)
    last_gt_106 = abs_max[abs_max > 10.6].index[-1]
    max_after_limit = float(abs_max[abs_max.index > last_gt_106].max())

    ev_mask = ((ret.index >= "2023-02-06") & (ret.index <= "2023-02-28")) | ((ret.index >= "2023-05-12") & (ret.index <= "2023-05-31"))
    rex = ret[~ev_mask]
    n_ev = int(ev_mask.sum())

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
    l45 = np.array([
        dict(zip(rics, lab)).get(r, "New_Brokers" if r in NEW_BROKERS else "Tech_FinTech_IPOs")
        for r in n45
    ])
    is_corp45 = l45 == "Corporates"
    is_bank45 = l45 == "Banks"

    # Global market series for Delta-CoVaR_{i | XU100} full-tightening trend check
    mac = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date")
    xu_ret = 100.0 * np.log(mac["XU100"].reindex(px.index).ffill().bfill()).diff().reindex(ret.index)

    n_workers = max(1, min((os.cpu_count() or 4) - 2, 12))
    print(f"Running rolling 405 core QVAR, CoVaR, and 45-firm systems across {n_workers} workers...")
    with ProcessPoolExecutor(n_workers) as ex:
        M36 = np.array(list(ex.map(_gfevd_window, [ret.values[i - 219 : i + 1] for i in idx36], chunksize=4)))
        X36 = M36.copy()
        M36_noev = np.array(list(ex.map(_gfevd_window, [rex.loc[: dts36[k]].values[-220:] for k in hit_idx], chunksize=2)))
        for p_k, k in enumerate(hit_idx):
            X36[k] = M36_noev[p_k]

        M45 = np.array(list(ex.map(_gfevd_window, [ret45.values[i - 159 : i + 1] for i in idx45], chunksize=4)))

        cov36_all = list(ex.map(_bilateral_covar_window, [(ret.values[i - 219 : i + 1], is_corp, is_bank) for i in idx36], chunksize=4))
        cov36_noev_hit = list(ex.map(_bilateral_covar_window, [(rex.loc[: dts36[k]].values[-220:], is_corp, is_bank) for k in hit_idx], chunksize=2))

        cov45_all = list(ex.map(_bilateral_covar_window, [(ret45.values[i - 159 : i + 1], is_corp45, is_bank45) for i in idx45], chunksize=4))
        mkt_cov36 = np.array(list(ex.map(_market_covar_window, [(ret.values[i - 219 : i + 1], xu_ret.values[i - 219 : i + 1]) for i in idx36], chunksize=4)))

    # 1. Verify exact NET match vs saved Stage 1
    Mz = M36.copy()
    for m in Mz:
        np.fill_diagonal(m, 0.0)
    net_df = pd.DataFrame(Mz.sum(axis=1) - Mz.sum(axis=2), columns=rics)
    net_df["Quarter"] = _qstr(dts36)
    net_q = net_df.groupby("Quarter").mean().stack()
    saved = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    saved = saved[saved["quantile"] == 0.05].set_index(["Quarter", "Instrument"])["NET"]
    max_net_diff = float((net_q - saved.reindex(net_q.index)).abs().max())
    print(f"Verified 405-window max |NET - Stage1 NET| = {max_net_diff:.6f}")

    # Build bilateral inflow panels
    c36 = _inflow_panel(M36, dts36, rics, lab, "Corporates")
    c36_noev = _inflow_panel(X36, dts36, rics, lab, "Corporates")
    b36 = _inflow_panel(M36, dts36, rics, lab, "Banks")

    # Save quarterly bilateral time series for Figure 3 & inspection
    ts_bilat = c36.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("from_corp_")
    ts_bank = b36.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("from_bank_")
    pd.concat([ts_bilat, ts_bank], axis=1).reset_index().to_csv(OUT_DIR / "bilateral_broker_timeseries.csv", index=False)

    # Trend and descriptive summary for Section 5.1
    def _trend_stats(df_in: pd.DataFrame) -> dict:
        s = df_in[df_in["R"] == "Brokers"].groupby("Quarter")["y"].mean()
        k_pre = int((s.index <= "2023Q1").sum())
        x = np.arange(len(s))
        coef = np.polyfit(x[:k_pre], s.values[:k_pre], 1)
        dev = s - np.polyval(coef, x)
        return {
            "pre_slope_per_qtr": round(float(coef[0]), 2),
            "tightening_dev_from_trend": round(float(dev.loc["2023Q2":"2025Q1"].mean()), 2),
            "max_abs_4q_dev_pre": round(float(dev.iloc[:k_pre].rolling(4).mean().abs().max()), 2),
        }

    s_brk = c36[c36["R"] == "Brokers"].groupby("Quarter")["y"].mean()
    annual_corp_to_brk = s_brk.groupby(s_brk.index.str[:4]).mean().round(2).to_dict()
    indiv_piv = c36[c36["R"] == "Brokers"].pivot_table(index="Instrument", columns="Regime", values="y")[["Pre", "Tight", "Post"]]
    indiv_diff = indiv_piv["Tight"] - indiv_piv["Pre"]
    indiv_dict = {
        idx_i: {"Pre": round(float(row["Pre"]), 2), "Tight": round(float(row["Tight"]), 2), "Post": round(float(row["Post"]), 2), "Change": round(float(row["Tight"] - row["Pre"]), 2)}
        for idx_i, row in indiv_piv.iterrows()
    }

    bilat_block = {
        "max_net_diff_vs_stage1": round(max_net_diff, 6),
        "n_windows": len(idx36),
        "n_event_days": n_ev,
        "from_corp_by_group_regime": c36.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(2).to_dict(),
        "from_bank_by_group_regime": b36.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(2).to_dict(),
        "per_sender_broker_inflow": {
            "corp_15": {k: round(float(v / 15.0), 2) for k, v in c36[c36["R"] == "Brokers"].groupby("Regime")["y"].mean().items()},
            "bank_9": {k: round(float(v / 9.0), 2) for k, v in b36[b36["R"] == "Brokers"].groupby("Regime")["y"].mean().items()},
        },
        "annual_corp_to_brokers": annual_corp_to_brk,
        "q2023q1_corp_to_brokers": round(float(s_brk["2023Q1"]), 2),
        "individual_5_brokers": indiv_dict,
        "individual_mean_change": round(float(indiv_diff.mean()), 2),
        "individual_paired_p": round(float(ttest_1samp(indiv_diff.values, 0.0).pvalue), 4),
        "trend_all_days": _trend_stats(c36),
        "trend_no_event_days": _trend_stats(c36_noev),
        "did_and_perm": _battery_36(c36, c36_noev, rics, lab, val_col="y"),
    }

    # 2. Expanded 45-firm bilateral check (separating 7 Brokerages vs 7 Software/FinTech IPOs)
    c45 = _inflow_panel(M45, dts45, n45, l45, "Corporates")
    W36 = c36.pivot(index="Instrument", columns="Quarter", values="y").loc[rics]
    W45 = c45.pivot(index="Instrument", columns="Quarter", values="y").loc[n45]
    rng = np.random.default_rng(1)

    def _perm45(W_mat: pd.DataFrame, labs_arr: np.ndarray, target_labels: list[str]) -> dict:
        v = (W_mat.loc[:, "2023Q2":"2025Q1"].mean(axis=1) - W_mat.loc[:, "2022Q3":"2023Q1"].mean(axis=1)).values
        mask = np.isin(labs_arr, target_labels)
        m = int(mask.sum())
        obs = float(v[mask].mean() - v[~mask].mean())
        S = np.array([v[rng.permutation(len(v))[:m]].sum() for _ in range(100000)], dtype=np.float64)
        u = S / m - (v.sum() - S) / (len(v) - m)
        return {
            "n_treat": m,
            "raw_change": round(float(v[mask].mean()), 2),
            "rel_other_diff": round(obs, 2),
            "perm_p_100k": round(float(np.mean(np.abs(u) >= abs(obs) - 1e-9)), 4),
        }

    c45_regimes = {}
    for nm_grp, t_labs in [
        ("Core_5_Brokers", ["Brokers"]),
        ("New_2_Brokers_OYYAT_UNLU", ["New_Brokers"]),
        ("All_7_Brokerages", ["Brokers", "New_Brokers"]),
        ("Software_FinTech_7_IPOs", ["Tech_FinTech_IPOs"]),
        ("All_9_IPO_Entrants", ["New_Brokers", "Tech_FinTech_IPOs"]),
    ]:
        sub_g = c45[c45["R"].isin(t_labs)]
        reg_m = sub_g.groupby("Regime")["y"].mean().round(2).to_dict()
        # Did against all other firms in 45-firm panel
        other_labs = sorted(set(l45) - set(t_labs))
        did_45 = _did_bilateral(c45, other_labs, "2023Q2", "2025Q1", "2025Q2", trend=False, treat=t_labs, val_col="y")
        c45_regimes[nm_grp] = {
            "regime_means": reg_m,
            "did_vs_others": did_45,
            **_perm45(W45, l45, t_labs),
        }
    exp45_block = {
        "n_windows": len(idx45),
        "core_36_same_window_brokers": _perm45(W36, lab, ["Brokers"]),
        "groups_45_panel": c45_regimes,
    }

    # 3. Tail-specific bilateral Delta-CoVaR_{i | Corp} & Delta-CoVaR_{i | Bank}
    cov_c = np.array([x[0] for x in cov36_all])
    cov_b = np.array([x[1] for x in cov36_all])
    b05_c = np.array([x[2] for x in cov36_all])
    b50_c = np.array([x[3] for x in cov36_all])
    b05_b = np.array([x[4] for x in cov36_all])
    b50_b = np.array([x[5] for x in cov36_all])

    cov_c_noev = cov_c.copy()
    b05_c_noev = b05_c.copy()
    for p_k, k in enumerate(hit_idx):
        cov_c_noev[k] = cov36_noev_hit[p_k][0]
        b05_c_noev[k] = cov36_noev_hit[p_k][2]

    df_cov_c = _metric_panel(cov_c, dts36, rics, lab)
    df_cov_c_noev = _metric_panel(cov_c_noev, dts36, rics, lab)
    df_cov_b = _metric_panel(cov_b, dts36, rics, lab)
    df_b05_c = _metric_panel(b05_c, dts36, rics, lab)
    df_b05_c_noev = _metric_panel(b05_c_noev, dts36, rics, lab)
    df_b50_c = _metric_panel(b50_c, dts36, rics, lab)
    df_asym_c = _metric_panel(b05_c - b50_c, dts36, rics, lab)
    df_b05_b = _metric_panel(b05_b, dts36, rics, lab)
    df_b50_b = _metric_panel(b50_b, dts36, rics, lab)

    # Save quarterly CoVaR timeseries for Figure 3 Panel B
    cov_save = pd.concat(
        [
            df_cov_c.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("covar_corp_"),
            df_cov_b.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("covar_bank_"),
            df_b05_c.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("beta05_corp_"),
            df_b50_c.groupby(["Quarter", "R"])["y"].mean().unstack("R").add_prefix("beta50_corp_"),
        ],
        axis=1,
    ).reset_index()
    cov_save.to_csv(OUT_DIR / "broker_covar_timeseries.csv", index=False)

    # 45-firm CoVaR check
    cov45_c = np.array([x[0] for x in cov45_all])
    df_cov45 = _metric_panel(cov45_c, dts45, n45, l45)
    cov45_summary = {}
    for nm_grp, t_labs in [
        ("Core_5_Brokers", ["Brokers"]),
        ("New_2_Brokers_OYYAT_UNLU", ["New_Brokers"]),
        ("All_7_Brokerages", ["Brokers", "New_Brokers"]),
        ("Software_FinTech_7_IPOs", ["Tech_FinTech_IPOs"]),
    ]:
        other_labs = sorted(set(l45) - set(t_labs))
        cov45_summary[nm_grp] = {
            "regime_means": df_cov45[df_cov45["R"].isin(t_labs)].groupby("Regime")["y"].mean().round(3).to_dict(),
            "did_vs_others": _did_bilateral(df_cov45, other_labs, "2023Q2", "2025Q1", "2025Q2", trend=False, treat=t_labs, val_col="y"),
        }

    # Verify full-tightening Delta-CoVaR_{i | XU100} corporate-minus-bank deviation vs pre-trend (-0.028)
    df_mkt_cov = pd.DataFrame(mkt_cov36, columns=rics)
    df_mkt_cov["Quarter"] = _qstr(dts36)
    df_mkt_cov["Group"] = None
    mc_q = df_mkt_cov.drop(columns=["Group"]).groupby("Quarter").mean().stack().rename("dcovar").rename_axis(["Quarter", "Instrument"]).reset_index()
    mc_q["Group"] = mc_q["Instrument"].map(grp_map)
    mc_q = mc_q[mc_q["Quarter"] >= "2019Q1"]
    mc_gap = mc_q.groupby(["Quarter", "Group"])["dcovar"].mean().unstack()
    mc_cb = mc_gap["Corporate"] - mc_gap["Bank"]
    n_pre_mc = int((mc_cb.index <= "2023Q1").sum())
    x_mc = np.arange(len(mc_cb))
    b_mc = np.polyfit(x_mc[:n_pre_mc], mc_cb.values[:n_pre_mc], 1)
    dev_mc = mc_cb - np.polyval(b_mc, x_mc)

    covar_block = {
        "covar_corp_means": df_cov_c.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "covar_bank_means": df_cov_b.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "beta05_corp_means": df_b05_c.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "beta50_corp_means": df_b50_c.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "beta_asym_corp_means": df_asym_c.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "beta05_bank_means": df_b05_b.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "beta50_bank_means": df_b50_b.pivot_table(index="R", columns="Regime", values="y")[["Pre", "Tight", "Post"]].round(3).to_dict(),
        "covar_corp_battery": _battery_36(df_cov_c, df_cov_c_noev, rics, lab),
        "beta05_corp_battery": _battery_36(df_b05_c, df_b05_c_noev, rics, lab),
        "asym_corp_did_all_others": _did_bilateral(df_asym_c, ["Banks", "Corporates", "Leasing", "Tech"], "2023Q2", "2025Q1", "2025Q2", trend=False),
        "covar_45_panel": cov45_summary,
        "xu100_dcovar_tight_full_dev_vs_trend": round(float(dev_mc.loc["2023Q2":"2025Q1"].mean()), 3),
        "xu100_dcovar_23q3_24q2_dev_vs_trend": round(float(dev_mc.loc["2023Q3":"2024Q2"].mean()), 3),
        "last_day_abs_ret_gt_10_6": str(last_gt_106.date()),
        "max_abs_ret_after_limit_pct": round(max_after_limit, 2),
    }

    # 4. Strict Publication-Lag ML & 15-Seed Portfolio Check
    print("Running strict publication-lag ML & 15-seed portfolio checks...")
    pub_lag_block = run_strict_pub_lag_ml()

    audit_path = OUT_DIR / "referee_audit_results.json"
    j = json.loads(audit_path.read_text(encoding="utf-8"))
    j["round3_option_b"] = {
        "bilateral_405w": bilat_block,
        "expanded_45f": exp45_block,
        "bilateral_covar": covar_block,
        "strict_publication_lag_ml": pub_lag_block,
    }
    audit_path.write_text(json.dumps(j, indent=2), encoding="utf-8")
    print(f"Saved Round 3 Option B results to {audit_path}")


if __name__ == "__main__":
    main()
