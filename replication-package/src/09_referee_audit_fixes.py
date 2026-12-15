"""
Stage 9: Reproducible Verification & Audit Script Addressing External Referee Checks.

Computes and archives every supplemental check referenced in the revised manuscript
to guarantee 100% numerical traceability in outputs/referee_audit_results.json:
  1. evds_survey_lp: Spliced EVDS3 survey-surprise HAC LPs (2018-2026) + pre-June-2025
     consistent-definition (TP.PKAUO.S04.A.U only) check.
  2. placebo_and_pretrend: Pre-tightening placebo TWFE regimes, restricted 2022Q1-2023Q1
     baseline, linear pre-trend extrapolations, 2020Q3-2021Q1 episode, and demeaned TO sum.
  3. table2_aligned_and_firms: Exact 2019Q1-2023Q1 Table 2 averages, tightening firm means,
     weeks with TCI > 85%, 2022-2024 TCI comparison, and BIST 10% lower price-limit share.
  4. h2_paired_and_volume: Paired firm tests for the 2018-2021 IPO cohort and core brokerages,
     plus trading-value/turnover panel FE regressions.
  5. ml_heldout_and_naive: Seen-firm vs. 6-fold held-out-firm CV (4 random splits), last-4-quarter
     firm mean benchmark, and firm-dummy R^2 shares.
  6. portfolio_seeds_and_hedged_es: 15-seed USD portfolio robustness (log & simple returns),
     market betas, market-hedged 5% ES, and within-sector tail-to-volatility ratios.
  7. qvar_covariance_and_event_days: Every-10th-day QVAR(1) at q = 0.05 across centred,
     sample-correlation (Phi = 0), and uncentred second-moment covariances, plus excluding
     the 25 Feb 2023 earthquake and May 2023 election trading days.
  8. aefes_reclassification: Within-corporate 11 vs. 4 split moving AEFES to cyclical group.

Outputs:
    outputs/referee_audit_results.json
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import t as t_dist, ttest_rel, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


def _did_twfe(df: pd.DataFrame, dep: str, lo: str, hi: str, post_start: str | None = None) -> dict:
    d = df.sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    tight = ((d["Quarter"] >= lo) & (d["Quarter"] <= hi)).astype(float)
    regs = {
        "corp_x_tight": (d["Group"] == "Corporate").astype(float) * tight,
        "fintech_x_tight": (d["Group"] == "FinTech_Brokerage").astype(float) * tight,
    }
    if post_start is not None:
        post = (d["Quarter"] >= post_start).astype(float)
        regs["corp_x_post"] = (d["Group"] == "Corporate").astype(float) * post
        regs["fintech_x_post"] = (d["Group"] == "FinTech_Brokerage").astype(float) * post
    firm_fe = pd.get_dummies(d["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(d["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=d.index, name="const"), pd.DataFrame(regs, index=d.index), firm_fe, qtr_fe], axis=1)
    m = _twoway_cluster(d[dep].values, X, d["Instrument"], d["Quarter"])
    return {
        "corp_b": m["params"]["corp_x_tight"],
        "corp_se": m["se"]["corp_x_tight"],
        "corp_p": m["pval"]["corp_x_tight"],
        "fintech_b": m["params"]["fintech_x_tight"],
        "fintech_se": m["se"]["fintech_x_tight"],
        "fintech_p": m["pval"]["fintech_x_tight"],
        "r2": m["r2"],
        "n_obs": m["n_obs"],
    }


def block1_evds_survey_lp(q05: pd.DataFrame) -> dict:
    ev = pd.read_csv(DATA_DIR / "cbrt_evds_survey_expectations.csv")
    # Quarterly sum of monthly surprises
    sq_spliced = ev.groupby("Quarter", as_index=False)["Survey_Surprise_pp"].sum().rename(columns={"Survey_Surprise_pp": "surp_spliced"})
    ev_pre = ev.dropna(subset=["EVDS_Exp_Repo_CurrMonth"]).copy()
    ev_pre["surp_pre"] = ev_pre["Actual_Repo_EOM"] - ev_pre["EVDS_Exp_Repo_CurrMonth"]
    sq_pre = ev_pre.groupby("Quarter", as_index=False)["surp_pre"].sum()

    mq = q05.groupby("Quarter", as_index=False)[["cpi_yoy", "usdtry_vol"]].mean()
    mq = mq.merge(sq_spliced, on="Quarter", how="left").merge(sq_pre, on="Quarter", how="left")
    sec = q05.groupby(["Group", "Quarter"], as_index=False)[["NET", "TO"]].mean().merge(mq, on="Quarter", how="left")

    def run_lp(col_shock: str, max_q: str | None = None) -> list[dict]:
        rows = []
        for dep in ["TO", "NET"]:
            for grp in ["Bank", "Corporate"]:
                sg = sec[sec["Group"] == grp].sort_values("Quarter").reset_index(drop=True)
                if max_q is not None:
                    sg = sg[sg["Quarter"] <= max_q].reset_index(drop=True)
                for h in range(5):
                    sg["y_lp"] = sg[dep].shift(-h) - sg[dep].shift(1)
                    sg["lag1"] = sg[dep].shift(1)
                    reg = sg.dropna(subset=["y_lp", col_shock, "lag1", "cpi_yoy", "usdtry_vol"])
                    X = sm.add_constant(reg[[col_shock, "lag1", "cpi_yoy", "usdtry_vol"]])
                    fit = sm.OLS(reg["y_lp"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(h + 1, 2)})
                    rows.append({
                        "dep": dep, "Group": grp, "h": h, "n_q": int(fit.nobs),
                        "b": round(float(fit.params[col_shock]), 3),
                        "se": round(float(fit.bse[col_shock]), 3),
                        "p": round(float(fit.pvalues[col_shock]), 4),
                    })
        return rows

    key_months = ev[ev["YearMonth"].isin(["2023-06", "2023-07", "2023-08", "2024-03", "2025-04", "2025-08", "2025-11"])][
        ["YearMonth", "EVDS_Exp_Repo_CurrMonth", "EVDS_Exp_Repo_FirstMtg", "Actual_Repo_EOM", "Survey_Surprise_pp"]
    ].round(2).to_dict(orient="records")

    return {
        "spliced_2018_2026": run_lp("surp_spliced"),
        "pre_june2025_curr_month_only": run_lp("surp_pre", max_q="2025Q1"),
        "notable_monthly_surprises": key_months,
    }


def block2_placebo_and_pretrend(q05: pd.DataFrame) -> dict:
    pre = q05[q05["Quarter"] <= "2023Q1"].copy()
    placebos = {}
    for lo, hi in [("2021Q2", "2023Q1"), ("2021Q1", "2022Q4"), ("2020Q4", "2022Q3")]:
        sub = pre[pre["Quarter"] <= hi]
        placebos[f"{lo}_{hi}"] = {
            "NET": _did_twfe(sub, "NET", lo, hi),
            "TO": _did_twfe(sub, "TO", lo, hi),
        }

    restricted = {
        "NET": _did_twfe(q05[q05["Quarter"] >= "2022Q1"], "NET", "2023Q2", "2025Q1", "2025Q2"),
        "TO": _did_twfe(q05[q05["Quarter"] >= "2022Q1"], "TO", "2023Q2", "2025Q1", "2025Q2"),
    }

    extrap = {}
    gap_net_q = {}
    for dep in ["NET", "TO"]:
        g = q05.groupby(["Quarter", "Group"])[dep].mean().unstack()
        gap = g["Corporate"] - g["Bank"]
        n_pre = int((gap.index <= "2023Q1").sum())
        slope, intercept = np.polyfit(np.arange(n_pre), gap.values[:n_pre], 1)
        dev = gap.values - np.polyval([slope, intercept], np.arange(len(gap)))
        mask_t = (gap.index >= "2023Q2") & (gap.index <= "2025Q1")
        extrap[dep] = {
            "pre_trend_slope_per_q": round(float(slope), 2),
            "tightening_minus_extrapolated_pretrend": round(float(dev[mask_t].mean()), 2),
        }
        if dep == "NET":
            gap_net_q = {k: round(float(v), 1) for k, v in gap.items()}

    to_wide = q05.pivot(index="Instrument", columns="Quarter", values="TO").dropna(axis=1)
    max_q_demeaned_to_sum = float((to_wide - to_wide.mean(axis=0)).sum(axis=0).abs().max())

    return {
        "baseline_twfe": {"NET": _did_twfe(q05, "NET", "2023Q2", "2025Q1", "2025Q2"), "TO": _did_twfe(q05, "TO", "2023Q2", "2025Q1", "2025Q2")},
        "pre_tightening_placebos": placebos,
        "restricted_2022Q1_2023Q1_baseline": restricted,
        "linear_pretrend_extrapolation": extrap,
        "corp_minus_bank_net_by_quarter": gap_net_q,
        "max_abs_sum_quarter_demeaned_TO": max_q_demeaned_to_sum,
    }


def block3_table2_and_micro_checks() -> dict:
    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    f05 = fq[fq["quantile"] == 0.05].copy()
    f50 = fq[fq["quantile"] == 0.50].copy()

    def regime_map(q: str) -> str:
        if q < "2023Q2":
            return "1_Pre"
        if q <= "2025Q1":
            return "2_Tight"
        return "3_Post"

    f05["R"] = f05["Quarter"].map(regime_map)
    f50["R"] = f50["Quarter"].map(regime_map)

    pre_inc_2018q4 = f05[f05["Quarter"] < "2023Q2"].groupby("Group")[["TO", "FROM", "NET"]].mean().round(2).to_dict(orient="index")
    pre_2019q1_2023q1 = f05[(f05["Quarter"] >= "2019Q1") & (f05["Quarter"] < "2023Q2")].groupby("Group")[["TO", "FROM", "NET"]].mean().round(2).to_dict(orient="index")
    pre_2019q1_med = f50[(f50["Quarter"] >= "2019Q1") & (f50["Quarter"] < "2023Q2")].groupby("Group")[["NET"]].mean().round(2).to_dict(orient="index")
    corp_share_inc = round(100.0 * float((f05[(f05["Quarter"] < "2023Q2") & (f05["Group"] == "Corporate")]["NET"] > 0).mean()), 1)
    corp_share_2019 = round(100.0 * float((f05[(f05["Quarter"] >= "2019Q1") & (f05["Quarter"] < "2023Q2") & (f05["Group"] == "Corporate")]["NET"] > 0).mean()), 1)

    focus_firms = ["THYAO.IS", "SISE.IS", "TTKOM.IS", "PGSUS.IS", "TSKB.IS", "HALKB.IS", "ISMEN.IS"]
    firm_regimes = f05[f05["Instrument"].isin(focus_firms)].pivot_table(index="Instrument", columns="R", values="NET").round(2).to_dict(orient="index")
    ismen_q = f05[f05["Instrument"] == "ISMEN.IS"].set_index("Quarter")["NET"].round(1).to_dict()

    tci = pd.read_csv(OUT_DIR / "qvar_tci_timeseries.csv")
    T = tci.pivot_table(index="Date", columns="quantile", values="TCI")
    T.index = pd.to_datetime(T.index)
    weeks_above_85 = [str(d.date()) for d in T.index[T[0.05] > 85.0]]
    sub_22_24 = T.loc["2022":"2024"]

    # Price limit censoring since April 2020
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[uni["Instrument"].tolist()]
    ret = 100.0 * np.log(px).diff().dropna()
    lim = ret.loc["2020-04-01":]
    limit_shares = ((lim <= -10.3).sum() / (0.05 * len(lim))).groupby(pd.Series(grp_map)).mean().mul(100.0).round(1).to_dict()

    return {
        "pre_including_2018Q4": pre_inc_2018q4,
        "pre_2019Q1_2023Q1_q05": pre_2019q1_2023q1,
        "pre_2019Q1_2023Q1_q50": pre_2019q1_med,
        "corp_pos_share_inc2018Q4": corp_share_inc,
        "corp_pos_share_2019Q1": corp_share_2019,
        "firm_regime_net": firm_regimes,
        "ismen_quarterly_net": ismen_q,
        "weeks_tci_q05_above_85": {"count": len(weeks_above_85), "dates": weeks_above_85},
        "tci_05_gt_50_share": {
            "full_sample": round(float((T[0.05] > T[0.50]).mean()), 2),
            "years_2022_2024": round(float((sub_22_24[0.05] > sub_22_24[0.50]).mean()), 2),
            "means_2022_2024": {"q05": round(float(sub_22_24[0.05].mean()), 2), "q50": round(float(sub_22_24[0.50].mean()), 2)},
        },
        "lower_price_limit_worst5pct_share_pct": limit_shares,
        "max_abs_daily_log_ret_post_apr2020": round(float(lim.abs().max().max()), 2),
    }


def block4_h2_paired_and_volume() -> dict:
    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    f05 = fq[fq["quantile"] == 0.05].copy()
    f05["R"] = np.where(f05["Quarter"] < "2023Q2", "1pre", np.where(f05["Quarter"] <= "2025Q1", "2tight", "3post"))

    e = pd.read_csv(OUT_DIR / "qvar_expanded45_firm_quarter.csv")
    e = e[(e["quantile"] == 0.05) & (e["Group"] == "FinTech_Pure2021")].copy()
    e["P"] = np.where(e["Quarter"] <= "2023Q1", "pre", np.where(e["Quarter"].str[:4] == "2025", "y25", np.where(e["Quarter"].str[:4] == "2026", "y26", "other")))
    ew = e.pivot_table(index="Instrument", columns="P", values="NET")

    cohort_paired = {}
    for a, b in [("y25", "pre"), ("y26", "y25")]:
        t_res = ttest_rel(ew[a], ew[b])
        w_res = wilcoxon(ew[a], ew[b])
        cohort_paired[f"{a}_vs_{b}"] = {
            "diff": round(float((ew[a] - ew[b]).mean()), 2),
            "paired_t_p": round(float(t_res.pvalue), 4),
            "wilcoxon_p": round(float(w_res.pvalue), 4),
            "n_firms": int(len(ew)),
        }

    brok = ["ISMEN.IS", "GEDIK.IS", "INFO.IS", "GLBMD.IS", "INVEO.IS"]
    brok_paired = {}
    for dep in ["TO", "NET"]:
        bw = f05[f05["Instrument"].isin(brok)].pivot_table(index="Instrument", columns="R", values=dep)
        t_res = ttest_rel(bw["2tight"], bw["1pre"])
        brok_paired[dep] = {
            "by_firm": bw.round(2).to_dict(orient="index"),
            "paired_tight_vs_pre_p": round(float(t_res.pvalue), 4),
        }

    # Trading volume check
    v9 = pd.read_csv(DATA_DIR / "bist_fintech_2021_prices.csv", parse_dates=["Date"])
    v36 = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    for v in (v9, v36):
        v["tv"] = v["PriceClose"] * v["Volume"]
        v["Quarter"] = v["Date"].dt.to_period("Q").astype(str)
        v["Y"] = v["Date"].dt.year
    by9 = v9.pivot_table(index="Instrument", columns="Y", values="tv")
    cohort_tv_m = (by9.mean() / 1e6).round(1).to_dict()
    core_tv_b = (v36.groupby(["Y", "Date"])["tv"].sum().groupby("Y").mean() / 1e9).round(1).to_dict()

    cpi = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    cpi["Quarter"] = cpi["Date"].dt.to_period("Q").astype(str)
    infl = cpi.groupby("Quarter")["CPI_YoY"].mean()
    P_idx = {}
    for z in sorted(infl.index):
        prev = f"{int(z[:4]) - 1}{z[4:]}"
        P_idx[z] = P_idx[prev] * (1.0 + infl[z] / 100.0) if prev in P_idx else 1.0
    c9 = v9.groupby(["Instrument", "Quarter"])["tv"].mean().reset_index()
    c9["x"] = np.log(c9["tv"] / c9["Quarter"].map(P_idx))

    v36["tor"] = v36["tv"] / v36["CompanyMarketCap"].replace(0, np.nan)
    c5 = np.log(v36.groupby(["Instrument", "Quarter"])["tor"].mean()).rename("x").reset_index()

    def vol_reg(d: pd.DataFrame, dep: str, qfe: bool) -> dict:
        d = d.dropna(subset=[dep, "x"]).reset_index(drop=True)
        z = d["x"] / (d["x"] - d.groupby("Instrument")["x"].transform("mean")).std()
        cols = [z.rename("z"), pd.get_dummies(d["Instrument"], dtype=float)]
        if qfe:
            cols.append(pd.get_dummies(d["Quarter"], drop_first=True, dtype=float))
        X = pd.concat(cols, axis=1)
        grp = pd.factorize(d["Instrument" if qfe else "Quarter"])[0]
        fit = sm.OLS(d[dep].values, X).fit(cov_type="cluster", cov_kwds={"groups": grp})
        return {"b": round(float(fit.params["z"]), 2), "p": round(float(fit.pvalues["z"]), 4), "n": int(len(d))}

    vol_regs = {
        "cohort_log_real_tv_NET_firmFE": vol_reg(e.merge(c9, on=["Instrument", "Quarter"]), "NET", False),
        "cohort_log_real_tv_NET_twowayFE": vol_reg(e.merge(c9, on=["Instrument", "Quarter"]), "NET", True),
        "cohort_log_real_tv_TO_firmFE": vol_reg(e.merge(c9, on=["Instrument", "Quarter"]), "TO", False),
        "cohort_log_real_tv_TO_twowayFE": vol_reg(e.merge(c9, on=["Instrument", "Quarter"]), "TO", True),
        "brok5_log_turnover_NET_firmFE": vol_reg(f05[f05["Instrument"].isin(brok)].merge(c5, on=["Instrument", "Quarter"]), "NET", False),
        "brok5_log_turnover_NET_twowayFE": vol_reg(f05[f05["Instrument"].isin(brok)].merge(c5, on=["Instrument", "Quarter"]), "NET", True),
        "brok5_log_turnover_TO_firmFE": vol_reg(f05[f05["Instrument"].isin(brok)].merge(c5, on=["Instrument", "Quarter"]), "TO", False),
        "brok5_log_turnover_TO_twowayFE": vol_reg(f05[f05["Instrument"].isin(brok)].merge(c5, on=["Instrument", "Quarter"]), "TO", True),
    }
    return {
        "cohort_paired_tests": cohort_paired,
        "brokerages5_paired_tests": brok_paired,
        "cohort_mean_daily_trading_val_TRY_m": cohort_tv_m,
        "cohort_firms_lower_2025_than_2024": int((by9[2025] < by9[2024]).sum()),
        "cohort_firms_higher_2026_than_2025": int((by9[2026] > by9[2025]).sum()),
        "core36_total_daily_trading_val_TRY_bn": core_tv_b,
        "volume_regressions": vol_regs,
    }


def block5_ml_heldout_and_naive(q05: pd.DataFrame) -> dict:
    fw = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1",
    ]
    mc = ["cbrt_policy_rate", "usdtry_vol", "cpi_yoy", "usdtry_q_ret"]
    q = q05.copy()
    Q = sorted(q["Quarter"].unique())
    TQ = Q[12:]
    q["NETw"] = q["NET"] - q.groupby(["Group", "Quarter"])["NET"].transform("mean")
    for c in fw:
        q[c + "_w"] = q[c] - q.groupby(["Group", "Quarter"])[c].transform("mean")

    spec = {
        "pooled": ("NET", fw + mc + ["is_bank", "is_fintech"]),
        "within_sector": ("NETw", [c + "_w" for c in fw] + mc),
    }
    mk_xgb = lambda: xgb.XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, min_child_weight=5, random_state=42, n_jobs=4)
    mk_rdg = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))

    def eval_oos(y: str, cols: list[str], mdl_fn, folds=None) -> float:
        preds = pd.Series(index=q.index, dtype=float)
        for t in TQ:
            tr, te = q[q["Quarter"] < t], q[q["Quarter"] == t]
            if folds is None:
                preds[te.index] = mdl_fn().fit(tr[cols], tr[y]).predict(te[cols])
            else:
                for h in folds:
                    a, b = tr[~tr["Instrument"].isin(h)], te[te["Instrument"].isin(h)]
                    if len(b):
                        preds[b.index] = mdl_fn().fit(a[cols], a[y]).predict(b[cols])
        mask = preds.notna()
        return round(float(r2_score(q.loc[mask, y], preds[mask])), 3)

    def eval_naive(y: str, last: int | None = None) -> float:
        preds = pd.Series(index=q.index, dtype=float)
        for t in TQ:
            i = Q.index(t)
            tr = q[q["Quarter"].isin(Q[max(0, i - last) : i] if last else Q[:i])]
            te = q[q["Quarter"] == t]
            preds[te.index] = te["Instrument"].map(tr.groupby("Instrument")[y].mean())
        mask = preds.notna()
        return round(float(r2_score(q.loc[mask, y], preds[mask])), 3)

    out = {}
    rics = sorted(q["Instrument"].unique())
    for k, (y, cols) in spec.items():
        ho_xgb, ho_rdg = [], []
        for s in range(4):
            folds = np.array_split(np.random.default_rng(s).permutation(rics), 6)
            ho_xgb.append(eval_oos(y, cols, mk_xgb, folds))
            ho_rdg.append(eval_oos(y, cols, mk_rdg, folds))
        out[k] = {
            "seen_xgb_r2": eval_oos(y, cols, mk_xgb),
            "seen_ridge_r2": eval_oos(y, cols, mk_rdg),
            "firm_last4q_mean_r2": eval_naive(y, 4),
            "firm_expanding_mean_r2": eval_naive(y, None),
            "heldout_xgb_mean_r2": round(float(np.mean(ho_xgb)), 3),
            "heldout_xgb_range": [round(float(min(ho_xgb)), 3), round(float(max(ho_xgb)), 3)],
            "heldout_ridge_mean_r2": round(float(np.mean(ho_rdg)), 3),
            "heldout_ridge_range": [round(float(min(ho_rdg)), 3), round(float(max(ho_rdg)), 3)],
        }

    dm = pd.get_dummies(q["Instrument"], dtype=float).values
    out["firm_dummy_r2"] = {
        "NET": round(float(sm.OLS(q["NET"].values, dm).fit().rsquared), 3),
        "log_assets_lag1": round(float(sm.OLS(q["log_assets_lag1"].values, dm).fit().rsquared), 3),
    }
    return out


def block6_portfolio_seeds_and_hedged_es(q05: pd.DataFrame) -> dict:
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    Q = sorted(q05["Quarter"].unique())
    TQ = Q[12:]
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    mac = pd.read_csv(DATA_DIR / "cbrt_macro.csv", usecols=["Date", "USDTRY", "XU100"], parse_dates=["Date"])
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    mac = mac.set_index("Date").reindex(px.index).ffill().bfill()
    lr = np.log(px).diff().iloc[1:]
    sr = px.pct_change(fill_method=None).iloc[1:]
    lf = np.log(mac["USDTRY"]).diff().iloc[1:]
    sf = mac["USDTRY"].pct_change().iloc[1:]
    mk = np.log(mac["XU100"]).diff().iloc[1:] - lf
    pq = lr.index.to_period("Q").astype(str)
    es5 = lambda s: float(100.0 * s[s <= s.quantile(0.05)].mean())

    seed_rows = []
    hedged = {}
    for seed in [42] + list(range(1, 15)):
        preds = pd.Series(index=q05.index, dtype=float)
        for t in TQ:
            tr, te = q05[q05["Quarter"] < t], q05[q05["Quarter"] == t]
            mdl = xgb.XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0, min_child_weight=5, random_state=seed, n_jobs=4)
            mdl.fit(tr[feat_cols], tr["NET"].values)
            preds[te.index] = mdl.predict(te[feat_cols])

        H_list, L_list, S_list = [], [], []
        for t in TQ:
            a = q05[q05["Quarter"] == t]
            med = preds[a.index].median()
            hi = a.loc[preds[a.index] > med, "Instrument"].tolist()
            lo = a.loc[preds[a.index] <= med, "Instrument"].tolist()
            k = pq == t
            H_list.append(lr.loc[k, hi].mean(axis=1) - lf[k])
            L_list.append(lr.loc[k, lo].mean(axis=1) - lf[k])
            u = (1.0 + sr.loc[k]).div(1.0 + sf[k], axis=0) - 1.0
            S_list.append(u[hi].mean(axis=1) - u[lo].mean(axis=1))
        H, L, S = pd.concat(H_list), pd.concat(L_list), pd.concat(S_list)
        d = H - L
        seed_rows.append({
            "seed": seed,
            "r2": round(float(r2_score(q05.loc[preds.notna(), "NET"], preds[preds.notna()])), 3),
            "log_spread_pct": round(float(d.mean() * 25200.0), 2),
            "log_tstat": round(float(d.mean() / d.std() * np.sqrt(len(d))), 2),
            "simple_spread_pct": round(float(S.mean() * 25200.0), 2),
            "es_high": round(es5(H), 2),
            "es_low": round(es5(L), 2),
        })
        if seed == 42:
            for lbl, ser in [("High_Hub", H), ("Low_Hub", L)]:
                m = mk.reindex(ser.index)
                b = np.polyfit(m.values, ser.values, 1)
                hedged[lbl] = {
                    "market_beta": round(float(b[0]), 2),
                    "es5_pct": round(es5(ser), 2),
                    "es_to_daily_sd": round(float(es5(ser) / (100.0 * ser.std())), 3),
                    "market_hedged_es5_pct": round(es5(ser - np.polyval(b, m.values)), 2),
                }

    df_s = pd.DataFrame(seed_rows)
    return {
        "seed42_market_hedged": hedged,
        "summary_15_seeds": {
            "log_spread_min": float(df_s["log_spread_pct"].min()),
            "log_spread_max": float(df_s["log_spread_pct"].max()),
            "log_tstat_min": float(df_s["log_tstat"].min()),
            "log_tstat_max": float(df_s["log_tstat"].max()),
            "simple_spread_min": float(df_s["simple_spread_pct"].min()),
            "simple_spread_max": float(df_s["simple_spread_pct"].max()),
        },
        "seeds": seed_rows,
    }


def _cov_task(task: tuple) -> tuple:
    dt_str, Y, rics, grp_list = task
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
    k = max(len(U) - N - 1, 1)
    eps = 1e-8 * np.eye(N)

    def gfevd(Phi_m: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.eye(N)
        num = np.zeros((N, N), dtype=np.float64)
        den = np.zeros(N, dtype=np.float64)
        for _ in range(10):
            AS = A @ S
            num += AS ** 2
            den += (AS * A).sum(axis=1)
            A = Phi_m @ A
        th = num / (den[:, None] * np.diag(S)[None, :])
        th = 100.0 * th / th.sum(axis=1, keepdims=True)
        np.fill_diagonal(th, 0.0)
        return th.sum(axis=0), th.sum(axis=1)

    res = {}
    for key, Phi_m, S_m in [
        ("centred_residuals", Phi, (Uc.T @ Uc) / k + eps),
        ("uncentred_second_moment", Phi, (U.T @ U) / k + eps),
        ("sample_corr_phi0", np.zeros((N, N)), np.corrcoef(Z_dep.T)),
    ]:
        to_v, fr_v = gfevd(Phi_m, S_m)
        res[key] = [(dt_str, rics[i], grp_list[i], float(to_v[i]), float(fr_v[i]), float(to_v[i] - fr_v[i])) for i in range(N)]
    return res


def block7_qvar_covariance_and_event_days() -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics = uni["Instrument"].tolist()
    grp_list = uni["Group"].tolist()
    px = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[rics]
    ret = 100.0 * np.log(px).diff().dropna()

    tasks_all = [(str(ret.index[i].date()), ret.values[i - 219 : i + 1], rics, grp_list) for i in range(219, len(ret), 10)]
    n_workers = max(1, min((os.cpu_count() or 4) - 1, 10))
    rows_all = {k: [] for k in ("centred_residuals", "uncentred_second_moment", "sample_corr_phi0")}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_cov_task, tasks_all):
            for k in rows_all:
                rows_all[k].extend(res[k])

    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    base_net = fq[fq["quantile"] == 0.05].set_index(["Instrument", "Quarter"])["NET"]

    cov_comp = {}
    all_centred_df = None
    for k, rlist in rows_all.items():
        df = pd.DataFrame(rlist, columns=["Date", "Instrument", "Group", "TO", "FROM", "NET"])
        df["Quarter"] = pd.PeriodIndex(df["Date"], freq="Q").strftime("%YQ%q")
        qm = df.groupby(["Instrument", "Group", "Quarter"], as_index=False)[["TO", "FROM", "NET"]].mean()
        if k == "centred_residuals":
            all_centred_df = qm
        s = qm[(qm["Quarter"] >= "2019Q1") & (qm["Quarter"] <= "2026Q3")].copy()
        common_net = base_net.reindex(pd.MultiIndex.from_frame(qm[["Instrument", "Quarter"]])).values
        corr_val = round(float(np.corrcoef(qm["NET"].values, common_net)[0, 1]), 4)
        cov_comp[k] = {
            "mean_tci": round(float(qm["FROM"].mean()), 2),
            "corr_with_baseline_net": corr_val,
            "twfe_NET": _did_twfe(s, "NET", "2023Q2", "2025Q1", "2025Q2"),
            "twfe_TO": _did_twfe(s, "TO", "2023Q2", "2025Q1", "2025Q2"),
        }

    # Exclude 25 earthquake & election days in Feb/May 2023
    drop_mask = ((ret.index >= "2023-02-06") & (ret.index <= "2023-02-28")) | ((ret.index >= "2023-05-12") & (ret.index <= "2023-05-31"))
    ret_ex = ret[~drop_mask]
    tasks_ex = [
        (str(ret_ex.index[i].date()), ret_ex.values[i - 219 : i + 1], rics, grp_list)
        for i in range(219, len(ret_ex), 10)
        if pd.Timestamp("2022-12-01") <= ret_ex.index[i] <= pd.Timestamp("2024-03-31")
    ]
    rows_ex = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_cov_task, tasks_ex):
            rows_ex.extend(res["centred_residuals"])
    df_ex = pd.DataFrame(rows_ex, columns=["Date", "Instrument", "Group", "TO", "FROM", "NET"])
    df_ex["Quarter"] = pd.PeriodIndex(df_ex["Date"], freq="Q").strftime("%YQ%q")
    qm_ex = df_ex.groupby(["Instrument", "Group", "Quarter"], as_index=False)[["NET"]].mean()

    g_all = all_centred_df.groupby(["Quarter", "Group"])["NET"].mean().unstack()
    g_ex = qm_ex.groupby(["Quarter", "Group"])["NET"].mean().unstack()
    gap_all = (g_all["Corporate"] - g_all["Bank"]).loc["2023Q1":"2023Q4"].round(1).to_dict()
    gap_ex = (g_ex["Corporate"] - g_ex["Bank"]).loc["2023Q1":"2023Q4"].round(1).to_dict()

    return {
        "covariance_conventions": cov_comp,
        "event_day_exclusion": {
            "n_days_excluded": int(drop_mask.sum()),
            "corp_minus_bank_NET_all_days": gap_all,
            "corp_minus_bank_NET_excluding_event_days": gap_ex,
        },
    }


def block8_aefes_reclassification(q05: pd.DataFrame) -> dict:
    mod8 = import_module("08_journal_extensions")
    corp = q05[q05["Group"] == "Corporate"].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    corp["tight"] = ((corp["Quarter"] >= "2023Q2") & (corp["Quarter"] <= "2025Q1")).astype(int)
    corp["post"] = (corp["Quarter"] >= "2025Q2").astype(int)
    dom4 = {"BIMAS.IS", "MGROS.IS", "TCELL.IS", "TTKOM.IS"}
    corp["intl11"] = (~corp["Instrument"].isin(dom4)).astype(int)
    corp["intl11_x_tight"] = corp["intl11"] * corp["tight"]
    corp["intl11_x_post"] = corp["intl11"] * corp["post"]
    firm_fe = pd.get_dummies(corp["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(corp["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=corp.index, name="const"), corp[["intl11_x_tight", "intl11_x_post"]], firm_fe, qtr_fe], axis=1)
    m_net = mod8.twoway_cluster_ols(corp["NET"].values, X, corp["Instrument"], corp["Quarter"])
    m_to = mod8.twoway_cluster_ols(corp["TO"].values, X, corp["Instrument"], corp["Quarter"])
    return {
        "split": "11_cyclical_or_international_vs_4_pure_domestic",
        "NET": {"b": m_net["params"]["intl11_x_tight"], "se": m_net["se"]["intl11_x_tight"], "p": m_net["pval"]["intl11_x_tight"]},
        "TO": {"b": m_to["params"]["intl11_x_tight"], "se": m_to["se"]["intl11_x_tight"], "p": m_to["pval"]["intl11_x_tight"]},
    }


def main() -> None:
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)

    print("Running Stage 9 referee audit & verification checks...")
    res = {
        "evds_survey_lp": block1_evds_survey_lp(q05),
        "placebo_and_pretrend": block2_placebo_and_pretrend(q05),
        "table2_aligned_and_firms": block3_table2_and_micro_checks(),
        "h2_paired_and_volume": block4_h2_paired_and_volume(),
        "ml_heldout_and_naive": block5_ml_heldout_and_naive(q05),
        "portfolio_seeds_and_hedged_es": block6_portfolio_seeds_and_hedged_es(q05),
        "qvar_covariance_and_event_days": block7_qvar_covariance_and_event_days(),
        "aefes_reclassification": block8_aefes_reclassification(q05),
    }

    out_path = OUT_DIR / "referee_audit_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
