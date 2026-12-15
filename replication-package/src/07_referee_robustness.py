"""
Stage 7: Comprehensive Referee Robustness & Mechanism Extensions.

Addresses every substantive econometric question raised in external review:
  1. Non-zero-sum TO and FROM TWFE regressions + sector-specific linear time trends
     + dynamic half-year event-study TWFE + alternative tightening cutoffs (2024Q4, 2025Q2).
  2. Local Projections with two-way clustering, sector-level Newey-West HAC (Montiel Olea &
     Plagborg-Moller / common-shock inference), and residualized CBRT policy innovations.
  3. Sub-group decomposition of the 12 core non-bank/FinTech firms (Brokerages, Non-Bank Credit,
     Tech/Software/Cards) + formal cohort tests & 2025-vs-2026 trajectory for 2018-2021 IPOs.
  4. ML persistence & overlap checks: AR(1) lagged-NET benchmark, Fundamentals + Lagged NET,
     Accounting-Only (no market-return overlap), and fully embargoed non-overlapping horizons
     (t+3 and t+4 quarters ahead, both pooled and within-sector).
  5. Downstream validation controls: Firm 5% ES controlling for size, lagged volatility,
     Sector FE, and Quarter FE (two-way clustered); High-Hub vs. Low-Hub sector composition;
     and sector-neutral within-sector hub-sorted portfolios.

Output:
    outputs/referee_robustness_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import t as t_dist, ttest_ind
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"


def twoway_cluster_ols(y: np.ndarray, X: pd.DataFrame, g1: pd.Series, g2: pd.Series) -> dict:
    model = sm.OLS(y, X).fit()
    v1 = model.get_robustcov_results(cov_type="cluster", groups=g1.values).cov_params()
    v2 = model.get_robustcov_results(cov_type="cluster", groups=g2.values).cov_params()
    g12 = g1.astype(str) + "__" + g2.astype(str)
    v12 = model.get_robustcov_results(cov_type="cluster", groups=g12.values).cov_params()
    cov_2w = v1 + v2 - v12
    diag_cov = np.maximum(np.diag(cov_2w), np.maximum(np.diag(v1), np.diag(v2)))
    se_2w = np.sqrt(diag_cov)
    params = model.params
    tstats = params.values / se_2w
    df_resid = max(min(g1.nunique(), g2.nunique()) - 1, 10)
    pvals = 2.0 * (1.0 - t_dist.cdf(np.abs(tstats), df=df_resid))
    return {
        "params": {k: round(float(v), 4) for k, v in params.items()},
        "se": {k: round(float(v), 4) for k, v in zip(X.columns, se_2w)},
        "pval": {k: round(float(v), 4) for k, v in zip(X.columns, pvals)},
        "r2": round(float(model.rsquared), 4),
        "n_obs": int(model.nobs),
    }


def section1_twfe_to_trends_event_regime(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    quarters = sorted(q05["Quarter"].unique())
    q_to_idx = {q: i for i, q in enumerate(quarters)}
    q05["t_idx"] = q05["Quarter"].map(q_to_idx).astype(float)
    q05["is_corp"] = (q05["Group"] == "Corporate").astype(int)
    q05["corp_t"] = q05["is_corp"] * q05["t_idx"]
    q05["fintech_t"] = q05["is_fintech"] * q05["t_idx"]

    firm_fe = pd.get_dummies(q05["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(q05["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)

    out = {}
    # 1A. Baseline Regime DiD on NET, TO, and FROM (plus sector-specific linear time trends)
    for dep in ["NET", "TO", "FROM"]:
        q05["tight"] = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= "2025Q1")).astype(int)
        q05["post"] = (q05["Quarter"] >= "2025Q2").astype(int)
        q05["corp_x_tight"] = q05["is_corp"] * q05["tight"]
        q05["fintech_x_tight"] = q05["is_fintech"] * q05["tight"]
        q05["corp_x_post"] = q05["is_corp"] * q05["post"]
        q05["fintech_x_post"] = q05["is_fintech"] * q05["post"]

        X_base = pd.concat([
            pd.Series(1.0, index=q05.index, name="const"),
            q05[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]],
            firm_fe, qtr_fe,
        ], axis=1)
        m_base = twoway_cluster_ols(q05[dep].values, X_base, q05["Instrument"], q05["Quarter"])

        X_trend = pd.concat([
            pd.Series(1.0, index=q05.index, name="const"),
            q05[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post", "corp_t", "fintech_t"]],
            firm_fe, qtr_fe,
        ], axis=1)
        m_trend = twoway_cluster_ols(q05[dep].values, X_trend, q05["Instrument"], q05["Quarter"])

        keys = ["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]
        out[f"{dep}_base"] = {k: {"b": m_base["params"][k], "se": m_base["se"][k], "p": m_base["pval"][k]} for k in keys}
        out[f"{dep}_base"]["r2"] = m_base["r2"]
        out[f"{dep}_with_trends"] = {k: {"b": m_trend["params"][k], "se": m_trend["se"][k], "p": m_trend["pval"][k]} for k in keys + ["corp_t", "fintech_t"]}
        out[f"{dep}_with_trends"]["r2"] = m_trend["r2"]

    # 1B. Alternative Regime Cutoffs (ending tightening at 2024Q4 or 2025Q2 to test April 2025 re-hike)
    alt_regimes = {}
    for lbl, end_q, post_q in [("end_2024Q4", "2024Q4", "2025Q1"), ("end_2025Q1_base", "2025Q1", "2025Q2"), ("end_2025Q2_apr25hike", "2025Q2", "2025Q3")]:
        tight = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= end_q)).astype(int)
        post = (q05["Quarter"] >= post_q).astype(int)
        tmp = pd.DataFrame({
            "corp_x_tight": q05["is_corp"] * tight,
            "fintech_x_tight": q05["is_fintech"] * tight,
            "corp_x_post": q05["is_corp"] * post,
            "fintech_x_post": q05["is_fintech"] * post,
        }, index=q05.index)
        X_alt = pd.concat([pd.Series(1.0, index=q05.index, name="const"), tmp, firm_fe, qtr_fe], axis=1)
        m_net = twoway_cluster_ols(q05["NET"].values, X_alt, q05["Instrument"], q05["Quarter"])
        m_to = twoway_cluster_ols(q05["TO"].values, X_alt, q05["Instrument"], q05["Quarter"])
        alt_regimes[lbl] = {
            "NET_corp_tight": {"b": m_net["params"]["corp_x_tight"], "se": m_net["se"]["corp_x_tight"], "p": m_net["pval"]["corp_x_tight"]},
            "TO_corp_tight": {"b": m_to["params"]["corp_x_tight"], "se": m_to["se"]["corp_x_tight"], "p": m_to["pval"]["corp_x_tight"]},
            "NET_corp_post": {"b": m_net["params"]["corp_x_post"], "se": m_net["se"]["corp_x_post"], "p": m_net["pval"]["corp_x_post"]},
        }
    out["regime_dating_sensitivity"] = alt_regimes

    # 1C. Event-Study TWFE (Annual/Half-Year bins relative to 2022Q4-2023Q1 pre-pivot baseline)
    # Use annual bins relative to 2022 (or 2022H2-2023Q1) for clean power with 31 quarters
    def period_bin(q: str) -> str:
        if q in ("2019Q1", "2019Q2", "2019Q3", "2019Q4"):
            return "2019"
        if q in ("2020Q1", "2020Q2", "2020Q3", "2020Q4"):
            return "2020"
        if q in ("2021Q1", "2021Q2", "2021Q3", "2021Q4"):
            return "2021"
        if q in ("2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1"):
            return "REF_2022_23Q1"
        if q in ("2023Q2", "2023Q3", "2023Q4"):
            return "2023Q2_Q4"
        if q in ("2024Q1", "2024Q2", "2024Q3", "2024Q4"):
            return "2024"
        if q in ("2025Q1", "2025Q2"):
            return "2025H1"
        return "2025H2_26"

    q05["pbin"] = q05["Quarter"].map(period_bin)
    bins = ["2019", "2020", "2021", "2023Q2_Q4", "2024", "2025H1", "2025H2_26"]
    ev_cols = {}
    for b in bins:
        ind = (q05["pbin"] == b).astype(float)
        ev_cols[f"corp_{b}"] = q05["is_corp"] * ind
        ev_cols[f"fintech_{b}"] = q05["is_fintech"] * ind
    ev_df = pd.DataFrame(ev_cols, index=q05.index)
    X_ev = pd.concat([pd.Series(1.0, index=q05.index, name="const"), ev_df, firm_fe, qtr_fe], axis=1)
    ev_net = twoway_cluster_ols(q05["NET"].values, X_ev, q05["Instrument"], q05["Quarter"])
    ev_to = twoway_cluster_ols(q05["TO"].values, X_ev, q05["Instrument"], q05["Quarter"])
    out["event_study_vs_2022_23Q1"] = {
        b: {
            "NET_corp": {"b": ev_net["params"][f"corp_{b}"], "se": ev_net["se"][f"corp_{b}"], "p": ev_net["pval"][f"corp_{b}"]},
            "TO_corp": {"b": ev_to["params"][f"corp_{b}"], "se": ev_to["se"][f"corp_{b}"], "p": ev_to["pval"][f"corp_{b}"]},
        }
        for b in bins
    }
    return out


def section2_lp_robust_inference(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    # Build quarterly macro series and residualized CBRT policy innovation
    mq = (
        q05.groupby("Quarter", as_index=False)
        .agg(
            cbrt_policy_rate=("cbrt_policy_rate", "mean"),
            cpi_yoy=("cpi_yoy", "mean"),
            usdtry_vol=("usdtry_vol", "mean"),
            usdtry_q_ret=("usdtry_q_ret", "mean"),
        )
        .sort_values("Quarter")
        .reset_index(drop=True)
    )
    mq["d_rate"] = mq["cbrt_policy_rate"].diff()
    mq["d_rate_lag1"] = mq["d_rate"].shift(1)
    mq["cpi_lag1"] = mq["cpi_yoy"].shift(1)
    mq["fxret_lag1"] = mq["usdtry_q_ret"].shift(1)
    fit_inn = sm.OLS(
        mq.dropna(subset=["d_rate", "d_rate_lag1", "cpi_lag1", "fxret_lag1"])["d_rate"],
        sm.add_constant(mq.dropna(subset=["d_rate", "d_rate_lag1", "cpi_lag1", "fxret_lag1"])[["d_rate_lag1", "cpi_lag1", "fxret_lag1"]]),
    ).fit()
    mq["rate_innov_10pp"] = np.nan
    mq.loc[fit_inn.fittedvalues.index, "rate_innov_10pp"] = fit_inn.resid / 10.0
    mq["d_rate_10pp"] = mq["d_rate"] / 10.0

    # Sector-averaged quarterly time series LP (Newey-West HAC, T ~ 26-30 quarters)
    sec_q = q05.groupby(["Group", "Quarter"], as_index=False)[["NET", "TO", "FROM"]].mean()
    sec_q = sec_q.merge(mq, on="Quarter", how="left").sort_values(["Group", "Quarter"]).reset_index(drop=True)

    results = {"sector_hac_net": [], "sector_hac_to": [], "sector_hac_innov_net": [], "panel_twoway_net": []}
    for grp in ["Bank", "Corporate", "FinTech_Brokerage"]:
        sub_g = sec_q[sec_q["Group"] == grp].copy().reset_index(drop=True)
        for h in range(5):
            for dep, shock_col, key in [
                ("NET", "d_rate_10pp", "sector_hac_net"),
                ("TO", "d_rate_10pp", "sector_hac_to"),
                ("NET", "rate_innov_10pp", "sector_hac_innov_net"),
            ]:
                sub_g["y_lp"] = sub_g[dep].shift(-h) - sub_g[dep].shift(1)
                sub_g["dep_lag1"] = sub_g[dep].shift(1)
                reg = sub_g.dropna(subset=["y_lp", shock_col, "dep_lag1", "cpi_yoy", "usdtry_vol"])
                X = sm.add_constant(reg[[shock_col, "dep_lag1", "cpi_yoy", "usdtry_vol"]])
                fit = sm.OLS(reg["y_lp"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(h + 1, 2)})
                results[key].append({
                    "h": h, "Group": grp, "n_q": int(fit.nobs),
                    "irf": round(float(fit.params[shock_col]), 3),
                    "se_hac": round(float(fit.bse[shock_col]), 3),
                    "p_hac": round(float(fit.pvalues[shock_col]), 4),
                })

    # Panel LP with Two-Way Clustered SEs (Firm + Quarter)
    q05 = q05.merge(mq[["Quarter", "d_rate_10pp"]], on="Quarter", how="left")
    q05["net_lag1"] = q05.groupby("Instrument")["NET"].shift(1)
    for h in range(5):
        q05[f"net_lead_{h}"] = q05.groupby("Instrument")["NET"].shift(-h)
        q05["y_lp"] = q05[f"net_lead_{h}"] - q05["net_lag1"]
        for grp in ["Bank", "Corporate", "FinTech_Brokerage"]:
            sub = q05[q05["Group"] == grp].dropna(subset=["y_lp", "d_rate_10pp", "net_lag1", "q_realized_vol_lag1"]).copy()
            fe = pd.get_dummies(sub["Instrument"], prefix="FE", drop_first=True, dtype=float)
            X = pd.concat([
                pd.Series(1.0, index=sub.index, name="const"),
                sub[["d_rate_10pp", "net_lag1", "q_realized_vol_lag1", "cpi_yoy", "usdtry_vol"]],
                fe,
            ], axis=1)
            res = twoway_cluster_ols(sub["y_lp"].values, X, sub["Instrument"], sub["Quarter"])
            results["panel_twoway_net"].append({
                "h": h, "Group": grp, "n_obs": res["n_obs"],
                "irf": res["params"]["d_rate_10pp"],
                "se_2w": res["se"]["d_rate_10pp"],
                "p_2w": res["pval"]["d_rate_10pp"],
            })
    return results


def section3_fintech_subgroups_and_cohort(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy()
    sub_map = {
        "ISMEN.IS": "Brokerage_InvHold",
        "GEDIK.IS": "Brokerage_InvHold",
        "INFO.IS": "Brokerage_InvHold",
        "GLBMD.IS": "Brokerage_InvHold",
        "INVEO.IS": "Brokerage_InvHold",
        "ISFIN.IS": "NonBank_Credit",
        "GARFA.IS": "NonBank_Credit",
        "LOGO.IS": "Tech_Software_Cards",
        "ARENA.IS": "Tech_Software_Cards",
        "PKART.IS": "Tech_Software_Cards",
        "LINK.IS": "Tech_Software_Cards",
        "KRONT.IS": "Tech_Software_Cards",
    }
    ft = q05[q05["Group"] == "FinTech_Brokerage"].copy()
    ft["SubGroup"] = ft["Instrument"].map(sub_map)
    def reg_lbl(q: str) -> str:
        if q <= "2023Q1":
            return "Pre_Tightening"
        if q <= "2025Q1":
            return "Tightening"
        return "Post_Tightening"
    ft["Regime"] = ft["Quarter"].map(reg_lbl)
    sub_tbl = (
        ft.groupby(["SubGroup", "Regime"], as_index=False)[["TO", "FROM", "NET"]]
        .mean()
        .round(2)
        .to_dict("records")
    )

    # Expanded 45-firm cohort: formal test + 2025 vs 2026 trajectory
    e45 = pd.read_csv(OUT_DIR / "qvar_expanded45_firm_quarter.csv")
    e45_q05 = e45[(e45["quantile"] == 0.05) & (e45["Group"] == "FinTech_Pure2021")].copy()
    e45_q05["Year"] = e45_q05["Quarter"].str[:4]
    by_year = e45_q05.groupby("Year", as_index=False)[["TO", "FROM", "NET"]].mean().round(2).to_dict("records")
    pre = e45_q05[e45_q05["Quarter"] <= "2023Q1"]["NET"].values
    tight = e45_q05[(e45_q05["Quarter"] >= "2023Q2") & (e45_q05["Quarter"] <= "2025Q1")]["NET"].values
    y25 = e45_q05[e45_q05["Year"] == "2025"]["NET"].values
    y26 = e45_q05[e45_q05["Year"] == "2026"]["NET"].values
    t_pre_25, p_pre_25 = ttest_ind(y25, pre, equal_var=False)
    t_26_25, p_26_25 = ttest_ind(y26, y25, equal_var=False)
    return {
        "core_fintech_subgroups": sub_tbl,
        "cohort_2018_2021_by_year": by_year,
        "cohort_tests": {
            "n_pre_obs": int(len(pre)),
            "pre_mean": round(float(np.mean(pre)), 2),
            "tight_mean": round(float(np.mean(tight)), 2),
            "y2025_mean": round(float(np.mean(y25)), 2),
            "y2026_mean": round(float(np.mean(y26)), 2),
            "diff_2025_vs_pre_p": round(float(p_pre_25), 4),
            "diff_2026_vs_2025_p": round(float(p_26_25), 4),
        },
    }


def section4_ml_persistence_and_embargo(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    q05["net_lag1"] = q05.groupby("Instrument")["NET"].shift(1)
    q05["net_lead2"] = q05.groupby("Instrument")["NET"].shift(-2)
    q05["net_lead3"] = q05.groupby("Instrument")["NET"].shift(-3)
    q05["net_lead4"] = q05.groupby("Instrument")["NET"].shift(-4)

    all_feats = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    acct_only_feats = [
        "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1",
        "cbrt_policy_rate", "cpi_yoy", "is_bank", "is_fintech",
    ]
    acct_only_ws = [
        "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1",
    ]
    ws_all_feats = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1",
    ]

    quarters = sorted(q05["Quarter"].unique())
    test_qs = quarters[12:]  # 2022Q1-2026Q3

    def eval_oos(df_in: pd.DataFrame, target_col: str, fcols: list[str], demean_sector: bool = False, embargo_k: int = 0) -> dict:
        sub = df_in.dropna(subset=[target_col] + fcols).copy()
        y_true, p_xgb, p_rdg = [], [], []
        q_idx = {q: i for i, q in enumerate(quarters)}
        for tq in test_qs:
            ti = q_idx[tq]
            tr = sub[sub["Quarter"].map(q_idx) <= (ti - 1 - embargo_k)].copy()
            te = sub[sub["Quarter"] == tq].copy()
            if len(tr) < 100 or len(te) == 0:
                continue
            if demean_sector:
                # Demean target and features within (Group, Quarter)
                for frame in (tr, te):
                    frame["_y"] = frame[target_col] - frame.groupby(["Group", "Quarter"])[target_col].transform("mean")
                    for c in fcols:
                        frame[c] = frame[c] - frame.groupby(["Group", "Quarter"])[c].transform("mean")
                ycol = "_y"
            else:
                ycol = target_col

            sc = StandardScaler()
            Xtr = sc.fit_transform(tr[fcols].values)
            Xte = sc.transform(te[fcols].values)
            ytr = tr[ycol].values
            yte = te[ycol].values

            rdg = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xtr, ytr)
            mdl = xgb.XGBRegressor(
                n_estimators=180, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
                min_child_weight=5, random_state=42, n_jobs=4,
            ).fit(tr[fcols].values, ytr)

            y_true.extend(yte.tolist())
            p_rdg.extend(rdg.predict(Xte).tolist())
            p_xgb.extend(mdl.predict(te[fcols].values).tolist())

        y_arr = np.array(y_true)
        return {
            "n_oos": int(len(y_arr)),
            "ridge_r2": round(float(r2_score(y_arr, p_rdg)), 4),
            "ridge_rmse": round(float(root_mean_squared_error(y_arr, p_rdg)), 3),
            "xgb_r2": round(float(r2_score(y_arr, p_xgb)), 4),
            "xgb_rmse": round(float(root_mean_squared_error(y_arr, p_xgb)), 3),
        }

    # AR(1) lagged-NET OLS benchmark
    ar_y, ar_p = [], []
    for tq in test_qs:
        tr = q05[(q05["Quarter"] < tq)].dropna(subset=["NET", "net_lag1"])
        te = q05[(q05["Quarter"] == tq)].dropna(subset=["NET", "net_lag1"])
        if len(tr) < 100 or len(te) == 0:
            continue
        fit = sm.OLS(tr["NET"].values, sm.add_constant(tr[["net_lag1"]].values)).fit()
        ar_y.extend(te["NET"].values.tolist())
        ar_p.extend(fit.predict(sm.add_constant(te[["net_lag1"]].values, has_constant="add")).tolist())

    return {
        "ar1_lagged_net_only": {
            "n_oos": int(len(ar_y)),
            "r2": round(float(r2_score(ar_y, ar_p)), 4),
            "rmse": round(float(root_mean_squared_error(ar_y, ar_p)), 3),
        },
        "full_plus_lagged_net": eval_oos(q05, "NET", all_feats + ["net_lag1"]),
        "accounting_only_pooled": eval_oos(q05, "NET", acct_only_feats, demean_sector=False),
        "accounting_only_within_sector": eval_oos(q05, "NET", acct_only_ws, demean_sector=True),
        "embargoed_t_plus_3_pooled": eval_oos(q05, "net_lead3", all_feats, demean_sector=False, embargo_k=3),
        "embargoed_t_plus_3_within_sector": eval_oos(q05, "net_lead3", ws_all_feats, demean_sector=True, embargo_k=3),
        "embargoed_t_plus_4_pooled_zero_overlap": eval_oos(q05, "net_lead4", all_feats, demean_sector=False, embargo_k=4),
        "embargoed_t_plus_4_within_sector_zero_overlap": eval_oos(q05, "net_lead4", ws_all_feats, demean_sector=True, embargo_k=4),
    }


def section5_es_controls_and_within_sector_portfolios(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    quarters = sorted(q05["Quarter"].unique())
    test_qs = quarters[12:]
    oos = []
    for tq in test_qs:
        tr = q05[q05["Quarter"] < tq]
        te = q05[q05["Quarter"] == tq].copy()
        mdl = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            min_child_weight=5, random_state=42, n_jobs=4,
        ).fit(tr[feat_cols], tr["NET"].values)
        te["NET_hat"] = mdl.predict(te[feat_cols])
        oos.append(te[["Instrument", "Quarter", "Group", "NET", "NET_hat", "log_assets_lag1", "log_mcap_lag1", "q_realized_vol_lag1"]])
    pred_df = pd.concat(oos, ignore_index=True)

    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    ret_d = 100.0 * np.log(px).diff().dropna()
    fx = macro.set_index("Date")["USDTRY"].reindex(px.index).ffill().bfill()
    ret_fx = 100.0 * np.log(fx).diff().reindex(ret_d.index).fillna(0.0)
    ret_d_usd = ret_d.sub(ret_fx, axis=0)
    xu = macro.set_index("Date")["XU100"].reindex(px.index).ffill().bfill()
    xu_try = 100.0 * np.log(xu).diff().reindex(ret_d.index).fillna(0.0)
    xu_usd = xu_try - ret_fx

    ret_long = ret_d.stack().rename("ret_try").reset_index()
    ret_long["Quarter"] = ret_long["Date"].dt.to_period("Q").astype(str)
    firm_es = ret_long.groupby(["Instrument", "Quarter"], as_index=False).agg(
        firm_es5_try=("ret_try", lambda s: float(s[s <= np.quantile(s, 0.05)].mean()))
    )
    cm = pred_df.merge(firm_es, on=["Instrument", "Quarter"], how="inner")
    cm["NET_hat_z"] = (cm["NET_hat"] - cm["NET_hat"].mean()) / cm["NET_hat"].std()
    cm["is_bank"] = (cm["Group"] == "Bank").astype(float)
    cm["is_fintech"] = (cm["Group"] == "FinTech_Brokerage").astype(float)
    qfe = pd.get_dummies(cm["Quarter"], prefix="Q", drop_first=True, dtype=float)

    # ES Model 1: Univariate (2-way cluster)
    m1 = twoway_cluster_ols(cm["firm_es5_try"].values, sm.add_constant(cm[["NET_hat_z"]]), cm["Instrument"], cm["Quarter"])
    # ES Model 2: + Size & Lagged Volatility (2-way cluster)
    X2 = sm.add_constant(cm[["NET_hat_z", "log_assets_lag1", "log_mcap_lag1", "q_realized_vol_lag1"]])
    m2 = twoway_cluster_ols(cm["firm_es5_try"].values, X2, cm["Instrument"], cm["Quarter"])
    # ES Model 3: + Size, Vol, Sector FE, Quarter FE (2-way cluster)
    X3 = pd.concat([sm.add_constant(cm[["NET_hat_z", "log_assets_lag1", "log_mcap_lag1", "q_realized_vol_lag1", "is_bank", "is_fintech"]]), qfe], axis=1)
    m3 = twoway_cluster_ols(cm["firm_es5_try"].values, X3, cm["Instrument"], cm["Quarter"])

    # Portfolio sector composition (median split) + Within-Sector Hub-Sorted Portfolio
    comp_high, comp_low = [], []
    ws_rows = []
    for tq in test_qs:
        sub_p = pred_df[pred_df["Quarter"] == tq].copy()
        med = sub_p["NET_hat"].median()
        hi = sub_p[sub_p["NET_hat"] > med]
        lo = sub_p[sub_p["NET_hat"] <= med]
        comp_high.append(hi["Group"].value_counts(normalize=True).to_dict())
        comp_low.append(lo["Group"].value_counts(normalize=True).to_dict())

        # Within-sector median split (sector-neutral)
        ws_hi, ws_lo = [], []
        for grp in ["Bank", "Corporate", "FinTech_Brokerage"]:
            sg = sub_p[sub_p["Group"] == grp]
            gm = sg["NET_hat"].median()
            ws_hi.extend(sg[sg["NET_hat"] > gm]["Instrument"].tolist())
            ws_lo.extend(sg[sg["NET_hat"] <= gm]["Instrument"].tolist())
        med_sz = sub_p["log_mcap_lag1"].median()
        small_r = sub_p[sub_p["log_mcap_lag1"] <= med_sz]["Instrument"].tolist()
        big_r = sub_p[sub_p["log_mcap_lag1"] > med_sz]["Instrument"].tolist()

        d_usd = ret_d_usd[ret_d_usd.index.to_period("Q").astype(str) == tq]
        for dt in d_usd.index:
            ws_rows.append({
                "Date": dt,
                "ws_high_usd": float(d_usd.loc[dt, ws_hi].mean()),
                "ws_low_usd": float(d_usd.loc[dt, ws_lo].mean()),
                "mkt_usd": float(xu_usd.loc[dt]),
                "smb_usd": float(d_usd.loc[dt, small_r].mean() - d_usd.loc[dt, big_r].mean()),
            })
    ws_df = pd.DataFrame(ws_rows).sort_values("Date").reset_index(drop=True)
    ws_df["ws_hml_usd"] = ws_df["ws_high_usd"] - ws_df["ws_low_usd"]

    def pstat(s: pd.Series) -> dict:
        r = s.values / 100.0
        ann_ret = float(np.mean(r) * 252 * 100.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252) * 100.0)
        es5 = float(np.mean(s[s <= np.quantile(s, 0.05)]))
        return {"ann_ret_pct": round(ann_ret, 2), "ann_vol_pct": round(ann_vol, 2), "sharpe": round(ann_ret / ann_vol, 3), "daily_es5_pct": round(es5, 2)}

    f_capm = sm.OLS(ws_df["ws_hml_usd"].values, sm.add_constant(ws_df[["mkt_usd"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    f_2f = sm.OLS(ws_df["ws_hml_usd"].values, sm.add_constant(ws_df[["mkt_usd", "smb_usd"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    comp_high_avg = pd.DataFrame(comp_high).fillna(0.0).mean().mul(100.0).round(1).to_dict()
    comp_low_avg = pd.DataFrame(comp_low).fillna(0.0).mean().mul(100.0).round(1).to_dict()

    return {
        "es_m1_univariate_2w": {"b": m1["params"]["NET_hat_z"], "se": m1["se"]["NET_hat_z"], "p": m1["pval"]["NET_hat_z"], "r2": m1["r2"]},
        "es_m2_size_vol_2w": {"b": m2["params"]["NET_hat_z"], "se": m2["se"]["NET_hat_z"], "p": m2["pval"]["NET_hat_z"], "r2": m2["r2"]},
        "es_m3_full_fe_2w": {"b": m3["params"]["NET_hat_z"], "se": m3["se"]["NET_hat_z"], "p": m3["pval"]["NET_hat_z"], "r2": m3["r2"]},
        "pooled_high_hub_sector_pct": comp_high_avg,
        "pooled_low_hub_sector_pct": comp_low_avg,
        "within_sector_portfolios_usd": {
            "ws_low": pstat(ws_df["ws_low_usd"]),
            "ws_high": pstat(ws_df["ws_high_usd"]),
            "ws_spread_ann_ret_pct": round(float(ws_df["ws_hml_usd"].mean() * 252.0), 2),
            "ws_capm_alpha": round(float(f_capm.params["const"] * 252.0), 2),
            "ws_capm_t": round(float(f_capm.tvalues["const"]), 2),
            "ws_2f_alpha": round(float(f_2f.params["const"] * 252.0), 2),
            "ws_2f_t": round(float(f_2f.tvalues["const"]), 2),
            "ws_2f_beta_smb": round(float(f_2f.params["smb_usd"]), 3),
        },
    }


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    res = {
        "section1_twfe": section1_twfe_to_trends_event_regime(panel),
        "section2_lp": section2_lp_robust_inference(panel),
        "section3_fintech": section3_fintech_subgroups_and_cohort(panel),
        "section4_ml": section4_ml_persistence_and_embargo(panel),
        "section5_downstream": section5_es_controls_and_within_sector_portfolios(panel),
    }
    out_path = OUT_DIR / "referee_robustness_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
