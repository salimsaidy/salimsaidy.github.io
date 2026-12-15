"""
Stage 7c: Fast Zero-Risk Micro-Tests Before Submission:
  1. Diebold-Mariano (DM) HAC test for XGBoost vs. Ridge OOS MSE (Pooled & Within-Sector).
  2. Quantile-specificity TWFE (q = 0.05, 0.50, 0.95, and Tail Spread q05 - q50).
  3. Moving-block bootstrap (B = 2,000, 10-day blocks) p-value on High-Hub vs. Low-Hub
     daily 5% Expected Shortfall spreads (Pooled & Within-Sector USD portfolios).

Output:
    outputs/micro_tests_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import t as t_dist
from sklearn.linear_model import RidgeCV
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


def run_dm_tests(panel: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    all_feats = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    ws_feats = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1",
    ]
    quarters = sorted(q05["Quarter"].unique())
    test_qs = quarters[12:]  # 19 OOS quarters (2022Q1-2026Q3)

    out = {}
    for label, fcols, demean in [("pooled_q05", all_feats, False), ("within_sector_q05", ws_feats, True)]:
        q_diffs = []
        for tq in test_qs:
            tr = q05[q05["Quarter"] < tq].copy()
            te = q05[q05["Quarter"] == tq].copy()
            if demean:
                for fr in (tr, te):
                    fr["_y"] = fr["NET"] - fr.groupby(["Group", "Quarter"])["NET"].transform("mean")
                    for c in fcols:
                        fr[c] = fr[c] - fr.groupby(["Group", "Quarter"])[c].transform("mean")
                ycol = "_y"
            else:
                ycol = "NET"

            sc = StandardScaler()
            Xtr = sc.fit_transform(tr[fcols].values)
            Xte = sc.transform(te[fcols].values)
            ytr, yte = tr[ycol].values, te[ycol].values

            rdg = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xtr, ytr)
            mdl = xgb.XGBRegressor(
                n_estimators=180, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
                min_child_weight=5, random_state=42, n_jobs=4,
            ).fit(tr[fcols].values, ytr)

            e_rdg = yte - rdg.predict(Xte)
            e_xgb = yte - mdl.predict(te[fcols].values)
            # Loss differential d_t = MSE_Ridge - MSE_XGB (> 0 favors XGBoost)
            q_diffs.append(float(np.mean(e_rdg**2 - e_xgb**2)))

        d_arr = np.array(q_diffs)
        fit_dm = sm.OLS(d_arr, np.ones((len(d_arr), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        t_dm = float(fit_dm.tvalues[0])
        p_dm = float(2.0 * (1.0 - t_dist.cdf(abs(t_dm), df=len(d_arr) - 1)))
        out[label] = {
            "n_quarters": int(len(d_arr)),
            "mean_mse_gain": round(float(d_arr.mean()), 2),
            "dm_t_hac": round(t_dm, 3),
            "dm_p_twosided": round(p_dm, 4),
            "quarters_xgb_wins": int(np.sum(d_arr > 0)),
        }
    return out


def run_quantile_twfe(panel: pd.DataFrame) -> dict:
    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    # Restrict strictly to the exact 1,115 firm-quarters of the baseline panel (2019Q1-2026Q3)
    base_keys = panel[panel["quantile"] == 0.05][["Instrument", "Quarter", "Group"]].drop_duplicates()

    piv = fq.pivot_table(index=["Instrument", "Quarter"], columns="quantile", values="NET").reset_index()
    piv = base_keys.merge(piv, on=["Instrument", "Quarter"], how="inner").sort_values(["Instrument", "Quarter"]).reset_index(drop=True)
    piv["is_corp"] = (piv["Group"] == "Corporate").astype(int)
    piv["is_fintech"] = (piv["Group"] == "FinTech_Brokerage").astype(int)
    piv["tight"] = ((piv["Quarter"] >= "2023Q2") & (piv["Quarter"] <= "2025Q1")).astype(int)
    piv["post"] = (piv["Quarter"] >= "2025Q2").astype(int)
    piv["corp_x_tight"] = piv["is_corp"] * piv["tight"]
    piv["fintech_x_tight"] = piv["is_fintech"] * piv["tight"]
    piv["corp_x_post"] = piv["is_corp"] * piv["post"]
    piv["fintech_x_post"] = piv["is_fintech"] * piv["post"]
    piv["tail_spread"] = piv[0.05] - piv[0.50]

    firm_fe = pd.get_dummies(piv["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(piv["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([
        pd.Series(1.0, index=piv.index, name="const"),
        piv[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]],
        firm_fe, qtr_fe,
    ], axis=1)

    res = {}
    for col, lbl in [(0.05, "q05"), (0.50, "q50"), (0.95, "q95"), ("tail_spread", "spread_q05_minus_q50")]:
        m = twoway_cluster_ols(piv[col].values, X, piv["Instrument"], piv["Quarter"])
        res[lbl] = {
            "corp_x_tight": {"b": m["params"]["corp_x_tight"], "se": m["se"]["corp_x_tight"], "p": m["pval"]["corp_x_tight"]},
            "fintech_x_tight": {"b": m["params"]["fintech_x_tight"], "se": m["se"]["fintech_x_tight"], "p": m["pval"]["fintech_x_tight"]},
            "r2": m["r2"],
            "n_obs": m["n_obs"],
        }
    return res


def run_es_bootstrap(panel: pd.DataFrame) -> dict:
    # Match exact row ordering of 03_mechanism_and_downstream.py so Table 7 portfolio returns match identically
    q05 = panel[panel["quantile"] == 0.05].copy()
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
        oos.append(te[["Instrument", "Quarter", "Group", "NET_hat"]])
    pred_df = pd.concat(oos, ignore_index=True)

    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    ret_d = 100.0 * np.log(px).diff().dropna()
    fx = macro.set_index("Date")["USDTRY"].reindex(px.index).ffill().bfill()
    ret_fx = 100.0 * np.log(fx).diff().reindex(ret_d.index).fillna(0.0)
    ret_d_usd = ret_d.sub(ret_fx, axis=0)

    rows = []
    for tq in test_qs:
        sp = pred_df[pred_df["Quarter"] == tq]
        med = sp["NET_hat"].median()
        hi = sp[sp["NET_hat"] > med]["Instrument"].tolist()
        lo = sp[sp["NET_hat"] <= med]["Instrument"].tolist()
        ws_hi, ws_lo = [], []
        for g in ["Bank", "Corporate", "FinTech_Brokerage"]:
            sg = sp[sp["Group"] == g]
            gm = sg["NET_hat"].median()
            ws_hi.extend(sg[sg["NET_hat"] > gm]["Instrument"].tolist())
            ws_lo.extend(sg[sg["NET_hat"] <= gm]["Instrument"].tolist())
        du = ret_d_usd[ret_d_usd.index.to_period("Q").astype(str) == tq]
        for dt in du.index:
            rows.append((
                float(du.loc[dt, hi].mean()),
                float(du.loc[dt, lo].mean()),
                float(du.loc[dt, ws_hi].mean()),
                float(du.loc[dt, ws_lo].mean()),
            ))
    arr = np.array(rows)
    T = len(arr)

    def es5(x: np.ndarray) -> float:
        return float(x[x <= np.quantile(x, 0.05)].mean())

    rng = np.random.default_rng(42)
    B, blk = 2000, 10
    n_blk = int(np.ceil(T / blk))
    out = {}
    for lbl, i_hi, i_lo in [("pooled_usd", 0, 1), ("within_sector_usd", 2, 3)]:
        obs_diff = es5(arr[:, i_hi]) - es5(arr[:, i_lo])  # negative = High-Hub deeper loss
        boot_diffs = np.empty(B)
        for b in range(B):
            starts = rng.integers(0, T - blk + 1, size=n_blk)
            idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:T]
            boot_diffs[b] = es5(arr[idx, i_hi]) - es5(arr[idx, i_lo])
        se = float(np.std(boot_diffs, ddof=1))
        # One-sided & two-sided bootstrap p-value testing H0: diff >= 0 (High-Hub not deeper than Low-Hub)
        p_one = float(np.mean(boot_diffs >= 0.0))
        p_two = float(2.0 * min(p_one, 1.0 - p_one))
        out[lbl] = {
            "es_high": round(es5(arr[:, i_hi]), 2),
            "es_low": round(es5(arr[:, i_lo]), 2),
            "es_diff_high_minus_low": round(obs_diff, 3),
            "boot_se": round(se, 3),
            "boot_p_onesided": round(p_one, 4),
            "boot_p_twosided": round(p_two, 4),
        }
    return out


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    res = {
        "diebold_mariano": run_dm_tests(panel),
        "quantile_twfe": run_quantile_twfe(panel),
        "es_block_bootstrap": run_es_bootstrap(panel),
    }
    out_path = OUT_DIR / "micro_tests_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
