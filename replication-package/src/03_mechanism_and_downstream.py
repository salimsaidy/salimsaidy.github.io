"""
Stage 3: Causal Mechanisms (Two-Way FE DiD & Jordà Local Projections) and
Downstream Economic Validation (Turkey 5Y Sovereign CDS & OOS Tail Portfolio)
(Gaps 5 & 6).

Outputs:
    outputs/mechanism_and_downstream_results.json
    outputs/table3_mechanism_did_lp.tex
    outputs/table4_downstream_cds_portfolio.tex
    outputs/fig6_mechanism_irf_and_cds.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"


def twoway_cluster_ols(y: np.ndarray, X: pd.DataFrame, g1: pd.Series, g2: pd.Series) -> dict:
    """OLS with Cameron-Gelbach-Miller two-way clustered standard errors."""
    model = sm.OLS(y, X).fit()
    # One-way clusters and intersection cluster
    v1 = model.get_robustcov_results(cov_type="cluster", groups=g1.values).cov_params()
    v2 = model.get_robustcov_results(cov_type="cluster", groups=g2.values).cov_params()
    g12 = g1.astype(str) + "__" + g2.astype(str)
    v12 = model.get_robustcov_results(cov_type="cluster", groups=g12.values).cov_params()
    cov_2w = v1 + v2 - v12
    # Guard negative diagonal from finite-sample cluster subtraction
    diag_cov = np.maximum(np.diag(cov_2w), np.maximum(np.diag(v1), np.diag(v2)))
    se_2w = np.sqrt(diag_cov)
    params = model.params
    tstats = params.values / se_2w
    from scipy.stats import t as t_dist
    df_resid = max(min(g1.nunique(), g2.nunique()) - 1, 10)
    pvals = 2.0 * (1.0 - t_dist.cdf(np.abs(tstats), df=df_resid))
    return {
        "params": params.to_dict(),
        "se": dict(zip(X.columns, se_2w)),
        "tstat": dict(zip(X.columns, tstats)),
        "pval": dict(zip(X.columns, pvals)),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "n_obs": int(model.nobs),
    }


def run_did_mechanisms(panel: pd.DataFrame, own: pd.DataFrame) -> dict:
    q05 = panel[panel["quantile"] == 0.05].copy()
    q05 = q05.merge(own[["Instrument", "is_bank_affiliated"]], on="Instrument", how="left")
    q05["is_bank_affiliated"] = q05["is_bank_affiliated"].fillna(0).astype(int)
    q05["is_corp"] = (q05["Group"] == "Corporate").astype(int)
    q05["tight"] = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= "2025Q1")).astype(int)
    q05["post_tight"] = (q05["Quarter"] >= "2025Q2").astype(int)
    bddk_exempt = ["ISFIN.IS", "GARFA.IS"]  # supervised by BDDK, inflation accounting was never applied
    q05["ias29_nonbank"] = ((q05["Quarter"] >= "2023Q4") & (q05["Group"] != "Bank") & ~q05["Instrument"].isin(bddk_exempt)).astype(int)

    # Interaction terms (Banks omitted as reference group under Firm + Quarter FE)
    q05["corp_x_tight"] = q05["is_corp"] * q05["tight"]
    q05["fintech_x_tight"] = q05["is_fintech"] * q05["tight"]
    q05["corp_x_post"] = q05["is_corp"] * q05["post_tight"]
    q05["fintech_x_post"] = q05["is_fintech"] * q05["post_tight"]

    # Demeaned controls for clean interaction interpretation
    for c in ["leverage_lag1", "q_turnover_lag1", "log_mcap_lag1", "roa_lag1", "opex_intensity_lag1"]:
        q05[c] = q05[c].fillna(q05[c].median())
    q05["lev_c"] = q05["leverage_lag1"] - q05["leverage_lag1"].mean()
    q05["turn_c"] = (q05["q_turnover_lag1"] - q05["q_turnover_lag1"].mean()) * 100.0  # in % daily turnover
    q05["lev_x_tight"] = q05["lev_c"] * q05["tight"]
    q05["turn_x_tight"] = q05["turn_c"] * q05["tight"]

    firm_fe = pd.get_dummies(q05["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(q05["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)

    # Model 1: Pure Two-Way FE DiD Regime Shift (Corporates & FinTechs vs. Banks)
    X1 = pd.concat([
        pd.Series(1.0, index=q05.index, name="const"),
        q05[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]],
        firm_fe, qtr_fe,
    ], axis=1)
    m1 = twoway_cluster_ols(q05["NET"].values, X1, q05["Instrument"], q05["Quarter"])

    # Model 2: Two-Way FE DiD + Balance-Sheet & Liquidity Channels
    X2 = pd.concat([
        pd.Series(1.0, index=q05.index, name="const"),
        q05[[
            "corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post",
            "lev_c", "turn_c", "lev_x_tight", "turn_x_tight",
            "roa_lag1", "opex_intensity_lag1", "log_mcap_lag1", "ias29_nonbank",
        ]],
        firm_fe, qtr_fe,
    ], axis=1)
    m2 = twoway_cluster_ols(q05["NET"].values, X2, q05["Instrument"], q05["Quarter"])

    # Model 3: Within FinTech/Brokerage Group — Bank-Affiliated vs. Independent
    ft = q05[q05["Group"] == "FinTech_Brokerage"].copy()
    ft["bankaff_x_tight"] = ft["is_bank_affiliated"] * ft["tight"]
    ft["bankaff_x_post"] = ft["is_bank_affiliated"] * ft["post_tight"]
    ft_fe = pd.get_dummies(ft["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    ft_qfe = pd.get_dummies(ft["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X3 = pd.concat([
        pd.Series(1.0, index=ft.index, name="const"),
        ft[["bankaff_x_tight", "bankaff_x_post", "lev_c", "turn_c", "log_mcap_lag1"]],
        ft_fe, ft_qfe,
    ], axis=1)
    m3 = twoway_cluster_ols(ft["NET"].values, X3, ft["Instrument"], ft["Quarter"])

    def keep_key(res: dict, keys: list[str]) -> dict:
        return {
            "n_obs": res["n_obs"],
            "r2": round(res["r2"], 4),
            "r2_adj": round(res["r2_adj"], 4),
            "coefs": {
                k: {
                    "beta": round(float(res["params"][k]), 3),
                    "se": round(float(res["se"][k]), 3),
                    "t": round(float(res["tstat"][k]), 2),
                    "p": round(float(res["pval"][k]), 4),
                }
                for k in keys if k in res["params"]
            },
        }

    return {
        "model1_twfe_regime": keep_key(m1, ["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]),
        "model2_twfe_channels": keep_key(m2, [
            "corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post",
            "lev_c", "turn_c", "lev_x_tight", "turn_x_tight", "ias29_nonbank",
        ]),
        "model3_fintech_bank_affiliated": keep_key(m3, ["bankaff_x_tight", "bankaff_x_post", "lev_c", "turn_c"]),
    }


def run_local_projections(panel: pd.DataFrame) -> dict:
    """Jordà Local Projections: dynamic response of NET_{i,t+h} - NET_{i,t-1} to +10pp CBRT rate shock."""
    q05 = panel[panel["quantile"] == 0.05].sort_values(["Instrument", "Quarter"]).copy()
    q05["d_rate_10pp"] = q05.groupby("Instrument")["cbrt_policy_rate"].diff() / 10.0
    q05["net_lag1"] = q05.groupby("Instrument")["NET"].shift(1)
    q05["d_rate_x_corp"] = q05["d_rate_10pp"] * (q05["Group"] == "Corporate").astype(float)
    q05["d_rate_x_fintech"] = q05["d_rate_10pp"] * (q05["Group"] == "FinTech_Brokerage").astype(float)

    irf_rows = []
    for h in range(0, 5):
        q05[f"net_lead_{h}"] = q05.groupby("Instrument")["NET"].shift(-h)
        q05["y_lp"] = q05[f"net_lead_{h}"] - q05["net_lag1"]
        sub = q05.dropna(subset=["y_lp", "d_rate_10pp", "net_lag1", "q_realized_vol_lag1"]).copy()
        fe = pd.get_dummies(sub["Instrument"], prefix="FE", drop_first=True, dtype=float)
        X = pd.concat([
            pd.Series(1.0, index=sub.index, name="const"),
            sub[["d_rate_10pp", "d_rate_x_corp", "d_rate_x_fintech", "net_lag1", "q_realized_vol_lag1", "cpi_yoy", "usdtry_vol"]],
            fe,
        ], axis=1)
        fit = sm.OLS(sub["y_lp"].values, X).fit(cov_type="cluster", cov_kwds={"groups": sub["Instrument"].values})
        cov = fit.cov_params()

        # Marginal effects for Bank (base), Corporate (base + corp), FinTech (base + fintech)
        for grp, add_col in [("Bank", None), ("Corporate", "d_rate_x_corp"), ("FinTech_Brokerage", "d_rate_x_fintech")]:
            b = float(fit.params["d_rate_10pp"])
            var_b = float(cov.loc["d_rate_10pp", "d_rate_10pp"])
            if add_col is not None:
                b += float(fit.params[add_col])
                var_b += float(cov.loc[add_col, add_col] + 2.0 * cov.loc["d_rate_10pp", add_col])
            se = float(np.sqrt(max(var_b, 1e-12)))
            irf_rows.append({"h": h, "Group": grp, "irf": round(b, 3), "se": round(se, 3)})

    return {"irf": irf_rows}


def run_downstream_cds_and_portfolio(panel: pd.DataFrame) -> dict:
    # 1. Macro-Systemic Link: TCI(q=0.05) vs Turkey 5Y CDS & BIST-100 5% Expected Shortfall
    tci = pd.read_csv(OUT_DIR / "qvar_tci_timeseries.csv", parse_dates=["Date"])
    tci_tw = pd.read_csv(OUT_DIR / "qvar_robustness_tci.csv", parse_dates=["Date"])
    cds = pd.read_csv(DATA_DIR / "turkey_cds_5y.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])

    tci05_q = tci[tci["quantile"] == 0.05].groupby("Quarter", as_index=False)[["TCI", "NET_Bank_mean", "NET_Corp_mean", "NET_FinTech_mean"]].mean()
    tw05_q = tci_tw[(tci_tw["spec"] == "tail_weighted") & (tci_tw["quantile"] == 0.05)].groupby("Quarter", as_index=False)["TCI"].mean().rename(columns={"TCI": "TCI_tw"})

    cds_q = cds.groupby("Quarter", as_index=False)["CDS_5Y_Spread"].mean()
    macro["XU100_ret"] = 100.0 * np.log(macro["XU100"]).diff()
    xu_q = (
        macro.dropna(subset=["XU100_ret"])
        .groupby("Quarter", as_index=False)
        .agg(
            XU100_ES5=("XU100_ret", lambda s: float(s[s <= np.quantile(s, 0.05)].mean())),
            CBRT_PolicyRate=("CBRT_PolicyRate", "mean"),
            CPI_YoY=("CPI_YoY", "mean"),
            USDTRY_Vol20d=("USDTRY_Vol20d", "mean"),
        )
    )

    m_q = tci05_q.merge(tw05_q, on="Quarter").merge(cds_q, on="Quarter").merge(xu_q, on="Quarter").sort_values("Quarter").reset_index(drop=True)
    m_q["CDS_lag1"] = m_q["CDS_5Y_Spread"].shift(1)
    m_q["TCI_tw_lag1"] = m_q["TCI_tw"].shift(1)
    m_q["NET_Corp_lag1"] = m_q["NET_Corp_mean"].shift(1)
    m_q["d_CDS"] = m_q["CDS_5Y_Spread"] - m_q["CDS_lag1"]

    # HAC regression: CDS_t on TCI_tw_lag1 + macro controls + CDS_lag1
    reg_cds = m_q.dropna(subset=["CDS_lag1", "TCI_tw_lag1"]).copy()
    X_cds = sm.add_constant(reg_cds[["TCI_tw_lag1", "CDS_lag1", "CBRT_PolicyRate", "CPI_YoY", "USDTRY_Vol20d"]])
    fit_cds = sm.OLS(reg_cds["CDS_5Y_Spread"].values, X_cds).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

    # HAC regression: Contemporaneous & predictive XU100_ES5 (tail crash severity, negative = worse) on TCI_tw_lag1
    reg_es = m_q.dropna(subset=["TCI_tw_lag1"]).copy()
    X_es = sm.add_constant(reg_es[["TCI_tw_lag1", "CBRT_PolicyRate", "USDTRY_Vol20d"]])
    fit_es = sm.OLS(reg_es["XU100_ES5"].values, X_es).fit(cov_type="HAC", cov_kwds={"maxlags": 2})

    # 2. Out-of-Sample Firm Crash Risk & Tail-Spillover-Mitigated Portfolio (2022Q1-2026Q3)
    q05 = panel[panel["quantile"] == 0.05].copy()
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    quarters = sorted(q05["Quarter"].unique())
    test_quarters = quarters[12:]  # 2022Q1-2026Q3
    oos_preds = []
    for tq in test_quarters:
        tr = q05[q05["Quarter"] < tq]
        te = q05[q05["Quarter"] == tq].copy()
        mdl = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            min_child_weight=5, random_state=42, n_jobs=4,
        )
        mdl.fit(tr[feat_cols], tr["NET"].values)
        te["NET_hat"] = mdl.predict(te[feat_cols])
        oos_preds.append(te[["Instrument", "Quarter", "Group", "NET", "NET_hat"]])
    pred_df = pd.concat(oos_preds, ignore_index=True)

    # Realized daily returns in test quarters (2022Q1-2026Q3)
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    ret_d = 100.0 * np.log(px).diff().dropna()
    fx = macro.set_index("Date")["USDTRY"].reindex(px.index).ffill().bfill()
    ret_fx = 100.0 * np.log(fx).diff().reindex(ret_d.index).fillna(0.0)
    ret_d_usd = ret_d.sub(ret_fx, axis=0)

    ret_d_long = ret_d.stack().rename("ret_try").reset_index()
    ret_d_long["ret_usd"] = ret_d_usd.stack().values
    ret_d_long["Quarter"] = ret_d_long["Date"].dt.to_period("Q").astype(str)

    # Firm-quarter realized crash risk (5% ES and worst daily drop)
    firm_crash = (
        ret_d_long.groupby(["Instrument", "Quarter"], as_index=False)
        .agg(
            firm_es5_try=("ret_try", lambda s: float(s[s <= np.quantile(s, 0.05)].mean())),
            firm_min_try=("ret_try", "min"),
            firm_vol=("ret_try", lambda s: float(s.std() * np.sqrt(252))),
        )
    )
    crash_m = pred_df.merge(firm_crash, on=["Instrument", "Quarter"], how="inner")
    crash_m["NET_hat_z"] = (crash_m["NET_hat"] - crash_m["NET_hat"].mean()) / crash_m["NET_hat"].std()
    X_cr = sm.add_constant(crash_m[["NET_hat_z"]])
    fit_cr = sm.OLS(crash_m["firm_es5_try"].values, X_cr).fit(cov_type="cluster", cov_kwds={"groups": crash_m["Quarter"].values})

    # Daily OOS Portfolio Backtest (rebalanced quarterly strictly from NET_hat)
    port_rows = []
    for tq in test_quarters:
        sub_p = pred_df[pred_df["Quarter"] == tq]
        med = sub_p["NET_hat"].median()
        low_rics = sub_p[sub_p["NET_hat"] <= med]["Instrument"].tolist()
        high_rics = sub_p[sub_p["Quarter"] == tq][sub_p["NET_hat"] > med]["Instrument"].tolist()
        all_rics = sub_p["Instrument"].tolist()

        d_sub = ret_d[ret_d.index.to_period("Q").astype(str) == tq]
        d_sub_usd = ret_d_usd.reindex(d_sub.index)
        for dt in d_sub.index:
            port_rows.append({
                "Date": dt,
                "ew_try": float(d_sub.loc[dt, all_rics].mean()),
                "low_hub_try": float(d_sub.loc[dt, low_rics].mean()),
                "high_hub_try": float(d_sub.loc[dt, high_rics].mean()),
                "ew_usd": float(d_sub_usd.loc[dt, all_rics].mean()),
                "low_hub_usd": float(d_sub_usd.loc[dt, low_rics].mean()),
                "high_hub_usd": float(d_sub_usd.loc[dt, high_rics].mean()),
            })
    port_df = pd.DataFrame(port_rows).sort_values("Date").reset_index(drop=True)

    def perf_stats(s: pd.Series) -> dict:
        r = s.values / 100.0
        ann_ret = float(np.mean(r) * 252 * 100.0)
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(252) * 100.0)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        down = r[r < 0]
        down_vol = float(np.std(down, ddof=1) * np.sqrt(252) * 100.0) if len(down) > 1 else ann_vol
        sortino = ann_ret / down_vol if down_vol > 0 else 0.0
        cum = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak) * 100.0)
        es5 = float(np.mean(s[s <= np.quantile(s, 0.05)]))
        return {
            "ann_ret_pct": round(ann_ret, 2),
            "ann_vol_pct": round(ann_vol, 2),
            "sharpe": round(sharpe, 3),
            "sortino": round(sortino, 3),
            "max_drawdown_pct": round(mdd, 2),
            "daily_es5_pct": round(es5, 2),
        }

    port_stats = {k: perf_stats(port_df[k]) for k in ["ew_try", "low_hub_try", "high_hub_try", "ew_usd", "low_hub_usd", "high_hub_usd"]}

    return {
        "cds_regression": {
            "n_q": int(fit_cds.nobs),
            "r2": round(float(fit_cds.rsquared), 4),
            "tci_tw_lag1_beta": round(float(fit_cds.params["TCI_tw_lag1"]), 3),
            "tci_tw_lag1_p": round(float(fit_cds.pvalues["TCI_tw_lag1"]), 4),
            "corr_tci_tw_cds": round(float(m_q["TCI_tw"].corr(m_q["CDS_5Y_Spread"])), 4),
        },
        "xu100_es5_regression": {
            "n_q": int(fit_es.nobs),
            "r2": round(float(fit_es.rsquared), 4),
            "tci_tw_lag1_beta": round(float(fit_es.params["TCI_tw_lag1"]), 3),
            "tci_tw_lag1_p": round(float(fit_es.pvalues["TCI_tw_lag1"]), 4),
        },
        "firm_crash_oos_prediction": {
            "n_obs": int(fit_cr.nobs),
            "net_hat_z_beta_on_es5": round(float(fit_cr.params["NET_hat_z"]), 3),
            "net_hat_z_p": round(float(fit_cr.pvalues["NET_hat_z"]), 4),
        },
        "oos_portfolio": port_stats,
        "m_q": m_q,
        "port_df": port_df,
    }


def plot_fig6(lp_res: dict, down_res: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Jordà Local Projections (+10pp CBRT Tightening Shock)
    ax1 = axes[0]
    irf_df = pd.DataFrame(lp_res["irf"])
    styles = {
        "Bank": ("#1e3a8a", "-", "Banks"),
        "Corporate": ("#059669", "--", "BIST-30 Corporates"),
        "FinTech_Brokerage": ("#dc2626", "-.", "FinTech / Brokerages"),
    }
    for grp, (col, ls, lbl) in styles.items():
        sub = irf_df[irf_df["Group"] == grp].sort_values("h")
        ax1.plot(sub["h"], sub["irf"], color=col, ls=ls, lw=2.0, marker="o", label=lbl)
        ax1.fill_between(sub["h"], sub["irf"] - 1.645 * sub["se"], sub["irf"] + 1.645 * sub["se"], color=col, alpha=0.12)
    ax1.axhline(0.0, color="black", ls=":", lw=0.9)
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xlabel("Horizon h (Quarters After +10 pp Rate Shock)", fontsize=9.5)
    ax1.set_ylabel("Cumulative ΔNET Spillover (pp)", fontsize=9.5)
    ax1.set_title("A. Jordà Local Projection: +10 pp CBRT Shock\n(90% Clustered Confidence Bands)", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="best", fontsize=8.8)
    ax1.grid(alpha=0.25)

    # Panel B: Tail-Weighted TCI vs Turkey 5Y Sovereign CDS
    ax2 = axes[1]
    m_q = down_res["m_q"].copy()
    m_q["QDate"] = pd.PeriodIndex(m_q["Quarter"], freq="Q").to_timestamp(how="end")
    l1 = ax2.plot(m_q["QDate"], m_q["TCI_tw"], color="#b91c1c", lw=2.0, label="Tail-Weighted TCI (q=0.05, %)")
    ax2.set_ylabel("Tail-Weighted TCI (%)", color="#b91c1c", fontsize=9.5)
    ax2b = ax2.twinx()
    l2 = ax2b.plot(m_q["QDate"], m_q["CDS_5Y_Spread"], color="#1d4ed8", lw=1.8, ls="--", label="Turkey 5Y Sovereign CDS (bps)")
    ax2b.set_ylabel("Turkey 5Y Sovereign CDS (bps)", color="#1d4ed8", fontsize=9.5)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=8.3)
    ax2.set_title(f"B. Tail Connectedness vs. Sovereign CDS\n(Quarterly r = {down_res['cds_regression']['corr_tci_tw_cds']:.2f})",
                  fontsize=10.8, fontweight="bold")
    ax2.grid(alpha=0.25)

    # Panel C: OOS Tail-Mitigated vs High-Hub USD Cumulative Wealth (2022Q1-2026Q3)
    ax3 = axes[2]
    pdf = down_res["port_df"]
    for col, c, ls, lbl in [
        ("low_hub_usd", "#059669", "-", "Low-Predicted-Hub Portfolio (USD)"),
        ("ew_usd", "#1d4ed8", "--", "Equal-Weight BIST-36 (USD)"),
        ("high_hub_usd", "#dc2626", ":", "High-Predicted-Hub Portfolio (USD)"),
    ]:
        wealth = 100.0 * np.cumprod(1.0 + pdf[col].values / 100.0)
        ax3.plot(pdf["Date"], wealth, color=c, ls=ls, lw=1.9, label=lbl)
    ax3.set_title("C. Out-of-Sample USD Cumulative Wealth\n(Quarterly Rebalanced on Lagged XGBoost NET_hat)", fontsize=10.8, fontweight="bold")
    ax3.set_ylabel("Portfolio Index (2022-01 = 100, USD)", fontsize=9.5)
    ax3.legend(loc="upper left", fontsize=8.3)
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig6_mechanism_irf_and_cds.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_tables(did_res: dict, down_res: dict) -> None:
    # Table 3: Two-Way FE DiD Mechanisms
    m1 = did_res["model1_twfe_regime"]["coefs"]
    m2 = did_res["model2_twfe_channels"]["coefs"]
    m3 = did_res["model3_fintech_bank_affiliated"]["coefs"]

    def fmt_cell(d: dict, key: str) -> str:
        if key not in d:
            return "--"
        c = d[key]
        stars = "***" if c["p"] < 0.01 else ("**" if c["p"] < 0.05 else ("*" if c["p"] < 0.10 else ""))
        return f"{c['beta']:+.2f}{stars} ({c['se']:.2f})"

    t3 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Two-Way Fixed Effects Mechanism Regressions (Dependent Variable: $\text{NET}_{i,t}^{q=0.05}$)}",
        r"\label{tab:mechanism_did}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Regressor (Two-Way Clustered SEs) & (1) Regime DiD & (2) + Channels & (3) FinTech Ownership \\",
        r"\midrule",
        f"Corporate $\\times$ Tightening & {fmt_cell(m1, 'corp_x_tight')} & {fmt_cell(m2, 'corp_x_tight')} & -- \\\\",
        f"FinTech $\\times$ Tightening & {fmt_cell(m1, 'fintech_x_tight')} & {fmt_cell(m2, 'fintech_x_tight')} & -- \\\\",
        f"Corporate $\\times$ Post-Tightening & {fmt_cell(m1, 'corp_x_post')} & {fmt_cell(m2, 'corp_x_post')} & -- \\\\",
        f"FinTech $\\times$ Post-Tightening & {fmt_cell(m1, 'fintech_x_post')} & {fmt_cell(m2, 'fintech_x_post')} & -- \\\\",
        f"Leverage ($t-1$) $\\times$ Tightening & -- & {fmt_cell(m2, 'lev_x_tight')} & -- \\\\",
        f"Turnover ($t-1$) $\\times$ Tightening & -- & {fmt_cell(m2, 'turn_x_tight')} & -- \\\\",
        f"IAS-29 Non-Bank Indicator & -- & {fmt_cell(m2, 'ias29_nonbank')} & -- \\\\",
        f"Bank-Affiliated $\\times$ Tightening & -- & -- & {fmt_cell(m3, 'bankaff_x_tight')} \\\\",
        f"Bank-Affiliated $\\times$ Post-Tightening & -- & -- & {fmt_cell(m3, 'bankaff_x_post')} \\\\",
        r"\midrule",
        r"Firm \& Quarter FE & Yes & Yes & Yes \\",
        f"Observations & {did_res['model1_twfe_regime']['n_obs']} & {did_res['model2_twfe_channels']['n_obs']} & {did_res['model3_fintech_bank_affiliated']['n_obs']} \\\\",
        f"$R^2$ & {did_res['model1_twfe_regime']['r2']:.3f} & {did_res['model2_twfe_channels']['r2']:.3f} & {did_res['model3_fintech_bank_affiliated']['r2']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (OUT_DIR / "table3_mechanism_did_lp.tex").write_text("\n".join(t3), encoding="utf-8")

    # Table 4: OOS Portfolio & Downstream CDS Summary
    p = down_res["oos_portfolio"]
    t4 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Out-of-Sample Tail-Spillover Portfolio Performance (2022Q1--2026Q3)}",
        r"\label{tab:downstream_portfolio}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Portfolio (Quarterly Rebalanced on $\widehat{\text{NET}}_{t-1}$) & Ann. Ret (\%) & Ann. Vol (\%) & Sharpe & Sortino & Max DD (\%) & Daily 5\% ES (\%) \\",
        r"\midrule",
        f"Low-Predicted-Hub (USD) & {p['low_hub_usd']['ann_ret_pct']:.2f} & {p['low_hub_usd']['ann_vol_pct']:.2f} & {p['low_hub_usd']['sharpe']:.3f} & {p['low_hub_usd']['sortino']:.3f} & {p['low_hub_usd']['max_drawdown_pct']:.2f} & {p['low_hub_usd']['daily_es5_pct']:.2f} \\\\",
        f"Equal-Weight BIST-36 (USD) & {p['ew_usd']['ann_ret_pct']:.2f} & {p['ew_usd']['ann_vol_pct']:.2f} & {p['ew_usd']['sharpe']:.3f} & {p['ew_usd']['sortino']:.3f} & {p['ew_usd']['max_drawdown_pct']:.2f} & {p['ew_usd']['daily_es5_pct']:.2f} \\\\",
        f"High-Predicted-Hub (USD) & {p['high_hub_usd']['ann_ret_pct']:.2f} & {p['high_hub_usd']['ann_vol_pct']:.2f} & {p['high_hub_usd']['sharpe']:.3f} & {p['high_hub_usd']['sortino']:.3f} & {p['high_hub_usd']['max_drawdown_pct']:.2f} & {p['high_hub_usd']['daily_es5_pct']:.2f} \\\\",
        r"\midrule",
        f"Low-Predicted-Hub (TRY) & {p['low_hub_try']['ann_ret_pct']:.2f} & {p['low_hub_try']['ann_vol_pct']:.2f} & {p['low_hub_try']['sharpe']:.3f} & {p['low_hub_try']['sortino']:.3f} & {p['low_hub_try']['max_drawdown_pct']:.2f} & {p['low_hub_try']['daily_es5_pct']:.2f} \\\\",
        f"Equal-Weight BIST-36 (TRY) & {p['ew_try']['ann_ret_pct']:.2f} & {p['ew_try']['ann_vol_pct']:.2f} & {p['ew_try']['sharpe']:.3f} & {p['ew_try']['sortino']:.3f} & {p['ew_try']['max_drawdown_pct']:.2f} & {p['ew_try']['daily_es5_pct']:.2f} \\\\",
        f"High-Predicted-Hub (TRY) & {p['high_hub_try']['ann_ret_pct']:.2f} & {p['high_hub_try']['ann_vol_pct']:.2f} & {p['high_hub_try']['sharpe']:.3f} & {p['high_hub_try']['sortino']:.3f} & {p['high_hub_try']['max_drawdown_pct']:.2f} & {p['high_hub_try']['daily_es5_pct']:.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (OUT_DIR / "table4_downstream_cds_portfolio.tex").write_text("\n".join(t4), encoding="utf-8")


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    own = pd.read_csv(DATA_DIR / "bist_ownership_meta.csv")

    did_res = run_did_mechanisms(panel, own)
    lp_res = run_local_projections(panel)
    down_res = run_downstream_cds_and_portfolio(panel)

    plot_fig6(lp_res, down_res)
    write_tables(did_res, down_res)

    payload = {
        "did_mechanisms": did_res,
        "local_projections": lp_res,
        "cds_regression": down_res["cds_regression"],
        "xu100_es5_regression": down_res["xu100_es5_regression"],
        "firm_crash_oos_prediction": down_res["firm_crash_oos_prediction"],
        "oos_portfolio": down_res["oos_portfolio"],
    }
    with open(OUT_DIR / "mechanism_and_downstream_results.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print("\n=== Stage 3 Mechanism & Downstream Summary ===")
    print("DiD Model 1 (Two-Way FE):", json.dumps(did_res["model1_twfe_regime"], indent=2))
    print("DiD Model 2 (+ Channels):", json.dumps(did_res["model2_twfe_channels"], indent=2))
    print("DiD Model 3 (FinTech Bank-Affiliated):", json.dumps(did_res["model3_fintech_bank_affiliated"], indent=2))
    print("CDS Regression:", down_res["cds_regression"])
    print("XU100 ES5 Regression:", down_res["xu100_es5_regression"])
    print("OOS Firm Crash Prediction:", down_res["firm_crash_oos_prediction"])
    print("OOS Portfolio Stats:", json.dumps(down_res["oos_portfolio"], indent=2))


if __name__ == "__main__":
    main()
