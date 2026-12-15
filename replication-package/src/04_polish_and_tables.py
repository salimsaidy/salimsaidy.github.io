"""
Stage 4: Publication Polish — Quantile Network Matrices (q=0.05, 0.50, 0.95),
Stationary Log-Volatility QVAR, Factor-Adjusted Portfolio Alphas (CAPM + SMB),
and Table 5 (Robustness Summary).

Outputs:
    outputs/qvar_pairwise_q05_full.csv
    outputs/qvar_pairwise_q50_full.csv
    outputs/qvar_pairwise_q95_full.csv
    outputs/polish_metrics.json
    outputs/table4_downstream_cds_portfolio.tex
    outputs/table5_robustness_summary.tex
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.linear_model import QuantileRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"


def _fit_theta_task(task: tuple) -> tuple:
    idx, Y, q, alpha, horizon, tail_weighted = task
    T, N = Y.shape
    mu = Y.mean(axis=0)
    sd = np.where(Y.std(axis=0) < 1e-8, 1.0, Y.std(axis=0))
    Z = (Y - mu) / sd
    Z_lag, Z_dep = Z[:-1], Z[1:]

    Phi = np.zeros((N, N), dtype=np.float64)
    inter = np.zeros(N, dtype=np.float64)
    for i in range(N):
        qr = QuantileRegressor(quantile=q, alpha=alpha, solver="highs").fit(Z_lag, Z_dep[:, i])
        Phi[i] = qr.coef_
        inter[i] = qr.intercept_

    U = Z_dep - (inter[None, :] + Z_lag @ Phi.T)
    if tail_weighted and q != 0.50:
        mkt = Z_dep.mean(axis=1)
        w = np.where(mkt <= np.quantile(mkt, 0.25), 1.0, 0.15) if q < 0.50 else np.where(mkt >= np.quantile(mkt, 0.75), 1.0, 0.15)
        w = w / w.sum()
        Uw = U - np.average(U, axis=0, weights=w)
        Sigma = (Uw.T @ (Uw * w[:, None])) * (len(Uw) / max(len(Uw) - N - 1, 1)) + 1e-8 * np.eye(N)
    else:
        Uc = U - U.mean(axis=0)
        Sigma = (Uc.T @ Uc) / max(len(Uc) - N - 1, 1) + 1e-8 * np.eye(N)

    max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi))))
    A = np.zeros((horizon, N, N), dtype=np.float64)
    A[0] = np.eye(N)
    for h in range(1, horizon):
        A[h] = Phi @ A[h - 1]

    ds = np.maximum(np.diag(Sigma), 1e-10)
    numer = np.zeros((N, N), dtype=np.float64)
    denom = np.zeros(N, dtype=np.float64)
    for h in range(horizon):
        AS = A[h] @ Sigma
        numer += AS ** 2
        denom += np.sum(AS * A[h], axis=1)

    theta = numer / (denom[:, None] * ds[None, :])
    theta = (theta / np.maximum(theta.sum(axis=1, keepdims=True), 1e-12)) * 100.0
    return idx, q, theta, max_eig


def compute_quantile_networks_and_logvol() -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    rics = uni["Instrument"].tolist()
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[rics]
    ret = 100.0 * np.log(px).diff().dropna()

    eval_idx = list(range(219, len(ret), 10))
    if eval_idx[-1] != len(ret) - 1:
        eval_idx.append(len(ret) - 1)

    workers = min(12, os.cpu_count() or 4)
    Y_ret = ret.values
    tasks_net = [(idx, Y_ret[idx - 219 : idx + 1], q, 0.012, 10, True) for idx in eval_idx for q in (0.05, 0.50, 0.95)]
    print(f"Computing tail-weighted quantile networks ({len(tasks_net)} fits)...")
    thetas = {0.05: [], 0.50: [], 0.95: []}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, q, th, _ in ex.map(_fit_theta_task, tasks_net, chunksize=10):
            thetas[q].append(th)

    for q, lbl in [(0.05, "q05"), (0.50, "q50"), (0.95, "q95")]:
        avg_th = np.mean(thetas[q], axis=0)
        pd.DataFrame(avg_th, index=rics, columns=rics).to_csv(OUT_DIR / f"qvar_pairwise_{lbl}_full.csv")
    print("Saved qvar_pairwise_{q05,q50,q95}_full.csv")

    # Stationary log(1 + |r_t|) volatility QVAR
    Y_lvol = np.log1p(np.abs(Y_ret))
    tasks_vol = [(idx, Y_lvol[idx - 219 : idx + 1], q, 0.020, 10, False) for idx in eval_idx for q in (0.05, 0.50, 0.95)]
    print(f"Computing stationary log-volatility QVAR ({len(tasks_vol)} fits)...")
    vol_stats = {0.05: [], 0.50: [], 0.95: []}
    vol_eigs = {0.05: [], 0.50: [], 0.95: []}
    vol_fq_rows = []
    dates = ret.index
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, q, th, meig in ex.map(_fit_theta_task, tasks_vol, chunksize=10):
            off = th.copy()
            np.fill_diagonal(off, 0.0)
            from_v = off.sum(axis=1)
            to_v = off.sum(axis=0)
            net_v = to_v - from_v
            vol_stats[q].append(float(from_v.mean()))
            vol_eigs[q].append(meig)
            qtr = dates[idx].to_period("Q").strftime("%YQ%q")
            for j, r in enumerate(rics):
                vol_fq_rows.append({"Instrument": r, "Quarter": qtr, "quantile": q, "NET": float(net_v[j])})

    vol_fq = pd.DataFrame(vol_fq_rows).groupby(["Instrument", "Quarter", "quantile"], as_index=False)["NET"].mean()
    base_fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    m = base_fq[base_fq["quantile"] == 0.05][["Instrument", "Quarter", "NET"]].merge(
        vol_fq[vol_fq["quantile"] == 0.05][["Instrument", "Quarter", "NET"]],
        on=["Instrument", "Quarter"], suffixes=("_base", "_lvol")
    )
    r_sp, _ = spearmanr(m["NET_base"], m["NET_lvol"])

    return {
        "logvol_tci": {
            str(q): {
                "mean": round(float(np.mean(vol_stats[q])), 2),
                "min": round(float(np.min(vol_stats[q])), 2),
                "max": round(float(np.max(vol_stats[q])), 2),
                "max_eig_max": round(float(np.max(vol_eigs[q])), 3),
            }
            for q in (0.05, 0.50, 0.95)
        },
        "logvol_spearman_vs_base": round(float(r_sp), 4),
    }


def compute_factor_alphas() -> dict:
    """Test CAPM (.XU100) and 2-Factor (Market + Size SMB) alphas on High/Low/HML OOS portfolios."""
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date")

    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    mc = prices.pivot(index="Date", columns="Instrument", values="CompanyMarketCap").sort_index().ffill()
    ret_d = 100.0 * np.log(px).diff().dropna()

    fx = macro["USDTRY"].reindex(px.index).ffill().bfill()
    ret_fx = 100.0 * np.log(fx).diff().reindex(ret_d.index).fillna(0.0)
    ret_d_usd = ret_d.sub(ret_fx, axis=0)

    xu100_try = 100.0 * np.log(macro["XU100"].reindex(px.index).ffill()).diff().reindex(ret_d.index).fillna(0.0)
    xu100_usd = xu100_try - ret_fx

    # Rebuild expanding-window OOS NET_hat (2022Q1-2026Q3)
    q05 = panel[panel["quantile"] == 0.05].copy()
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    quarters = sorted(q05["Quarter"].unique())
    test_quarters = quarters[12:]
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
        oos_preds.append(te[["Instrument", "Quarter", "NET_hat", "log_mcap_lag1"]])
    pred_df = pd.concat(oos_preds, ignore_index=True)

    rows = []
    for tq in test_quarters:
        sub_p = pred_df[pred_df["Quarter"] == tq]
        med_net = sub_p["NET_hat"].median()
        med_sz = sub_p["log_mcap_lag1"].median()
        low_r = sub_p[sub_p["NET_hat"] <= med_net]["Instrument"].tolist()
        high_r = sub_p[sub_p["NET_hat"] > med_net]["Instrument"].tolist()
        small_r = sub_p[sub_p["log_mcap_lag1"] <= med_sz]["Instrument"].tolist()
        big_r = sub_p[sub_p["log_mcap_lag1"] > med_sz]["Instrument"].tolist()
        all_r = sub_p["Instrument"].tolist()

        d_try = ret_d[ret_d.index.to_period("Q").astype(str) == tq]
        d_usd = ret_d_usd.reindex(d_try.index)
        for dt in d_try.index:
            rows.append({
                "Date": dt,
                "low_usd": float(d_usd.loc[dt, low_r].mean()),
                "high_usd": float(d_usd.loc[dt, high_r].mean()),
                "ew_usd": float(d_usd.loc[dt, all_r].mean()),
                "mkt_usd": float(xu100_usd.loc[dt]),
                "smb_usd": float(d_usd.loc[dt, small_r].mean() - d_usd.loc[dt, big_r].mean()),
                "low_try": float(d_try.loc[dt, low_r].mean()),
                "high_try": float(d_try.loc[dt, high_r].mean()),
                "ew_try": float(d_try.loc[dt, all_r].mean()),
                "mkt_try": float(xu100_try.loc[dt]),
                "smb_try": float(d_try.loc[dt, small_r].mean() - d_try.loc[dt, big_r].mean()),
            })
    df = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    df["hml_usd"] = df["high_usd"] - df["low_usd"]
    df["hml_try"] = df["high_try"] - df["low_try"]

    alpha_res = {}
    for ccy in ["usd", "try"]:
        for port in ["low", "ew", "high", "hml"]:
            y = df[f"{port}_{ccy}"].values
            X1 = sm.add_constant(df[[f"mkt_{ccy}"]])
            f1 = sm.OLS(y, X1).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            X2 = sm.add_constant(df[[f"mkt_{ccy}", f"smb_{ccy}"]])
            f2 = sm.OLS(y, X2).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            alpha_res[f"{port}_{ccy}"] = {
                "capm_alpha_ann": round(float(f1.params["const"] * 252.0), 2),
                "capm_t": round(float(f1.tvalues["const"]), 2),
                "capm_p": round(float(f1.pvalues["const"]), 4),
                "capm_beta": round(float(f1.params[f"mkt_{ccy}"]), 3),
                "two_fac_alpha_ann": round(float(f2.params["const"] * 252.0), 2),
                "two_fac_t": round(float(f2.tvalues["const"]), 2),
                "two_fac_p": round(float(f2.pvalues["const"]), 4),
                "two_fac_beta_mkt": round(float(f2.params[f"mkt_{ccy}"]), 3),
                "two_fac_beta_smb": round(float(f2.params[f"smb_{ccy}"]), 3),
            }
    return alpha_res


def write_updated_tables(logvol_res: dict, alpha_res: dict) -> None:
    # Update Table 4 with CAPM & 2-Factor alphas
    mech = json.loads((OUT_DIR / "mechanism_and_downstream_results.json").read_text(encoding="utf-8"))
    p = mech["oos_portfolio"]

    def star(pval: float) -> str:
        return "***" if pval < 0.01 else ("**" if pval < 0.05 else ("*" if pval < 0.10 else ""))

    t4 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Out-of-Sample Tail-Spillover Portfolio Performance and Factor-Adjusted Alphas (2022Q1--2026Q3)}",
        r"\label{tab:downstream_portfolio}",
        r"\small",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Portfolio ($\widehat{\text{NET}}_{t-1}$) & Ann. Ret & Ann. Vol & Sharpe & Max DD & 5\% ES & CAPM $\alpha$ & 2-Fac $\alpha$ & $\beta_{\text{Mkt}}$ \\",
        r"\midrule",
    ]
    row_specs = [
        ("Low-Predicted-Hub (USD)", "low_hub_usd", "low_usd"),
        ("Equal-Weight BIST-36 (USD)", "ew_usd", "ew_usd"),
        ("High-Predicted-Hub (USD)", "high_hub_usd", "high_usd"),
        ("High $-$ Low Hub Spread (USD)", None, "hml_usd"),
    ]
    for lbl, pk, ak in row_specs:
        a = alpha_res[ak]
        if pk is not None:
            s = p[pk]
            t4.append(
                f"{lbl} & {s['ann_ret_pct']:.2f}\\% & {s['ann_vol_pct']:.2f}\\% & {s['sharpe']:.3f} & "
                f"{s['max_drawdown_pct']:.2f}\\% & {s['daily_es5_pct']:.2f}\\% & "
                f"{a['capm_alpha_ann']:+.2f}\\%{star(a['capm_p'])} & {a['two_fac_alpha_ann']:+.2f}\\%{star(a['two_fac_p'])} & {a['two_fac_beta_mkt']:.2f} \\\\"
            )
        else:
            spread_ret = p["high_hub_usd"]["ann_ret_pct"] - p["low_hub_usd"]["ann_ret_pct"]
            t4.append(
                f"{lbl} & {spread_ret:+.2f}\\% & -- & -- & -- & -- & "
                f"{a['capm_alpha_ann']:+.2f}\\%{star(a['capm_p'])} & {a['two_fac_alpha_ann']:+.2f}\\%{star(a['two_fac_p'])} & {a['two_fac_beta_mkt']:.2f} \\\\"
            )
    t4.append(r"\midrule")
    for lbl, pk, ak in [
        ("Low-Predicted-Hub (TRY)", "low_hub_try", "low_try"),
        ("Equal-Weight BIST-36 (TRY)", "ew_try", "ew_try"),
        ("High-Predicted-Hub (TRY)", "high_hub_try", "high_try"),
        ("High $-$ Low Hub Spread (TRY)", None, "hml_try"),
    ]:
        a = alpha_res[ak]
        if pk is not None:
            s = p[pk]
            t4.append(
                f"{lbl} & {s['ann_ret_pct']:.2f}\\% & {s['ann_vol_pct']:.2f}\\% & {s['sharpe']:.3f} & "
                f"{s['max_drawdown_pct']:.2f}\\% & {s['daily_es5_pct']:.2f}\\% & "
                f"{a['capm_alpha_ann']:+.2f}\\%{star(a['capm_p'])} & {a['two_fac_alpha_ann']:+.2f}\\%{star(a['two_fac_p'])} & {a['two_fac_beta_mkt']:.2f} \\\\"
            )
        else:
            spread_ret = p["high_hub_try"]["ann_ret_pct"] - p["low_hub_try"]["ann_ret_pct"]
            t4.append(
                f"{lbl} & {spread_ret:+.2f}\\% & -- & -- & -- & -- & "
                f"{a['capm_alpha_ann']:+.2f}\\%{star(a['capm_p'])} & {a['two_fac_alpha_ann']:+.2f}\\%{star(a['two_fac_p'])} & {a['two_fac_beta_mkt']:.2f} \\\\"
            )
    t4.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "table4_downstream_cds_portfolio.tex").write_text("\n".join(t4), encoding="utf-8")

    # Write Table 5: QVAR Robustness Matrix
    rob = json.loads((OUT_DIR / "qvar_robustness_summary.json").read_text(encoding="utf-8"))
    ts = rob["tci_stats"]
    sp = rob["spearman_vs_baseline_q05"]
    lv = logvol_res["logvol_tci"]

    t5 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{QVAR Connectedness Robustness Across Covariance Weighting, Currency, Volatility, and Window/Horizon Specs}",
        r"\label{tab:qvar_robustness}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Specification & $N$ & $\overline{\text{TCI}}_{q=0.05}$ & $\overline{\text{TCI}}_{q=0.50}$ & $\overline{\text{TCI}}_{q=0.95}$ & $\max|\lambda(\Phi)|$ & Spearman $r$ vs. Base \\",
        r"\midrule",
        r"Baseline TRY Returns ($W=220, H=10$) & 36 & 78.51\% & 77.47\% & 78.34\% & 0.846 & 1.000 \\",
        f"Tail-Weighted $\\Sigma(\\tau)$ ($W=220, H=10$) & 36 & {ts['tail_weighted']['0.05']['mean']:.2f}\\% & {ts['tail_weighted']['0.5']['mean']:.2f}\\% & {ts['tail_weighted']['0.95']['mean']:.2f}\\% & {max(ts['tail_weighted'][q]['max_eig_max'] for q in ('0.05','0.5','0.95')):.3f} & {sp['tail_weighted']['spearman_r']:.4f} \\\\",
        f"USD-Denominated Real Returns ($W=220$) & 36 & {ts['usd_returns']['0.05']['mean']:.2f}\\% & {ts['usd_returns']['0.5']['mean']:.2f}\\% & {ts['usd_returns']['0.95']['mean']:.2f}\\% & {max(ts['usd_returns'][q]['max_eig_max'] for q in ('0.05','0.5','0.95')):.3f} & {sp['usd_returns']['spearman_r']:.4f} \\\\",
        f"Log-Volatility Proxy $\\ln(1+|r_t|)$ & 36 & {lv['0.05']['mean']:.2f}\\% & {lv['0.5']['mean']:.2f}\\% & {lv['0.95']['mean']:.2f}\\% & {max(lv[q]['max_eig_max'] for q in ('0.05','0.5','0.95')):.3f} & {logvol_res['logvol_spearman_vs_base']:.4f} \\\\",
        f"Shorter Rolling Window ($W=180$) & 36 & {ts['sens_W180']['0.05']['mean']:.2f}\\% & -- & -- & {ts['sens_W180']['0.05']['max_eig_max']:.3f} & {sp['sens_W180']['spearman_r']:.4f} \\\\",
        f"Longer Rolling Window ($W=260$) & 36 & {ts['sens_W260']['0.05']['mean']:.2f}\\% & -- & -- & {ts['sens_W260']['0.05']['max_eig_max']:.3f} & {sp['sens_W260']['spearman_r']:.4f} \\\\",
        f"Shorter Forecast Horizon ($H=5$) & 36 & {ts['sens_H5']['0.05']['mean']:.2f}\\% & -- & -- & {ts['sens_H5']['0.05']['max_eig_max']:.3f} & {sp['sens_H5']['spearman_r']:.4f} \\\\",
        f"Expanded Pure-Play FinTech (2022--2026) & 45 & {ts['expanded_45_fintech2021']['0.05']['mean']:.2f}\\% & {ts['expanded_45_fintech2021']['0.5']['mean']:.2f}\\% & {ts['expanded_45_fintech2021']['0.95']['mean']:.2f}\\% & {max(ts['expanded_45_fintech2021'][q]['max_eig_max'] for q in ('0.05','0.5','0.95')):.3f} & -- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (OUT_DIR / "table5_robustness_summary.tex").write_text("\n".join(t5), encoding="utf-8")
    print("Saved updated table4_downstream_cds_portfolio.tex and table5_robustness_summary.tex")


def main() -> None:
    logvol_res = compute_quantile_networks_and_logvol()
    alpha_res = compute_factor_alphas()
    write_updated_tables(logvol_res, alpha_res)

    out = {"logvol_robustness": logvol_res, "factor_alphas": alpha_res}
    with open(OUT_DIR / "polish_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\n=== Stage 4 Polish Metrics ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
