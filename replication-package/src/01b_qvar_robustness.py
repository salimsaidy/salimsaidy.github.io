"""
Stage 1B: QVAR Econometric Robustness & Expanded Pure-Play FinTech Panel (Gaps 1, 2, 3).

Estimates:
  1. Tail-Weighted Residual Covariance QVAR-GFEVD (2018-2026, N=36)
  2. USD-Denominated Real Returns QVAR-GFEVD (2018-2026, N=36)
  3. Volatility (|r_t|) QVAR-GFEVD (2018-2026, N=36)
  4. Expanded 45-Firm Pure-Play FinTech Panel (2021-12 to 2026-12, N=45, W=160)
  5. Window / Horizon / L1-Penalty Sensitivity & Spearman Rank Correlations

Outputs:
    outputs/qvar_robustness_tci.csv
    outputs/qvar_expanded45_firm_quarter.csv
    outputs/qvar_usd_firm_quarter.csv
    outputs/qvar_robustness_summary.json
    outputs/fig4_robustness_and_fintech2021.png
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import QuantileRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _fit_qvar_task(task: tuple) -> tuple:
    idx, d_str, Y, q, alpha, horizon, tail_weighted = task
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
        if q < 0.50:
            w = np.where(mkt <= np.quantile(mkt, 0.25), 1.0, 0.15)
        else:
            w = np.where(mkt >= np.quantile(mkt, 0.75), 1.0, 0.15)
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
    off = theta.copy()
    np.fill_diagonal(off, 0.0)
    to_vec = off.sum(axis=0)
    from_vec = off.sum(axis=1)
    net_vec = to_vec - from_vec
    tci = float(from_vec.mean())
    return idx, d_str, q, tci, to_vec, from_vec, net_vec, max_eig


def run_spec(
    ret_df: pd.DataFrame,
    spec_name: str,
    window: int,
    step: int,
    horizon: int,
    alpha: float,
    tail_weighted: bool,
    quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rics = ret_df.columns.tolist()
    dates = ret_df.index
    Y_all = ret_df.values
    eval_idx = list(range(window - 1, len(dates), step))
    if eval_idx[-1] != len(dates) - 1:
        eval_idx.append(len(dates) - 1)

    tasks = [
        (idx, dates[idx].strftime("%Y-%m-%d"), Y_all[idx - window + 1 : idx + 1], q, alpha, horizon, tail_weighted)
        for idx in eval_idx
        for q in quantiles
    ]
    print(f"[{spec_name}] Running {len(tasks)} fits (N={len(rics)}, W={window}, H={horizon}, alpha={alpha}, tail_w={tail_weighted})...")
    workers = min(12, os.cpu_count() or 4)
    tci_rows, firm_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, d_str, q, tci, to_v, from_v, net_v, max_eig in ex.map(_fit_qvar_task, tasks, chunksize=12):
            dt = pd.Timestamp(d_str)
            qtr = dt.to_period("Q").strftime("%YQ%q")
            tci_rows.append({"spec": spec_name, "Date": dt, "Quarter": qtr, "quantile": q, "TCI": tci, "max_eig": max_eig})
            for j, r in enumerate(rics):
                firm_rows.append({
                    "spec": spec_name, "Date": dt, "Quarter": qtr, "Instrument": r,
                    "quantile": q, "TO": float(to_v[j]), "FROM": float(from_v[j]), "NET": float(net_v[j]),
                })

    tci_df = pd.DataFrame(tci_rows).sort_values(["quantile", "Date"]).reset_index(drop=True)
    firm_df = (
        pd.DataFrame(firm_rows)
        .groupby(["spec", "Instrument", "Quarter", "quantile"], as_index=False)[["TO", "FROM", "NET"]]
        .mean()
    )
    return tci_df, firm_df


def main() -> None:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date")
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[uni["Instrument"].tolist()]

    # Core TRY log returns
    ret_try = 100.0 * np.log(px).diff().dropna()

    # USD-adjusted real returns: r_TRY - dlog(USDTRY)
    fx = macro["USDTRY"].reindex(px.index).ffill().bfill()
    ret_fx = 100.0 * np.log(fx).diff().reindex(ret_try.index).fillna(0.0)
    ret_usd = ret_try.sub(ret_fx, axis=0)

    # Volatility proxy: |r_TRY|
    vol_abs = ret_try.abs()

    # Expanded 45-firm Pure-Play FinTech panel (2021-12-01 to 2026-12-09)
    uni_new = pd.read_csv(DATA_DIR / "bist_fintech_2021_universe.csv")
    px_new_df = pd.read_csv(DATA_DIR / "bist_fintech_2021_prices.csv", parse_dates=["Date"])
    px_new = px_new_df.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    px_45 = px.join(px_new, how="inner").ffill()
    ret_45 = 100.0 * np.log(px_45).diff().dropna()

    # Run specifications
    tci_tw, fq_tw = run_spec(ret_try, "tail_weighted", window=220, step=5, horizon=10, alpha=0.012, tail_weighted=True)
    tci_usd, fq_usd = run_spec(ret_usd, "usd_returns", window=220, step=5, horizon=10, alpha=0.012, tail_weighted=False)
    tci_vol, fq_vol = run_spec(vol_abs, "volatility_abs", window=220, step=10, horizon=10, alpha=0.012, tail_weighted=False)
    tci_45, fq_45 = run_spec(ret_45, "expanded_45_fintech2021", window=160, step=5, horizon=10, alpha=0.012, tail_weighted=False)

    # Parameter sensitivity checks at q=0.05 (biweekly step=10 for speed)
    tci_w180, fq_w180 = run_spec(ret_try, "sens_W180", window=180, step=10, horizon=10, alpha=0.012, tail_weighted=False, quantiles=(0.05,))
    tci_w260, fq_w260 = run_spec(ret_try, "sens_W260", window=260, step=10, horizon=10, alpha=0.012, tail_weighted=False, quantiles=(0.05,))
    tci_h5, fq_h5 = run_spec(ret_try, "sens_H5", window=220, step=10, horizon=5, alpha=0.012, tail_weighted=False, quantiles=(0.05,))

    # Combine & save TCI robustness
    all_tci = pd.concat([tci_tw, tci_usd, tci_vol, tci_45, tci_w180, tci_w260, tci_h5], ignore_index=True)
    all_tci.to_csv(OUT_DIR / "qvar_robustness_tci.csv", index=False)

    # Add group labels & save USD + Expanded-45 firm-quarter tables
    grp_map_36 = dict(zip(uni["Instrument"], uni["Group"]))
    fq_usd["Group"] = fq_usd["Instrument"].map(grp_map_36)
    fq_usd.to_csv(OUT_DIR / "qvar_usd_firm_quarter.csv", index=False)

    grp_map_45 = {**grp_map_36, **dict(zip(uni_new["Instrument"], uni_new["Group"]))}
    name_map_45 = {**dict(zip(uni["Instrument"], uni["CommonName"])), **dict(zip(uni_new["Instrument"], uni_new["CommonName"]))}
    fq_45["Group"] = fq_45["Instrument"].map(grp_map_45)
    fq_45["CommonName"] = fq_45["Instrument"].map(name_map_45)
    fq_45.to_csv(OUT_DIR / "qvar_expanded45_firm_quarter.csv", index=False)

    # Compare Spearman rank correlations against baseline firm-quarter NET (q=0.05)
    base_fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    base05 = base_fq[base_fq["quantile"] == 0.05][["Instrument", "Quarter", "NET"]].rename(columns={"NET": "NET_base"})

    corr_summary = {}
    for name, df_alt in [("tail_weighted", fq_tw), ("usd_returns", fq_usd), ("volatility_abs", fq_vol),
                         ("sens_W180", fq_w180), ("sens_W260", fq_w260), ("sens_H5", fq_h5)]:
        m = base05.merge(df_alt[df_alt["quantile"] == 0.05][["Instrument", "Quarter", "NET"]], on=["Instrument", "Quarter"])
        r_sp, p_sp = spearmanr(m["NET_base"], m["NET"])
        corr_summary[name] = {"n_pairs": int(len(m)), "spearman_r": round(float(r_sp), 4), "p_value": float(p_sp)}

    # TCI summary by spec & quantile
    tci_stats = {}
    for (sp, q), grp in all_tci.groupby(["spec", "quantile"]):
        tci_stats.setdefault(sp, {})[str(q)] = {
            "mean": round(float(grp["TCI"].mean()), 2),
            "std": round(float(grp["TCI"].std()), 2),
            "min": round(float(grp["TCI"].min()), 2),
            "max": round(float(grp["TCI"].max()), 2),
            "max_eig_max": round(float(grp["max_eig"].max()), 3),
        }

    # Expanded 45-firm Pure-Play FinTech regime breakdown (q=0.05)
    f45_05 = fq_45[fq_45["quantile"] == 0.05].copy()
    f45_05["Regime"] = np.where(
        (f45_05["Quarter"] >= "2023Q2") & (f45_05["Quarter"] <= "2025Q1"),
        "2_Tightening",
        np.where(f45_05["Quarter"] < "2023Q2", "1_PreTightening", "3_PostTightening"),
    )
    grp45_reg = f45_05.groupby(["Regime", "Group"])[["TO", "FROM", "NET"]].mean().round(2)
    pure_fintech_firms = (
        f45_05[f45_05["Group"] == "FinTech_Pure2021"]
        .pivot_table(index="Instrument", columns="Regime", values="NET", aggfunc="mean")
        .round(2)
    )

    summary = {
        "tci_stats": tci_stats,
        "spearman_vs_baseline_q05": corr_summary,
        "expanded_45_group_regime_q05": grp45_reg.reset_index().to_dict(orient="records"),
        "pure_fintech_2021_firm_net_q05": pure_fintech_firms.reset_index().to_dict(orient="records"),
    }
    with open(OUT_DIR / "qvar_robustness_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Figure 4: Robustness comparison (Tail-Weighted vs USD TCI + Expanded 45-Firm Pure FinTech Regime Shift)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.2))
    ax1 = axes[0]
    for q, col, lbl in [(0.05, "#b91c1c", "Tail-Weighted q=0.05 (Crash)"),
                        (0.50, "#1d4ed8", "Median q=0.50 (Normal)"),
                        (0.95, "#047857", "Tail-Weighted q=0.95 (Rally)")]:
        sub = tci_tw[tci_tw["quantile"] == q]
        ax1.plot(sub["Date"], sub["TCI"], color=col, lw=1.6, label=lbl)
    sub_usd = tci_usd[tci_usd["quantile"] == 0.05]
    ax1.plot(sub_usd["Date"], sub_usd["TCI"], color="#7c3aed", lw=1.3, ls="--", alpha=0.85, label="USD-Denominated Returns q=0.05")
    ax1.axvspan(pd.Timestamp("2023-06-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.55)
    ax1.set_title("A. Tail-Weighted Covariance & USD-Return TCI Robustness (N = 36)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Total Connectedness Index (%)", fontsize=10)
    ax1.legend(loc="lower right", ncol=2, fontsize=8.8)
    ax1.grid(alpha=0.25)

    ax2 = axes[1]
    f45_05["QDate"] = pd.PeriodIndex(f45_05["Quarter"], freq="Q").to_timestamp(how="end")
    g45 = f45_05.groupby(["QDate", "Group"])["NET"].mean().unstack("Group").sort_index()
    styles = {
        "Bank": ("#1e3a8a", "-", "Banks (N=9)"),
        "Corporate": ("#059669", "--", "BIST-30 Corporates (N=15)"),
        "FinTech_Brokerage": ("#ea580c", "-", "Core Brokerage/IT (N=12)"),
        "FinTech_Pure2021": ("#dc2626", "-.", "Pure-Play 2021+ FinTech IPOs (N=9)"),
    }
    for g, (c, ls, lbl) in styles.items():
        if g in g45.columns:
            ax2.plot(g45.index, g45[g], color=c, ls=ls, lw=1.9, marker="o", ms=3.5, label=lbl)
    ax2.axhline(0.0, color="black", ls=":", lw=0.9)
    ax2.axvspan(pd.Timestamp("2023-06-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.55)
    ax2.set_title("B. Expanded 45-Firm Panel (2022–2026): Pure-Play 2021+ FinTechs vs. Core Groups (q = 0.05)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Mean Group NET Spillover (%)", fontsize=10)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_robustness_and_fintech2021.png", dpi=300)
    plt.close(fig)

    print("\n=== Stage 1B Robustness Summary ===")
    print("TCI Stats:", json.dumps(tci_stats, indent=2))
    print("Spearman vs Baseline q=0.05 NET:", json.dumps(corr_summary, indent=2))
    print("\nExpanded 45-Firm Group NET (q=0.05):\n", grp45_reg)
    print("\nPure-Play 2021+ FinTech Firm NET (q=0.05):\n", pure_fintech_firms)


if __name__ == "__main__":
    main()
