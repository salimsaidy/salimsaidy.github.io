"""
Stage 1: Quantile VAR (QVAR) Diebold-Yilmaz Tail-Risk Connectedness.

Estimates rolling-window L1-stabilized QVAR(1) GFEVD networks at quantiles
tau in {0.05, 0.50, 0.95} across 36 liquid Borsa Istanbul (BIST) equities
(Banks, FinTech/Payment-Tech/Brokerages, BIST-30 Non-Financial Corporates).

Outputs:
    outputs/qvar_tci_timeseries.csv
    outputs/firm_quarter_net_spillovers.csv
    outputs/qvar_pairwise_q05_pre_tightening.csv
    outputs/qvar_pairwise_q05_tightening.csv
    outputs/fig1_tci_tails.png
    outputs/fig2_spillover_network.png
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUANTILES = (0.05, 0.50, 0.95)
WINDOW = 220       # ~10.5 months of BIST trading days
STEP = 5           # weekly rolling evaluation
HORIZON = 10       # 10-day GFEVD horizon
L1_ALPHA = 0.012   # scale-invariant L1 penalty on standardized returns


def _fit_single_window(task: tuple[int, str, np.ndarray, float]) -> tuple[int, str, float, np.ndarray, float]:
    """Fit QVAR(1) + GFEVD for one rolling window and one quantile."""
    idx, date_str, Y, q = task
    T, N = Y.shape
    mu = Y.mean(axis=0)
    sd = Y.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (Y - mu) / sd

    Z_lag = Z[:-1]
    Z_dep = Z[1:]

    Phi = np.zeros((N, N), dtype=np.float64)
    intercept = np.zeros(N, dtype=np.float64)
    for i in range(N):
        qr = QuantileRegressor(quantile=q, alpha=L1_ALPHA, solver="highs")
        qr.fit(Z_lag, Z_dep[:, i])
        Phi[i, :] = qr.coef_
        intercept[i] = qr.intercept_

    U = Z_dep - (intercept[None, :] + Z_lag @ Phi.T)
    Uc = U - U.mean(axis=0)
    Sigma = (Uc.T @ Uc) / max(len(Uc) - N - 1, 1)
    # Small ridge floor for numerical PD safety
    Sigma = Sigma + 1e-8 * np.eye(N)

    max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi))))

    # Wold VMA(H-1)
    A = np.zeros((HORIZON, N, N), dtype=np.float64)
    A[0] = np.eye(N)
    for h in range(1, HORIZON):
        A[h] = Phi @ A[h - 1]

    # Pesaran-Shin GFEVD
    diag_sig = np.diag(Sigma)
    diag_sig = np.where(diag_sig < 1e-10, 1e-10, diag_sig)

    numer = np.zeros((N, N), dtype=np.float64)
    denom = np.zeros(N, dtype=np.float64)
    for h in range(HORIZON):
        A_S = A[h] @ Sigma          # N x N
        numer += A_S ** 2
        denom += np.sum(A_S * A[h], axis=1)

    theta = numer / (denom[:, None] * diag_sig[None, :])
    row_sums = theta.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums < 1e-12, 1.0, row_sums)
    theta_norm = (theta / row_sums) * 100.0  # percent, rows sum to 100

    return idx, date_str, q, theta_norm, max_eig


def load_return_matrix() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])

    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()
    vol = prices.pivot(index="Date", columns="Instrument", values="Volume").sort_index().fillna(0.0)
    mcap = prices.pivot(index="Date", columns="Instrument", values="CompanyMarketCap").sort_index().ffill()

    # Align columns to universe order
    rics = uni["Instrument"].tolist()
    px = px[rics]
    vol = vol[rics]
    mcap = mcap[rics]

    ret = 100.0 * np.log(px).diff().dropna()
    # Align turnover proxy: daily TRY volume / market cap (or log volume)
    turnover = (px * vol) / mcap.replace(0, np.nan)
    turnover = turnover.reindex(ret.index)

    return uni, ret, turnover


def plot_fig1_tci(tci_df: pd.DataFrame, fq_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.0]})

    # Panel A: TCI across quantiles
    ax = axes[0]
    colors = {0.05: "#b91c1c", 0.50: "#1d4ed8", 0.95: "#047857"}
    labels = {
        0.05: "Left Tail (q = 0.05, Crash State)",
        0.50: "Median (q = 0.50, Normal State)",
        0.95: "Right Tail (q = 0.95, Rally State)",
    }
    for q in QUANTILES:
        sub = tci_df[tci_df["quantile"] == q].sort_values("Date")
        ax.plot(sub["Date"], sub["TCI"], color=colors[q], lw=1.7, label=labels[q])

    ax.axvspan(pd.Timestamp("2023-06-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.65,
               label="CBRT Tightening Cycle (2023Q2–2025Q1)")
    ax.axvline(pd.Timestamp("2020-03-15"), color="#6b7280", ls="--", lw=0.9, alpha=0.8)
    ax.text(pd.Timestamp("2020-03-25"), ax.get_ylim()[0] + 2, "COVID-19", fontsize=8, color="#4b5563")
    ax.axvline(pd.Timestamp("2021-12-17"), color="#6b7280", ls="--", lw=0.9, alpha=0.8)
    ax.text(pd.Timestamp("2021-12-25"), ax.get_ylim()[0] + 2, "FX Shock", fontsize=8, color="#4b5563")

    ax.set_ylabel("Total Connectedness Index (%)", fontsize=10.5)
    ax.set_title("A. Borsa Istanbul Tail-Risk Total Connectedness Index (QVAR-GFEVD, N = 36)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.8, ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: Average Group NET Spillover at q = 0.05 by Quarter
    ax2 = axes[1]
    q05 = fq_df[fq_df["quantile"] == 0.05].copy()
    q05["QDate"] = pd.PeriodIndex(q05["Quarter"], freq="Q").to_timestamp(how="end")
    grp_q = q05.groupby(["QDate", "Group"])["NET"].mean().unstack("Group").sort_index()

    grp_styles = {
        "Bank": ("#1e3a8a", "-", "Banks (N = 9)"),
        "FinTech_Brokerage": ("#dc2626", "-", "FinTech / Payment / Brokerages (N = 12)"),
        "Corporate": ("#059669", "--", "BIST-30 Corporates (N = 15)"),
    }
    for grp, (col, ls, lbl) in grp_styles.items():
        if grp in grp_q.columns:
            ax2.plot(grp_q.index, grp_q[grp], color=col, ls=ls, lw=1.9, marker="o", ms=3.5, label=lbl)

    ax2.axhline(0.0, color="black", lw=0.9, ls=":")
    ax2.axvspan(pd.Timestamp("2023-06-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.65)
    ax2.set_ylabel("Mean Group NET Spillover (%)", fontsize=10.5)
    ax2.set_xlabel("Date", fontsize=10.5)
    ax2.set_title("B. Left-Tail (q = 0.05) Net Directional Spillover by Sector Group (TO - FROM)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=9)
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    out_fig = OUT_DIR / "fig1_tci_tails.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved {out_fig}")


def plot_fig2_network(
    uni: pd.DataFrame,
    theta_pre: np.ndarray,
    theta_tight: np.ndarray,
    rics: list[str],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    color_map = {"Bank": "#2563eb", "FinTech_Brokerage": "#dc2626", "Corporate": "#16a34a"}

    # Shared circular/grouped layout so node positions are comparable across panels
    banks = [r for r in rics if grp_map[r] == "Bank"]
    fintechs = [r for r in rics if grp_map[r] == "FinTech_Brokerage"]
    corps = [r for r in rics if grp_map[r] == "Corporate"]
    ordered = banks + fintechs + corps
    pos = {}
    for k, r in enumerate(ordered):
        angle = 2 * np.pi * k / len(ordered)
        pos[r] = (np.cos(angle), np.sin(angle))

    panels = [
        (axes[0], theta_pre, "A. Pre-Tightening (2019Q1–2023Q1), q = 0.05"),
        (axes[1], theta_tight, "B. CBRT Tightening Cycle (2023Q2–2025Q1), q = 0.05"),
    ]

    for ax, theta, title in panels:
        mat = theta.copy()
        np.fill_diagonal(mat, 0.0)
        to_vals = mat.sum(axis=0)
        from_vals = mat.sum(axis=1)
        net_vals = to_vals - from_vals

        G = nx.DiGraph()
        for idx_r, r in enumerate(rics):
            G.add_node(r, group=grp_map[r], net=net_vals[idx_r], to=to_vals[idx_r])

        # Keep top 12% strongest off-diagonal directional edges for legibility
        off_vals = mat[mat > 0]
        thresh = np.percentile(off_vals, 88)
        for i in range(len(rics)):
            for j in range(len(rics)):
                if i != j and mat[i, j] >= thresh:
                    # mat[i, j] is spillover FROM j TO i
                    G.add_edge(rics[j], rics[i], weight=float(mat[i, j]))

        node_colors = [color_map[grp_map[n]] for n in G.nodes()]
        node_sizes = [220 + max(G.nodes[n]["net"], 0) * 18 + 80 * (G.nodes[n]["net"] > 0) for n in G.nodes()]
        edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
        max_w = max(edge_weights) if edge_weights else 1.0
        edge_widths = [0.5 + 2.2 * (w / max_w) for w in edge_weights]

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, alpha=0.88, edgecolors="white", linewidths=1.0)
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths, alpha=0.38, edge_color="#475569",
                               arrowsize=9, connectionstyle="arc3,rad=0.08")
        labels = {n: n.replace(".IS", "") for n in G.nodes()}
        label_pos = {n: (xy[0] * 1.15, xy[1] * 1.15) for n, xy in pos.items()}
        nx.draw_networkx_labels(G, label_pos, labels=labels, ax=ax, font_size=7.3, font_weight="bold")

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.axis("off")

    # Legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Banks", markerfacecolor="#2563eb", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="FinTech / Payment / Brokerages", markerfacecolor="#dc2626", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="BIST-30 Corporates", markerfacecolor="#16a34a", markersize=9),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=9.5, bbox_to_anchor=(0.5, 0.01))
    plt.suptitle("Left-Tail (q = 0.05) Directional Spillover Network Across Monetary Regimes (Top 12% Edges; Node Size ~ Positive NET)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out_fig = OUT_DIR / "fig2_spillover_network.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    uni, ret, turnover = load_return_matrix()
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date")

    rics = ret.columns.tolist()
    dates = ret.index
    Y_all = ret.values
    N = len(rics)

    # Build rolling window evaluation indices
    eval_indices = list(range(WINDOW - 1, len(dates), STEP))
    if eval_indices[-1] != len(dates) - 1:
        eval_indices.append(len(dates) - 1)

    tasks = []
    for idx in eval_indices:
        Y_win = Y_all[idx - WINDOW + 1 : idx + 1]
        d_str = dates[idx].strftime("%Y-%m-%d")
        for q in QUANTILES:
            tasks.append((idx, d_str, Y_win, q))

    print(f"Estimating QVAR(1) across {len(eval_indices)} weekly windows x {len(QUANTILES)} quantiles = {len(tasks)} fits (N={N}, W={WINDOW})...")
    max_workers = min(12, os.cpu_count() or 4)
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_fit_single_window, tasks, chunksize=12):
            results.append(res)

    # Assemble TCI time series & firm-level daily/weekly connectedness
    tci_rows = []
    firm_rows = []
    theta_by_q_date: dict[tuple[float, pd.Timestamp], np.ndarray] = {}

    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    name_map = dict(zip(uni["Instrument"], uni["CommonName"]))
    ind_map = dict(zip(uni["Instrument"], uni["TRBCIndustry"]))

    for idx, d_str, q, theta, max_eig in results:
        dt = pd.Timestamp(d_str)
        theta_by_q_date[(q, dt)] = theta

        off = theta.copy()
        np.fill_diagonal(off, 0.0)
        to_vec = off.sum(axis=0)
        from_vec = off.sum(axis=1)
        net_vec = to_vec - from_vec
        tci = float(from_vec.mean())
        tci_adj = float(tci * N / (N - 1))

        # Group averages
        grp_nets: dict[str, list[float]] = {"Bank": [], "FinTech_Brokerage": [], "Corporate": []}
        for j, r in enumerate(rics):
            grp_nets[grp_map[r]].append(float(net_vec[j]))
            firm_rows.append({
                "Date": dt,
                "Quarter": dt.to_period("Q").strftime("%YQ%q"),
                "Instrument": r,
                "Group": grp_map[r],
                "quantile": q,
                "TO": float(to_vec[j]),
                "FROM": float(from_vec[j]),
                "NET": float(net_vec[j]),
            })

        tci_rows.append({
            "Date": dt,
            "Quarter": dt.to_period("Q").strftime("%YQ%q"),
            "quantile": q,
            "TCI": tci,
            "TCI_adj": tci_adj,
            "max_eig": max_eig,
            "NET_Bank_mean": float(np.mean(grp_nets["Bank"])),
            "NET_FinTech_mean": float(np.mean(grp_nets["FinTech_Brokerage"])),
            "NET_Corp_mean": float(np.mean(grp_nets["Corporate"])),
        })

    tci_df = pd.DataFrame(tci_rows).sort_values(["quantile", "Date"]).reset_index(drop=True)
    # Merge macro snapshot
    macro_cols = ["USDTRY", "USDTRY_Vol20d", "CBRT_PolicyRate", "CPI_YoY"]
    macro_daily = macro[macro_cols].reindex(tci_df["Date"]).reset_index(drop=True)
    tci_df = pd.concat([tci_df, macro_daily], axis=1)

    tci_path = OUT_DIR / "qvar_tci_timeseries.csv"
    tci_df.to_csv(tci_path, index=False)
    print(f"Saved {tci_path} ({len(tci_df)} rows).")

    # Aggregate firm-level spillovers to firm-quarter panel + realized return/vol/turnover
    firm_df = pd.DataFrame(firm_rows)
    fq = (
        firm_df.groupby(["Instrument", "Group", "Quarter", "quantile"], as_index=False)[["TO", "FROM", "NET"]]
        .mean()
    )
    fq["CommonName"] = fq["Instrument"].map(name_map)
    fq["TRBCIndustry"] = fq["Instrument"].map(ind_map)
    fq["is_net_transmitter"] = (fq["NET"] > 0).astype(int)

    # Add quarterly return, realized volatility (annualized), and turnover from daily prices
    ret_long = ret.stack().rename("ret").reset_index()
    ret_long["Quarter"] = ret_long["Date"].dt.to_period("Q").astype(str)
    turn_long = turnover.stack().rename("turnover").reset_index()
    turn_long["Quarter"] = turn_long["Date"].dt.to_period("Q").astype(str)

    q_trading = (
        ret_long.groupby(["Instrument", "Quarter"], as_index=False)
        .agg(
            q_return_pct=("ret", "sum"),
            q_realized_vol=("ret", lambda x: float(np.std(x, ddof=1) * np.sqrt(252))),
            q_trading_days=("ret", "count"),
        )
    )
    q_turn = (
        turn_long.groupby(["Instrument", "Quarter"], as_index=False)["turnover"]
        .mean()
        .rename(columns={"turnover": "q_turnover"})
    )
    fq = fq.merge(q_trading, on=["Instrument", "Quarter"], how="left")
    fq = fq.merge(q_turn, on=["Instrument", "Quarter"], how="left")

    fq_path = OUT_DIR / "firm_quarter_net_spillovers.csv"
    fq.to_csv(fq_path, index=False)
    print(f"Saved {fq_path} ({len(fq)} rows).")

    # Save regime-average pairwise matrices at q=0.05
    q05_dates = sorted([dt for (q, dt) in theta_by_q_date if q == 0.05])
    pre_mats = [theta_by_q_date[(0.05, d)] for d in q05_dates if pd.Timestamp("2019-01-01") <= d <= pd.Timestamp("2023-03-31")]
    tight_mats = [theta_by_q_date[(0.05, d)] for d in q05_dates if pd.Timestamp("2023-04-01") <= d <= pd.Timestamp("2025-03-31")]

    theta_pre = np.mean(pre_mats, axis=0)
    theta_tight = np.mean(tight_mats, axis=0)

    pd.DataFrame(theta_pre, index=rics, columns=rics).to_csv(OUT_DIR / "qvar_pairwise_q05_pre_tightening.csv")
    pd.DataFrame(theta_tight, index=rics, columns=rics).to_csv(OUT_DIR / "qvar_pairwise_q05_tightening.csv")

    # Figures
    plot_fig1_tci(tci_df, fq)
    plot_fig2_network(uni, theta_pre, theta_tight, rics)

    print("\n=== Stage 1 Connectedness Summary ===")
    print(tci_df.groupby("quantile")[["TCI", "TCI_adj", "max_eig"]].agg(["mean", "min", "max"]).round(3))
    print("\nMean NET (q=0.05) by Group & Monetary Regime:")
    fq05 = fq[fq["quantile"] == 0.05].copy()
    fq05["Regime"] = np.where(
        (fq05["Quarter"] >= "2023Q2") & (fq05["Quarter"] <= "2025Q1"),
        "2_Tightening (2023Q2-2025Q1)",
        np.where(fq05["Quarter"] < "2023Q2", "1_PreTightening (<=2023Q1)", "3_PostTightening (>=2025Q2)")
    )
    print(fq05.groupby(["Regime", "Group"])[["TO", "FROM", "NET", "is_net_transmitter"]].mean().round(3))


if __name__ == "__main__":
    main()
