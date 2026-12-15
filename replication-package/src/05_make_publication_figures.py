"""
Stage 5: Unified Publication-Quality Figure Suite (600 DPI).

Generates consistent, journal-ready figures with unified serif typography,
harmonized aspect ratios, clean integer Year x-axis labels (no 2027 overhang),
polar-aligned network labels, and ALL legends placed outside underneath figures:
  1. outputs/fig1_tci_tails.png
  2. outputs/fig2_spillover_network.png
  3. outputs/fig2b_network_quantiles.png  (Bearish q=0.05, Normal q=0.50, Bullish q=0.95)
  4. outputs/fig3_shap_summary.png
  5. outputs/fig4_robustness_and_fintech2021.png
  6. outputs/fig5_within_sector_and_interactions.png
  7. outputs/fig6_mechanism_irf_and_cds.png          (Horizontal 1x3)
  8. outputs/fig6b_mechanism_irf_and_cds_vertical.png (Vertical 3x1 alternative)
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#d1d5db",
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#374151",
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

DPI = 600

GROUP_COLORS = {
    "Bank": "#1d4ed8",
    "FinTech_Brokerage": "#dc2626",
    "Corporate": "#059669",
    "FinTech_Pure2021": "#9333ea",
}


def style_axes(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def set_year_axis(ax: plt.Axes, start_year: int, end_year: int = 2026) -> None:
    ticks = [pd.Timestamp(f"{y}-01-01") for y in range(start_year, end_year + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(y) for y in range(start_year, end_year + 1)])
    ax.set_xlim(pd.Timestamp(f"{start_year - 1}-10-15"), pd.Timestamp("2026-12-31"))


def _draw_network_panel(
    ax: plt.Axes,
    theta: np.ndarray,
    rics: list[str],
    grp_map: dict[str, str],
    pos: dict[str, tuple[float, float]],
    title: str,
    edge_pct: float = 88.0,
    font_size: float = 6.5,
) -> None:
    mat = theta.copy()
    np.fill_diagonal(mat, 0.0)
    to_vals = mat.sum(axis=0)
    from_vals = mat.sum(axis=1)
    net_vals = to_vals - from_vals

    G = nx.DiGraph()
    for idx_r, r in enumerate(rics):
        G.add_node(r, group=grp_map[r], net=float(net_vals[idx_r]), to=float(to_vals[idx_r]))

    off_vals = mat[mat > 0]
    thresh = np.percentile(off_vals, edge_pct)
    for i in range(len(rics)):
        for j in range(len(rics)):
            if i != j and mat[i, j] >= thresh:
                G.add_edge(rics[j], rics[i], weight=float(mat[i, j]))

    node_colors = [GROUP_COLORS[grp_map[n]] for n in G.nodes()]
    node_sizes = [165 + max(G.nodes[n]["net"], 0) * 13.5 + 60 * (G.nodes[n]["net"] > 0) for n in G.nodes()]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(edge_weights) if edge_weights else 1.0
    edge_widths = [0.45 + 1.8 * (w / max_w) for w in edge_weights]

    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
        alpha=0.90, edgecolors="white", linewidths=0.9,
    )
    nx.draw_networkx_edges(
        G, pos, ax=ax, width=edge_widths, alpha=0.33, edge_color="#475569",
        arrowsize=8, connectionstyle="arc3,rad=0.08",
    )

    # Polar-aligned labels placed close to circle nodes
    for n in G.nodes():
        x, y = pos[n]
        r_lbl = 1.075
        lx, ly = x * r_lbl, y * r_lbl
        ha = "left" if x > 0.12 else ("right" if x < -0.12 else "center")
        va = "bottom" if y > 0.12 else ("top" if y < -0.12 else "center")
        ax.text(
            lx, ly, n.replace(".IS", ""),
            fontsize=font_size, fontweight="bold", fontfamily="serif",
            ha=ha, va=va, color="#111827",
        )

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.33, 1.33)
    ax.set_aspect("equal")
    ax.axis("off")


def _circle_layout(uni: pd.DataFrame) -> tuple[list[str], dict[str, str], dict[str, tuple[float, float]]]:
    rics = uni["Instrument"].tolist()
    grp_map = dict(zip(uni["Instrument"], uni["Group"]))
    ordered = (
        [r for r in rics if grp_map[r] == "Bank"]
        + [r for r in rics if grp_map[r] == "FinTech_Brokerage"]
        + [r for r in rics if grp_map[r] == "Corporate"]
    )
    pos = {r: (float(np.cos(2 * np.pi * k / len(ordered))), float(np.sin(2 * np.pi * k / len(ordered)))) for k, r in enumerate(ordered)}
    return rics, grp_map, pos


def make_fig1() -> None:
    tci_df = pd.read_csv(OUT_DIR / "qvar_tci_timeseries.csv", parse_dates=["Date"])
    fq_df = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.22})

    ax1 = axes[0]
    style_axes(ax1)
    q_styles = [
        (0.05, "#b91c1c", "-", "Bearish Tail (q = 0.05)"),
        (0.50, "#1d4ed8", "-", "Normal Median (q = 0.50)"),
        (0.95, "#047857", "-", "Bullish Tail (q = 0.95)"),
    ]
    h_a = []
    for q, col, ls, lbl in q_styles:
        sub = tci_df[tci_df["quantile"] == q].sort_values("Date")
        ln, = ax1.plot(sub["Date"], sub["TCI"], color=col, ls=ls, lw=1.5, label=lbl)
        h_a.append(ln)
    sh = ax1.axvspan(pd.Timestamp("2023-04-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.65, label="CBRT Tightening (2023Q2-2025Q1)")
    h_a.append(sh)

    ax1.axvline(pd.Timestamp("2020-03-15"), color="#6b7280", ls="--", lw=0.85, alpha=0.8)
    ax1.text(pd.Timestamp("2020-04-01"), 62.5, "COVID-19", fontsize=8, color="#4b5563")
    ax1.axvline(pd.Timestamp("2021-12-17"), color="#6b7280", ls="--", lw=0.85, alpha=0.8)
    ax1.text(pd.Timestamp("2022-01-05"), 62.5, "2021 FX Shock", fontsize=8, color="#4b5563")
    ax1.set_ylabel("Total Connectedness Index (%)")
    ax1.set_title("Panel A. Borsa Istanbul Tail-Risk Total Connectedness Index (QVAR-GFEVD, N = 36)")

    ax2 = axes[1]
    style_axes(ax2)
    q05 = fq_df[fq_df["quantile"] == 0.05].copy()
    q05["QDate"] = pd.PeriodIndex(q05["Quarter"], freq="Q").to_timestamp(how="end")
    grp_q = q05.groupby(["QDate", "Group"])["NET"].mean().unstack("Group").sort_index()
    h_b = []
    for grp, col, ls, lbl in [
        ("Bank", GROUP_COLORS["Bank"], "-", "Banks (N = 9)"),
        ("FinTech_Brokerage", GROUP_COLORS["FinTech_Brokerage"], "-", "Non-Bank Fin. & Tech (N = 12)"),
        ("Corporate", GROUP_COLORS["Corporate"], "--", "BIST-30 Corporates (N = 15)"),
    ]:
        ln, = ax2.plot(grp_q.index, grp_q[grp], color=col, ls=ls, lw=1.7, marker="o", ms=3.2, label=lbl)
        h_b.append(ln)
    ax2.axhline(0.0, color="#111827", lw=0.85, ls=":")
    ax2.axvspan(pd.Timestamp("2023-04-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.65)
    ax2.set_ylabel("Mean Group NET Spillover (%)")
    ax2.set_xlabel("Year")
    ax2.set_title("Panel B. Bearish-Tail (q = 0.05) Net Directional Spillover by Sector Group (TO − FROM)")
    set_year_axis(ax2, 2019, 2026)

    handles = h_a + h_b
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.01), columnspacing=1.1)
    plt.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.17)
    fig.savefig(OUT_DIR / "fig1_tci_tails.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig2_and_fig2b() -> None:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    rics, grp_map, pos = _circle_layout(uni)

    th_pre = pd.read_csv(OUT_DIR / "qvar_pairwise_q05_pre_tightening.csv", index_col=0).loc[rics, rics].values
    th_tight = pd.read_csv(OUT_DIR / "qvar_pairwise_q05_tightening.csv", index_col=0).loc[rics, rics].values

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.4))
    _draw_network_panel(axes[0], th_pre, rics, grp_map, pos, "Panel A. Pre-Tightening (2019Q1-2023Q1), q = 0.05", font_size=6.8)
    _draw_network_panel(axes[1], th_tight, rics, grp_map, pos, "Panel B. CBRT Tightening (2023Q2-2025Q1), q = 0.05", font_size=6.8)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Banks (N = 9)", markerfacecolor=GROUP_COLORS["Bank"], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Non-Bank Fin. & Tech (N = 12)", markerfacecolor=GROUP_COLORS["FinTech_Brokerage"], markersize=8.5),
        plt.Line2D([0], [0], marker="o", color="w", label="BIST-30 Corporates (N = 15)", markerfacecolor=GROUP_COLORS["Corporate"], markersize=8.5),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Bearish-Tail (q = 0.05) Directional Spillover Network Across Monetary Regimes", fontsize=12, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.11, wspace=0.08)
    fig.savefig(OUT_DIR / "fig2_spillover_network.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # Fig 2B: Bearish, Normal, Bullish Market Conditions
    th_05 = pd.read_csv(OUT_DIR / "qvar_pairwise_q05_full.csv", index_col=0).loc[rics, rics].values
    th_50 = pd.read_csv(OUT_DIR / "qvar_pairwise_q50_full.csv", index_col=0).loc[rics, rics].values
    th_95 = pd.read_csv(OUT_DIR / "qvar_pairwise_q95_full.csv", index_col=0).loc[rics, rics].values

    fig2b, axes2b = plt.subplots(1, 3, figsize=(15.0, 5.8))
    _draw_network_panel(axes2b[0], th_05, rics, grp_map, pos, "Panel A. Bearish Market Condition (q = 0.05)", font_size=6.3)
    _draw_network_panel(axes2b[1], th_50, rics, grp_map, pos, "Panel B. Normal Market Condition (q = 0.50)", font_size=6.3)
    _draw_network_panel(axes2b[2], th_95, rics, grp_map, pos, "Panel C. Bullish Market Condition (q = 0.95)", font_size=6.3)

    fig2b.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig2b.suptitle("Borsa Istanbul Directional Spillover Networks Across Market Conditions (2018-2026 Average)", fontsize=12, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.06)
    fig2b.savefig(OUT_DIR / "fig2b_network_quantiles.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig2b)


def make_fig3() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy()
    feat_cols = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1", "cbrt_policy_rate", "usdtry_vol",
        "cpi_yoy", "usdtry_q_ret", "is_bank", "is_fintech",
    ]
    labels = {
        "log_mcap_lag1": "Log Market Cap (t-1)",
        "log_assets_lag1": "Log Total Assets (t-1)",
        "leverage_lag1": "Debt / Assets (t-1)",
        "equity_to_assets_lag1": "Equity / Assets (t-1)",
        "roa_lag1": "Return on Assets (t-1)",
        "opex_intensity_lag1": "OpEx / Assets (t-1)",
        "asset_growth_yoy_lag1": "YoY Asset Growth (t-1)",
        "q_turnover_lag1": "Turnover Ratio (t-1)",
        "q_realized_vol_lag1": "Realized Volatility (t-1)",
        "q_return_pct_lag1": "Quarterly Return (t-1)",
        "cbrt_policy_rate": "CBRT Policy Rate (%)",
        "usdtry_vol": "USD/TRY Volatility",
        "cpi_yoy": "Headline CPI YoY (%)",
        "usdtry_q_ret": "USD/TRY Depreciation (%)",
        "is_bank": "Bank Indicator",
        "is_fintech": "Non-Bank Fin. & Tech Indicator",
    }
    quarters = sorted(q05["Quarter"].unique())
    sv_list, x_list = [], []
    for tq in quarters[12:]:
        tr = q05[q05["Quarter"] < tq]
        te = q05[q05["Quarter"] == tq]
        m = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            min_child_weight=5, random_state=42, n_jobs=4,
        )
        m.fit(tr[feat_cols], tr["NET"].values)
        sv_list.append(shap.TreeExplainer(m).shap_values(te[feat_cols]))
        x_list.append(te[feat_cols])
    oos_sv = np.vstack(sv_list)
    oos_x = pd.concat(x_list, ignore_index=True)

    imp = pd.DataFrame({
        "feature": feat_cols,
        "label": [labels[f] for f in feat_cols],
        "mean_abs": np.mean(np.abs(oos_sv), axis=0),
    }).sort_values("mean_abs", ascending=False).reset_index(drop=True)
    top3 = [f for f in imp["feature"] if f not in ("is_bank", "is_fintech")][:3]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), gridspec_kw={"hspace": 0.30, "wspace": 0.28})
    ax_bar = axes[0, 0]
    style_axes(ax_bar)
    top12 = imp.head(12).iloc[::-1]
    bar_cols = ["#dc2626" if f in ("is_bank", "is_fintech") else "#1d4ed8" for f in top12["feature"]]
    ax_bar.barh(top12["label"], top12["mean_abs"], color=bar_cols, alpha=0.88)
    ax_bar.set_xlabel("Mean |SHAP Value| (pp on NET Spillover)")
    ax_bar.set_title("Panel A. OOS SHAP Feature Importance (q = 0.05)")

    for ax, feat, tag in zip([axes[0, 1], axes[1, 0], axes[1, 1]], top3, ["Panel B", "Panel C", "Panel D"]):
        style_axes(ax)
        idx_f = feat_cols.index(feat)
        xv = oos_x[feat].values
        yv = oos_sv[:, idx_f]
        cv = oos_x["cbrt_policy_rate"].values
        sc = ax.scatter(xv, yv, c=cv, cmap="coolwarm", s=14, alpha=0.72, edgecolors="none")
        ax.axhline(0.0, color="#111827", ls=":", lw=0.85)
        valid = np.isfinite(xv) & np.isfinite(yv)
        bins = pd.qcut(xv[valid], q=10, duplicates="drop")
        tr_df = pd.DataFrame({"x": xv[valid], "y": yv[valid], "b": bins}).groupby("b", observed=True).mean()
        ax.plot(tr_df["x"], tr_df["y"], color="#111827", lw=1.8, marker="o", ms=3.2)
        cb = plt.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label("CBRT Policy Rate (%)", fontsize=8)
        ax.set_xlabel(labels[feat])
        ax.set_ylabel("OOS SHAP Value (pp)")
        ax.set_title(f"{tag}. SHAP Dependence - {labels[feat]}")

    handles = [
        mpatches.Patch(color="#1d4ed8", alpha=0.88, label="Continuous Balance-Sheet / Trading / Macro Features"),
        mpatches.Patch(color="#dc2626", alpha=0.88, label="Sector Group Indicators"),
        plt.Line2D([0], [0], color="#111827", lw=1.8, marker="o", ms=4, label="Binned Decile Mean Trend"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Explainable ML Attribution of Bearish-Tail (q = 0.05) Net Directional Spillovers", fontsize=12, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.18, right=0.96, top=0.90, bottom=0.11)
    fig.savefig(OUT_DIR / "fig3_shap_summary.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    tci_r = pd.read_csv(OUT_DIR / "qvar_robustness_tci.csv", parse_dates=["Date"])
    fq_45 = pd.read_csv(OUT_DIR / "qvar_expanded45_firm_quarter.csv")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.28})

    ax1 = axes[0]
    style_axes(ax1)
    h_a = []
    for spec, q, col, ls, lbl in [
        ("tail_weighted", 0.05, "#b91c1c", "-", "Tail-Weighted Bearish (q = 0.05)"),
        ("tail_weighted", 0.50, "#1d4ed8", "-", "Normal Median (q = 0.50)"),
        ("tail_weighted", 0.95, "#047857", "-", "Tail-Weighted Bullish (q = 0.95)"),
        ("usd_returns", 0.05, "#7c3aed", "--", "USD Returns Bearish (q = 0.05)"),
    ]:
        sub = tci_r[(tci_r["spec"] == spec) & (tci_r["quantile"] == q)].sort_values("Date")
        ln, = ax1.plot(sub["Date"], sub["TCI"], color=col, ls=ls, lw=1.5, label=lbl)
        h_a.append(ln)
    sh = ax1.axvspan(pd.Timestamp("2023-04-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.6, label="CBRT Tightening (2023Q2-2025Q1)")
    h_a.append(sh)
    ax1.set_ylabel("Total Connectedness Index (%)")
    ax1.set_xlabel("Year")
    ax1.set_title("Panel A. Tail-Weighted Covariance & USD-Return TCI Robustness (N = 36)")
    set_year_axis(ax1, 2019, 2026)

    ax2 = axes[1]
    style_axes(ax2)
    f45 = fq_45[fq_45["quantile"] == 0.05].copy()
    f45["QDate"] = pd.PeriodIndex(f45["Quarter"], freq="Q").to_timestamp(how="end")
    g45 = f45.groupby(["QDate", "Group"])["NET"].mean().unstack("Group").sort_index()
    h_b = []
    for grp, col, ls, lbl in [
        ("Bank", GROUP_COLORS["Bank"], "-", "Banks (N = 9)"),
        ("Corporate", GROUP_COLORS["Corporate"], "--", "Corporates (N = 15)"),
        ("FinTech_Brokerage", GROUP_COLORS["FinTech_Brokerage"], "-", "Non-Bank Fin. & Tech (N = 12)"),
        ("FinTech_Pure2021", GROUP_COLORS["FinTech_Pure2021"], "-.", "2018-2021 Tech/Brokerage IPOs (N = 9)"),
    ]:
        ln, = ax2.plot(g45.index, g45[grp], color=col, ls=ls, lw=1.7, marker="o", ms=3.2, label=lbl)
        h_b.append(ln)
    ax2.axhline(0.0, color="#111827", ls=":", lw=0.85)
    ax2.axvspan(pd.Timestamp("2023-04-01"), pd.Timestamp("2025-03-31"), color="#fef3c7", alpha=0.6)
    ax2.set_ylabel("Mean Group NET Spillover (%)")
    ax2.set_xlabel("Year")
    ax2.set_title("Panel B. Expanded 45-Firm Panel (2022-2026) Including 2018-2021 Tech/Brokerage IPOs (q = 0.05)")
    set_year_axis(ax2, 2022, 2026)
    ax2.set_xlim(pd.Timestamp("2022-07-01"), pd.Timestamp("2026-12-31"))

    handles = h_a + h_b
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01), columnspacing=1.1)
    plt.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.18)
    fig.savefig(OUT_DIR / "fig4_robustness_and_fintech2021.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig5() -> None:
    m_within = json.loads((OUT_DIR / "ml_within_sector_metrics.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy()
    q05["ias29_nonbank"] = ((q05["Quarter"] >= "2023Q4") & (q05["Group"] != "Bank")).astype(int)
    q05["NET_within"] = q05["NET"] - q05.groupby(["Group", "Quarter"])["NET"].transform("mean")

    within_cols = []
    short_labels = [
        "log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
        "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
        "q_realized_vol_lag1", "q_return_pct_lag1",
    ]
    for c in short_labels:
        wc = f"{c}_w"
        q05[wc] = q05[c] - q05.groupby(["Group", "Quarter"])[c].transform("mean")
        within_cols.append(wc)
    macro_feats = ["cbrt_policy_rate", "usdtry_vol", "cpi_yoy", "usdtry_q_ret", "ias29_nonbank"]
    all_w_feats = within_cols + macro_feats

    quarters = sorted(q05["Quarter"].unique())
    sv_list, x_list = [], []
    for tq in quarters[12:]:
        tr = q05[q05["Quarter"] < tq]
        te = q05[q05["Quarter"] == tq]
        m = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            min_child_weight=5, random_state=42, n_jobs=4,
        )
        m.fit(tr[all_w_feats], tr["NET_within"].values)
        sv_list.append(shap.TreeExplainer(m).shap_values(te[all_w_feats]))
        x_list.append(te[all_w_feats])
    oos_sv = np.vstack(sv_list)
    oos_x = pd.concat(x_list, ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), gridspec_kw={"hspace": 0.34, "wspace": 0.48})

    ax1 = axes[0, 0]
    style_axes(ax1)
    imp_w = pd.DataFrame(m_within["within_sector_ml"]["shap_importance"]).head(10).iloc[::-1]
    imp_w["clean_lbl"] = imp_w["label"].str.replace(r" \[Within-Grp\]", "", regex=True)
    ax1.barh(imp_w["clean_lbl"], imp_w["mean_abs_shap"], color="#0f766e", alpha=0.88)
    ax1.set_xlabel("Mean |SHAP Value| (pp vs. Group Mean)")
    ax1.set_title("Panel A. Within-Sector OOS SHAP Importance")

    ax2 = axes[0, 1]
    style_axes(ax2)
    inter_df = pd.DataFrame(m_within["top_shap_interactions_q05"]).head(8).iloc[::-1]
    inter_df["short_pair"] = (
        inter_df["pair_label"]
        .str.replace(" (t-1)", "", regex=False)
        .str.replace("Log Total Assets", "Assets", regex=False)
        .str.replace("Log Market Cap", "MCap", regex=False)
        .str.replace("FinTech / Brokerage Indicator", "Non-Bank Fin. & Tech", regex=False)
        .str.replace("Headline CPI YoY (%)", "CPI YoY", regex=False)
        .str.replace("Turnover Ratio", "Turnover", regex=False)
    )
    ax2.barh(inter_df["short_pair"], inter_df["mean_abs_interaction"], color="#7c3aed", alpha=0.88)
    ax2.set_xlabel("Mean |SHAP Interaction| (pp)")
    ax2.set_title("Panel B. Pooled Pairwise SHAP Interactions (In-Sample, q = 0.05)")

    for ax, col_w, x_lbl, tag in [
        (axes[1, 0], "q_turnover_lag1_w", "Excess Turnover Ratio (t-1 vs. Group Mean)", "Panel C. Within-Sector Turnover Dependence"),
        (axes[1, 1], "leverage_lag1_w", "Excess Debt / Assets (t-1 vs. Group Mean)", "Panel D. Within-Sector Leverage Dependence"),
    ]:
        style_axes(ax)
        idx_c = all_w_feats.index(col_w)
        xv = oos_x[col_w].values
        yv = oos_sv[:, idx_c]
        cv = oos_x["cbrt_policy_rate"].values
        sc = ax.scatter(xv, yv, c=cv, cmap="coolwarm", s=14, alpha=0.72, edgecolors="none")
        ax.axhline(0.0, color="#111827", ls=":", lw=0.85)
        ax.axvline(0.0, color="#6b7280", ls="--", lw=0.8)
        valid = np.isfinite(xv) & np.isfinite(yv)
        bins = pd.qcut(xv[valid], q=10, duplicates="drop")
        tr_df = pd.DataFrame({"x": xv[valid], "y": yv[valid], "b": bins}).groupby("b", observed=True).mean()
        ax.plot(tr_df["x"], tr_df["y"], color="#111827", lw=1.8, marker="o", ms=3.2)
        cb = plt.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label("CBRT Policy Rate (%)", fontsize=8)
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("OOS SHAP Value (pp vs. Group)")
        ax.set_title(tag)

    handles = [
        mpatches.Patch(color="#0f766e", alpha=0.88, label="Within-Sector OOS SHAP Importance (Dem. Target)"),
        mpatches.Patch(color="#7c3aed", alpha=0.88, label="Pairwise TreeExplainer Interaction Strength"),
        plt.Line2D([0], [0], color="#111827", lw=1.8, marker="o", ms=4, label="Binned Decile Mean Trend"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Within-Sector Feature Attributions and Pooled Pairwise SHAP Interactions", fontsize=12, fontweight="bold", y=0.97)
    plt.subplots_adjust(left=0.17, right=0.97, top=0.90, bottom=0.11)
    fig.savefig(OUT_DIR / "fig5_within_sector_and_interactions.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _populate_fig6_panels(axes, hac_irf_df: pd.DataFrame, down_res: dict, ens_df: pd.DataFrame, vertical: bool = False) -> None:
    # Panel A. Sector-Averaged Newey-West HAC Jordà LPs (matching Table A3 Panel B)
    ax1 = axes[0]
    style_axes(ax1)
    h1 = []
    for grp, col, ls, lbl in [
        ("Bank", GROUP_COLORS["Bank"], "-", "Banks"),
        ("Corporate", GROUP_COLORS["Corporate"], "--", "BIST-30 Corporates"),
        ("FinTech_Brokerage", GROUP_COLORS["FinTech_Brokerage"], "-.", "Non-Bank Fin. & Tech"),
    ]:
        sub = hac_irf_df[hac_irf_df["Group"] == grp].sort_values("h")
        ln, = ax1.plot(sub["h"], sub["irf"], color=col, ls=ls, lw=1.8, marker="o", ms=4, label=lbl)
        h1.append(ln)
        ax1.fill_between(sub["h"], sub["irf"] - 1.96 * sub["se_hac"], sub["irf"] + 1.96 * sub["se_hac"], color=col, alpha=0.12)
    ax1.axhline(0.0, color="#111827", ls=":", lw=0.85)
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xlabel("Horizon h (Quarters After 10 pp Hike)")
    ax1.set_ylabel("Cumulative ΔNET Spillover (pp)")
    ax1.set_title(
        "Panel A. Sector-Averaged HAC Local Projections (10 pp Hike, 95% CI)"
        if vertical
        else "Panel A. Sector-Averaged HAC LPs\n(10 pp Hike, 95% HAC CI)"
    )
    if vertical:
        ax1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)
    else:
        ax1.legend(handles=h1, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=True)

    # Panel B. TCI vs Sovereign CDS
    ax2 = axes[1]
    style_axes(ax2, keep_right=True)
    m_q = down_res["m_q"].copy()
    m_q["QDate"] = pd.PeriodIndex(m_q["Quarter"], freq="Q").to_timestamp(how="end")
    l1, = ax2.plot(m_q["QDate"], m_q["TCI_tw"], color="#b91c1c", lw=1.8, label="Tail-Weighted TCI (%)")
    ax2.set_ylabel("Tail-Weighted TCI (%)", color="#b91c1c")
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    l2, = ax2b.plot(m_q["QDate"], m_q["CDS_5Y_Spread"], color="#1d4ed8", lw=1.6, ls="--", label="Turkey 5Y Sovereign CDS (bps)")
    ax2b.set_ylabel("Turkey 5Y Sovereign CDS (bps)", color="#1d4ed8")
    ax2.set_xlabel("Year")
    set_year_axis(ax2, 2019, 2026)
    if not vertical:
        ticks_b = [pd.Timestamp(f"{y}-01-01") for y in (2020, 2022, 2024, 2026)]
        ax2.set_xticks(ticks_b)
        ax2.set_xticklabels(["2020", "2022", "2024", "2026"])
    ax2.set_title(
        f"Panel B. Tail-Weighted TCI vs. Turkey 5Y Sovereign CDS (r = {down_res['cds_regression']['corr_tci_tw_cds']:.2f})"
        if vertical
        else f"Panel B. Tail TCI vs. 5Y CDS\n(Quarterly r = {down_res['cds_regression']['corr_tci_tw_cds']:.2f})"
    )
    if vertical:
        ax2.legend(handles=[l1, l2], loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)
    else:
        ax2.legend(handles=[l1, l2], loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=True)

    # Panel C. 15-Seed Ensemble OOS USD Cumulative Wealth (matching Table 7)
    ax3 = axes[2]
    style_axes(ax3)
    h3 = []
    for col, c, ls, lbl in [
        ("wealth_high_usd", "#dc2626", "-", "High-Predicted-Hub (USD, 15-Seed)"),
        ("wealth_ew_usd", "#1d4ed8", "--", "Equal-Weight BIST-36 (USD)"),
        ("wealth_low_usd", "#059669", ":", "Low-Predicted-Hub (USD, 15-Seed)"),
    ]:
        ln, = ax3.plot(ens_df["Date"], ens_df[col], color=c, ls=ls, lw=1.7, label=lbl)
        h3.append(ln)
    ax3.set_xlabel("Year")
    ax3.set_ylabel("Portfolio Index (2022-01 = 100, USD)")
    set_year_axis(ax3, 2022, 2026)
    ax3.set_title(
        "Panel C. Out-of-Sample 15-Seed Hub-Sorted USD Wealth (2022Q1-2026Q3)"
        if vertical
        else "Panel C. 15-Seed OOS USD Wealth\n(2022Q1-2026Q3)"
    )
    if vertical:
        ax3.legend(handles=h3, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)
    else:
        ax3.legend(handles=h3, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=1, frameon=True)


def make_fig6_variants() -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    m3 = importlib.import_module("03_mechanism_and_downstream")

    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    down_res = m3.run_downstream_cds_and_portfolio(panel)
    rob = json.loads((OUT_DIR / "referee_robustness_results.json").read_text(encoding="utf-8"))
    hac_irf_df = pd.DataFrame(rob["section2_lp"]["sector_hac_net"])
    ens_df = pd.read_csv(OUT_DIR / "portfolio_15seed_daily.csv", parse_dates=["Date"])

    # Horizontal 1x3 version
    fig_h, axes_h = plt.subplots(1, 3, figsize=(15.0, 5.5), gridspec_kw={"wspace": 0.36})
    _populate_fig6_panels(axes_h, hac_irf_df, down_res, ens_df, vertical=False)
    fig_h.suptitle("Dynamic Policy Responses, Sovereign CDS Co-Movement, and Hub-Sorted USD Wealth", fontsize=12, fontweight="bold", y=0.99)
    plt.subplots_adjust(left=0.06, right=0.96, top=0.83, bottom=0.28)
    fig_h.savefig(OUT_DIR / "fig6_mechanism_irf_and_cds.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig_h)

    # Vertical 3x1 version (retained for completeness)
    fig_v, axes_v = plt.subplots(3, 1, figsize=(10.2, 11.8), gridspec_kw={"hspace": 0.44})
    _populate_fig6_panels(axes_v, hac_irf_df, down_res, ens_df, vertical=True)
    fig_v.suptitle("Dynamic Policy Responses, Sovereign CDS Co-Movement, and Hub-Sorted USD Wealth", fontsize=12.5, fontweight="bold", y=0.975)
    plt.subplots_adjust(left=0.09, right=0.92, top=0.93, bottom=0.07)
    fig_v.savefig(OUT_DIR / "fig6b_mechanism_irf_and_cds_vertical.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig_v)


def main() -> None:
    print("Rendering all 8 publication figures at 600 DPI...")
    make_fig1()
    make_fig2_and_fig2b()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6_variants()
    print("All 8 publication figures saved at 600 DPI.")


if __name__ == "__main__":
    main()
