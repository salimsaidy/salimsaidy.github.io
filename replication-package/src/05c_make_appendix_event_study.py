"""
Generate Appendix Figure A1: Dynamic Event-Study TWFE Estimates of
Corporate Relative to Bank Left-Tail Connectedness (NET and Non-Zero-Sum TO)
relative to the immediate pre-pivot baseline (2022Q1-2023Q1 = 0).

Reads:
    outputs/referee_robustness_results.json

Output:
    outputs/figA1_event_study.png (600 DPI, Times New Roman)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


def main() -> None:
    res = json.loads((OUT_DIR / "referee_robustness_results.json").read_text(encoding="utf-8"))
    ev = res["section1_twfe"]["event_study_vs_2022_23Q1"]

    periods = [
        ("2019", "2019"),
        ("2020", "2020"),
        ("2021", "2021"),
        ("REF", "2022-23Q1\n(Ref.)"),
        ("2023Q2_Q4", "2023Q2-Q4"),
        ("2024", "2024"),
        ("2025H1", "2025H1"),
        ("2025H2_26", "2025H2-26"),
    ]
    x = np.arange(len(periods))
    xlabels = [lbl for _, lbl in periods]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=600)

    specs = [
        ("NET_corp", "Panel A. Net Directional Spillover (NET, q = 0.05)", "#1d4ed8", "Corporate vs. Bank Relative NET (pp)"),
        ("TO_corp", "Panel B. Outward Spillover (TO, q = 0.05)", "#059669", "Corporate vs. Bank Relative TO (pp)"),
    ]

    legend_handles = []
    for idx, (key, title, color, ylabel) in enumerate(specs):
        ax = axes[idx]
        betas, ses = [], []
        for code, _ in periods:
            if code == "REF":
                betas.append(0.0)
                ses.append(0.0)
            else:
                betas.append(float(ev[code][key]["b"]))
                ses.append(float(ev[code][key]["se"]))
        betas = np.array(betas)
        ci95 = 1.96 * np.array(ses)

        # Highlight tightening cycle (2023Q2-Q4 through 2024, extending into 2025H1 which contains 2025Q1)
        sh = ax.axvspan(3.5, 6.0, color="#fef3c7", alpha=0.65, label="CBRT Tightening (2023Q2-2025Q1; 2025H1 spans cutoff)")
        ax.axhline(0.0, color="#111827", ls="--", lw=1.0, zorder=2)
        ax.axvline(3.5, color="#6b7280", ls=":", lw=1.0, zorder=2)

        ln = ax.errorbar(
            x,
            betas,
            yerr=ci95,
            fmt="-o",
            color=color,
            ecolor=color,
            elinewidth=1.3,
            capsize=3.5,
            markersize=5.2,
            lw=1.7,
            zorder=4,
            label=f"Point Estimate & 95% CI ({'NET' if idx == 0 else 'TO'})",
        )
        # Mark reference baseline point cleanly
        ax.plot(3, 0.0, marker="s", markersize=6.2, color="#111827", zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if idx == 0:
            legend_handles.extend([ln, sh])
        else:
            legend_handles.insert(1, ln)

    fig.suptitle(
        "Dynamic Event-Study TWFE Estimates: Corporate Relative to Bank Left-Tail Connectedness",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
        frameon=True,
    )
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.93])
    out_path = OUT_DIR / "figA1_event_study.png"
    fig.savefig(out_path, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
