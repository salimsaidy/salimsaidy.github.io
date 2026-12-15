"""
Stage 7b: Asymmetric CBRT Tightening (Hike) vs. Easing (Cut) Local Projections
(Sector-Averaged Newey-West HAC, horizons h = 0..4) for both NET and non-zero-sum TO.

Saves:
    outputs/asymmetric_lp_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs"


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy().sort_values(["Instrument", "Quarter"]).reset_index(drop=True)

    mq = (
        q05.groupby("Quarter", as_index=False)
        .agg(
            cbrt_policy_rate=("cbrt_policy_rate", "mean"),
            cpi_yoy=("cpi_yoy", "mean"),
            usdtry_vol=("usdtry_vol", "mean"),
        )
        .sort_values("Quarter")
        .reset_index(drop=True)
    )
    mq["d_rate"] = mq["cbrt_policy_rate"].diff()
    # Positive hike magnitude (in 10 pp units) and positive cut magnitude (in 10 pp units)
    mq["hike_10pp"] = np.maximum(mq["d_rate"], 0.0) / 10.0
    mq["cut_10pp"] = np.maximum(-mq["d_rate"], 0.0) / 10.0

    sec_q = q05.groupby(["Group", "Quarter"], as_index=False)[["NET", "TO", "FROM"]].mean()
    sec_q = sec_q.merge(mq, on="Quarter", how="left").sort_values(["Group", "Quarter"]).reset_index(drop=True)

    out = {"NET": [], "TO": []}
    for dep in ["NET", "TO"]:
        for grp in ["Bank", "Corporate", "FinTech_Brokerage"]:
            sg = sec_q[sec_q["Group"] == grp].copy().reset_index(drop=True)
            for h in range(5):
                sg["y_lp"] = sg[dep].shift(-h) - sg[dep].shift(1)
                sg["lag1"] = sg[dep].shift(1)
                reg = sg.dropna(subset=["y_lp", "hike_10pp", "cut_10pp", "lag1", "cpi_yoy", "usdtry_vol"])
                X = sm.add_constant(reg[["hike_10pp", "cut_10pp", "lag1", "cpi_yoy", "usdtry_vol"]])
                fit = sm.OLS(reg["y_lp"].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(h + 1, 2)})
                out[dep].append({
                    "h": h,
                    "Group": grp,
                    "n_q": int(fit.nobs),
                    "hike_b": round(float(fit.params["hike_10pp"]), 3),
                    "hike_se": round(float(fit.bse["hike_10pp"]), 3),
                    "hike_p": round(float(fit.pvalues["hike_10pp"]), 4),
                    "cut_b": round(float(fit.params["cut_10pp"]), 3),
                    "cut_se": round(float(fit.bse["cut_10pp"]), 3),
                    "cut_p": round(float(fit.pvalues["cut_10pp"]), 4),
                })

    out_path = OUT_DIR / "asymmetric_lp_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
