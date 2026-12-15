"""
Stage 2B: Within-Sector SHAP, IAS-29 Hyperinflation Check, USD-Return Target,
and SHAP Interaction Attribution (Gaps 3 & 4).

Outputs:
    outputs/ml_within_sector_metrics.json
    outputs/fig5_within_sector_and_interactions.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs"

BASE_FEATURES = [
    "log_mcap_lag1",
    "log_assets_lag1",
    "leverage_lag1",
    "equity_to_assets_lag1",
    "roa_lag1",
    "opex_intensity_lag1",
    "asset_growth_yoy_lag1",
    "q_turnover_lag1",
    "q_realized_vol_lag1",
    "q_return_pct_lag1",
    "cbrt_policy_rate",
    "usdtry_vol",
    "cpi_yoy",
    "usdtry_q_ret",
]

FEATURE_LABELS = {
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
    "is_fintech": "FinTech / Brokerage Indicator",
    "ias29_nonbank": "IAS-29 Non-Bank Regime",
}


def run_expanding_reg(df: pd.DataFrame, target_col: str, feature_cols: list[str], min_train_q: int = 12) -> dict:
    quarters = sorted(df["Quarter"].unique())
    test_quarters = quarters[min_train_q:]
    y_true, y_xgb, y_ridge = [], [], []
    q_oos, sv_list, x_list = [], [], []

    for tq in test_quarters:
        tr = df[df["Quarter"] < tq]
        te = df[df["Quarter"] == tq]
        X_tr, X_te = tr[feature_cols], te[feature_cols]
        yr_tr, yr_te = tr[target_col].values, te[target_col].values

        m_xgb = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
            min_child_weight=5, random_state=42, n_jobs=4,
        )
        m_xgb.fit(X_tr, yr_tr)
        p_xgb = m_xgb.predict(X_te)

        m_ridge = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ])
        m_ridge.fit(X_tr, yr_tr)
        p_ridge = m_ridge.predict(X_te)

        expl = shap.TreeExplainer(m_xgb)
        sv_list.append(expl.shap_values(X_te))
        x_list.append(X_te)

        y_true.extend(yr_te)
        y_xgb.extend(p_xgb)
        y_ridge.extend(p_ridge)
        q_oos.extend([tq] * len(yr_te))

    y_true = np.array(y_true)
    y_xgb = np.array(y_xgb)
    y_ridge = np.array(y_ridge)
    q_oos = np.array(q_oos)
    oos_sv = np.vstack(sv_list)
    oos_x = pd.concat(x_list, ignore_index=True)

    imp = (
        pd.DataFrame({
            "feature": feature_cols,
            "label": [FEATURE_LABELS[f] for f in feature_cols],
            "mean_abs_shap": np.mean(np.abs(oos_sv), axis=0),
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Pre vs Post IAS-29 breakdown
    pre_mask = q_oos <= "2023Q3"
    post_mask = q_oos >= "2023Q4"

    return {
        "n_oos": int(len(y_true)),
        "xgb_rmse": float(root_mean_squared_error(y_true, y_xgb)),
        "xgb_mae": float(mean_absolute_error(y_true, y_xgb)),
        "xgb_r2": float(r2_score(y_true, y_xgb)),
        "ridge_rmse": float(root_mean_squared_error(y_true, y_ridge)),
        "ridge_r2": float(r2_score(y_true, y_ridge)),
        "pre_ias29_xgb_r2": float(r2_score(y_true[pre_mask], y_xgb[pre_mask])) if pre_mask.any() else None,
        "post_ias29_xgb_r2": float(r2_score(y_true[post_mask], y_xgb[post_mask])) if post_mask.any() else None,
        "shap_importance": imp.to_dict(orient="records"),
        "oos_sv": oos_sv,
        "oos_x": oos_x,
    }


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    q05 = panel[panel["quantile"] == 0.05].copy()
    q05["ias29_nonbank"] = ((q05["Quarter"] >= "2023Q4") & (q05["Group"] != "Bank")).astype(int)

    # 1. Within-sector demeaned target (removes Bank vs FinTech vs Corporate level differences)
    q05["NET_within"] = q05["NET"] - q05.groupby(["Group", "Quarter"])["NET"].transform("mean")
    # Also demean continuous firm features within Group x Quarter so splits capture purely relative within-sector drivers
    within_feats = []
    for c in ["log_mcap_lag1", "log_assets_lag1", "leverage_lag1", "equity_to_assets_lag1",
              "roa_lag1", "opex_intensity_lag1", "asset_growth_yoy_lag1", "q_turnover_lag1",
              "q_realized_vol_lag1", "q_return_pct_lag1"]:
        wc = f"{c}_w"
        q05[wc] = q05[c] - q05.groupby(["Group", "Quarter"])[c].transform("mean")
        within_feats.append(wc)
        FEATURE_LABELS[wc] = FEATURE_LABELS[c] + " [Within-Grp]"

    macro_feats = ["cbrt_policy_rate", "usdtry_vol", "cpi_yoy", "usdtry_q_ret", "ias29_nonbank"]

    print("1) Running Within-Sector Demeaned NET ML (removes sector/size level confounding)...")
    res_within = run_expanding_reg(q05, "NET_within", within_feats + macro_feats)

    # 2. IAS-29 Augmented Level Model
    print("2) Running IAS-29-Controlled Level NET ML...")
    res_ias29 = run_expanding_reg(q05, "NET", BASE_FEATURES + ["is_bank", "is_fintech", "ias29_nonbank"])

    # 3. USD-Return NET Target
    usd_fq = pd.read_csv(OUT_DIR / "qvar_usd_firm_quarter.csv")
    usd05 = usd_fq[usd_fq["quantile"] == 0.05][["Instrument", "Quarter", "NET"]].rename(columns={"NET": "NET_usd"})
    q05_usd = q05.merge(usd05, on=["Instrument", "Quarter"], how="inner")
    print("3) Running USD-Denominated NET ML...")
    res_usd = run_expanding_reg(q05_usd, "NET_usd", BASE_FEATURES + ["is_bank", "is_fintech", "ias29_nonbank"])

    # 4. SHAP Interaction Values on Full Level Model (q=0.05)
    feat_full = BASE_FEATURES + ["is_bank", "is_fintech", "ias29_nonbank"]
    full_m = xgb.XGBRegressor(
        n_estimators=180, max_depth=3, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=3.0,
        min_child_weight=5, random_state=42, n_jobs=4,
    )
    full_m.fit(q05[feat_full], q05["NET"].values)
    expl = shap.TreeExplainer(full_m)
    inter_vals = expl.shap_interaction_values(q05[feat_full])  # (n, p, p)
    mean_abs_inter = np.mean(np.abs(inter_vals), axis=0)
    np.fill_diagonal(mean_abs_inter, 0.0)

    inter_pairs = []
    p = len(feat_full)
    for i in range(p):
        for j in range(i + 1, p):
            val = float(mean_abs_inter[i, j] * 2.0)  # symmetric off-diag sum
            inter_pairs.append({
                "f1": feat_full[i],
                "f2": feat_full[j],
                "pair_label": f"{FEATURE_LABELS[feat_full[i]]} × {FEATURE_LABELS[feat_full[j]]}",
                "mean_abs_interaction": round(val, 4),
            })
    inter_df = pd.DataFrame(inter_pairs).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)

    # Plot Figure 5: Panel A Within-Sector SHAP Importance | Panel B Top SHAP Interactions | Panel C Within-Sector Leverage/Turnover Dependence
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    ax1 = axes[0]
    imp_w = pd.DataFrame(res_within["shap_importance"]).head(10).iloc[::-1]
    ax1.barh(imp_w["label"], imp_w["mean_abs_shap"], color="#0f766e", alpha=0.9)
    ax1.set_title("A. Within-Sector OOS SHAP Importance\n(Sector & Size Level Removed)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Mean |SHAP Value| (pp vs. Group Mean)", fontsize=9.5)
    ax1.grid(axis="x", alpha=0.25)

    ax2 = axes[1]
    top_int = inter_df.head(10).iloc[::-1]
    ax2.barh(top_int["pair_label"], top_int["mean_abs_interaction"], color="#7c3aed", alpha=0.88)
    ax2.set_title("B. Top Pairwise SHAP Interaction Strengths\n(Full q = 0.05 Model)", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Mean |SHAP Interaction| (pp)", fontsize=9.5)
    ax2.grid(axis="x", alpha=0.25)

    ax3 = axes[2]
    # Plot Within-Group Turnover vs Within-Group SHAP colored by Within-Group Leverage
    w_cols = within_feats + macro_feats
    turn_idx = w_cols.index("q_turnover_lag1_w")
    x_t = res_within["oos_x"]["q_turnover_lag1_w"].values
    y_t = res_within["oos_sv"][:, turn_idx]
    c_t = res_within["oos_x"]["cbrt_policy_rate"].values
    sc = ax3.scatter(x_t, y_t, c=c_t, cmap="coolwarm", s=16, alpha=0.75)
    ax3.axhline(0.0, color="black", ls=":", lw=0.9)
    ax3.axvline(0.0, color="gray", ls="--", lw=0.8)
    cb = plt.colorbar(sc, ax=ax3, pad=0.02)
    cb.set_label("CBRT Policy Rate (%)", fontsize=8.5)
    ax3.set_title("C. Within-Sector Turnover SHAP Dependence\n(Excess Turnover vs. Excess NET)", fontsize=10.8, fontweight="bold")
    ax3.set_xlabel("Excess Turnover Ratio (t-1 vs. Group Mean)", fontsize=9.5)
    ax3.set_ylabel("OOS SHAP Value (pp vs. Group Mean)", fontsize=9.5)
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig5_within_sector_and_interactions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    out_json = {
        "within_sector_ml": {k: v for k, v in res_within.items() if k not in ("oos_sv", "oos_x")},
        "ias29_controlled_ml": {k: v for k, v in res_ias29.items() if k not in ("oos_sv", "oos_x")},
        "usd_net_ml": {k: v for k, v in res_usd.items() if k not in ("oos_sv", "oos_x")},
        "top_shap_interactions_q05": inter_df.head(15).to_dict(orient="records"),
    }
    with open(OUT_DIR / "ml_within_sector_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(out_json, fh, indent=2)

    print("\n=== Stage 2B Summary ===")
    print(f"Within-Sector Demeaned NET: XGB R2={res_within['xgb_r2']:.3f} (RMSE={res_within['xgb_rmse']:.3f}) vs Ridge R2={res_within['ridge_r2']:.3f}")
    print(f"IAS-29 Controlled Level NET: XGB R2={res_ias29['xgb_r2']:.3f} | Pre-IAS29 R2={res_ias29['pre_ias29_xgb_r2']:.3f}, Post-IAS29 R2={res_ias29['post_ias29_xgb_r2']:.3f}")
    print(f"USD-Return NET Target: XGB R2={res_usd['xgb_r2']:.3f} (RMSE={res_usd['xgb_rmse']:.3f}) vs Ridge R2={res_usd['ridge_r2']:.3f}")
    print("Top 5 Within-Sector OOS SHAP Drivers:")
    for r in res_within["shap_importance"][:5]:
        print(f"  {r['label']:40s} : {r['mean_abs_shap']:.3f}")
    print("Top 5 SHAP Interactions:")
    for r in inter_df.head(5).to_dict(orient="records"):
        print(f"  {r['pair_label']:55s} : {r['mean_abs_interaction']:.3f}")


if __name__ == "__main__":
    main()
