"""
Stage 2: Explainable ML (XGBoost + SHAP) Attribution of Tail-Risk Spillovers.

Merges Stage 1 firm-quarter NET spillovers (q = 0.05, 0.50) with lagged (q-1)
Refinitiv fundamentals, trading liquidity/volatility controls, and CBRT macro
controls. Evaluates XGBoost vs. Ridge/Logistic baselines using strictly causal
expanding-window time-series cross-validation, computes SHAP attributions,
and exports metrics, figures, and publication LaTeX tables.

Outputs:
    outputs/ml_merged_panel.csv
    outputs/ml_cv_metrics.json
    outputs/fig3_shap_summary.png
    outputs/table1_connectedness_summary.tex
    outputs/table2_ml_cv_shap.tex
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def winsorize_series(s: pd.Series, low: float = 0.01, high: float = 0.99) -> pd.Series:
    lo, hi = s.quantile(low), s.quantile(high)
    return s.clip(lower=lo, upper=hi)


def build_feature_panel() -> pd.DataFrame:
    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    fund = pd.read_csv(DATA_DIR / "bist_quarterly_fundamentals.csv", parse_dates=["Date"])
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")

    # Quarter-end market cap & trading stats from daily prices (fills any sparse fundamental mcap NAs)
    prices["Quarter"] = prices["Date"].dt.to_period("Q").astype(str)
    q_px = (
        prices.sort_values(["Instrument", "Date"])
        .groupby(["Instrument", "Quarter"], as_index=False)
        .agg(DailyMCap_QEnd=("CompanyMarketCap", "last"))
    )

    # Aggregate daily macro to quarterly
    macro["Quarter"] = macro["Date"].dt.to_period("Q").astype(str)
    q_macro = (
        macro.sort_values("Date")
        .groupby("Quarter", as_index=False)
        .agg(
            cbrt_policy_rate=("CBRT_PolicyRate", "mean"),
            cpi_yoy=("CPI_YoY", "mean"),
            usdtry_vol=("USDTRY_Vol20d", "mean"),
            usdtry_start=("USDTRY", "first"),
            usdtry_end=("USDTRY", "last"),
        )
    )
    q_macro["usdtry_q_ret"] = 100.0 * np.log(q_macro["usdtry_end"] / q_macro["usdtry_start"])

    # Clean fundamentals & build ratios on full quarterly history (2017Q3–2026Q3)
    fund = fund.sort_values(["Instrument", "Date"]).drop_duplicates(subset=["Instrument", "Quarter"])
    fund = fund.merge(q_px, on=["Instrument", "Quarter"], how="left")
    fund["MarketCap_Q"] = fund["CompanyMarketCap"].fillna(fund["DailyMCap_QEnd"])

    # Forward-fill occasional single-quarter missing balance-sheet item within firm (strictly causal)
    bs_cols = ["TotalAssets", "TotalDebtOutstanding", "NetIncome", "UnifiedOperatingExpense", "TotalEquity", "MarketCap_Q"]
    for c in bs_cols:
        fund[c] = fund.groupby("Instrument")[c].ffill()

    assets = fund["TotalAssets"].replace(0, np.nan)
    fund["log_assets"] = np.log(assets.clip(lower=1.0))
    fund["log_mcap"] = np.log(fund["MarketCap_Q"].clip(lower=1.0))
    fund["leverage"] = winsorize_series(fund["TotalDebtOutstanding"] / assets)
    fund["equity_to_assets"] = winsorize_series(fund["TotalEquity"] / assets)
    fund["roa"] = winsorize_series(fund["NetIncome"] / assets)
    fund["opex_intensity"] = winsorize_series(fund["UnifiedOperatingExpense"] / assets)
    fund["asset_growth_yoy"] = winsorize_series(fund.groupby("Instrument")["TotalAssets"].pct_change(4, fill_method=None))

    # Merge Stage 1 trading metrics by Instrument x Quarter (from q=0.05 rows, identical across quantiles)
    trading_q = (
        fq[fq["quantile"] == 0.05][["Instrument", "Quarter", "q_return_pct", "q_realized_vol", "q_turnover"]]
        .drop_duplicates()
        .sort_values(["Instrument", "Quarter"])
    )
    fund = fund.merge(trading_q, on=["Instrument", "Quarter"], how="left")

    # Strictly lag ALL firm-level balance-sheet and trading predictors by 1 quarter (q-1 -> predict q)
    lag_source_cols = [
        "log_assets",
        "log_mcap",
        "leverage",
        "equity_to_assets",
        "roa",
        "opex_intensity",
        "asset_growth_yoy",
        "q_return_pct",
        "q_realized_vol",
        "q_turnover",
    ]
    for col in lag_source_cols:
        fund[f"{col}_lag1"] = fund.groupby("Instrument")[col].shift(1)

    keep_fund_cols = ["Instrument", "Quarter"] + [f"{c}_lag1" for c in lag_source_cols]
    fund_lag = fund[keep_fund_cols].copy()

    # Merge onto Stage 1 firm-quarter spillovers (q = 0.05 and 0.50)
    panel = fq[fq["quantile"].isin([0.05, 0.50])].copy()
    panel = panel.merge(fund_lag, on=["Instrument", "Quarter"], how="inner")
    panel = panel.merge(q_macro[["Quarter", "cbrt_policy_rate", "cpi_yoy", "usdtry_vol", "usdtry_q_ret"]], on="Quarter", how="left")

    # Sector indicators
    panel["is_bank"] = (panel["Group"] == "Bank").astype(int)
    panel["is_fintech"] = (panel["Group"] == "FinTech_Brokerage").astype(int)
    panel["tightening_regime"] = ((panel["Quarter"] >= "2023Q2") & (panel["Quarter"] <= "2025Q1")).astype(int)

    # Drop early quarters before Stage 1 rolling window stabilized or lacking lagged trading vars
    panel = panel.dropna(subset=["q_realized_vol_lag1", "log_assets_lag1"]).sort_values(["quantile", "Quarter", "Instrument"]).reset_index(drop=True)
    return panel


FEATURE_COLS = [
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
    "is_bank",
    "is_fintech",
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
}


def expanding_cv_eval(df_q: pd.DataFrame) -> dict:
    """Strictly causal expanding-window time-series CV across test quarters."""
    quarters = sorted(df_q["Quarter"].unique())
    # First 12 quarters (~2019Q1–2021Q4) as minimum initial training window; expand 1 quarter at a time
    min_train_quarters = 12
    test_quarters = quarters[min_train_quarters:]

    y_reg_true, y_reg_xgb, y_reg_ridge = [], [], []
    y_cls_true, p_cls_xgb, p_cls_logit = [], [], []
    fold_records = []
    oos_shap_list = []
    oos_X_list = []

    for tq in test_quarters:
        train_df = df_q[df_q["Quarter"] < tq]
        test_df = df_q[df_q["Quarter"] == tq]

        X_tr, X_te = train_df[FEATURE_COLS], test_df[FEATURE_COLS]
        yr_tr, yr_te = train_df["NET"].values, test_df["NET"].values
        yc_tr, yc_te = train_df["is_net_transmitter"].values, test_df["is_net_transmitter"].values

        # Regression: XGBoost vs Ridge
        xgb_reg = xgb.XGBRegressor(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            min_child_weight=5,
            random_state=42,
            n_jobs=4,
        )
        xgb_reg.fit(X_tr, yr_tr)
        pred_xgb_r = xgb_reg.predict(X_te)

        ridge = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0)),
        ])
        ridge.fit(X_tr, yr_tr)
        pred_ridge_r = ridge.predict(X_te)

        # Classification: XGBClassifier vs LogisticRegression
        xgb_cls = xgb.XGBClassifier(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=3.0,
            min_child_weight=5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )
        xgb_cls.fit(X_tr, yc_tr)
        prob_xgb_c = xgb_cls.predict_proba(X_te)[:, 1]

        logit = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000)),
        ])
        logit.fit(X_tr, yc_tr)
        prob_logit_c = logit.predict_proba(X_te)[:, 1]

        # Collect OOS predictions & OOS SHAP values
        expl = shap.TreeExplainer(xgb_reg)
        sv = expl.shap_values(X_te)
        oos_shap_list.append(sv)
        oos_X_list.append(X_te)

        y_reg_true.extend(yr_te)
        y_reg_xgb.extend(pred_xgb_r)
        y_reg_ridge.extend(pred_ridge_r)

        y_cls_true.extend(yc_te)
        p_cls_xgb.extend(prob_xgb_c)
        p_cls_logit.extend(prob_logit_c)

        fold_records.append({
            "Quarter": tq,
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "xgb_rmse": float(root_mean_squared_error(yr_te, pred_xgb_r)),
            "ridge_rmse": float(root_mean_squared_error(yr_te, pred_ridge_r)),
        })

    y_reg_true = np.array(y_reg_true)
    y_reg_xgb = np.array(y_reg_xgb)
    y_reg_ridge = np.array(y_reg_ridge)
    y_cls_true = np.array(y_cls_true)
    p_cls_xgb = np.array(p_cls_xgb)
    p_cls_logit = np.array(p_cls_logit)

    oos_shap = np.vstack(oos_shap_list)
    oos_X = pd.concat(oos_X_list, ignore_index=True)

    # Full-sample model for smooth global SHAP inspection (reported alongside OOS SHAP)
    full_xgb_reg = xgb.XGBRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=3.0,
        min_child_weight=5,
        random_state=42,
        n_jobs=4,
    )
    full_xgb_reg.fit(df_q[FEATURE_COLS], df_q["NET"].values)

    metrics = {
        "n_obs": int(len(df_q)),
        "n_quarters_total": int(len(quarters)),
        "n_test_quarters": int(len(test_quarters)),
        "test_start_quarter": str(test_quarters[0]),
        "test_end_quarter": str(test_quarters[-1]),
        "n_oos_obs": int(len(y_reg_true)),
        "regression": {
            "xgb_rmse": float(root_mean_squared_error(y_reg_true, y_reg_xgb)),
            "xgb_mae": float(mean_absolute_error(y_reg_true, y_reg_xgb)),
            "xgb_r2": float(r2_score(y_reg_true, y_reg_xgb)),
            "ridge_rmse": float(root_mean_squared_error(y_reg_true, y_reg_ridge)),
            "ridge_mae": float(mean_absolute_error(y_reg_true, y_reg_ridge)),
            "ridge_r2": float(r2_score(y_reg_true, y_reg_ridge)),
        },
        "classification": {
            "xgb_roc_auc": float(roc_auc_score(y_cls_true, p_cls_xgb)),
            "xgb_pr_auc": float(average_precision_score(y_cls_true, p_cls_xgb)),
            "xgb_accuracy": float(accuracy_score(y_cls_true, (p_cls_xgb >= 0.5).astype(int))),
            "xgb_f1": float(f1_score(y_cls_true, (p_cls_xgb >= 0.5).astype(int))),
            "xgb_brier": float(brier_score_loss(y_cls_true, p_cls_xgb)),
            "logit_roc_auc": float(roc_auc_score(y_cls_true, p_cls_logit)),
            "logit_pr_auc": float(average_precision_score(y_cls_true, p_cls_logit)),
            "logit_accuracy": float(accuracy_score(y_cls_true, (p_cls_logit >= 0.5).astype(int))),
            "logit_f1": float(f1_score(y_cls_true, (p_cls_logit >= 0.5).astype(int))),
            "logit_brier": float(brier_score_loss(y_cls_true, p_cls_logit)),
        },
        "folds": fold_records,
    }
    return {
        "metrics": metrics,
        "oos_shap": oos_shap,
        "oos_X": oos_X,
        "full_model": full_xgb_reg,
    }


def plot_fig3_shap(res_q05: dict) -> list[dict]:
    oos_shap = res_q05["oos_shap"]
    oos_X = res_q05["oos_X"].copy()
    mean_abs = np.mean(np.abs(oos_shap), axis=0)
    imp_df = (
        pd.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["label"] = imp_df["feature"].map(FEATURE_LABELS)

    # Select top 3 continuous non-indicator drivers for dependence panels
    cont_drivers = [f for f in imp_df["feature"] if f not in ("is_bank", "is_fintech")][:3]

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.28)

    # Panel A (left top + bottom or top-left): Global OOS SHAP Beeswarm-style + bar
    ax_bar = fig.add_subplot(gs[0, 0])
    top12 = imp_df.head(12).iloc[::-1]
    colors_bar = ["#dc2626" if f in ("is_bank", "is_fintech") else "#1d4ed8" for f in top12["feature"]]
    ax_bar.barh(top12["label"], top12["mean_abs_shap"], color=colors_bar, alpha=0.88)
    ax_bar.set_xlabel("Mean |SHAP Value| (pp impact on NET Spillover)", fontsize=9.8)
    ax_bar.set_title("A. Out-of-Sample SHAP Feature Importance (q = 0.05)", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="x", alpha=0.25)

    # Panels B, C, D: Non-linear SHAP Dependence Plots for top 3 continuous drivers
    panel_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    panel_tags = ["B", "C", "D"]
    for ax, feat, tag in zip(panel_axes, cont_drivers, panel_tags):
        f_idx = FEATURE_COLS.index(feat)
        x_vals = oos_X[feat].values
        y_vals = oos_shap[:, f_idx]
        # Color by equity_to_assets_lag1 or cbrt_policy_rate (whichever isn't feat)
        color_feat = "cbrt_policy_rate" if feat != "cbrt_policy_rate" else "log_mcap_lag1"
        c_vals = oos_X[color_feat].values
        sc = ax.scatter(x_vals, y_vals, c=c_vals, cmap="coolwarm", s=16, alpha=0.72, edgecolors="none")
        ax.axhline(0.0, color="black", ls=":", lw=0.9)

        # Add binned quantile trend line
        valid = np.isfinite(x_vals) & np.isfinite(y_vals)
        if valid.sum() > 20:
            bins = pd.qcut(x_vals[valid], q=10, duplicates="drop")
            trend = pd.DataFrame({"x": x_vals[valid], "y": y_vals[valid], "b": bins}).groupby("b", observed=True).mean()
            ax.plot(trend["x"], trend["y"], color="#111827", lw=2.0, marker="o", ms=3.5, label="Binned Mean")

        cb = plt.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label(FEATURE_LABELS[color_feat], fontsize=8)
        ax.set_xlabel(FEATURE_LABELS[feat], fontsize=9.8)
        ax.set_ylabel("OOS SHAP Value (NET pp)", fontsize=9.5)
        ax.set_title(f"{tag}. Non-Linear SHAP Dependence: {FEATURE_LABELS[feat]}", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)

    plt.suptitle("Explainable ML Attribution of Left-Tail (q = 0.05) Net Directional Spillovers (Expanding-Window OOS)",
                 fontsize=12.5, fontweight="bold", y=0.98)
    out_fig = OUT_DIR / "fig3_shap_summary.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig}")
    return imp_df.to_dict(orient="records")


def write_latex_tables(panel: pd.DataFrame, metrics_q05: dict, metrics_q50: dict, shap_records: list[dict]) -> None:
    # Table 1: Stage 1 QVAR Connectedness Summary by Sector Group & Monetary Regime (q=0.05 vs q=0.50)
    fq = pd.read_csv(OUT_DIR / "firm_quarter_net_spillovers.csv")
    tci = pd.read_csv(OUT_DIR / "qvar_tci_timeseries.csv")

    fq["Regime"] = np.where(
        (fq["Quarter"] >= "2023Q2") & (fq["Quarter"] <= "2025Q1"),
        "Tightening (2023Q2--2025Q1)",
        np.where(fq["Quarter"] < "2023Q2", "Pre-Tightening (2018Q4--2023Q1)", "Post-Tightening (2025Q2--2026Q4)")
    )
    grp_names = {"Bank": "Banks (N=9)", "FinTech_Brokerage": "FinTech / Brokerages (N=12)", "Corporate": "BIST-30 Corporates (N=15)"}

    lines1 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Borsa Istanbul Quantile VAR Connectedness Across Monetary Regimes}",
        r"\label{tab:qvar_connectedness}",
        r"\small",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Regime & Sector Group & $\text{TO}_{q=0.05}$ & $\text{FROM}_{q=0.05}$ & $\text{NET}_{q=0.05}$ & $\text{NET}_{q=0.50}$ \\",
        r"\midrule",
    ]
    for reg in ["Pre-Tightening (2018Q4--2023Q1)", "Tightening (2023Q2--2025Q1)", "Post-Tightening (2025Q2--2026Q4)"]:
        for g in ["Bank", "FinTech_Brokerage", "Corporate"]:
            s05 = fq[(fq["Regime"] == reg) & (fq["Group"] == g) & (fq["quantile"] == 0.05)]
            s50 = fq[(fq["Regime"] == reg) & (fq["Group"] == g) & (fq["quantile"] == 0.50)]
            lines1.append(
                f"{reg} & {grp_names[g]} & {s05['TO'].mean():.2f} & {s05['FROM'].mean():.2f} & "
                f"{s05['NET'].mean():+.2f} & {s50['NET'].mean():+.2f} \\\\"
            )
        lines1.append(r"\midrule")

    tci_means = tci.groupby("quantile")["TCI"].agg(["mean", "min", "max"])
    lines1.append(
        rf"\multicolumn{{6}}{{l}}{{\textit{{Full-Sample TCI:}} "
        rf"$q=0.05$: {tci_means.loc[0.05, 'mean']:.2f}\% ({tci_means.loc[0.05, 'min']:.2f}--{tci_means.loc[0.05, 'max']:.2f}\%); "
        rf"$q=0.50$: {tci_means.loc[0.50, 'mean']:.2f}\%; "
        rf"$q=0.95$: {tci_means.loc[0.95, 'mean']:.2f}\%.}} \\"
    )
    lines1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "table1_connectedness_summary.tex").write_text("\n".join(lines1), encoding="utf-8")

    # Table 2: Expanding-Window ML CV Metrics & Top-10 SHAP Features
    r05 = metrics_q05["regression"]
    c05 = metrics_q05["classification"]
    r50 = metrics_q50["regression"]
    c50 = metrics_q50["classification"]

    lines2 = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Expanding-Window Out-of-Sample ML Performance and Top SHAP Predictors}",
        r"\label{tab:ml_cv_shap}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model / Metric & \multicolumn{2}{c}{Left Tail ($q=0.05$)} & \multicolumn{2}{c}{Median ($q=0.50$)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & XGBoost & Ridge / Logit & XGBoost & Ridge / Logit \\",
        r"\midrule",
        f"NET Spillover RMSE & {r05['xgb_rmse']:.3f} & {r05['ridge_rmse']:.3f} & {r50['xgb_rmse']:.3f} & {r50['ridge_rmse']:.3f} \\\\",
        f"NET Spillover $R^2$ & {r05['xgb_r2']:.3f} & {r05['ridge_r2']:.3f} & {r50['xgb_r2']:.3f} & {r50['ridge_r2']:.3f} \\\\",
        f"Transmitter ROC-AUC & {c05['xgb_roc_auc']:.3f} & {c05['logit_roc_auc']:.3f} & {c50['xgb_roc_auc']:.3f} & {c50['logit_roc_auc']:.3f} \\\\",
        f"Transmitter PR-AUC & {c05['xgb_pr_auc']:.3f} & {c05['logit_pr_auc']:.3f} & {c50['xgb_pr_auc']:.3f} & {c50['logit_pr_auc']:.3f} \\\\",
        f"Transmitter Accuracy & {c05['xgb_accuracy']:.3f} & {c05['logit_accuracy']:.3f} & {c50['xgb_accuracy']:.3f} & {c50['logit_accuracy']:.3f} \\\\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textbf{Top 10 Out-of-Sample SHAP Drivers ($q=0.05$, Mean $|$SHAP$|$ in pp)}} \\",
        r"\midrule",
    ]
    for rank, rec in enumerate(shap_records[:10], start=1):
        lines2.append(f"{rank}. {rec['label']} & \\multicolumn{{4}}{{c}}{{{rec['mean_abs_shap']:.3f}}} \\\\")
    lines2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "table2_ml_cv_shap.tex").write_text("\n".join(lines2), encoding="utf-8")
    print("Saved table1_connectedness_summary.tex and table2_ml_cv_shap.tex")


def main() -> None:
    panel = build_feature_panel()
    panel_path = OUT_DIR / "ml_merged_panel.csv"
    panel.to_csv(panel_path, index=False)
    print(f"Saved {panel_path} ({len(panel)} rows, quarters {panel['Quarter'].min()} to {panel['Quarter'].max()}).")

    print("Running expanding-window time-series CV for q = 0.05...")
    res_q05 = expanding_cv_eval(panel[panel["quantile"] == 0.05].copy())
    print("Running expanding-window time-series CV for q = 0.50...")
    res_q50 = expanding_cv_eval(panel[panel["quantile"] == 0.50].copy())

    shap_records = plot_fig3_shap(res_q05)

    payload = {
        "q05": res_q05["metrics"],
        "q50": res_q50["metrics"],
        "top_shap_q05": shap_records,
    }
    metrics_path = OUT_DIR / "ml_cv_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Saved {metrics_path}")

    write_latex_tables(panel, res_q05["metrics"], res_q50["metrics"], shap_records)

    print("\n=== Stage 2 Expanding-Window OOS CV Summary ===")
    for q_lbl, m in [("q=0.05", res_q05["metrics"]), ("q=0.50", res_q50["metrics"])]:
        print(f"[{q_lbl}] OOS n={m['n_oos_obs']} ({m['test_start_quarter']}–{m['test_end_quarter']})")
        print(f"  Reg  XGB  RMSE={m['regression']['xgb_rmse']:.3f}, R2={m['regression']['xgb_r2']:.3f} | "
              f"Ridge RMSE={m['regression']['ridge_rmse']:.3f}, R2={m['regression']['ridge_r2']:.3f}")
        print(f"  Cls  XGB  AUC={m['classification']['xgb_roc_auc']:.3f}, Acc={m['classification']['xgb_accuracy']:.3f} | "
              f"Logit AUC={m['classification']['logit_roc_auc']:.3f}, Acc={m['classification']['logit_accuracy']:.3f}")
    print("\nTop 8 OOS SHAP Drivers (q=0.05):")
    for rec in shap_records[:8]:
        print(f"  {rec['label']:32s} : {rec['mean_abs_shap']:.3f}")


if __name__ == "__main__":
    main()
