"""
Stage 8: Journal-Grade Econometric Extensions:
  1. Global Financial Cycle Controls (VIX, US 2Y Yield, MSCI EM) in TWFE & HAC Local Projections.
  2. Corporate Short-Term Rollover Debt, Net Debt, & Geographic Revenue Split (within BIST-30 Corporates).
  3. Alternative Systemic Risk Benchmarks: Rolling 220-day Delta-CoVaR (Adrian & Brunnermeier, 2016)
     and Marginal Expected Shortfall MES (Acharya et al., 2017) vs. QVAR.
  4. Frequency-Domain Connectedness Decomposition (Barunik & Krehlik, 2018):
     Short-Run (1-5 trading days) vs. Long-Run (>5 trading days) spectral GFEVD.

Output:
    outputs/journal_extensions_results.json
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, t as t_dist
from sklearn.linear_model import Lasso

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


def ext1_global_financial_cycle(panel: pd.DataFrame) -> dict:
    glob = pd.read_csv(DATA_DIR / "global_controls_daily.csv", parse_dates=["Date"]).sort_values("Date")
    gq = (
        glob.groupby("Quarter", as_index=False)
        .agg(
            vix_mean=("VIX", "mean"),
            us2y_mean=("US2Y", "mean"),
            mscief_qret=("MSCIEF_LogRet", "sum"),
        )
        .sort_values("Quarter")
        .reset_index(drop=True)
    )
    gq["d_us2y"] = gq["us2y_mean"].diff().fillna(0.0)
    gq["vix_c"] = gq["vix_mean"] - gq["vix_mean"].mean()
    gq["dus2y_c"] = gq["d_us2y"] - gq["d_us2y"].mean()
    gq["emret_c"] = gq["mscief_qret"] - gq["mscief_qret"].mean()

    q05 = panel[panel["quantile"] == 0.05].copy().merge(gq, on="Quarter", how="left")
    q05["is_corp"] = (q05["Group"] == "Corporate").astype(int)
    q05["tight"] = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= "2025Q1")).astype(int)
    q05["post"] = (q05["Quarter"] >= "2025Q2").astype(int)

    q05["corp_x_tight"] = q05["is_corp"] * q05["tight"]
    q05["fintech_x_tight"] = q05["is_fintech"] * q05["tight"]
    q05["corp_x_post"] = q05["is_corp"] * q05["post"]
    q05["fintech_x_post"] = q05["is_fintech"] * q05["post"]
    # Sector x Global Cycle interactions
    for gcol, gpfx in [("is_corp", "corp"), ("is_fintech", "ft")]:
        q05[f"{gpfx}_x_vix"] = q05[gcol] * q05["vix_c"]
        q05[f"{gpfx}_x_dus2y"] = q05[gcol] * q05["dus2y_c"]
        q05[f"{gpfx}_x_emret"] = q05[gcol] * q05["emret_c"]

    firm_fe = pd.get_dummies(q05["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(q05["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    g_cols = [
        "corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post",
        "corp_x_vix", "corp_x_dus2y", "corp_x_emret",
        "ft_x_vix", "ft_x_dus2y", "ft_x_emret",
    ]
    X = pd.concat([pd.Series(1.0, index=q05.index, name="const"), q05[g_cols], firm_fe, qtr_fe], axis=1)
    m_net = twoway_cluster_ols(q05["NET"].values, X, q05["Instrument"], q05["Quarter"])
    m_to = twoway_cluster_ols(q05["TO"].values, X, q05["Instrument"], q05["Quarter"])

    # Sector-averaged HAC Local Projections controlling directly for VIX, d_US2Y, MSCI_EM_Ret
    mq = (
        q05.groupby("Quarter", as_index=False)
        .agg(
            cbrt_policy_rate=("cbrt_policy_rate", "mean"),
            cpi_yoy=("cpi_yoy", "mean"),
            usdtry_vol=("usdtry_vol", "mean"),
            vix_mean=("vix_mean", "mean"),
            d_us2y=("d_us2y", "mean"),
            mscief_qret=("mscief_qret", "mean"),
        )
        .sort_values("Quarter")
        .reset_index(drop=True)
    )
    mq["d_rate_10pp"] = mq["cbrt_policy_rate"].diff() / 10.0
    sec_q = q05.groupby(["Group", "Quarter"], as_index=False)[["NET", "TO"]].mean().merge(mq, on="Quarter", how="left")

    lp_glob = []
    for dep, grp in [("NET", "Bank"), ("TO", "Bank"), ("NET", "Corporate")]:
        sg = sec_q[sec_q["Group"] == grp].sort_values("Quarter").reset_index(drop=True)
        for h in [0, 1, 2]:
            sg["y"] = sg[dep].shift(-h) - sg[dep].shift(1)
            sg["lag1"] = sg[dep].shift(1)
            reg = sg.dropna(subset=["y", "d_rate_10pp", "lag1", "cpi_yoy", "usdtry_vol", "vix_mean", "d_us2y", "mscief_qret"])
            Xl = sm.add_constant(reg[["d_rate_10pp", "lag1", "cpi_yoy", "usdtry_vol", "vix_mean", "d_us2y", "mscief_qret"]])
            fit = sm.OLS(reg["y"].values, Xl).fit(cov_type="HAC", cov_kwds={"maxlags": max(h + 1, 2)})
            lp_glob.append({
                "dep": dep, "Group": grp, "h": h, "n_q": int(fit.nobs),
                "irf": round(float(fit.params["d_rate_10pp"]), 3),
                "se": round(float(fit.bse["d_rate_10pp"]), 3),
                "p": round(float(fit.pvalues["d_rate_10pp"]), 4),
            })

    return {
        "twfe_net_with_global": {
            "corp_x_tight": {"b": m_net["params"]["corp_x_tight"], "se": m_net["se"]["corp_x_tight"], "p": m_net["pval"]["corp_x_tight"]},
            "fintech_x_tight": {"b": m_net["params"]["fintech_x_tight"], "se": m_net["se"]["fintech_x_tight"], "p": m_net["pval"]["fintech_x_tight"]},
            "r2": m_net["r2"],
        },
        "twfe_to_with_global": {
            "corp_x_tight": {"b": m_to["params"]["corp_x_tight"], "se": m_to["se"]["corp_x_tight"], "p": m_to["pval"]["corp_x_tight"]},
            "r2": m_to["r2"],
        },
        "lp_hac_with_global": lp_glob,
    }


def ext2_corporate_debt_fx_mechanism(panel: pd.DataFrame) -> dict:
    debt = pd.read_csv(DATA_DIR / "bist_corp_debt_fx.csv")
    debt["Date"] = pd.to_datetime(debt["Date"], errors="coerce")
    debt = debt.dropna(subset=["Date"]).copy()
    debt["Quarter"] = debt["Date"].dt.to_period("Q").astype(str)
    debt = debt.rename(columns={
        "Short-Term Debt & Current Portion of Long-Term Debt": "st_debt",
        "Debt - Total": "tot_debt",
        "Cash & Short Term Investments": "cash",
        "Total Assets": "assets",
    })
    for c in ["st_debt", "tot_debt", "cash", "assets"]:
        debt[c] = pd.to_numeric(debt[c], errors="coerce")
    debt = debt.sort_values(["Instrument", "Quarter"]).drop_duplicates(["Instrument", "Quarter"], keep="last")
    debt["st_debt_assets"] = debt["st_debt"] / debt["assets"].replace(0, np.nan)
    debt["net_debt_assets"] = (debt["tot_debt"] - debt["cash"]) / debt["assets"].replace(0, np.nan)
    debt["st_debt_share"] = debt["st_debt"] / debt["tot_debt"].replace(0, np.nan)
    for c in ["st_debt_assets", "net_debt_assets", "st_debt_share"]:
        debt[f"{c}_lag1"] = debt.groupby("Instrument")[c].shift(1)

    # Verified TRBC domestic-demand vs. FX-revenue export-oriented corporate indicator
    domestic_corps = {"BIMAS.IS", "MGROS.IS", "TCELL.IS", "TTKOM.IS", "AEFES.IS"}

    corp = panel[(panel["quantile"] == 0.05) & (panel["Group"] == "Corporate")].copy()
    corp = corp.merge(
        debt[["Instrument", "Quarter", "st_debt_assets_lag1", "net_debt_assets_lag1", "st_debt_share_lag1"]],
        on=["Instrument", "Quarter"],
        how="left",
    )
    corp["is_exporter"] = (~corp["Instrument"].isin(domestic_corps)).astype(float)
    corp["tight"] = ((corp["Quarter"] >= "2023Q2") & (corp["Quarter"] <= "2025Q1")).astype(int)

    # Fill isolated missing lag with firm median
    for c in ["st_debt_assets_lag1", "net_debt_assets_lag1", "st_debt_share_lag1"]:
        corp[c] = corp[c].fillna(corp.groupby("Instrument")[c].transform("median")).fillna(corp[c].median())

    out = {"n_corp_obs": int(len(corp))}
    firm_fe = pd.get_dummies(corp["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(corp["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)

    for col, lbl in [
        ("st_debt_assets_lag1", "st_debt_to_assets"),
        ("st_debt_share_lag1", "st_debt_share_of_debt"),
        ("net_debt_assets_lag1", "net_debt_to_assets"),
        ("is_exporter", "exporter_vs_domestic"),
    ]:
        if col == "is_exporter":
            inter = corp["is_exporter"] * corp["tight"]
            X = pd.concat([pd.Series(1.0, index=corp.index, name="const"), pd.Series(inter, index=corp.index, name="z_x_tight"), firm_fe, qtr_fe], axis=1)
        else:
            z = (corp[col] - corp[col].mean()) / corp[col].std()
            inter = z * corp["tight"]
            X = pd.concat([pd.Series(1.0, index=corp.index, name="const"), pd.Series(z, index=corp.index, name="z_main"), pd.Series(inter, index=corp.index, name="z_x_tight"), firm_fe, qtr_fe], axis=1)
        m_net = twoway_cluster_ols(corp["NET"].values, X, corp["Instrument"], corp["Quarter"])
        m_to = twoway_cluster_ols(corp["TO"].values, X, corp["Instrument"], corp["Quarter"])
        out[lbl] = {
            "NET_z_x_tight": {"b": m_net["params"]["z_x_tight"], "se": m_net["se"]["z_x_tight"], "p": m_net["pval"]["z_x_tight"]},
            "TO_z_x_tight": {"b": m_to["params"]["z_x_tight"], "se": m_to["se"]["z_x_tight"], "p": m_to["pval"]["z_x_tight"]},
        }
    return out


def ext3_covar_and_mes(panel: pd.DataFrame) -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    macro = pd.read_csv(DATA_DIR / "cbrt_macro.csv", parse_dates=["Date"])
    rics = uni["Instrument"].tolist()
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[rics]
    ret = 100.0 * np.log(px).diff().dropna()
    xu = macro.set_index("Date")["XU100"].reindex(px.index).ffill().bfill()
    mkt = 100.0 * np.log(xu).diff().reindex(ret.index).dropna()
    common_idx = ret.index.intersection(mkt.index)
    ret = ret.loc[common_idx]
    mkt = mkt.loc[common_idx]

    # Rolling 220-day weekly step (matching QVAR cadence)
    eval_idx = list(range(219, len(ret), 5))
    if eval_idx[-1] != len(ret) - 1:
        eval_idx.append(len(ret) - 1)

    rows = []
    from sklearn.linear_model import QuantileRegressor
    for idx in eval_idx:
        dt = ret.index[idx]
        qtr = dt.to_period("Q").strftime("%YQ%q")
        Y_w = ret.iloc[idx - 219 : idx + 1].values
        m_w = mkt.iloc[idx - 219 : idx + 1].values
        tail_mask = m_w <= np.quantile(m_w, 0.05)
        for j, ric in enumerate(rics):
            rj = Y_w[:, j]
            mes = float(-np.mean(rj[tail_mask]))  # positive = larger systemic downside loss
            # Delta-CoVaR via 5% quantile regression of market on firm j
            qr = QuantileRegressor(quantile=0.05, alpha=0.0, solver="highs").fit(rj[:, None], m_w)
            beta_q = float(qr.coef_[0])
            var05 = float(np.quantile(rj, 0.05))
            med = float(np.median(rj))
            dcovar = float(-beta_q * (var05 - med))  # positive = larger systemic drop caused by firm j
            rows.append({"Instrument": ric, "Quarter": qtr, "MES": mes, "DeltaCoVaR": dcovar})

    bm = pd.DataFrame(rows).groupby(["Instrument", "Quarter"], as_index=False)[["MES", "DeltaCoVaR"]].mean()
    q05 = panel[panel["quantile"] == 0.05].copy().merge(bm, on=["Instrument", "Quarter"], how="inner")
    q05["is_corp"] = (q05["Group"] == "Corporate").astype(int)
    q05["tight"] = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= "2025Q1")).astype(int)
    q05["post"] = (q05["Quarter"] >= "2025Q2").astype(int)
    q05["corp_x_tight"] = q05["is_corp"] * q05["tight"]
    q05["fintech_x_tight"] = q05["is_fintech"] * q05["tight"]
    q05["corp_x_post"] = q05["is_corp"] * q05["post"]
    q05["fintech_x_post"] = q05["is_fintech"] * q05["post"]

    firm_fe = pd.get_dummies(q05["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(q05["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([
        pd.Series(1.0, index=q05.index, name="const"),
        q05[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]],
        firm_fe, qtr_fe,
    ], axis=1)

    m_dc = twoway_cluster_ols(q05["DeltaCoVaR"].values, X, q05["Instrument"], q05["Quarter"])
    m_mes = twoway_cluster_ols(q05["MES"].values, X, q05["Instrument"], q05["Quarter"])

    return {
        "n_obs": int(len(q05)),
        "spearman_dcovar_vs_qvar_to": round(float(spearmanr(q05["DeltaCoVaR"], q05["TO"]).statistic), 4),
        "spearman_dcovar_vs_qvar_net": round(float(spearmanr(q05["DeltaCoVaR"], q05["NET"]).statistic), 4),
        "spearman_mes_vs_qvar_to": round(float(spearmanr(q05["MES"], q05["TO"]).statistic), 4),
        "spearman_mes_vs_qvar_net": round(float(spearmanr(q05["MES"], q05["NET"]).statistic), 4),
        "twfe_dcovar": {
            "corp_x_tight": {"b": m_dc["params"]["corp_x_tight"], "se": m_dc["se"]["corp_x_tight"], "p": m_dc["pval"]["corp_x_tight"]},
            "fintech_x_tight": {"b": m_dc["params"]["fintech_x_tight"], "se": m_dc["se"]["fintech_x_tight"], "p": m_dc["pval"]["fintech_x_tight"]},
            "r2": m_dc["r2"],
        },
        "twfe_mes": {
            "corp_x_tight": {"b": m_mes["params"]["corp_x_tight"], "se": m_mes["se"]["corp_x_tight"], "p": m_mes["pval"]["corp_x_tight"]},
            "fintech_x_tight": {"b": m_mes["params"]["fintech_x_tight"], "se": m_mes["se"]["fintech_x_tight"], "p": m_mes["pval"]["fintech_x_tight"]},
            "r2": m_mes["r2"],
        },
    }


def _bk_freq_task(task: tuple) -> tuple:
    """Barunik & Krehlik (2018) spectral GFEVD on L1-penalized VAR(1)."""
    dt_str, Y, alpha = task
    T, N = Y.shape
    mu = Y.mean(axis=0)
    sd = np.where(Y.std(axis=0) < 1e-8, 1.0, Y.std(axis=0))
    Z = (Y - mu) / sd
    Z_lag, Z_dep = Z[:-1], Z[1:]

    Phi = np.zeros((N, N), dtype=np.float64)
    inter = np.zeros(N, dtype=np.float64)
    for i in range(N):
        ls = Lasso(alpha=alpha, max_iter=2000).fit(Z_lag, Z_dep[:, i])
        Phi[i] = ls.coef_
        inter[i] = ls.intercept_
    U = Z_dep - (inter[None, :] + Z_lag @ Phi.T)
    Uc = U - U.mean(axis=0)
    Sigma = (Uc.T @ Uc) / max(len(Uc) - N - 1, 1) + 1e-8 * np.eye(N)
    diag_s = np.maximum(np.diag(Sigma), 1e-10)

    # Spectral integration over omega in [0, pi] (M = 100 grid points)
    # Short-run: 1-5 trading days => omega in [pi/5, pi]; Long-run: >5 days => omega in [0, pi/5)
    M = 100
    omegas = np.linspace(0.0, np.pi, M)
    d_om = omegas[1] - omegas[0]
    I_N = np.eye(N, dtype=np.complex128)

    num_sr = np.zeros((N, N), dtype=np.float64)
    num_lr = np.zeros((N, N), dtype=np.float64)
    den_tot = np.zeros(N, dtype=np.float64)

    for om in omegas:
        Psi_om = np.linalg.inv(I_N - Phi * np.exp(-1j * om))
        PS = Psi_om @ Sigma
        spec_diag = np.real(np.sum(PS * np.conj(Psi_om), axis=1))  # diag(Psi Sigma Psi*)
        num_om = (np.abs(PS) ** 2) / diag_s[None, :]
        den_tot += spec_diag * d_om
        if om >= np.pi / 5.0:
            num_sr += num_om * d_om
        else:
            num_lr += num_om * d_om

    # Barunik-Krehlik (2018) normalization by total cross-frequency sum per row
    theta_sr = num_sr / np.maximum(den_tot[:, None], 1e-12)
    theta_lr = num_lr / np.maximum(den_tot[:, None], 1e-12)
    row_tot = np.maximum((theta_sr + theta_lr).sum(axis=1, keepdims=True), 1e-12)
    theta_sr = (theta_sr / row_tot) * 100.0
    theta_lr = (theta_lr / row_tot) * 100.0

    to_sr = theta_sr.sum(axis=0) - np.diag(theta_sr)
    fr_sr = theta_sr.sum(axis=1) - np.diag(theta_sr)
    to_lr = theta_lr.sum(axis=0) - np.diag(theta_lr)
    fr_lr = theta_lr.sum(axis=1) - np.diag(theta_lr)
    return dt_str, to_sr, fr_sr, to_lr, fr_lr


def ext4_frequency_connectedness(panel: pd.DataFrame) -> dict:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    prices = pd.read_csv(DATA_DIR / "bist_daily_prices.csv", parse_dates=["Date"])
    rics = uni["Instrument"].tolist()
    px = prices.pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[rics]
    ret = 100.0 * np.log(px).diff().dropna()

    eval_idx = list(range(219, len(ret), 10))
    if eval_idx[-1] != len(ret) - 1:
        eval_idx.append(len(ret) - 1)
    Y_all = ret.values
    tasks = [(ret.index[idx].strftime("%Y-%m-%d"), Y_all[idx - 219 : idx + 1], 0.02) for idx in eval_idx]

    workers = min(8, os.cpu_count() or 4)
    rows = []
    tci_sr_list, tci_lr_list = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for dt_str, to_sr, fr_sr, to_lr, fr_lr in ex.map(_bk_freq_task, tasks, chunksize=8):
            qtr = pd.Timestamp(dt_str).to_period("Q").strftime("%YQ%q")
            tci_sr_list.append(float(np.mean(fr_sr)))
            tci_lr_list.append(float(np.mean(fr_lr)))
            for j, ric in enumerate(rics):
                rows.append({
                    "Instrument": ric, "Quarter": qtr,
                    "TO_SR": float(to_sr[j]), "NET_SR": float(to_sr[j] - fr_sr[j]),
                    "TO_LR": float(to_lr[j]), "NET_LR": float(to_lr[j] - fr_lr[j]),
                })

    bk_q = pd.DataFrame(rows).groupby(["Instrument", "Quarter"], as_index=False)[["TO_SR", "NET_SR", "TO_LR", "NET_LR"]].mean()
    q05 = panel[panel["quantile"] == 0.05].copy().merge(bk_q, on=["Instrument", "Quarter"], how="inner")
    q05["is_corp"] = (q05["Group"] == "Corporate").astype(int)
    q05["tight"] = ((q05["Quarter"] >= "2023Q2") & (q05["Quarter"] <= "2025Q1")).astype(int)
    q05["post"] = (q05["Quarter"] >= "2025Q2").astype(int)
    q05["corp_x_tight"] = q05["is_corp"] * q05["tight"]
    q05["fintech_x_tight"] = q05["is_fintech"] * q05["tight"]
    q05["corp_x_post"] = q05["is_corp"] * q05["post"]
    q05["fintech_x_post"] = q05["is_fintech"] * q05["post"]

    firm_fe = pd.get_dummies(q05["Instrument"], prefix="FE_F", drop_first=True, dtype=float)
    qtr_fe = pd.get_dummies(q05["Quarter"], prefix="FE_Q", drop_first=True, dtype=float)
    X = pd.concat([
        pd.Series(1.0, index=q05.index, name="const"),
        q05[["corp_x_tight", "fintech_x_tight", "corp_x_post", "fintech_x_post"]],
        firm_fe, qtr_fe,
    ], axis=1)

    res = {
        "n_windows": len(tasks),
        "tci_sr_mean": round(float(np.mean(tci_sr_list)), 2),
        "tci_lr_mean": round(float(np.mean(tci_lr_list)), 2),
        "tci_total_mean": round(float(np.mean(tci_sr_list) + np.mean(tci_lr_list)), 2),
    }
    for col in ["NET_SR", "TO_SR", "NET_LR", "TO_LR"]:
        m = twoway_cluster_ols(q05[col].values, X, q05["Instrument"], q05["Quarter"])
        res[f"twfe_{col}"] = {
            "corp_x_tight": {"b": m["params"]["corp_x_tight"], "se": m["se"]["corp_x_tight"], "p": m["pval"]["corp_x_tight"]},
            "fintech_x_tight": {"b": m["params"]["fintech_x_tight"], "se": m["se"]["fintech_x_tight"], "p": m["pval"]["fintech_x_tight"]},
            "r2": m["r2"],
        }
    return res


def main() -> None:
    panel = pd.read_csv(OUT_DIR / "ml_merged_panel.csv")
    res = {
        "ext1_global_cycle": ext1_global_financial_cycle(panel),
        "ext2_corporate_debt_fx": ext2_corporate_debt_fx_mechanism(panel),
        "ext3_covar_mes": ext3_covar_and_mes(panel),
        "ext4_frequency_bk": ext4_frequency_connectedness(panel),
    }
    out_path = OUT_DIR / "journal_extensions_results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
