"""Broker checks for Section 5: the main comparison (Tables 2 and 3), the longer history and the regressions on digital access
(Table 4 and Appendix Table A8), the income mix, and Figures 1 to 4.

Reads data/ and outputs/, including data/free_prices_2012_2026.csv (daily closes from Yahoo Finance, used only before 2018 and for OSMEN).
Writes outputs/broker_checks_log.txt, outputs/exposure_2014_2026.npy, outputs/exposure_2014_2026_quarters.csv and the four figure files.
Run from the project folder:  python src/09e_broker_checks.py      (about 15 minutes on 12 cores)"""
import json, os, re, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import t as tdist
from sklearn.linear_model import QuantileRegressor
from statsmodels.stats.multitest import multipletests
ROOT = Path(__file__).resolve().parents[1]; D, O = ROOT / "data", ROOT / "outputs"
qstr = lambda d: pd.PeriodIndex(pd.to_datetime(d), freq="Q").strftime("%YQ%q")
SUB = {**dict.fromkeys("ISMEN.IS GEDIK.IS INFO.IS GLBMD.IS INVEO.IS".split(), "Brokers"), **dict.fromkeys("ISFIN.IS GARFA.IS".split(), "Leasing"), **dict.fromkeys("LOGO.IS ARENA.IS PKART.IS LINK.IS KRONT.IS".split(), "Tech")}
NEWB, ALL = ["OYYAT.IS", "UNLU.IS"], ["Banks", "Corporates", "Leasing", "Tech"]


def twoway(y, X, g1, g2):
    m = sm.OLS(y, X).fit(); V = lambda g: m.get_robustcov_results(cov_type="cluster", groups=pd.factorize(g)[0]).cov_params()
    a, b = V(g1), V(g2); c = a + b - V(g1.astype(str) + g2.astype(str)); s = np.sqrt(np.maximum(np.diag(c), np.maximum(np.diag(a), np.diag(b))))
    return m.params, s, 2 * tdist.sf(np.abs(m.params / s), max(min(g1.nunique(), g2.nunique()) - 1, 10))


def did(d, ctrl, lo, hi, post=None, trend=False, treat=("Brokers",), full=False):
    d = d[d.R.isin(list(treat) + list(ctrl))].reset_index(drop=True); B = d.R.isin(treat).astype(float); C = {"b": B * ((d.Quarter >= lo) & (d.Quarter <= hi))}
    if post: C["p"] = B * (d.Quarter >= post)
    if trend: C["t"] = B * d.Quarter.map({q: i for i, q in enumerate(sorted(d.Quarter.unique()))})
    X = pd.concat([pd.DataFrame(C).astype(float), pd.get_dummies(d.Instrument, dtype=float), pd.get_dummies(d.Quarter, drop_first=True, dtype=float)], axis=1)
    p, s, v = twoway(d.y.values, X.values, d.Instrument, d.Quarter); h = tdist.ppf(.975, max(min(d.Instrument.nunique(), d.Quarter.nunique()) - 1, 10)) * s[0]
    return (p[0], s[0], v[0]) if full else "%.2f [%.2f, %.2f] p=%.3f" % (p[0], p[0] - h, p[0] + h, v[0])


def perm(d, names, treat, a="2019Q1", lo="2023Q2", hi="2025Q1", pre="2023Q1", draws=None):
    W = d.pivot(index="Instrument", columns="Quarter", values="y").loc[names]; v = (W.loc[:, lo:hi].mean(axis=1) - W.loc[:, a:pre].mean(axis=1)).values
    k = np.isin(names, treat); n, m, T = len(names), int(k.sum()), v.sum(); obs = v[k].mean() - v[~k].mean()
    if draws: g = np.random.default_rng(1); S = np.array([v[g.permutation(n)[:m]].sum() for _ in range(draws)])
    else: S = np.array([v[list(i)].sum() for i in combinations(range(n), m)])
    return "%.2f perm p=%.3f" % (obs, np.mean(np.abs(S / m - (T - S) / (n - m)) >= abs(obs) - 1e-9))


NM = ["corp", "bank", "corp_std", "bank_std"]
FULL = {"corp": "to corporates, pp", "bank": "to banks, pp", "corp_std": "to corporates, own SD", "bank_std": "to banks, own SD"}


def say(*a):
    print(*a, flush=True)
    with open(O / "broker_checks_log.txt", "a", encoding="utf-8") as f: print(*a, file=f)


def head(s): say("\n=== " + s)


def cov(task):
    """Tail exposure (Equation 4a and 4b) for one window. h: return horizon in days. dim: adds the portfolio return of the day before and after."""
    x, C, B, h, dim = task; out = np.full((x.shape[1], 4), np.nan)
    if h > 1: c = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, 0)]); x = c[h:] - c[:-h]
    q = lambda y, X: QuantileRegressor(quantile=.05, alpha=0, solver="highs").fit(X, y).coef_
    for k, S in enumerate((C, B)):
        for i in range(x.shape[1]):
            s = S.copy(); s[i] = False; p = x[:, s].mean(1); d = np.quantile(p, .05) - np.quantile(p, .5)
            b = q(x[1:-1, i], np.c_[p[1:-1], p[:-2], p[2:]]).sum() if dim else q(x[:, i], p[:, None])[0]
            out[i, k] = -b * d; out[i, k + 2] = -b * d / x[:, i].std()
    return out


def run(X, idx, C, B, h=1, dim=False):
    with ProcessPoolExecutor(max(1, min((os.cpu_count() or 4) - 2, 14))) as ex: return np.array(list(ex.map(cov, [(X[i - 219:i + 1], C, B, h, dim) for i in idx], chunksize=4)))


def long(V, a, q, names, lab):
    w = pd.DataFrame(V[:, :, a], columns=names); w["Q"] = list(q); p = w.groupby("Q").mean().stack().rename("y").rename_axis(["Quarter", "Instrument"]).reset_index(); p["R"] = p.Instrument.map(dict(zip(names, lab))); return p


def hac(y, X, L=4): return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True})


def digital():
    f = D / "tspb"; x = pd.read_excel(f / "BTVY_Veriler_ak_faaliyet_202512_2.xls", sheet_name="1-Pay Piyasası", header=None); h = [str(v).strip() for v in x.iloc[1]]; l = [str(v).strip() for v in x.iloc[:, 1]]
    y = pd.DataFrame({k: {h[c]: pd.to_numeric(x.iloc[l.index(t), c], errors="coerce") for c in range(3, len(h)) if re.fullmatch(r"20\d\d/\d\d", h[c])} for k, t in {"ind": "Yurtiçi Bireyler", "tot": "TOPLAM", "net": "İnternet"}.items()})
    q = y.groupby(y.index.str[:4]).diff().fillna(y); q.index = [i[:4] + "Q%d" % (int(i[5:]) // 3) for i in q.index]; inv = {}; e = pd.ExcelFile(f / "AIM_veri_Spozet_2026_11_.xlsx")
    for s in e.sheet_names:
        d = e.parse(s, header=None, nrows=200); hd = [i for i in range(len(d)) if sum(bool(re.fullmatch(s + r"/\d\d", str(v).strip())) for v in d.iloc[i]) > 5]
        for i in range(70, len(d)):
            v = pd.to_numeric(d.iloc[i, 1:], errors="coerce")
            if any(re.match(r"Pay Senedi( Yatırımcıları)?$", str(t).strip()) for t in d.iloc[i, :2]) and len(v.dropna()) and 9e5 < v.dropna().iloc[0] < 9e6:
                r = max(k for k in hd if k < i)
                for j in range(1, d.shape[1]):
                    m = re.fullmatch(r"(\d{4})/(\d\d)", str(d.iloc[r, j]).strip())
                    if m and pd.notna(v[j]): inv[m.group(1) + "-" + m.group(2)] = float(v[j])
                break
    inv = pd.Series(inv).sort_index(); return y, q, inv, inv.groupby([i[:4] + "Q%d" % ((int(i[5:]) + 2) // 3) for i in inv.index]).mean()


def checks():
    uni = pd.read_csv(D / "bist_universe.csv"); rics = np.array(uni.Instrument); g = dict(zip(uni.Instrument, uni.Group)); lab = np.array([SUB.get(r, {"Bank": "Banks", "Corporate": "Corporates"}.get(g[r])) for r in rics]); b = lab == "Brokers"; tech = lab == "Tech"; BRK = list(rics[b]); C, B = lab == "Corporates", lab == "Banks"
    rl = 100 * np.log(pd.read_csv(D / "bist_daily_prices.csv", parse_dates=["Date"]).pivot(index="Date", columns="Instrument", values="PriceClose").sort_index().ffill()[list(rics)]).diff().dropna()
    fp = pd.read_csv(D / "free_prices_2012_2026.csv", parse_dates=["Date"], index_col="Date").ffill(); rf = 100 * np.log(fp).diff(); step = lambda n: sorted(set(range(219, n, 5)) | {n - 1})
    Bq = ("2019Q1", "2019Q4"); Hq = ("2021Q2", "2022Q4")
    sh = lambda p, lo=Bq, hi=Hq: "%s | %s" % (did(p[((p.Quarter >= lo[0]) & (p.Quarter <= lo[1])) | ((p.Quarter >= hi[0]) & (p.Quarter <= hi[1]))], ALL, *hi), perm(p, rics, BRK, lo[0], hi[0], hi[1], lo[1]))

    head("A. Tail exposure by group and period, all 405 windows, the paper's data")
    ix = step(len(rl)); q = qstr(rl.index[ix]); V = run(rl.values, ix, C, B)
    for a, j in enumerate(NM):
        p = long(V, a, q, rics, lab); p = p[p.Quarter >= "2019Q1"]
        for nm, k in [("brokers", p.R == "Brokers"), ("all 31 other firms", p.R != "Brokers"), ("banks", p.R == "Banks"), ("corporates", p.R == "Corporates"), ("technology", p.R == "Tech"), ("leasing", ~p.R.isin(["Brokers", "Banks", "Corporates", "Tech"]))]:
            f = lambda lo, hi: p[k & (p.Quarter >= lo) & (p.Quarter <= hi)].y.mean(); say("%-24s %-20s 2019 %.2f | 2021Q2-2022Q4 %.2f || 2019Q1-2023Q1 %.3f | 2023Q2-2025Q1 %.3f | 2025Q2-2026Q4 %.3f" % (FULL[j], nm, f("2019Q1", "2019Q4"), f("2021Q2", "2022Q4"), f("2019Q1", "2023Q1"), f("2023Q2", "2025Q1"), f("2025Q2", "2026Q4")))
        say("   extra rise of brokers, 2019 to 2021Q2-2022Q4:", sh(p))
    pv = [.046, .308, .016, .0002, .0038, .0011, .0037]; say("Holm-adjusted p-values of the seven outcomes in Table 2 (own share, corporate share, bank share, pp corporates, pp banks, SD corporates, SD banks):", multipletests(pv, method="holm")[1].round(4).tolist())

    head("B. Thin trading: share of days with a zero return, %, and exposure measured in ways that allow for it")
    o = rf["OSMEN.IS"].reindex(rl.index).fillna(0.); z = (rl == 0); t = pd.DataFrame({k: 100 * z.loc[:, m].mean(axis=1).groupby(z.index.year).mean() for k, m in {"brokers": b, "other firms": ~b, "technology": tech}.items()}); t["OSMEN"] = 100 * (o == 0).groupby(o.index.year).mean(); say(t.round(1).T.to_string())
    R7 = rl.copy(); R7["OSMEN.IS"] = o; n7 = np.append(rics, "OSMEN.IS"); l7 = np.append(lab, "Brokers"); keep = [k for k, v in zip(ix, q) if Bq[0] <= v <= Bq[1] or Hq[0] <= v <= Hq[1]]; kq = qstr(rl.index[keep])
    zs = pd.DataFrame([(R7.values[i - 219:i + 1] == 0).mean(0) * 100 for i in keep], columns=n7); zs["Q"] = kq; zq = zs.groupby("Q").mean().stack().rename("z").rename_axis(["Quarter", "Instrument"]).reset_index()
    for tag, h, dim in [("daily returns", 1, False), ("daily returns, with the portfolio return of the day before and after", 1, True), ("two-day returns", 2, False), ("five-day returns", 5, False)]:
        W = run(R7.values, keep, l7 == "Corporates", l7 == "Banks", h, dim); say("--", tag)
        for a, j in enumerate(NM):
            p = long(W, a, kq, n7, l7); e = p[p.Instrument != "OSMEN.IS"].reset_index(drop=True); m = e.merge(zq, on=["Instrument", "Quarter"]); X = pd.concat([pd.DataFrame({"b": ((m.R == "Brokers") & (m.Quarter >= Hq[0])).astype(float), "z": m.z}), pd.get_dummies(m.Instrument, dtype=float), pd.get_dummies(m.Quarter, drop_first=True, dtype=float)], axis=1); c, s, v = twoway(m.y.values, X.values, m.Instrument, m.Quarter); u = p[p.Instrument == "OSMEN.IS"]
            say("%-24s five brokers %s | controlling for zero-return days %.2f (SE %.2f, p=%.3f) | six brokers with OSMEN %s | OSMEN alone %.2f to %.2f" % (FULL[j], sh(e), c[0], s[0], v[0], did(p, ALL, *Hq), u[u.Quarter <= Bq[1]].y.mean(), u[u.Quarter >= Hq[0]].y.mean()))

    head("C. Was 2019 a normal base? Exposure from 2014, free prices before 2018 joined to the paper's data")
    hst = rf.loc["2013-05-02":"2017-12-31", list(rics)]; say("returns beyond the 20%% price limit set to zero: %d" % int((hst.abs() > 23).sum().sum())); com = rl.index.intersection(rf.index); say("median correlation of daily returns, free and paper's prices, 2018-2026: %.3f" % np.median([np.corrcoef(rl.loc[com, r], rf.loc[com, r].fillna(0))[0, 1] for r in rics]))
    hst = hst.where(hst.abs() <= 23, 0.).fillna(0.); R = pd.concat([hst[hst.index < rl.index[0]], rl]); R = R[~R.index.duplicated()]; il = step(len(R)); ql = np.array(qstr(R.index[il])); L = run(R.values, il, C, B); np.save(O / "exposure_2014_2026.npy", L); pd.Series(ql).to_csv(O / "exposure_2014_2026_quarters.csv", index=False)
    y, tq, inv, iq = digital(); ze = y[y.index.str.endswith("/12")]; T = pd.DataFrame({"investors, million, December": (inv[inv.index.str.endswith("-12")] / 1e6).rename(lambda s: s[:4]), "online, % of trading by individuals": (100 * ze.net / ze.ind).rename(lambda s: s[:4]), "online, % of all trading": (100 * ze.net / ze.tot).rename(lambda s: s[:4])})
    for a, j in enumerate(NM):
        for nm, k in [("brokers", b), ("others", ~b)]: w = pd.Series(L[:, k, a].mean(1)).groupby(ql).mean(); T["exposure %s, %s" % (FULL[j], nm)] = w.groupby(w.index.str[:4]).mean()
    say(T.loc["2014":].round(2).T.to_string())
    for a, j in enumerate(NM):
        p = long(L, a, ql, rics, lab)
        for nm, lo in [("base 2014Q2-2019Q4", ("2014Q2", "2019Q4")), ("base 2014Q2-2017Q4", ("2014Q2", "2017Q4")), ("base 2019", Bq)]: say("%-24s %s: %s" % (FULL[j], nm, sh(p, lo)))
        say("%-24s 2019 against 2014Q2-2017Q4: %s" % (FULL[j], sh(p, ("2014Q2", "2017Q4"), Bq)))

    head("D. Number of investors and move online, 2014Q2-2025Q4 (averages of four quarters, to match the 220-day windows)")
    on = (100 * tq.net / tq.ind).reindex(iq.index); X4 = pd.DataFrame({"investors": np.log(iq.rolling(4).mean()), "online": on.rolling(4).mean()}); Z = np.array([(R.values[i - 219:i + 1] == 0).mean(0) * 100 for i in il]); zg = pd.Series(Z[:, b].mean(1) - Z[:, ~b].mean(1)).groupby(ql).mean(); say("gap in zero-return days, brokers minus others, by year:", zg.groupby(zg.index.str[:4]).mean().round(1).to_dict())
    say("average number of investors, million: 2019 %.2f, 2021Q2-2022Q4 %.2f, log change %.3f" % (iq["2019Q1":"2019Q4"].mean() / 1e6, iq["2021Q2":"2022Q4"].mean() / 1e6, np.log(iq["2021Q2":"2022Q4"].mean() / iq["2019Q1":"2019Q4"].mean())))
    gap = lambda m, r, a: pd.Series(L[:, m, a].mean(1) - L[:, r, a].mean(1)).groupby(ql).mean(); ff = lambda m, ks: " ".join("%s %.4f (SE %.4f, p=%.3f)" % (k, m.params[k], m.bse[k], m.pvalues[k]) for k in ks); xs = ["investors", "online"]
    for a, j in enumerate(NM):
        for nm, yy in [("brokers minus all other firms", gap(b, ~b, a)), ("placebo, technology firms minus banks and corporates", gap(tech, C | B, a))]:
            d = pd.concat([yy.rename("y"), X4, zg.rename("thin")], axis=1).loc["2014Q2":].dropna(); d["t"] = np.arange(len(d)) / 4; d4 = d.diff(4).dropna(); m = hac(d.y, d[xs + ["t"]]); w = d.drop([i for i in ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"] if i in d.index])
            say("%-24s %s, n=%d | with trend: %s, R2 %.2f | trend, 8 lags: %s | four-quarter changes: %s" % (FULL[j], nm, len(d), ff(m, xs), m.rsquared, ff(hac(d.y, d[xs + ["t"]], 8), xs), ff(hac(d4.y, d4[xs], 7), xs)))
            if nm[0] == "b": say("      without 2020Q1-2021Q1: %s | adding thin trading: %s | investors only, with trend: %s" % (ff(hac(w.y, w[xs + ["t"]]), xs), ff(hac(d.y, d[xs + ["thin", "t"]]), xs + ["thin"]), ff(hac(d.y, d[["investors", "t"]]), ["investors"])))
    X1 = pd.DataFrame({"investors": np.log(iq), "online": on})
    for a, j in enumerate(NM): d = pd.concat([gap(b, ~b, a).rename("y"), X1], axis=1).loc["2014Q2":].dropna(); d["t"] = np.arange(len(d)) / 4; say("%-24s same-quarter values instead of averages, with trend: %s" % (FULL[j], ff(hac(d.y, d[xs + ["t"]]), xs)))
    tot, kid = {"2019": 82579440, "2022": 84979913, "2023": 85325965, "2025": 85878556}, {"2019": 18961753, "2022": 18856844, "2023": 18634959, "2025": 18054166}; say("equity investors in % of the population aged 15 and over (World Bank, SP.POP.TOTL and SP.POP.0014.TO):", {k: round(100 * inv[k + "-12"] / (tot[k] - kid[k]), 1) for k in tot})

    head("E. Facts used in the corrected sentences")
    c = pd.read_csv(O / "qvar_tci_timeseries.csv", parse_dates=["Date"]); c = c[c["quantile"] == .05].set_index("Date").TCI; say("total connectedness:", {d: round(float(c[d]), 2) for d in ["2020-03-05", "2020-03-12", "2021-01-21", "2021-01-28", "2021-03-18", "2021-03-25"]}, "| peak %.2f on %s" % (c.max(), c.idxmax().date()), "| weeks above 85:", {str(k): int(v) for k, v in c[c > 85].groupby(c[c > 85].index.to_period("Q")).size().items()})
    r = pd.read_csv(D / "cbrt_macro.csv", parse_dates=["Date"]).set_index("Date").CBRT_PolicyRate.dropna(); r = r[r.diff() != 0]["2024-12":]; say("policy rate changes:", {str(k.date()): float(v) for k, v in r.items()})
    for k, v in json.load(open(O / "referee_audit_results.json", encoding="utf-8"))["evds_survey_lp"].items():
        if isinstance(v, list) and "dep" in v[0]: say("policy surprise (per percentage point), NET,", k, [(x["Group"], x["h"], x["b"], x["p"]) for x in v if x["dep"] == "NET" and x["p"] < .1] or "no estimate with p < 0.10")
    n = pd.read_csv(O / "firm_quarter_net_spillovers.csv"); n = n[n["quantile"] == .05] if "quantile" in n else n
    for f in ("INFO.IS", "ISMEN.IS"):
        e = n[n.Instrument == f]; per = [("2019Q1", "2023Q1"), ("2023Q2", "2025Q1"), ("2025Q2", "2026Q4")]; say(f, "TO and NET by period:", [(round(float(e[(e.Quarter >= u) & (e.Quarter <= w)].TO.mean()), 2), round(float(e[(e.Quarter >= u) & (e.Quarter <= w)].NET.mean()), 2)) for u, w in per])
    say("\ndone")


def facts():
    uni = pd.read_csv(D / "bist_universe.csv"); b = np.array([SUB.get(r) == "Brokers" for r in uni.Instrument]); L = np.load(O / "exposure_2014_2026.npy"); q = pd.read_csv(O / "exposure_2014_2026_quarters.csv").iloc[:, 0].values
    y, tq, inv, iq = digital(); on = (100 * tq.net / tq.ind).reindex(iq.index); X = pd.DataFrame({"investors": np.log(iq.rolling(4).mean()), "online": on.rolling(4).mean()})

    head("G. What the regression in Section D implies for the change from 2019 to 2021Q2-2022Q4")
    av = lambda s: s["2021Q2":"2022Q4"].mean() - s["2019Q1":"2019Q4"].mean()
    say("four-quarter averages, change: log investors %.3f, online share %.1f points (from %.1f to %.1f)" % (av(X.investors), av(X.online), X.online["2019Q1":"2019Q4"].mean(), X.online["2021Q2":"2022Q4"].mean())); say("correlation of the two four-quarter averages, 2014Q2-2025Q4: %.2f, after removing a trend from both: %.2f" % (X.loc["2014Q2":"2025Q4"].corr().iloc[0, 1], (lambda Z: np.corrcoef(*[z - np.polyval(np.polyfit(range(len(z)), z, 1), range(len(z))) for z in Z.values.T])[0, 1])(X.loc["2014Q2":"2025Q4"])))
    for a, j in enumerate(NM):
        g = pd.Series(L[:, b, a].mean(1) - L[:, ~b, a].mean(1)).groupby(q).mean(); d = pd.concat([g.rename("y"), X], axis=1).loc["2014Q2":].dropna(); d["t"] = np.arange(len(d)) / 4; m = hac(d.y, d[["investors", "online", "t"]]); say("%-24s change to explain %.2f | investors %.2f | online %.2f | trend %.2f (coefficient per year %.3f, p=%.3f)" % (FULL[j], av(d.y), m.params["investors"] * av(d.investors), m.params["online"] * av(d.online), m.params["t"] * av(d.t), m.params["t"], m.pvalues["t"]))

    head("H. Share of commissions on shares and interest from clients in the income of all brokers, %")
    f = pd.ExcelFile(D / "tspb" / "BTVY_Veriler_ak_karsilastirmali_202512.xlsx"); I = {"net": "Toplam Net Aracılık", "com": "Hisse Senedi Aracılık", "prop": "Kurum Portföyü", "fin": "Kurumsal Finansman", "am": "Varlık Yönetimi", "int": "Müşterilerden Alınan Faiz", "oth": "Diğer Gelirler"}; R = {}
    for Y in range(2015, 2026):
        d = f.parse([s for s in f.sheet_names if s.strip() == "%d-12" % Y][0], header=None, nrows=135); h = [str(v).upper() for v in d.iloc[0]]; l = d.iloc[:, 0].astype(str); cs = [i for i, t in enumerate(h) if i > 2 and t not in ("NAN", "") and "TOPLAM" not in t and "TOTAL" not in t]
        row = lambda v: [i for i in np.where(l.str.contains(v, regex=False))[0] if i > 95][:1]
        g = {k: pd.to_numeric(d.iloc[row(v)[0], cs], errors="coerce").sum() if row(v) else 0. for k, v in I.items()}; R[Y] = 100 * (g["com"] + g["int"]) / sum(g[k] for k in ("net", "prop", "fin", "am", "int", "oth"))
    say({k: round(float(v)) for k, v in R.items()}); say("\ndone")


def figures():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "axes.unicode_minus": False, "font.size": 12}); OUT = O


    def box(ax, x, y, w, h, title, lines, fs=12.5):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="black", lw=1.6)); ax.text(x + w / 2, y + h - .035, title, ha="center", va="top", fontsize=fs + 1, fontweight="bold")
        nt = title.count("\n") + 1; top = y + h - .045 - .048 * nt; ax.plot([x + .012, x + w - .012], [top, top], color="black", lw=.9); ax.text(x + w / 2, (y + top) / 2, "\n".join(lines), ha="center", va="center", fontsize=fs, linespacing=1.35)


    def arrow(ax, a, b, style="-"): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5, ls=style, shrinkA=0, shrinkB=0, mutation_scale=16))


    def canvas(h): f, ax = plt.subplots(figsize=(13.5, h)); ax.set_xlim(-.005, 1.005); ax.set_ylim(-.02, 1); ax.axis("off"); return f, ax


    f, ax = canvas(6.2); ax.set_ylim(.04, 1)
    for x, t in [(.135, "Two forces"), (.5, "Possible links to listed brokers"), (.865, "What is measured")]: ax.text(x, .975, t, ha="center", fontsize=14.5, fontweight="bold")
    box(ax, .0, .53, .27, .38, "Wider digital access\n(mainly 2020-2022)", ["New individual investors", "Trading moves online", "Remote account opening", "allowed from March 2022"])
    box(ax, .0, .06, .27, .38, "Monetary tightening\n(2023Q2-2025Q1)", ["Policy rate from 8.50% to 50.00%", "Limits on loan growth", "End of FX-protected deposits"])
    box(ax, .365, .69, .27, .22, "1. Shared investors", ["The same new investors trade", "broker shares and other shares"])
    box(ax, .365, .4, .27, .22, "2. Client income", ["Commissions and client loans", "rise and fall with the market"])
    box(ax, .365, .06, .27, .26, "3. Corporate and bank stress", ["Higher funding costs reach brokers", "through clients and lenders"])
    box(ax, .73, .62, .27, .29, "Brokers", ["Tail exposure to corporates", "and to banks", "Own share of variance", "Compared with 31 other firms"])
    box(ax, .73, .34, .27, .21, "Whole market", ["Connectedness of banks,", "corporates and non-banks"])
    box(ax, .73, .06, .27, .21, "Prediction", ["Balance sheets and", "portfolio risk"])
    for a, b in [((.27, .78), (.365, .8)), ((.27, .65), (.365, .52)), ((.27, .3), (.365, .45)), ((.27, .19), (.365, .19)), ((.635, .8), (.73, .8)), ((.635, .51), (.73, .72)), ((.635, .25), (.73, .66)), ((.635, .16), (.73, .42))]: arrow(ax, a, b)
    arrow(ax, (.865, .34), (.865, .27)); f.savefig(OUT / "Figure1_conceptual_framework.png", dpi=300, bbox_inches="tight"); plt.close(f)

    f, ax = canvas(6.8)
    box(ax, .0, .55, .305, .42, "1. Data", ["LSEG: prices and accounts, 36 firms,", "and 45 firms from December 2021", "TSPB: investors, online trading,", "brokers' income and client activity", "CBRT and FRED: rates, survey, VIX", "Longer price history from 2014"], 12)
    box(ax, .3475, .55, .305, .42, "2. Risk measures", ["Quantile VAR, 405 windows of 220 days", "Four sources of each firm's variance", "Tail exposure to corporates and banks,", "in percentage points and own SD"], 12)
    box(ax, .695, .55, .305, .42, "3. Main test", ["Brokers and 31 other firms,", "2019 compared with 2021Q2-2022Q4", "Firm and quarter effects,", "exact permutation test", "Price limits, crash days, thin trading,", "longer history, a broker not in the sample"], 12)
    box(ax, .695, .03, .305, .42, "4. Digital access", ["Number of investors and", "online trading, 2014-2025", "Placebo test on technology firms", "Client activity of four brokers"], 12)
    box(ax, .3475, .03, .305, .42, "5. Monetary tightening", ["Brokers, 2023Q2-2025Q1", "Whole market: trends, placebos,", "event days, local projections"], 12)
    box(ax, .0, .03, .305, .42, "6. Prediction", ["Connectedness predicted", "from balance sheets", "Portfolios sorted on prediction"], 12)
    for a, b in [((.305, .76), (.3475, .76)), ((.6525, .76), (.695, .76)), ((.8475, .55), (.8475, .45)), ((.695, .24), (.6525, .24)), ((.3475, .24), (.305, .24))]: arrow(ax, a, b)
    f.savefig(OUT / "Figure2_research_design.png", dpi=300, bbox_inches="tight"); plt.close(f)

    uni = pd.read_csv(D / "bist_universe.csv"); b = np.array([SUB.get(r) == "Brokers" for r in uni.Instrument]); L = np.load(O / "exposure_2014_2026.npy"); q = pd.read_csv(O / "exposure_2014_2026_quarters.csv").iloc[:, 0].values
    y, tq, inv, iq = digital(); pos = lambda i: np.array([int(s[:4]) + (int(s[5]) - .5) / 4 for s in i]); iv = (iq / 1e6)["2014Q1":]; on = (100 * tq.net / tq.ind)["2014Q1":]
    BL, OR, INK = "#257de0", "#f47230", "#333333"; f, A = plt.subplots(2, 2, figsize=(13.5, 8.6)); A = A.ravel()
    for ax in A:
        ax.axvspan(2019, 2020, color="#e4e4e4", lw=0, zorder=0); ax.axvspan(2021.25, 2023, color="#cfe0f5", lw=0, zorder=0); ax.axvspan(2023.25, 2025.25, color="#fbf0cc", lw=0, zorder=0)
        ax.set_xlim(2014, 2027); ax.set_xticks(range(2014, 2027, 2)); ax.grid(axis="y", color="#e9e9e9", lw=.7); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.tick_params(colors=INK, labelsize=12)
    A[0].plot(pos(iv.index), iv.values, color=INK, lw=2); A[0].set_title("A. Equity investors (million)", fontsize=14, fontweight="bold", loc="left"); A[0].set_ylim(0, 9)
    A[1].plot(pos(on.index), on.values, color=INK, lw=2); A[1].set_title("B. Online trading (% of trading by individuals)", fontsize=14, fontweight="bold", loc="left"); A[1].set_ylim(0, 100)
    for ax, a, t in [(A[2], 0, "C. Tail exposure to corporates (percentage points)"), (A[3], 1, "D. Tail exposure to banks (percentage points)")]:
        for m, c, s in [(b, BL, "-"), (~b, OR, "--")]: w = pd.Series(L[:, m, a].mean(1)).groupby(q).mean(); ax.plot(pos(w.index), w.values, color=c, lw=2, ls=s)
        ax.set_title(t, fontsize=14, fontweight="bold", loc="left"); ax.set_ylim(0, 4.6)
    f.legend(handles=[plt.Line2D([], [], color=BL, lw=2), plt.Line2D([], [], color=OR, lw=2, ls="--"), Patch(color="#e4e4e4"), Patch(color="#cfe0f5"), Patch(color="#fbf0cc")], labels=["Five brokers", "Other 31 firms", "Base year 2019", "Comparison period 2021Q2-2022Q4", "Monetary tightening 2023Q2-2025Q1"], loc="lower center", ncol=5, frameon=False, fontsize=12.5); f.tight_layout(rect=(0, .05, 1, 1), h_pad=2.2, w_pad=2.5); f.savefig(OUT / "Figure3_access_and_broker_exposure.png", dpi=300); plt.close(f)

    d = pd.read_csv(O / "broker_all_sources_timeseries.csv", index_col=0); x = pos(d.index); AQ = "#00b894"; f, A = plt.subplots(1, 2, figsize=(13.5, 5.9))
    for ax in A:
        ax.axvspan(2019, 2020, color="#e4e4e4", lw=0, zorder=0); ax.axvspan(2021.25, 2023, color="#cfe0f5", lw=0, zorder=0); ax.axvspan(2023.25, 2025.25, color="#fbf0cc", lw=0, zorder=0)
        ax.set_xlim(2019, 2027); ax.set_xticks(range(2019, 2028)); ax.grid(axis="y", color="#e9e9e9", lw=.7); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ("top", "right")]; ax.tick_params(colors=INK, labelsize=12)
    for k, c, l, t in [("brk_own", "black", "-", "Own share"), ("brk_corp", OR, "-", "From 15 corporates"), ("brk_bank", BL, "--", "From 9 banks"), ("brk_other", AQ, ":", "From other non-bank firms")]: A[0].plot(x, d[k], color=c, ls=l, lw=2.2, label=t)
    for k, c, l, t in [("brk_covar_corp_std", OR, "-", "Brokers, to corporates"), ("brk_covar_bank_std", BL, "-", "Brokers, to banks"), ("oth_covar_corp_std", OR, "--", "Other 31 firms, to corporates"), ("oth_covar_bank_std", BL, "--", "Other 31 firms, to banks")]: A[1].plot(x, d[k], color=c, ls=l, lw=2.2, label=t)
    A[0].set_ylim(0, 65); A[1].set_ylim(0, 1.25); A[0].set_title("A. Sources of brokers' variance (%)", fontsize=14, fontweight="bold", loc="left"); A[1].set_title("B. Tail exposure (own standard deviations)", fontsize=14, fontweight="bold", loc="left")
    for ax in A: ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2, frameon=False, fontsize=12.5)
    f.legend(handles=[Patch(color="#e4e4e4"), Patch(color="#cfe0f5"), Patch(color="#fbf0cc")], labels=["Base year 2019", "Comparison period 2021Q2-2022Q4", "Monetary tightening 2023Q2-2025Q1"], loc="lower center", ncol=3, frameon=False, fontsize=12.5); f.tight_layout(rect=(0, .06, 1, 1), w_pad=2.5); f.savefig(OUT / "Figure4_broker_variance_and_exposure.png", dpi=300); plt.close(f)
    print("four figures saved to", OUT)


if __name__ == "__main__":
    (O / "broker_checks_log.txt").write_text("", encoding="utf-8")
    checks(); facts(); figures()
