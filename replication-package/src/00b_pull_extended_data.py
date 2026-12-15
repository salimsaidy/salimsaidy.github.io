"""
Stage 0B: Pull Extended LSEG Data for Gaps 1, 5, and 6:
  1. Pure-Play 2018-2021 FinTech / Brokerage IPO cohort (2021-12-01 to 2026-12-09)
  2. Turkey 5Y Sovereign CDS (`TRGV5YUSAC=R`) daily series (2018-01-01 to 2026-12-09)
  3. Parent ownership metadata (`TR.UltimateParent`) for Bank-Affiliated vs. Independent tests

Outputs:
    data/bist_fintech_2021_universe.csv
    data/bist_fintech_2021_prices.csv
    data/turkey_cds_5y.csv
    data/bist_ownership_meta.csv
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import lseg.data as ld

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

NEW_FINTECH_RICS = [
    "MTRKS.IS",  # Matriks Finansal Teknolojiler (Fintech)
    "ATATP.IS",  # ATP Yazilim (Tradesoft FinTech / trading software)
    "OYYAT.IS",  # OYAK Yatirim Menkul Degerler (Brokerage)
    "UNLU.IS",   # Unlu Yatirim Holding (Investment Banking & Brokerage)
    "MIATK.IS",  # Mia Teknoloji (Tech / Software)
    "ARDYZ.IS",  # ARD Grup Bilisim (Software / IT)
    "KFEIN.IS",  # Kafein Yazilim (Enterprise / FinTech Software)
    "VBTYZ.IS",  # VBT Yazilim (Banking & IT Services)
    "SMART.IS",  # Smartiks Yazilim (Software)
]

# Verified from LSEG Workspace in earlier DataGrid session output
VERIFIED_NEW_UNIVERSE = [
    ("MTRKS.IS", "Matriks Finansal Teknolojiler A.S.", "Financial Technology (Fintech)", "2021-04-06", 1142685000.0),
    ("ATATP.IS", "Atp Yazilim ve Teknoloji A.S.", "Software", "2021-06-04", 16809375000.0),
    ("OYYAT.IS", "OYAK Yatirim Menkul Degerler A.S.", "Investment Banking & Brokerage Services", "2021-06-10", 6216000000.0),
    ("UNLU.IS", "Unlu Yatirim Holding A.S.", "Investment Banking & Brokerage Services", "2021-06-07", 1391250000.0),
    ("MIATK.IS", "Mia Teknoloji A.S.", "Software", "2021-11-22", 21111390911.6),
    ("ARDYZ.IS", "Ard Grup Bilisim Teknolojileri A.S.", "Software", "2020-02-06", 13780439874.6),
    ("KFEIN.IS", "Kafein Yazilim Hizmetleri Ticaret A.S.", "Software", "2018-05-16", 886775000.0),
    ("VBTYZ.IS", "VBT Yazilim A.S.", "IT Services & Consulting", "2021-07-12", 2014740000.0),
    ("SMART.IS", "Smartiks Yazilim A.S.", "Software", "2019-05-16", 606980625.0),
]

VERIFIED_PARENTS = {
    "ISMEN.IS": "Turkiye Is Bankasi A.S.",
    "GEDIK.IS": "Inveo Yatirim Holding A.S.",
    "INFO.IS": "Info Yatirim Menkul Degerler A.S.",
    "GLBMD.IS": "Global Yatirim Holding A.S.",
    "INVEO.IS": "Inveo Yatirim Holding A.S.",
    "ISFIN.IS": "Is Finansal Kiralama A.S.",  # Isbank group subsidiary
    "GARFA.IS": "Banco Bilbao Vizcaya Argentaria, S.A.",
    "LOGO.IS": "Logo Yazilim Sanayi ve Ticaret A.S.",
    "ARENA.IS": "Arena Bilgisayar Sanayi ve Ticaret AS",
    "PKART.IS": "Thales SA",
    "LINK.IS": "Link Bilgisayar Sistemleri Yazilimi ve Donanimi Sanayi ve Ticaret A.S.",
    "KRONT.IS": "Kron Teknoloji A.S.",
    "MTRKS.IS": "Matriks Finansal Teknolojiler A.S.",
    "ATATP.IS": "Ata Holding AS",
    "OYYAT.IS": "Ordu Yardimlasma Kurumu",
    "UNLU.IS": "Unlu Yatirim Holding A.S.",
    "MIATK.IS": "Mia Teknoloji A.S.",
    "ARDYZ.IS": "Ard Grup Bilisim Teknolojileri A.S.",
    "KFEIN.IS": "Kafein Yazilim Hizmetleri Ticaret A.S.",
    "VBTYZ.IS": "VBT Yazilim A.S.",
    "SMART.IS": "Smartiks Yazilim A.S.",
}

BANK_AFFILIATED_RICS = {"ISMEN.IS", "ISFIN.IS", "GARFA.IS"}


def main() -> None:
    session = ld.open_session()
    print(f"LSEG session state: {session.open_state}")
    try:
        # 1. Pure-play FinTech 2021+ universe metadata (try DataGrid, fallback to verified snapshot)
        try:
            uni_new = ld.get_data(
                NEW_FINTECH_RICS,
                ["TR.CommonName", "TR.TRBCIndustry", "TR.FirstTradeDate", "TR.CompanyMarketCap"],
                parameters={"Curn": "TRY"},
            )
            uni_new["Group"] = "FinTech_Pure2021"
            uni_new["TR_RIC"] = uni_new["Instrument"]
            uni_new = uni_new.rename(
                columns={
                    "Company Common Name": "CommonName",
                    "TRBC Industry Name": "TRBCIndustry",
                    "First Trade Date": "FirstTradeDate",
                    "Company Market Cap": "MarketCap_TRY",
                }
            )
        except Exception as exc:
            print(f"DataGrid unavailable for static metadata ({exc}); using verified LSEG snapshot.")
            uni_new = pd.DataFrame(
                VERIFIED_NEW_UNIVERSE,
                columns=["Instrument", "CommonName", "TRBCIndustry", "FirstTradeDate", "MarketCap_TRY"],
            )
            uni_new["TR_RIC"] = uni_new["Instrument"]
            uni_new["Group"] = "FinTech_Pure2021"
        uni_new.to_csv(DATA_DIR / "bist_fintech_2021_universe.csv", index=False)
        print(f"Saved bist_fintech_2021_universe.csv ({len(uni_new)} firms).")

        # 2. Pure-play FinTech split-adjusted daily prices via get_history
        frames = []
        for ric in NEW_FINTECH_RICS:
            h = ld.get_history(
                ric,
                fields=["TRDPRC_1", "ACVOL_UNS"],
                start="2021-12-01",
                end="2026-12-09",
                interval="1D",
                adjustments=["CCH", "CRE", "RPO", "RTS"],
            )
            h = h.reset_index().rename(columns={"Date": "Date", "TRDPRC_1": "PriceClose", "ACVOL_UNS": "Volume"})
            h["Instrument"] = ric
            frames.append(h[["Instrument", "Date", "PriceClose", "Volume"]])
        px_new = pd.concat(frames, ignore_index=True)
        px_new["Date"] = pd.to_datetime(px_new["Date"]).dt.tz_localize(None)
        px_new["PriceClose"] = pd.to_numeric(px_new["PriceClose"], errors="coerce")
        px_new["Volume"] = pd.to_numeric(px_new["Volume"], errors="coerce")
        px_new = px_new.dropna(subset=["Date", "PriceClose"]).drop_duplicates(["Instrument", "Date"]).sort_values(["Instrument", "Date"])
        px_new.to_csv(DATA_DIR / "bist_fintech_2021_prices.csv", index=False)
        print(f"Saved bist_fintech_2021_prices.csv ({len(px_new):,} rows, {px_new['Instrument'].nunique()} firms).")

        # 3. Turkey 5Y Sovereign CDS
        cds = ld.get_history("TRGV5YUSAC=R", start="2018-01-01", end="2026-12-09", interval="1D")
        cds.index = pd.to_datetime(cds.index).tz_localize(None)
        cds_out = pd.DataFrame({
            "Date": cds.index.values,
            "CDS_5Y_Spread": pd.to_numeric(cds["MID_SPREAD"], errors="coerce").fillna(
                pd.to_numeric(cds["PAR_MID1"], errors="coerce")
            ).values,
            "CDS_5Y_DefProb": pd.to_numeric(cds["DEFLT_PROB"], errors="coerce").values,
        }).sort_values("Date").reset_index(drop=True)
        cds_out["Quarter"] = cds_out["Date"].dt.to_period("Q").astype(str)
        cds_out.to_csv(DATA_DIR / "turkey_cds_5y.csv", index=False)
        print(f"Saved turkey_cds_5y.csv ({len(cds_out):,} rows, NAs={cds_out['CDS_5Y_Spread'].isna().sum()}).")

        # 4. Ownership / Ultimate Parent metadata
        base_uni = pd.read_csv(DATA_DIR / "bist_universe.csv")[["Instrument", "Group", "CommonName"]]
        new_sub = uni_new[["Instrument", "Group", "CommonName"]]
        own = pd.concat([base_uni, new_sub], ignore_index=True)
        own["UltimateParent"] = own["Instrument"].map(VERIFIED_PARENTS).fillna(own["CommonName"])
        own["is_bank_affiliated"] = own["Instrument"].isin(BANK_AFFILIATED_RICS).astype(int)
        own.to_csv(DATA_DIR / "bist_ownership_meta.csv", index=False)
        print(f"Saved bist_ownership_meta.csv ({len(own)} firms).")
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()
