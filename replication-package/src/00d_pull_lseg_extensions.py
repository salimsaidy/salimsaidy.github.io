"""
Stage 0d: Pull Global Financial Cycle Controls (.VIX, US2YT=RR, .MSCIEF) and
BIST-30 Corporate Short-Term Debt / Foreign-Revenue Balance-Sheet Metrics
from LSEG Workspace (`lseg-data`).

Outputs:
    data/global_controls_daily.csv
    data/bist_corp_debt_fx.csv
"""

from __future__ import annotations

from pathlib import Path

import lseg.data as ld
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    uni = pd.read_csv(DATA_DIR / "bist_universe.csv")
    corps = uni[uni["Group"] == "Corporate"]["Instrument"].tolist()

    ld.open_session()
    try:
        # 1. Global Financial Cycle Controls (2018-01-01 to 2026-12-09)
        us2y_h = ld.get_history("US2YT=RR", fields=["YLDTOMAT"], start="2018-01-01", end="2026-12-09", interval="1D")
        em_h = ld.get_history(".MSCIEF", fields=["TRDPRC_1"], start="2018-01-01", end="2026-12-09", interval="1D")
        vix_fred = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS")
        vix_fred.columns = ["Date", "VIX"]
        vix_fred["Date"] = pd.to_datetime(vix_fred["Date"])
        vix_fred["VIX"] = pd.to_numeric(vix_fred["VIX"], errors="coerce")
        vix_h = vix_fred.set_index("Date")[["VIX"]].loc["2018-01-01":"2026-12-09"]

        for df in (us2y_h, em_h):
            df.index = pd.to_datetime(df.index).tz_localize(None)

        idx = vix_h.index.union(us2y_h.index).union(em_h.index).sort_values()
        glob = pd.DataFrame(index=idx)
        glob["VIX"] = pd.to_numeric(vix_h["VIX"], errors="coerce").reindex(idx).ffill()
        glob["US2Y"] = pd.to_numeric(us2y_h.iloc[:, 0], errors="coerce").reindex(idx).ffill()
        glob["MSCIEF"] = pd.to_numeric(em_h.iloc[:, 0], errors="coerce").reindex(idx).ffill()
        glob["MSCIEF_LogRet"] = 100.0 * np.log(glob["MSCIEF"]).diff()
        glob = glob.reset_index().rename(columns={"index": "Date", "Date": "Date"})
        glob["Quarter"] = pd.to_datetime(glob["Date"]).dt.to_period("Q").astype(str)
        glob_path = DATA_DIR / "global_controls_daily.csv"
        glob.to_csv(glob_path, index=False)
        print(f"Saved {glob_path} ({len(glob)} rows). Non-nulls:")
        print(glob[["VIX", "US2Y", "MSCIEF"]].notna().sum().to_dict())

        # 2. Corporate Short-Term Debt, Cash, Total Debt, Total Assets (Quarterly FQ0)
        q_df = ld.get_data(
            universe=corps,
            fields=[
                "TR.F.STDebtCurrPortOfLTDebt.date",
                "TR.F.STDebtCurrPortOfLTDebt",
                "TR.F.DebtTot",
                "TR.F.CashSTInvst",
                "TR.F.TotAssets",
            ],
            parameters={"SDate": "2018-01-01", "EDate": "2026-12-09", "Period": "FQ0", "Frq": "FQ"},
        )
        q_df.to_csv(DATA_DIR / "bist_corp_debt_fx.csv", index=False)
        print(f"Saved bist_corp_debt_fx.csv ({len(q_df)} rows), cols: {list(q_df.columns)}")
        print("Non-null debt cols:", q_df.notna().sum().to_dict())

        # Optional geographic revenue segment breakdown for export-revenue share
        try:
            geo = ld.get_data(
                universe=corps,
                fields=["TR.BGS.GeoSegmentName", "TR.BGS.GeoTotalRevenue"],
                parameters={"Period": "FY0"},
            )
            geo.to_csv(DATA_DIR / "bist_corp_geo_rev.csv", index=False)
            print(f"Saved bist_corp_geo_rev.csv ({len(geo)} rows)")
        except Exception as exc:
            print("Geo segment pull skipped:", exc)
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()
