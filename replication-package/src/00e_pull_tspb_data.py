"""
Stage 0E: Download public Turkish Capital Markets Association (TSPB) datasets.

Sources:
    https://tspb.org.tr/veriler/
    1. Monthly equity investor / account counts (AIM_veri_Spozet_2026_11_.xlsx)
    2. Equity trading by channel & investor type (BTVY_Veriler_ak_faaliyet_202512_2.xls)
    3. Broker-level quarterly/annual financial & activity data (BTVY_Veriler_ak_karsilastirmali_202512.xlsx)

Outputs:
    data/tspb/AIM_veri_Spozet_2026_11_.xlsx
    data/tspb/BTVY_Veriler_ak_faaliyet_202512_2.xls
    data/tspb/BTVY_Veriler_ak_karsilastirmali_202512.xlsx
"""

from __future__ import annotations

from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TSPB_DIR = PROJECT_ROOT / "data" / "tspb"
TSPB_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "AIM_veri_Spozet_2026_11_.xlsx": "https://tspb.org.tr/wp-content/uploads/2026/12/AIM_veri_Spozet_2026_11_.xlsx",
    "BTVY_Veriler_ak_faaliyet_202512_2.xls": "https://tspb.org.tr/wp-content/uploads/2026/06/BTVY_Veriler_ak_faaliyet_202512_2.xls",
    "BTVY_Veriler_ak_karsilastirmali_202512.xlsx": "https://tspb.org.tr/wp-content/uploads/2026/05/BTVY_Veriler_ak_karsilastirmali_202512.xlsx",
}


def main() -> None:
    headers = {"User-Agent": "Mozilla/5.0"}
    for fname, url in FILES.items():
        dest = TSPB_DIR / fname
        resp = requests.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        print(f"Downloaded {dest.name} ({len(resp.content):,} bytes)")


if __name__ == "__main__":
    main()
