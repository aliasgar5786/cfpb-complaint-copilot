"""Download CFPB's archived complaint export (narratives included) and build a balanced sample.

Source: CFPB Consumer Complaint Database Narratives Archive (US government public data).
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
CFPB stopped publishing narratives in its live API in August 2026; this archive is the official copy.
The 2026 exports carry almost no narratives, so we use the Nov-Dec 2025 export.
CFPB scrubs personal information from narratives before publication (shown as XXXX).

    python scripts/fetch_cfpb.py            # downloads ~64 MB zip (Nov-Dec 2025 complaints), writes data/complaints.jsonl
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import random
import sys
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
URL = "https://files.consumerfinance.gov/f/documents/CCDB_Export_14_November_2025_through_December_2025.zip"
OUT = ROOT / "data" / "complaints.jsonl"
PER_PRODUCT = 150
PRODUCTS = [
    "Credit reporting or other personal consumer reports",
    "Debt collection",
    "Checking or savings account",
    "Credit card",
    "Mortgage",
    "Money transfer, virtual currency, or money service",
    "Student loan",
    "Vehicle loan or lease",
]


def main() -> None:
    zpath = ROOT / "data" / "raw" / "ccdb_nov_dec_2025.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    if not zpath.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zpath)
    csv.field_size_limit(sys.maxsize)
    pools: dict[str, list[dict]] = {p: [] for p in PRODUCTS}
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", errors="replace")):
                text = (row.get("Consumer complaint narrative") or "").strip()
                if row["Product"] in pools and 250 <= len(text) <= 2500:
                    pools[row["Product"]].append({
                        "complaint_id": row["Complaint ID"],
                        "date_received": row["Date received"],
                        "product": row["Product"],
                        "sub_product": row["Sub-product"],
                        "issue": row["Issue"],
                        "sub_issue": row["Sub-issue"],
                        "company": row["Company"],
                        "state": row["State"],
                        "tags": row["Tags"] or "",
                        "company_response": row["Company response to consumer"],
                        "timely": row["Timely response?"],
                        "narrative": text,
                    })
    rng = random.Random(7)
    rows = []
    for p in PRODUCTS:
        pool = sorted(pools[p], key=lambda r: r["complaint_id"])
        rows += rng.sample(pool, min(PER_PRODUCT, len(pool)))
        print(f"{p}: {len(pool)} with narratives, sampled {min(PER_PRODUCT, len(pool))}")
    rng.shuffle(rows)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} complaints -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
