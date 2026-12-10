"""Assign a stratified train/test split to data/complaints.jsonl (25 test complaints per product)."""
from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "complaints.jsonl"
TEST_PER_PRODUCT = 25


def main() -> None:
    rows = [json.loads(l) for l in PATH.read_text().splitlines()]
    rng = random.Random(11)
    by_p: dict[str, list[dict]] = {}
    for r in rows:
        by_p.setdefault(r["product"], []).append(r)
    test_ids = set()
    for p, rs in sorted(by_p.items()):
        test_ids |= {r["complaint_id"] for r in rng.sample(sorted(rs, key=lambda r: r["complaint_id"]), TEST_PER_PRODUCT)}
    for r in rows:
        r["split"] = "test" if r["complaint_id"] in test_ids else "train"
    PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"test={len(test_ids)} train={len(rows) - len(test_ids)}")


if __name__ == "__main__":
    main()
