#!/usr/bin/env python3
"""Import data/hk_clinics_seed.csv into Mongo clinic collections."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.db.repositories import clinics as clinic_repo  # noqa: E402


def main() -> None:
    path = ROOT / "data" / "hk_clinics_seed.csv"
    if not path.is_file():
        print(f"Missing {path}")
        sys.exit(1)
    n_clinic = n_off = n_rev = 0
    seen_clinics: set[str] = set()
    seen_treatments: set[str] = set()

    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = row["clinic_id"].strip()
            tkey = row["treatment_key"].strip()
            if cid not in seen_clinics:
                clinic_repo.upsert_clinic(row)
                seen_clinics.add(cid)
                n_clinic += 1
            if tkey not in seen_treatments:
                clinic_repo.upsert_treatment({"treatment_key": tkey})
                seen_treatments.add(tkey)
            clinic_repo.upsert_offering(row)
            n_off += 1
            if row.get("review_score"):
                clinic_repo.upsert_review_score(row)
                n_rev += 1

    print(f"Imported clinics={n_clinic} offerings={n_off} review_scores={n_rev}")


if __name__ == "__main__":
    main()