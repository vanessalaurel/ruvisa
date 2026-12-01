"""Check Mongo, catalog, and eval user_ids before you run Ollama tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent


def main() -> int:
    ok = True
    users = json.loads((EVALS_DIR / "users.json").read_text(encoding="utf-8"))
    tasks = []
    for line in (EVALS_DIR / "tasks.jsonl").read_text().splitlines():
        line = line.strip()
        if line:
            tasks.append(json.loads(line))

    try:
        import db.crud as crud
        from backend.app.db.client import get_database

        get_database().command("ping")
        print("OK  MongoDB ping")
    except Exception as e:
        print("FAIL MongoDB:", e)
        return 1

    try:
        n_prod, n_scores = crud.count_catalog_rows()
        print(f"OK  catalog products={n_prod} review_scores={n_scores}")
        if n_prod == 0:
            print("WARN catalog empty — run scripts/migrate_sqlite_to_mongo.py")
            ok = False
    except Exception as e:
        print("FAIL catalog:", e)
        ok = False

    for t in tasks:
        if t.get("id", "").startswith("TODO_"):
            continue
        uid = t["user_id"]
        spec = users.get(uid)
        if not spec:
            print(f"WARN task {t['id']} user {uid} not in users.json")
        user = crud.get_user(uid)
        if not user:
            print(f"FAIL task {t['id']}: user_id {uid!r} not in Mongo")
            ok = False
            continue
        histories = crud.get_analysis_history(uid, limit=50)
        purchases = crud.get_purchase_history(uid, limit=50)
        if spec:
            if len(histories) < spec.get("min_analyses", 0):
                print(f"WARN {t['id']}: need min_analyses={spec['min_analyses']}, have {len(histories)}")
            if len(purchases) < spec.get("min_purchases", 0):
                print(f"WARN {t['id']}: need min_purchases={spec['min_purchases']}, have {len(purchases)}")
        print(f"OK  task {t['id']} user {uid} analyses={len(histories)} purchases={len(purchases)}")

    if not ok:
        print("\nFix the FAIL/WARN lines above, then run run_one.py")
        return 1
    print("\nSetup looks good. Next: evals/agent/run_one.py --id Q1")
    return 0


if __name__ == "__main__":
    sys.exit(main())