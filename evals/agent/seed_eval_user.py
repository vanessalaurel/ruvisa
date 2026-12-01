"""Create one fake user + 2 scans so agent eval tasks can run. Safe to run many times.

  PYTHONPATH=. .venv/bin/python evals/agent/seed_eval_user.py

Then: evals/agent/verify_setup.py → run_one.py --id Q1
"""
from __future__ import annotations

import db.crud as crud

EVAL_USER_ID = "ruvisa_eval_user"


def main() -> None:
    crud.create_user(EVAL_USER_ID, name="Eval Student", skin_type="oily")
    crud.update_user_profile(EVAL_USER_ID, skin_type="oily", concerns=["acne", "pores"])

    existing = crud.get_analysis_history(EVAL_USER_ID, limit=10)
    if len(existing) >= 2:
        print(f"OK  {EVAL_USER_ID} already has {len(existing)} analyses — nothing to do")
        return

    # Two scans so Q6 (compare_analyses) has data
    vectors = [
        [0.7, 0.2, 0.1, 0.2, 0.4, 0.1, 0.05],
        [0.5, 0.15, 0.1, 0.15, 0.35, 0.08, 0.05],
    ]
    for i, cv in enumerate(vectors, start=1):
        crud.save_analysis(
            user_id=EVAL_USER_ID,
            image_path=f"/tmp/eval_scan_{i}.jpg",
            concern_vector=cv,
            acne_summary={"total_detections": 5, "severity_distribution": {"mild": 3, "moderate": 2}},
            wrinkle_summary={"wrinkle_pct": 0.5, "severity": "mild", "severity_score": 1},
            full_report={"source": "eval_seed"},
        )
    print(f"Created user {EVAL_USER_ID} with 2 analyses")


if __name__ == "__main__":
    main()