"""
Dumps (context, expected_rule_label) pairs from the adherence training
table so the TypeScript rule engine (app/src/rules/adherenceRules.ts) can
be verified to reproduce the exact same rule_based_label values used to
compute the F1=0.455 rule-based benchmark reported for RQ2.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_PATH = Path(__file__).resolve().parents[1] / "models" / "exported" / "rule_test_vectors.json"

N_SAMPLES = 500
RNG = np.random.default_rng(99)


def main():
    df = pd.read_parquet(DATA_DIR / "adherence_training_data.parquet")
    idx = RNG.choice(len(df), size=N_SAMPLES, replace=False)
    sample = df.iloc[idx]

    cases = []
    for _, row in sample.iterrows():
        cases.append({
            "context": {
                "locationHome": bool(row["location_home"]),
                "activity": row["activity_bucket"],
                "hour": float(row["hour"]),
                "dayOfWeek": int(row["day_of_week"]),
                "recentAdherenceRate": float(row["recent_adherence_rate"]),
            },
            "expected_favorable": bool(row["rule_based_label"]),
            "expected_is_routine_period": bool(row["is_routine_period"]),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"Wrote {len(cases)} rule test vectors to {OUT_PATH}")


if __name__ == "__main__":
    main()
