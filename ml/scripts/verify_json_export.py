"""
Cross-validation harness: generates test feature vectors, runs them through
the original scikit-learn model, and dumps (input, expected_p1) pairs to
JSON for the JS tree-walker to reproduce independently. Correctness is
checked in verify_json_export.js.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
EXPORT_DIR = MODEL_DIR / "exported"

N_SAMPLES = 500
RNG = np.random.default_rng(123)


def dump_test_vectors(model, X, name):
    idx = RNG.choice(len(X), size=min(N_SAMPLES, len(X)), replace=False)
    X_sample = X[idx]
    proba = model.predict_proba(X_sample)[:, 1]
    cases = [
        {"input": row.tolist(), "expected_p1": float(p)}
        for row, p in zip(X_sample, proba)
    ]
    out_path = EXPORT_DIR / f"{name}_test_vectors.json"
    with open(out_path, "w") as f:
        json.dump(cases, f)
    print(f"Wrote {len(cases)} test vectors to {out_path}")


def main():
    activity_model = joblib.load(MODEL_DIR / "activity_rf_sklearn.joblib")
    activity_df = pd.read_parquet(DATA_DIR / "activity_features.parquet")
    X_activity = activity_df[[f"feat_{i}" for i in range(16)]].to_numpy()
    dump_test_vectors(activity_model, X_activity, "activity")

    adherence_model = joblib.load(MODEL_DIR / "adherence_rf_sklearn.joblib")
    adherence_df = pd.read_parquet(DATA_DIR / "adherence_training_data.parquet")
    feature_cols = [
        "location_home",
        "activity_stationary", "activity_walking", "activity_running", "activity_in_vehicle",
        "hour", "is_routine_period", "day_of_week", "recent_adherence_rate",
    ]
    X_adherence = adherence_df[feature_cols].to_numpy()
    dump_test_vectors(adherence_model, X_adherence, "adherence")


if __name__ == "__main__":
    main()
