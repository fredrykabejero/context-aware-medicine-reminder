"""
Trains the MAIN adherence Random Forest (context -> favorable/unfavorable for
reminder delivery) and evaluates it head-to-head against the rule-based
expert system on the same held-out test set -- this is the core evidence for
RQ2 (prediction accuracy comparison between the two approaches).
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    accuracy_score, confusion_matrix, classification_report,
)
import joblib

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    "location_home",
    "activity_stationary", "activity_walking", "activity_running", "activity_in_vehicle",
    "hour", "is_routine_period", "day_of_week", "recent_adherence_rate",
]
LABEL_COL = "favorable"


def evaluate(y_true, y_pred, y_proba=None, label=""):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["auc_roc"] = roc_auc_score(y_true, y_proba)
    print(f"\n=== {label} ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(confusion_matrix(y_true, y_pred))
    return metrics


def main():
    df = pd.read_parquet(DATA_DIR / "adherence_training_data.parquet")

    X = df[FEATURE_COLS].to_numpy()
    y = df[LABEL_COL].to_numpy()
    rule_pred_full = df["rule_based_label"].to_numpy()

    X_train, X_test, y_train, y_test, rule_train, rule_test = train_test_split(
        X, y, rule_pred_full, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    param_dist = {
        "n_estimators": [50, 100, 150, 200, 300],
        "max_depth": [5, 10, 15, 20, 30, None],
        "min_samples_leaf": [1, 2, 4, 6, 10],
    }
    base_clf = RandomForestClassifier(random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        base_clf, param_dist, n_iter=20, cv=cv, scoring="f1",
        random_state=42, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    clf = search.best_estimator_
    print(f"\nBest params: {search.best_params_}")
    print(f"Best CV F1: {search.best_score_:.4f}")

    y_pred_rf = clf.predict(X_test)
    y_proba_rf = clf.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate(y_test, y_pred_rf, y_proba_rf, "Random Forest (main adherence model)")

    rule_metrics = evaluate(y_test, rule_test, None, "Rule-based expert system (same test set)")

    print("\n=== Feature importances ===")
    for name, imp in sorted(zip(FEATURE_COLS, clf.feature_importances_), key=lambda t: -t[1]):
        print(f"  {name}: {imp:.4f}")

    print("\n" + classification_report(y_test, y_pred_rf, target_names=["unfavorable", "favorable"]))

    gate_passed = bool(rf_metrics["f1"] >= 0.85)
    print(f"\nF1 >= 0.85 gate: {'PASSED' if gate_passed else 'FAILED'}")

    joblib.dump(clf, MODEL_DIR / "adherence_rf_sklearn.joblib")
    with open(MODEL_DIR / "adherence_model_metrics.json", "w") as f:
        json.dump({
            "random_forest": rf_metrics,
            "rule_based": rule_metrics,
            "gate_passed": gate_passed,
            "best_params": search.best_params_,
            "feature_importances": dict(zip(FEATURE_COLS, clf.feature_importances_.tolist())),
        }, f, indent=2)

    print(f"\nSaved model to {MODEL_DIR / 'adherence_rf_sklearn.joblib'}")
    print(f"Saved metrics to {MODEL_DIR / 'adherence_model_metrics.json'}")


if __name__ == "__main__":
    main()
