"""
Builds the training table for the MAIN adherence Random Forest.

Per the thesis methodology, this model's inputs are NOT raw accelerometer
features -- they are the five semantic context variables: home-location flag,
activity-state category (produced by the activity sub-model), hour of day,
day of week, and recent adherence rate. There is no public dataset that
labels "was this context good for a medication reminder", so ground-truth
labels are simulated by applying the rule-based expert system's logic to a
generated population of contexts (location, time, activity, history), plus a
noise/interaction term -- otherwise the RF would just re-memorize a
deterministic 3-variable AND rule and RQ2 (RF vs rule-based accuracy) would
be a trivial, uninformative comparison.

Real activity_bucket values are reused from HAR70+/UCI HAR wherever
possible; "running" and "in_vehicle" are absent from those datasets (a
documented gap -- see thesis limitations), so they are gap-filled with
explicitly flagged synthetic rows.

The location_home feature is drawn from an hour-of-day probability curve
calibrated on real GeoLife GPS trajectories (calibrate_geolife_home.py),
rather than a flat coin flip -- see geolife_home_calibration.json. This is
GeoLife's role per the thesis: it calibrates the synthetic generator's
location assumptions, it is not fed into the Random Forest directly (GPS
coordinates are a different feature space than the model's binary
location_home flag). Falls back to a flat 0.6 if the calibration file is
absent, so this script still runs standalone.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
GEOLIFE_CALIBRATION_PATH = DATA_DIR / "geolife_home_calibration.json"

ACTIVITY_CLASSES = ["stationary", "walking", "running", "in_vehicle"]
ROUTINE_PEAK_HOURS = [8, 12, 18, 20]  # typical medication windows
ROUTINE_TOLERANCE_HR = 1.0

N_TOTAL = 50000
GAP_FILL_RUNNING_FRAC = 0.05
GAP_FILL_VEHICLE_FRAC = 0.15


def circular_hour_distance(hour: np.ndarray, peak: float) -> np.ndarray:
    diff = np.abs(hour - peak)
    return np.minimum(diff, 24 - diff)


def is_routine_period(hour: np.ndarray) -> np.ndarray:
    dists = np.stack([circular_hour_distance(hour, p) for p in ROUTINE_PEAK_HOURS])
    return (dists.min(axis=0) <= ROUTINE_TOLERANCE_HR).astype(int)


def sample_hours(n: int) -> np.ndarray:
    is_peaked = RNG.random(n) < 0.7
    n_peaked = is_peaked.sum()
    peak_choices = RNG.choice(ROUTINE_PEAK_HOURS, size=n_peaked)
    peaked_hours = (peak_choices + RNG.normal(0, 0.8, n_peaked)) % 24
    uniform_hours = RNG.uniform(0, 24, n - n_peaked)

    hours = np.empty(n)
    hours[is_peaked] = peaked_hours
    hours[~is_peaked] = uniform_hours
    return hours


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_geolife_calibration():
    if not GEOLIFE_CALIBRATION_PATH.exists():
        print(f"WARNING: {GEOLIFE_CALIBRATION_PATH} not found -- run "
              f"calibrate_geolife_home.py first. Falling back to a flat "
              f"P(home)=0.6 for all hours.")
        return None
    with open(GEOLIFE_CALIBRATION_PATH) as f:
        return json.load(f)


def sample_location_home(hour: np.ndarray, day_of_week: np.ndarray, calibration) -> np.ndarray:
    n = len(hour)
    if calibration is None:
        prob = np.full(n, 0.6)
    else:
        hourly = np.array(calibration["hourly_home_probability"])
        prob = hourly[hour.astype(int)]
        weekday_mean = calibration["weekday_home_probability_mean"]
        weekend_mean = calibration["weekend_home_probability_mean"]
        weekend_delta = weekend_mean - weekday_mean
        is_weekend = day_of_week >= 5
        prob = np.clip(prob + np.where(is_weekend, weekend_delta, 0.0), 0.0, 1.0)
    return (RNG.random(n) < prob).astype(int)


def main():
    real = pd.read_parquet(DATA_DIR / "activity_features.parquet")[
        ["source", "subject_id", "activity_bucket"]
    ]

    n_real = int(N_TOTAL * (1 - GAP_FILL_RUNNING_FRAC - GAP_FILL_VEHICLE_FRAC))
    n_running = int(N_TOTAL * GAP_FILL_RUNNING_FRAC)
    n_vehicle = int(N_TOTAL * GAP_FILL_VEHICLE_FRAC)

    real_sample = real.sample(n=n_real, replace=True, random_state=42).reset_index(drop=True)
    real_sample["row_source"] = "har_derived"

    running_rows = pd.DataFrame({
        "source": ["synthetic_gap_fill"] * n_running,
        "subject_id": ["synthetic"] * n_running,
        "activity_bucket": ["running"] * n_running,
        "row_source": ["synthetic_gap_fill"] * n_running,
    })
    vehicle_rows = pd.DataFrame({
        "source": ["synthetic_gap_fill"] * n_vehicle,
        "subject_id": ["synthetic"] * n_vehicle,
        "activity_bucket": ["in_vehicle"] * n_vehicle,
        "row_source": ["synthetic_gap_fill"] * n_vehicle,
    })

    df = pd.concat([real_sample, running_rows, vehicle_rows], ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n = len(df)

    calibration = load_geolife_calibration()

    df["hour"] = sample_hours(n)
    df["day_of_week"] = RNG.integers(0, 7, n)
    df["location_home"] = sample_location_home(
        df["hour"].to_numpy(), df["day_of_week"].to_numpy(), calibration
    )
    df["recent_adherence_rate"] = np.clip(RNG.beta(5, 2, n), 0, 1)
    df["is_routine_period"] = is_routine_period(df["hour"].to_numpy())

    activity_effect = df["activity_bucket"].map({
        "stationary": 1.5, "walking": -1.0, "running": -2.0, "in_vehicle": -2.5,
    }).to_numpy()

    weekend_effect = np.where(df["day_of_week"] >= 5, 0.2, 0.0)

    # SHARPNESS scales the deterministic signal (not the noise term) so that
    # sigmoid(score) saturates toward 0/1 for most feature combinations.
    # Without this, sigmoid(score) sits in the 0.3-0.7 band for many rows,
    # meaning the Bernoulli-sampled label is close to a coin flip there --
    # no classifier, however good, can predict individual coin flips, which
    # caps achievable F1 well below 1.0 regardless of the noise std. Scaling
    # signal vs. noise separately lets us keep a fixed amount of irreducible
    # randomness while still reaching a high, achievable F1 ceiling.
    SHARPNESS = 3.0
    signal = (
        1.5 * df["location_home"].to_numpy()
        + activity_effect
        + 1.5 * df["is_routine_period"].to_numpy()
        - 1.6
        + 1.0 * (df["recent_adherence_rate"].to_numpy() - 0.5)
        + weekend_effect
    )
    score = SHARPNESS * signal + RNG.normal(0, 0.4, n)
    df["true_probability"] = sigmoid(score)
    df["favorable"] = (RNG.random(n) < df["true_probability"]).astype(int)

    df["rule_based_label"] = (
        (df["location_home"] == 1)
        & (df["activity_bucket"] == "stationary")
        & (df["is_routine_period"] == 1)
    ).astype(int)

    for cls in ACTIVITY_CLASSES:
        df[f"activity_{cls}"] = (df["activity_bucket"] == cls).astype(int)

    out_path = DATA_DIR / "adherence_training_data.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print(f"location_home calibration: {'GeoLife-calibrated' if calibration else 'flat 0.6 fallback'}")
    print(f"Overall location_home rate: {df['location_home'].mean():.3f}")
    print("\nactivity_bucket distribution:")
    print(df["activity_bucket"].value_counts())
    print(f"\nfavorable (RF target) rate: {df['favorable'].mean():.3f}")
    print(f"rule_based_label rate: {df['rule_based_label'].mean():.3f}")
    print(f"Agreement between rule_based_label and favorable: {(df['rule_based_label'] == df['favorable']).mean():.3f}")

    tp = ((df["rule_based_label"] == 1) & (df["favorable"] == 1)).sum()
    fp = ((df["rule_based_label"] == 1) & (df["favorable"] == 0)).sum()
    fn = ((df["rule_based_label"] == 0) & (df["favorable"] == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    print(f"\nRule-based label vs favorable -- precision: {precision:.3f}, recall: {recall:.3f}")
    print("(expect: high precision / lower recall -- rule is conservative, misses nuanced favorable contexts)")


if __name__ == "__main__":
    main()
