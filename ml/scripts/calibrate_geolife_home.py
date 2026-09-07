"""
Derives a real hour-of-day "probability the user is at home" curve from the
GeoLife GPS Trajectory dataset, to calibrate the synthetic adherence training
generator's location_home feature (currently a flat 60% coin flip,
independent of time of day -- see generate_adherence_training_data.py).

GeoLife is GPS trajectories, not accelerometer data, so it cannot feed the
Random Forest directly (wrong feature space -- the adherence model's
location_home input is a binary flag, not raw coordinates). Instead this
script fulfills the thesis's stated "geofencing calibration" role for
GeoLife: it produces summary statistics from real movement data, which
generate_adherence_training_data.py then uses as parameters when sampling
the synthetic population, instead of an arbitrary constant.

Method (unsupervised "home" detection -- GeoLife has no home labels):
1. For each user, bin all GPS points into a coarse grid and find the modal
   cell during night hours (01:00-05:00), where "at home" is the most
   defensible default assumption for most people most nights.
2. Require a minimum number of night points to accept a user (avoids
   unreliable single-point estimates for sparsely-sampled users).
3. Treat that cell's centroid as the user's home location; every point
   (any hour) within HOME_RADIUS_M of it counts as "at home".
4. For each user, compute the fraction of points at home per hour-of-day.
   Average across users -> population-level P(home | hour) curve.

CAVEAT (documented deliberately, not hidden): GeoLife is trip-logged GPS
data from a Beijing research-institute population, not continuous presence
data from elderly Metro Manila users. Its raw absolute home-fraction is
biased low (the logger records more heavily during travel than while
stationary at home) and the population doesn't match this thesis's target
demographic. The *shape* of the curve -- home more at night/evening, out
more during midday -- is a broadly generalizable diurnal pattern and is the
part worth calibrating on. The *absolute level* is therefore rescaled to a
plausible baseline (TARGET_MEAN_HOME_PROB) rather than used as literal
ground truth. Both the raw and rescaled curves are saved for transparency.

Output: ml/data/processed/geolife_home_calibration.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "geolife" / "Geolife Trajectories 1.3" / "Data"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

MAX_FILES_PER_USER = 50      # bound worst-case per-user I/O (heaviest users have 300+ files)
NIGHT_HOURS = (1, 2, 3, 4)   # low-traffic hours used to seed home-cell detection
MIN_NIGHT_POINTS = 20        # skip users without enough night data to trust
GRID_DEG = 0.0015            # ~150m grid cell for coarse binning
HOME_RADIUS_M = 150.0
EARTH_RADIUS_M = 6371000.0
TARGET_MEAN_HOME_PROB = 0.6  # plausible baseline the real diurnal shape is rescaled to (see module docstring)


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def load_user_points(user_dir: Path) -> pd.DataFrame:
    traj_dir = user_dir / "Trajectory"
    if not traj_dir.exists():
        return pd.DataFrame()
    files = sorted(traj_dir.glob("*.plt"))[:MAX_FILES_PER_USER]
    frames = []
    for f in files:
        try:
            df = pd.read_csv(
                f, skiprows=6, header=None,
                names=["lat", "lon", "zero", "alt", "days", "date", "time"],
                usecols=["lat", "lon", "date", "time"],
            )
        except Exception:
            continue
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(out["date"] + " " + out["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    out["hour"] = ts.dt.hour
    out["weekday"] = ts.dt.dayofweek
    return out.dropna(subset=["hour"])


def find_home_cell(points: pd.DataFrame):
    night = points[points["hour"].isin(NIGHT_HOURS)]
    if len(night) < MIN_NIGHT_POINTS:
        return None
    cell_lat = (night["lat"] / GRID_DEG).round().astype(int)
    cell_lon = (night["lon"] / GRID_DEG).round().astype(int)
    cells = pd.DataFrame({"cell_lat": cell_lat, "cell_lon": cell_lon})
    counts = cells.value_counts()
    if counts.iloc[0] < MIN_NIGHT_POINTS:
        return None
    top_cell_lat, top_cell_lon = counts.index[0]
    mask = (cell_lat == top_cell_lat) & (cell_lon == top_cell_lon)
    return float(night.loc[mask, "lat"].mean()), float(night.loc[mask, "lon"].mean())


def main():
    user_dirs = sorted([d for d in RAW_DIR.iterdir() if d.is_dir()])
    print(f"Found {len(user_dirs)} GeoLife users")

    hourly_fracs = {h: [] for h in range(24)}
    weekday_fracs, weekend_fracs = [], []
    users_used = 0

    for user_dir in user_dirs:
        points = load_user_points(user_dir)
        if points.empty:
            continue
        home = find_home_cell(points)
        if home is None:
            continue
        home_lat, home_lon = home

        dist = haversine_m(points["lat"].to_numpy(), points["lon"].to_numpy(), home_lat, home_lon)
        points = points.assign(at_home=dist <= HOME_RADIUS_M)
        users_used += 1

        for h, grp in points.groupby("hour"):
            hourly_fracs[h].append(grp["at_home"].mean())

        wd = points[points["weekday"] < 5]
        we = points[points["weekday"] >= 5]
        if len(wd):
            weekday_fracs.append(wd["at_home"].mean())
        if len(we):
            weekend_fracs.append(we["at_home"].mean())

        if users_used % 20 == 0:
            print(f"  ...processed {users_used} usable users so far")

    raw_hourly = [
        float(np.mean(hourly_fracs[h])) if hourly_fracs[h] else None for h in range(24)
    ]
    observed = [v for v in raw_hourly if v is not None]
    fallback = float(np.mean(observed)) if observed else TARGET_MEAN_HOME_PROB
    raw_hourly = [v if v is not None else fallback for v in raw_hourly]

    # Rescale the real diurnal SHAPE to a plausible absolute baseline -- see
    # module docstring CAVEAT. raw_mean is near-guaranteed > 0 since at least
    # one hour must have data for `users_used` > 0.
    raw_mean = float(np.mean(raw_hourly))
    scale = TARGET_MEAN_HOME_PROB / raw_mean if raw_mean > 0 else 1.0
    hourly_home_probability = [float(np.clip(v * scale, 0.0, 1.0)) for v in raw_hourly]

    raw_weekday_mean = float(np.mean(weekday_fracs)) if weekday_fracs else fallback
    raw_weekend_mean = float(np.mean(weekend_fracs)) if weekend_fracs else fallback

    calibration = {
        "n_users_scanned": len(user_dirs),
        "n_users_used": users_used,
        "min_night_points_threshold": MIN_NIGHT_POINTS,
        "home_geofence_radius_m": HOME_RADIUS_M,
        "target_mean_home_probability": TARGET_MEAN_HOME_PROB,
        "raw_hourly_home_probability": raw_hourly,
        "hourly_home_probability": hourly_home_probability,
        "weekday_home_probability_mean": float(np.clip(raw_weekday_mean * scale, 0.0, 1.0)),
        "weekend_home_probability_mean": float(np.clip(raw_weekend_mean * scale, 0.0, 1.0)),
        "method": (
            "Unsupervised home-cell detection: modal ~150m grid cell during "
            "01:00-05:00 local time per user (min 20 night points required); "
            "home probability per hour = fraction of that user's GPS points "
            "within 150m of the home-cell centroid at that hour, averaged "
            "across all qualifying users. The raw curve (raw_hourly_home_probability) "
            "is biased low by GeoLife's trip-logging collection method and its "
            "non-elderly Beijing population, so it is rescaled to a plausible "
            f"baseline (target_mean_home_probability={TARGET_MEAN_HOME_PROB}) while "
            "preserving the real relative diurnal shape; hourly_home_probability "
            "is the rescaled curve actually used by generate_adherence_training_data.py."
        ),
    }

    out_path = OUT_DIR / "geolife_home_calibration.json"
    with open(out_path, "w") as f:
        json.dump(calibration, f, indent=2)

    print(f"\nUsers with a detected home cell: {users_used} / {len(user_dirs)}")
    print(f"\nRaw mean home-fraction (GeoLife, trip-logging-biased): {raw_mean:.3f}")
    print(f"Rescaled to target mean: {TARGET_MEAN_HOME_PROB}")
    print("\nHour | raw (GeoLife) | rescaled (used)")
    for h in range(24):
        print(f"  {h:02d}:00 |     {raw_hourly[h]:.3f}     |     {hourly_home_probability[h]:.3f}")
    print(f"\nWeekday mean (rescaled): {calibration['weekday_home_probability_mean']:.3f}")
    print(f"Weekend mean (rescaled): {calibration['weekend_home_probability_mean']:.3f}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
