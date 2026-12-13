"""
Generate a synthetic travel dataset for the AI Travel Planner project.

Task: given information about a traveler, predict the best destination type:
    Beach Resort | Historical City | Nature & Mountains | Modern City

The data is synthetic (rule-based + random noise) so the project runs offline
and the results are reproducible (fixed random seed).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 3000
OUT_PATH = Path(__file__).resolve().parent / "trips.csv"

SEASONS = ["winter", "spring", "summer", "autumn"]
TRAVELER_TYPES = ["solo", "couple", "family", "friends"]
INTERESTS = ["beach", "history", "nature", "shopping", "adventure", "food"]
CLIMATES = ["warm", "mild", "cold"]
CLASSES = ["Beach Resort", "Historical City", "Nature & Mountains", "Modern City"]


def score_row(r, rng):
    """Give each destination type a score; the highest score wins."""
    s = dict.fromkeys(CLASSES, 0.0)

    # interests
    s["Beach Resort"] += 3 * (r["interest"] == "beach")
    s["Historical City"] += 3 * (r["interest"] == "history")
    s["Nature & Mountains"] += 3 * (r["interest"] in ("nature", "adventure"))
    s["Modern City"] += 3 * (r["interest"] in ("shopping", "food"))

    # season & climate
    s["Beach Resort"] += 1.5 * (r["season"] == "summer") + 1.2 * (r["climate_pref"] == "warm")
    s["Nature & Mountains"] += 1.2 * (r["climate_pref"] == "cold") + 0.8 * (r["season"] in ("spring", "autumn"))
    s["Historical City"] += 0.8 * (r["season"] == "winter") + 0.6 * (r["climate_pref"] == "mild")

    # who is travelling
    s["Beach Resort"] += 1.0 * (r["traveler_type"] in ("family", "couple"))
    s["Nature & Mountains"] += 1.0 * (r["traveler_type"] in ("friends", "solo"))
    s["Historical City"] += 0.04 * (r["age"] - 35)  # older -> more history

    # money & time
    s["Modern City"] += 0.0012 * (r["budget_usd"] - 1500)
    s["Historical City"] += 0.25 * (r["duration_days"] <= 4)
    s["Beach Resort"] += 0.15 * (r["duration_days"] >= 7)
    s["Nature & Mountains"] += 0.05 * r["num_activities"]

    # noise so the problem is not trivially solvable
    for k in s:
        s[k] += rng.normal(0, 1.0)
    return max(s, key=s.get)


def main():
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, N_ROWS),
        "budget_usd": rng.integers(300, 5000, N_ROWS),
        "duration_days": rng.integers(2, 15, N_ROWS),
        "num_activities": rng.integers(1, 12, N_ROWS),
        "season": rng.choice(SEASONS, N_ROWS),
        "traveler_type": rng.choice(TRAVELER_TYPES, N_ROWS),
        "interest": rng.choice(INTERESTS, N_ROWS),
        "climate_pref": rng.choice(CLIMATES, N_ROWS),
    })
    df["destination_type"] = df.apply(lambda r: score_row(r, rng), axis=1)

    # add a few missing values on purpose (to practise imputation)
    for col in ["age", "budget_usd", "climate_pref"]:
        idx = rng.choice(N_ROWS, size=int(0.02 * N_ROWS), replace=False)
        df.loc[idx, col] = np.nan

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows -> {OUT_PATH}")
    print(df["destination_type"].value_counts())


if __name__ == "__main__":
    main()
