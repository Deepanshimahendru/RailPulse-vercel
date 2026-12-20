
"""
RailPulse synthetic dataset generator.

IMPORTANT:
All generated delays and weather values are SIMULATED.
Original source files are read-only and are never overwritten.

Output:
data/simulated/processed/simulated_train_stops.parquet
data/simulated/processed/simulated_test_stops.parquet
data/simulated/processed/simulated_weather_hourly.parquet
data/simulated/processed/simulation_metadata.json
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE_RAILWAY = ROOT / "data/processed/railway_clean.parquet"
SOURCE_WEATHER = ROOT / "data/processed/weather_hourly.parquet"

OUTPUT_DIR = ROOT / "data/simulated/processed"

SEED = 42
TIMEZONE = "Asia/Kolkata"

TRAIN_START = "2025-01-01"
TRAIN_DAYS = 365
TEST_START = "2026-01-01"
TEST_DAYS = 7


def check_inputs():
    if not SOURCE_RAILWAY.exists():
        raise FileNotFoundError(SOURCE_RAILWAY)

    if not SOURCE_WEATHER.exists():
        raise FileNotFoundError(SOURCE_WEATHER)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        OUTPUT_DIR / "simulated_train_stops.parquet",
        OUTPUT_DIR / "simulated_test_stops.parquet",
        OUTPUT_DIR / "simulated_weather_hourly.parquet",
        OUTPUT_DIR / "simulation_metadata.json",
    ]

    existing = [str(p) for p in outputs if p.exists()]

    if existing:
        raise FileExistsError(
            "Output already exists. Nothing was overwritten:\n"
            + "\n".join(existing)
        )


def load_templates():
    data = pd.read_parquet(SOURCE_RAILWAY)

    data = data[
        data["status"].astype(str) == "completed"
    ].copy()

    if data.empty:
        raise ValueError("No completed journeys found.")

    data["start_date"] = pd.to_datetime(
        data["start_date"]
    ).dt.strftime("%Y-%m-%d")

    data = data.sort_values(
        ["train_number", "start_date", "seq"]
    )

    templates = {
        date: group.drop(columns=["_source_date"], errors="ignore")
        for date, group in data.groupby("start_date", sort=True)
    }

    if len(templates) < 2:
        raise ValueError("At least two source dates are required.")

    return templates


def simulate_day(template, target_date, rng):
    """Shift schedules and generate correlated synthetic delays."""

    day = template.copy()

    source_date = pd.Timestamp(day["start_date"].iloc[0])
    target_date = pd.Timestamp(target_date)

    shift = target_date - source_date

    time_columns = [
        "scheduled_arrival",
        "scheduled_departure",
    ]

    for col in time_columns:
        day[col] = day[col] + shift

    day["start_date"] = target_date.strftime("%Y-%m-%d")

    day = day.sort_values(
        ["train_number", "start_date", "seq"]
    ).reset_index(drop=True)

    arrival_delay = np.full(len(day), np.nan)
    departure_delay = np.full(len(day), np.nan)

    # Generate delays separately for each journey.
    groups = day.groupby(
        ["train_number", "start_date"],
        sort=False,
        observed=True,
    ).indices

    for indices in groups.values():

        previous_departure_delay = None

        for i in indices:

            has_arrival = pd.notna(
                day.at[i, "scheduled_arrival"]
            )

            has_departure = pd.notna(
                day.at[i, "scheduled_departure"]
            )

            if has_arrival:

                if previous_departure_delay is None:
                    current_arrival_delay = rng.normal(8, 12)
                else:
                    current_arrival_delay = (
                        0.85 * previous_departure_delay
                        + rng.normal(0, 8)
                    )

                current_arrival_delay = float(
                    np.clip(current_arrival_delay, -10, 240)
                )

                arrival_delay[i] = current_arrival_delay

            if has_departure:

                if has_arrival:
                    current_departure_delay = (
                        current_arrival_delay + rng.normal(0, 3)
                    )
                elif previous_departure_delay is None:
                    current_departure_delay = rng.normal(8, 12)
                else:
                    current_departure_delay = (
                        previous_departure_delay + rng.normal(0, 5)
                    )

                current_departure_delay = float(
                    np.clip(current_departure_delay, -10, 240)
                )

                departure_delay[i] = current_departure_delay
                previous_departure_delay = current_departure_delay

    day["actual_arrival"] = (
        day["scheduled_arrival"]
        + pd.to_timedelta(arrival_delay, unit="m")
    )

    day["actual_departure"] = (
        day["scheduled_departure"]
        + pd.to_timedelta(departure_delay, unit="m")
    )

    day["arrival_delay_min"] = arrival_delay
    day["departure_delay_min"] = departure_delay

    day["arrival_reported"] = day["actual_arrival"].notna()
    day["departure_reported"] = day["actual_departure"].notna()

    # All journeys in this simulation are completed.
    day["status"] = "completed"

    return day


def generate_period(templates, dates, rng):
    """Generate one chronological period."""

    source_dates = list(templates.keys())
    frames = []

    for number, date in enumerate(dates):

        source_date = source_dates[number % len(source_dates)]

        simulated = simulate_day(
            templates[source_date],
            date,
            rng,
        )

        frames.append(simulated)

        if (number + 1) % 50 == 0:
            print(
                f"Generated {number + 1}/{len(dates)} days"
            )

    result = pd.concat(frames, ignore_index=True)

    return result


def generate_weather(train, test, rng):
    """Generate synthetic hourly weather for required station-time keys."""

    all_stops = pd.concat(
        [train, test],
        ignore_index=True,
    )

    keys = []

    for time_col in [
        "scheduled_arrival",
        "scheduled_departure",
    ]:

        part = all_stops[
            ["station_code", time_col]
        ].dropna().copy()

        part["ts"] = (
            part[time_col]
            .dt.tz_localize(None)
            .dt.floor("h")
        )

        keys.append(part[["station_code", "ts"]])

    weather = (
        pd.concat(keys, ignore_index=True)
        .drop_duplicates(["station_code", "ts"])
        .reset_index(drop=True)
    )

    # Broad synthetic seasonal pattern for India.
    # These are not observed station-level climate measurements.
    day_of_year = weather["ts"].dt.dayofyear.to_numpy()
    hour = weather["ts"].dt.hour.to_numpy()

    seasonal_temp = (
        27
        + 8 * np.cos(
            2 * np.pi * (day_of_year - 135) / 365.0
        )
    )

    daily_temp = 3 * np.sin(
        2 * np.pi * (hour - 9) / 24.0
    )

    temperature = (
        seasonal_temp
        + daily_temp
        + rng.normal(0, 1.5, len(weather))
    )

    humidity = (
        65
        - 1.2 * (temperature - 27)
        + rng.normal(0, 7, len(weather))
    )

    month = weather["ts"].dt.month.to_numpy()

    monsoon_probability = np.where(
        np.isin(month, [6, 7, 8, 9]),
        0.18,
        0.025,
    )

    rain_occurs = (
        rng.random(len(weather)) < monsoon_probability
    )

    precipitation = np.where(
        rain_occurs,
        rng.exponential(4, len(weather)),
        0.0,
    )

    wind_speed = np.clip(
        rng.normal(9, 4, len(weather)),
        0,
        60,
    )

    weather["temperature"] = np.round(
        np.clip(temperature, -20, 55), 1
    )

    weather["humidity"] = np.round(
        np.clip(humidity, 0, 100), 1
    )

    weather["precipitation"] = np.round(
        np.clip(precipitation, 0, 200), 2
    )

    weather["wind_speed"] = np.round(
        wind_speed, 1
    )

    weather = weather.rename(
        columns={"ts": "timestamp"}
    )

    return weather.sort_values(
        ["station_code", "timestamp"]
    ).reset_index(drop=True)


def main():

    print("Checking original input files...")
    check_inputs()

    rng = np.random.default_rng(SEED)

    print("\nLoading completed journey templates...")
    templates = load_templates()

    print("Source dates:", list(templates.keys()))

    train_dates = pd.date_range(
        TRAIN_START,
        periods=TRAIN_DAYS,
        freq="D",
    )

    test_dates = pd.date_range(
        TEST_START,
        periods=TEST_DAYS,
        freq="D",
    )

    print("\nGenerating training data...")
    train = generate_period(
        templates,
        train_dates,
        rng,
    )

    print("\nGenerating testing data...")
    test = generate_period(
        templates,
        test_dates,
        rng,
    )

    print("\nGenerating synthetic weather...")
    weather = generate_weather(
        train,
        test,
        rng,
    )

    train_file = OUTPUT_DIR / "simulated_train_stops.parquet"
    test_file = OUTPUT_DIR / "simulated_test_stops.parquet"
    weather_file = OUTPUT_DIR / "simulated_weather_hourly.parquet"
    metadata_file = OUTPUT_DIR / "simulation_metadata.json"

    print("\nSaving Parquet files...")

    train.to_parquet(train_file, index=False)
    test.to_parquet(test_file, index=False)
    weather.to_parquet(weather_file, index=False)

    metadata = {
        "dataset_type": "SIMULATED",
        "source": "RailPulse original completed journey templates",
        "random_seed": SEED,
        "training_period": {
            "start": str(train_dates.min().date()),
            "end": str(train_dates.max().date()),
            "days": TRAIN_DAYS,
            "rows": len(train),
        },
        "testing_period": {
            "start": str(test_dates.min().date()),
            "end": str(test_dates.max().date()),
            "days": TEST_DAYS,
            "rows": len(test),
        },
        "weather": {
            "rows": len(weather),
            "type": "Synthetic seasonal hourly weather",
        },
        "simulation_method": {
            "routes": "Reused from completed original journeys",
            "schedules": "Original schedules shifted to simulated dates",
            "delays": "Synthetic correlated station-to-station delays",
            "weather": "Synthetic seasonal variation",
        },
        "limitations": [
            "This is not genuine year-long railway operational data.",
            "Repeated route templates do not represent independent observations.",
            "Synthetic weather is not observed or forecast weather.",
            "Evaluation measures performance on simulated holdout data only.",
            "Results must not be presented as real-world predictive accuracy.",
        ],
    }

    metadata_file.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\n========== SIMULATION COMPLETE ==========")
    print("Training rows:", len(train))
    print("Testing rows:", len(test))
    print("Weather rows:", len(weather))
    print("Training dates:", train["start_date"].nunique())
    print("Testing dates:", test["start_date"].nunique())
    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
