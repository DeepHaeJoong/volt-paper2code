"""
Download hourly weather covariates for the 15 Table I series from the Open-Meteo archive API
(ERA5 reanalysis, https://open-meteo.com/en/docs/historical-weather-api).

The VOLT paper does not say which meteorological variables, locations or NWP product it used
(§II-A: "meteorological covariates ... typically available from numerical weather prediction").
Everything below is our choice:
  * ERA5 reanalysis, i.e. *observed* weather, not forecasts. A model trained on it gets cleaner
    future covariates than it would in operation. Open-Meteo's historical-forecast API has archived
    NWP forecasts from about 2022 onward, for a closer match to the paper.
  * A few representative points per region (population centres for load, plant clusters for PV
    and wind), averaged with equal weight. Wind directions are averaged as u/v components.
  * Variables per data type, listed in VARIABLES.
  * Timestamps mark the START of each hour, like the EIA/OPSD series (prepare_public_data.py).
    Open-Meteo reports radiation and precipitation as the mean/sum over the PRECEDING hour,
    labelled at the hour's end, so those columns are shifted back by one hour. Without this,
    PV generation correlates best with the next hour's radiation (checked on all five PV series).
    Instantaneous variables (temperature, wind, pressure, ...) are left as they are.

Output: OUT/<series>.csv, hourly UTC, one column per covariate.
Usage: python -I fetch_weather.py SERIES_DIR OUT_DIR
"""

import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://archive-api.open-meteo.com/v1/archive"

VARIABLES = {
    "load": ["temperature_2m", "relative_humidity_2m", "apparent_temperature", "shortwave_radiation",
             "cloud_cover", "precipitation", "wind_speed_10m"],
    "pv": ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "temperature_2m",
           "cloud_cover", "snow_depth"],
    "wind": ["wind_speed_10m", "wind_direction_10m", "wind_speed_100m", "wind_direction_100m",
             "wind_gusts_10m", "temperature_2m", "surface_pressure"],
}

# (lat, lon) points per series — our approximation of where demand / generation sits
POINTS = {
    "load_EPE": [(31.76, -106.49)],                                                 # El Paso
    "load_FLA": [(25.76, -80.19), (27.95, -82.46), (28.54, -81.38), (30.33, -81.66)],  # Miami, Tampa, Orlando, Jacksonville
    "load_MISO": [(44.98, -93.27), (42.33, -83.05), (39.77, -86.16), (38.63, -90.20), (30.00, -90.07)],
    "load_NYIS": [(40.71, -74.00), (42.65, -73.75), (42.89, -78.88)],              # NYC, Albany, Buffalo
    "load_TPWR": [(47.25, -122.44)],                                                # Tacoma
    "pv_DK": [(55.70, 12.60), (56.20, 9.50)],
    "pv_GB": [(51.50, -0.10), (51.00, -2.50), (52.50, -1.90), (53.50, -2.20)],
    "pv_IT": [(45.50, 9.20), (41.90, 12.50), (40.80, 16.60), (37.50, 14.00)],
    "pv_PT": [(38.70, -9.10), (38.00, -7.90), (41.15, -8.60)],
    "pv_RO": [(44.40, 26.10), (44.30, 23.80), (46.80, 23.60)],
    "wind_BPAT": [(45.70, -120.20), (46.20, -119.00)],                              # Columbia Gorge / plateau
    "wind_ERCO": [(32.00, -101.50), (33.60, -101.90), (35.20, -101.80), (27.80, -97.40)],
    "wind_MISO": [(42.50, -93.50), (44.00, -95.50), (46.90, -100.00), (41.00, -89.50)],
    "wind_PACW": [(45.60, -120.50), (46.00, -120.80)],
    "wind_PJM": [(40.60, -88.90), (40.50, -87.00), (40.00, -78.90), (41.00, -84.50)],
}


def fetch(lat: float, lon: float, variables: list[str], start: str, end: str) -> pd.DataFrame:
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": ",".join(variables), "timezone": "GMT", "wind_speed_unit": "ms",
    })
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=300) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            time.sleep(60 * (attempt + 1))  # rate limit: wait and retry
    df = pd.DataFrame(data["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time")


def to_uv(df: pd.DataFrame) -> pd.DataFrame:
    """Replace each wind_direction_X (meteorological degrees) by u/v components of wind_speed_X."""
    for col in [c for c in df.columns if c.startswith("wind_direction_")]:
        level = col.removeprefix("wind_direction_")
        speed, rad = df[f"wind_speed_{level}"], df[col] * math.pi / 180
        df[f"wind_u_{level}"] = -speed * rad.map(math.sin)
        df[f"wind_v_{level}"] = -speed * rad.map(math.cos)
        df = df.drop(columns=col)
    return df


PRECEDING_HOUR = ["shortwave_radiation", "direct_radiation", "diffuse_radiation", "precipitation"]


def align_to_interval_start(df: pd.DataFrame) -> pd.DataFrame:
    """Move preceding-hour mean/sum variables from the interval's end label to its start label."""
    df = df.copy()
    for col in [c for c in PRECEDING_HOUR if c in df.columns]:
        df[col] = df[col].shift(-1)  # value labelled t+1 covers [t, t+1) -> label it t
    return df


def main(series_dir: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, points in POINTS.items():
        target = out / f"{name}.csv"
        if target.exists():
            continue
        series = pd.read_csv(series_dir / f"{name}.csv", parse_dates=["utc_timestamp"])
        start = series["utc_timestamp"].min().strftime("%Y-%m-%d")
        end = min(series["utc_timestamp"].max(), pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        variables = VARIABLES[name.split("_")[0]]
        frames = [to_uv(fetch(lat, lon, variables, start, end)) for lat, lon in points]
        mean = sum(frames) / len(frames)  # equal-weight average over points
        mean = align_to_interval_start(mean)
        mean.rename_axis("utc_timestamp").round(3).to_csv(target)
        print(f"{name}: {len(points)} points, {mean.shape[0]} hours, {start} ~ {end}", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
