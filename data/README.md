# Processed public data

Hourly series for the same 15 regions as the VOLT paper's Table I, plus weather covariates for each. They were built with `scripts/prepare_public_data.py` and `scripts/fetch_weather.py`, and explored in `notebooks/data_exploration.ipynb`.

These come from the paper's **sources and regions**, but they are **not the paper's data**. The paper does not give its exact files, periods, weather variables or locations.

## Contents

```
data/
├── series/    <type>_<region>.csv   utc_timestamp, value (MW)
└── weather/   <type>_<region>.csv   utc_timestamp, one column per covariate
```

| Type | Regions | Source | Period (UTC) | Covariates |
|---|---|---|---|---|
| load | EPE, FLA, MISO, NYIS, TPWR | EIA-930, `Demand (MW) (Adjusted)` | 2020-01-01 – 2026-12-17 | temperature_2m, relative_humidity_2m, apparent_temperature, shortwave_radiation, cloud_cover, precipitation, wind_speed_10m |
| pv | DK, GB, IT, PT, RO | OPSD time series (60 min), `*_solar_generation_actual` | 2015-01 – 2020-09 | shortwave_radiation, direct_radiation, diffuse_radiation, temperature_2m, cloud_cover, snow_depth |
| wind | BPAT, ERCO, MISO, PACW, PJM | EIA-930, `Net Generation (MW) from Wind (Adjusted)` | 2020-01-01 – 2026-12-17 | wind_speed_10m, wind_speed_100m, wind_gusts_10m, temperature_2m, surface_pressure, wind_u/v_10m, wind_u/v_100m |

Conventions:
- **Timestamps:** one row per hour, labelled with the **start** of the hour, in UTC. Gaps in the energy series are explicit rows with an empty value.
- **Units:** energy in MW. Weather in Open-Meteo units: °C, %, W/m², mm, m/s, hPa, m.
- **Weather coverage:** weather ends about 7 days before the energy data (2026-12-11), because the ERA5 archive lags.

## How the files were made

- **Energy series:** the docstring of `scripts/prepare_public_data.py` lists every choice. In short:
  - EIA values use EIA's "Adjusted" columns.
  - FLA is the sum of 9 Florida balancing authorities.
  - From July 2024, wind adds EIA's two new columns ("with" and "without" integrated battery storage).
  - GB PV is Great Britain (GB_GBN).
- **Weather:** ERA5 reanalysis from the Open-Meteo archive API, averaged over 1–5 representative points per region (`POINTS` in `scripts/fetch_weather.py`).
  - Wind directions are converted to u/v components.
  - Radiation and precipitation are shifted back 1 hour to match the start-of-hour labels.
  - ERA5 is observed weather, not a forecast, so it is cleaner than the NWP forecasts the paper's model would see in operation.

## Known issues (not cleaned in these files)

See `notebooks/data_exploration.ipynb` §3. Clean these before training:

| Series | Issue | Suggested fix |
|---|---|---|
| load_NYIS | 11 hours of reporting errors, including 0 MW | set to missing |
| load_FLA | 380 missing hours (longest 204 h) | drop windows that contain gaps |
| wind_BPAT, wind_PACW | small negative values (station consumption, at most −6 MW) | clip to 0 |
| pv_* | strong capacity growth (DK, PT max roughly doubles 2015→2020) | keep in mind for max-normalised metrics |
| weather pv_PT | `snow_depth` is always 0 | drop the column |
| weather load_* | `apparent_temperature` nearly duplicates `temperature_2m` | keep one |

## Sources, licences and attribution

If you reuse these files, credit the original sources. Check each source's current terms yourself; the summaries below are not legal advice.

- **EIA-930 Hourly Electric Grid Monitor**, U.S. Energy Information Administration, https://www.eia.gov/electricity/gridmonitor/. U.S. government data. EIA asks that it be cited as the source.
- **Open Power System Data, Time series package** (version 2020-10-06), https://data.open-power-system-data.org/time_series/. It compiles data from ENTSO-E Transparency and national sources, whose own terms apply. Cite: Open Power System Data, 2020. *Data Package Time series*. https://doi.org/10.25832/time_series/2020-10-06.
- **Weather:** Open-Meteo Historical Weather API (https://open-meteo.com/), licensed CC BY 4.0. It is based on Copernicus ERA5 (Hersbach et al., 2020, *The ERA5 global reanalysis*, QJRMS 146:1999–2049). Required attribution: "Weather data by Open-Meteo.com", and the ERA5 citation.

## Rebuilding from scratch

Raw files (about 716 MB) are not in the repository (`data/raw/` is git-ignored). To rebuild:

1. Download the 13 EIA-930 half-year files, `EIA930_BALANCE_<year>_<Jan_Jun|Jul_Dec>.csv` for 2020 Jan_Jun through 2026 Jul_Dec, into `data/raw/eia/`.
2. Download OPSD's `time_series_60min_singleindex.csv` as `data/raw/opsd_60min.csv`.
3. Run:

```bash
python scripts/prepare_public_data.py data/raw data/series
python scripts/fetch_weather.py data/series data/weather
```

Newer EIA data, or a later Open-Meteo download, will give slightly different files from the ones committed here.
