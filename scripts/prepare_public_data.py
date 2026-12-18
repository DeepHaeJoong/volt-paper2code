"""
Extract the 15 Table I evaluation series of the VOLT paper from public raw files.

Paper Table I (§IV-A2):
  Load (EIA): EPE, FLA, MISO, NYIS, TPWR
  PV   (OPSD): DK, GB, IT, PT, RO
  Wind (EIA): BPAT, ERCO, MISO, PACW, PJM

Inputs (downloaded separately, not by this script):
  RAW/eia/EIA930_BALANCE_<year>_<Jan_Jun|Jul_Dec>.csv  from https://www.eia.gov/electricity/gridmonitor/
  RAW/opsd_60min.csv  = time_series_60min_singleindex.csv from https://data.open-power-system-data.org/time_series/

Output: OUT/<type>_<region>.csv with columns utc_timestamp, value (MW), one row per hour.

Choices that are ours, not the paper's (the paper names only the source and region):
  * EIA values use the "(Adjusted)" columns: EIA's cleaned series, with outliers and gaps imputed.
  * FLA is a region, not a balancing authority; it is the hourly sum of the 9 Florida BAs that
    report throughout 2020-2026 (NSB, Jan 2020 only, is left out). An hour counts only if all 9 report.
  * From July 2024 wind = "without" + "with Integrated Battery Storage" (EIA split the column).
  * GB PV uses GB_GBN (Great Britain), not GB_UKM (United Kingdom).

Usage: python -I prepare_public_data.py RAW_DIR OUT_DIR
"""

import sys
from pathlib import Path

import pandas as pd

EIA_LOAD = ["EPE", "FLA", "MISO", "NYIS", "TPWR"]
EIA_WIND = ["BPAT", "ERCO", "MISO", "PACW", "PJM"]
OPSD_PV = {"DK": "DK_solar_generation_actual", "GB": "GB_GBN_solar_generation_actual",
           "IT": "IT_solar_generation_actual", "PT": "PT_solar_generation_actual",
           "RO": "RO_solar_generation_actual"}

# Florida BAs reporting 2020-2026. NSB (New Smyrna Beach, ~43 MW) reports only in Jan 2020 and is left out.
FLA_BAS = ["FMPP", "FPC", "FPL", "GVL", "HST", "JEA", "SEC", "TAL", "TEC"]

BA, UTC, REGION = "Balancing Authority", "UTC Time at End of Hour", "Region"
DEMAND = "Demand (MW) (Adjusted)"
WIND = "Net Generation (MW) from Wind (Adjusted)"
WIND_NO_BATT = "Net Generation (MW) from Wind without Integrated Battery Storage (Adjusted)"
WIND_BATT = "Net Generation (MW) from Wind with Integrated Battery Storage (Adjusted)"


def load_eia(raw: Path) -> pd.DataFrame:
    frames = []
    for f in sorted((raw / "eia").glob("EIA930_BALANCE_*.csv")):
        header = pd.read_csv(f, nrows=0).columns
        if WIND in header:
            df = pd.read_csv(f, usecols=[BA, UTC, REGION, DEMAND, WIND], thousands=",", low_memory=False)
        else:
            # From July 2024 EIA splits wind into "without" and "with Integrated Battery Storage".
            # Total wind = the sum of both (NaN only when both are missing).
            parts = [WIND_NO_BATT, WIND_BATT]
            df = pd.read_csv(f, usecols=[BA, UTC, REGION, DEMAND, *parts], thousands=",", low_memory=False)
            df[WIND] = df[parts].sum(axis=1, min_count=1)
            df = df.drop(columns=parts)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # "UTC Time at End of Hour" -> timestamp at the start of the hour, like OPSD's utc_timestamp
    df["utc_timestamp"] = pd.to_datetime(df[UTC], format="%m/%d/%Y %I:%M:%S %p", utc=True) - pd.Timedelta(hours=1)
    return df.drop(columns=[UTC]).drop_duplicates([BA, "utc_timestamp"])


def eia_series(df: pd.DataFrame, region: str, column: str) -> pd.Series:
    if region == "FLA":
        sub = df[df[BA].isin(FLA_BAS)]
        wide = sub.pivot(index="utc_timestamp", columns=BA, values=column)
        return wide.sum(axis=1, min_count=wide.shape[1])  # NaN unless every Florida BA reports
    sub = df[df[BA] == region].set_index("utc_timestamp")[column]
    return sub


def save(series: pd.Series, path: Path) -> None:
    s = series.sort_index()
    s = s.loc[s.first_valid_index():s.last_valid_index()]
    full = pd.date_range(s.index[0], s.index[-1], freq="h", tz="UTC")  # make gaps explicit as NaN
    s.reindex(full).rename("value").rename_axis("utc_timestamp").to_csv(path)


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    eia = load_eia(raw)
    for r in EIA_LOAD:
        save(eia_series(eia, r, DEMAND), out / f"load_{r}.csv")
    for r in EIA_WIND:
        save(eia_series(eia, r, WIND), out / f"wind_{r}.csv")
    opsd = pd.read_csv(raw / "opsd_60min.csv", usecols=["utc_timestamp", *OPSD_PV.values()],
                       parse_dates=["utc_timestamp"], index_col="utc_timestamp")
    for r, col in OPSD_PV.items():
        save(opsd[col], out / f"pv_{r}.csv")
    print("wrote", len(list(out.glob("*.csv"))), "files to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
