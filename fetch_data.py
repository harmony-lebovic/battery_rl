"""Pull hourly demand, solar, wind and day-ahead hub prices for CAISO and ERCOT.

Sources
-------
- Demand, solar, wind: EIA hourly grid monitor, through the gridstatus library
  (same datasets as Harmony's fetch_iso_data.ipynb).
- Prices: day-ahead hourly prices at one trading hub per region, through the
  GridStatus.io API (gridstatusio library).

API keys
--------
Put both keys in eia_authentication.env in this folder (already ignored by git):

    EIA_API_KEY=your-eia-key                 # free: https://www.eia.gov/opendata/register.php
    GRIDSTATUS_API_KEY=your-gridstatus-key   # free tier: https://www.gridstatus.io

Usage
-----
    python fetch_data.py --check         # tiny test requests: keys, dataset names, columns
    python fetch_data.py                 # full pull, 2021-2025
    python fetch_data.py --skip-prices   # EIA data only
    python fetch_data.py --start 2022-01-01 --end 2024-01-01
    python fetch_data.py --refresh       # ignore saved downloads (~/.cache/battery_rl) and fetch again

Outputs (in data/, one row per UTC hour, start inclusive, end exclusive)
-------
    <region>_raw_<years>.csv      as fetched; missing hours left empty
    <region>_filled_<years>.csv   gaps filled, negative demand/solar/wind set to 0,
                                  columns renamed to demand/solar/wind/price, local_hour added
    fill_log_<years>.csv          every gap that was filled, and how

Gap filling (every fill is logged so the team can review it)
-----------
- Runs of up to MAX_INTERPOLATE_HOURS missing hours: straight line between the
  hours on either side.
- Longer runs: average of the same hour on the day before and the day after.
- Prices are never clipped, because negative prices are real.

Not done here, on purpose: the one-hour CAISO timestamp shift, the renewable
scaling and firm capacity. Those stay in prepare_region.ipynb.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Harmless NumPy/pandas notice about timedelta units; hides noise in the output
warnings.filterwarnings("ignore", message=".*'generic' unit for NumPy timedelta.*")

DATA_DIR = Path(__file__).resolve().parent / "data"
# Downloads are saved here so a rerun skips anything already fetched (--refresh ignores it)
CACHE_DIR = Path.home() / ".cache" / "battery_rl"
KEY_FILE = Path(__file__).resolve().parent / "eia_authentication.env"

REGIONS = {
    # file name: EIA respondent code, local time zone, price dataset, hub, price column
    "caiso": {
        "eia_code": "CISO",
        "timezone": "America/Los_Angeles",
        "price_dataset": "caiso_lmp_day_ahead_hourly",
        "price_location": "TH_SP15_GEN-APND",  # SP15 trading hub (Southern California)
        "price_column": "lmp",
    },
    "ercot": {
        "eia_code": "ERCO",
        "timezone": "America/Chicago",
        "price_dataset": "ercot_spp_day_ahead_hourly",
        "price_location": "HB_HUBAVG",          # average of ERCOT's trading hubs
        "price_column": "spp",
    },
}

EIA_DEMAND_DATASET = "electricity/rto/region-data"
EIA_FUEL_DATASET = "electricity/rto/fuel-type-data"
MAX_INTERPOLATE_HOURS = 3
# gridstatusio sets no network timeout, so one silent server could hang the script forever.
# With a timeout, a stalled request raises an error that the library retries on its own.
REQUEST_TIMEOUT_SECONDS = 120


# ---------------------------------------------------------------------- caching

def cached(name: str, fetch, refresh: bool = False):
    """Return the saved copy of a download if there is one; otherwise fetch and save it."""
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists() and not refresh:
        print(f"  using saved download {path.name}")
        return pd.read_pickle(path)
    value = fetch()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(value, path)
    return value


def add_request_timeout() -> None:
    """Give gridstatusio's requests a time limit (it calls requests.get with none)."""
    import requests

    if getattr(requests.get, "has_timeout", False):
        return
    original_get = requests.get

    def get_with_timeout(*args, **kwargs):
        kwargs.setdefault("timeout", REQUEST_TIMEOUT_SECONDS)
        return original_get(*args, **kwargs)

    get_with_timeout.has_timeout = True
    requests.get = get_with_timeout


# ---------------------------------------------------------------------- fetching

def year_chunks(start: pd.Timestamp, end: pd.Timestamp):
    """Split [start, end) into pieces of at most one year, so each request stays small."""
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(years=1), end)
        yield chunk_start, chunk_end
        chunk_start = chunk_end


def fetch_eia(start: pd.Timestamp, end: pd.Timestamp, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Hourly Load, Solar and Wind per region from EIA, indexed by UTC interval start."""
    import gridstatus

    eia = gridstatus.EIA()  # reads EIA_API_KEY
    codes = [cfg["eia_code"] for cfg in REGIONS.values()]
    demand_parts, fuel_parts = [], []

    # Pad by a day so no hour at the edges is lost to time-zone handling; trimmed later
    for chunk_start, chunk_end in year_chunks(start - pd.Timedelta(days=1), end + pd.Timedelta(days=1)):
        span = f"{chunk_start:%Y-%m-%d}_{chunk_end:%Y-%m-%d}"
        print(f"  EIA {span.replace('_', ' to ')}")
        demand_parts.append(cached(f"eia_demand_{span}", lambda: eia.get_dataset(
            EIA_DEMAND_DATASET, start=chunk_start, end=chunk_end, facets={"respondent": codes}), refresh))
        fuel_parts.append(cached(f"eia_fuel_{span}", lambda: eia.get_dataset(
            EIA_FUEL_DATASET, start=chunk_start, end=chunk_end, facets={"respondent": codes}), refresh))
    demand = pd.concat(demand_parts)
    fuel = pd.concat(fuel_parts)

    result = {}
    for region, cfg in REGIONS.items():
        load = _one_series(demand, cfg["eia_code"], "Load")
        solar = _one_series(fuel, cfg["eia_code"], "Solar")
        wind = _one_series(fuel, cfg["eia_code"], "Wind")
        result[region] = pd.concat([load, solar, wind], axis=1)
    return result


def _one_series(frame: pd.DataFrame, code: str, column: str) -> pd.Series:
    rows = frame.loc[frame["Respondent"] == code].set_index("Interval Start")[column]
    rows = rows[~rows.index.duplicated(keep="first")]  # chunks overlap at their edges
    return rows.sort_index().rename(column)


def fetch_prices(start: pd.Timestamp, end: pd.Timestamp, refresh: bool = False) -> dict[str, pd.Series]:
    """Day-ahead hourly hub price per region from GridStatus.io, indexed by UTC interval start."""
    from gridstatusio import GridStatusClient

    add_request_timeout()
    client = GridStatusClient()  # reads GRIDSTATUS_API_KEY
    span = f"{start:%Y-%m-%d}_{end:%Y-%m-%d}"
    result = {}
    for region, cfg in REGIONS.items():
        print(f"  GridStatus {cfg['price_dataset']} at {cfg['price_location']}")
        prices = cached(f"prices_{region}_{span}", lambda cfg=cfg: client.get_dataset(
            dataset=cfg["price_dataset"],
            start=start.isoformat(),
            end=end.isoformat(),
            filter_column="location",
            filter_value=cfg["price_location"],
            columns=["interval_start_utc", "location", cfg["price_column"]],
            verbose=False,
        ), refresh)
        print(f"    {len(prices):,} hourly prices")
        series = prices.set_index(pd.to_datetime(prices["interval_start_utc"], utc=True))[cfg["price_column"]]
        result[region] = series[~series.index.duplicated(keep="first")].sort_index().rename("Price")
    return result


# ---------------------------------------------------------------- gaps and fills

def missing_runs(series: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Each run of consecutive missing hours as (first hour, last hour, length)."""
    missing = series.index[series.isna()]
    if missing.empty:
        return []
    run_id = (missing.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    runs = missing.to_series().groupby(run_id.to_numpy()).agg(["first", "last", "count"])
    return list(runs.itertuples(index=False, name=None))


def fill_gaps(series: pd.Series, region: str) -> tuple[pd.Series, list[dict]]:
    """Fill missing hours (rules in the module docstring) and describe every fill."""
    filled = series.copy()
    log = []
    for first, last, hours in missing_runs(series):
        if hours <= MAX_INTERPOLATE_HOURS:
            method = "straight line between neighbors"
            window = filled.loc[first - pd.Timedelta(hours=1): last + pd.Timedelta(hours=1)]
            filled.loc[first:last] = window.interpolate(method="time").loc[first:last]
        else:
            method = "average of same hour, day before and day after"
            hours_to_fill = pd.date_range(first, last, freq="h")
            day_before = series.reindex(hours_to_fill - pd.Timedelta(days=1)).to_numpy()
            day_after = series.reindex(hours_to_fill + pd.Timedelta(days=1)).to_numpy()
            filled.loc[first:last] = pd.DataFrame({"before": day_before, "after": day_after}).mean(axis=1).to_numpy()

        still_missing = int(filled.loc[first:last].isna().sum())
        log.append({"region": region, "column": series.name, "first_hour_utc": first,
                    "last_hour_utc": last, "hours": hours, "method": method,
                    "hours_left_empty": still_missing})
    return filled, log


# ------------------------------------------------------------------------- build

def build_region(region: str, eia: pd.DataFrame, price: pd.Series | None,
                 hours: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Return (raw, filled, fill log) for one region on the full hourly index."""
    raw = eia.reindex(hours)
    if price is not None:
        raw["Price"] = price.reindex(hours)
    raw.index.name = "Interval Start"

    filled = pd.DataFrame(index=hours)
    filled.index.name = "Interval Start"
    log = []
    for column in raw.columns:
        values, column_log = fill_gaps(raw[column], region)
        if column != "Price":
            values = values.clip(lower=0)  # e.g. solar is slightly negative at night
        filled[column] = values
        log.extend(column_log)

    filled = filled.rename(columns={"Load": "demand", "Solar": "solar", "Wind": "wind", "Price": "price"})
    filled["local_hour"] = filled.index.tz_convert(REGIONS[region]["timezone"]).hour
    return raw, filled, log


def report(region: str, raw: pd.DataFrame, filled: pd.DataFrame) -> None:
    print(f"\n{region.upper()}: {len(raw):,} hours")
    for column in raw.columns:
        runs = missing_runs(raw[column])
        longest = max((r[2] for r in runs), default=0)
        print(f"  {column:6s} missing {int(raw[column].isna().sum()):5d} hours in {len(runs):3d} gaps "
              f"(longest {longest} h); negative values {int((raw[column] < 0).sum())}")
    left = int(filled.isna().sum().sum())
    if left:
        print(f"  WARNING: {left} values could not be filled; see the fill log")


# ------------------------------------------------------------------------- check

def check(skip_prices: bool) -> None:
    """Make tiny requests to confirm keys, dataset names and column names."""
    start, end = pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2024-07-02", tz="UTC")
    import gridstatus

    eia = gridstatus.EIA()
    codes = [cfg["eia_code"] for cfg in REGIONS.values()]
    for dataset, needed in ((EIA_DEMAND_DATASET, ["Load"]), (EIA_FUEL_DATASET, ["Solar", "Wind"])):
        frame = eia.get_dataset(dataset, start=start, end=end, facets={"respondent": codes})
        missing = [c for c in ["Interval Start", "Respondent", *needed] if c not in frame.columns]
        print(f"EIA {dataset}: {len(frame)} rows, {'OK' if not missing else f'MISSING COLUMNS {missing}'}")

    if skip_prices:
        return
    from gridstatusio import GridStatusClient

    add_request_timeout()
    client = GridStatusClient()
    for region, cfg in REGIONS.items():
        try:
            frame = client.get_dataset(dataset=cfg["price_dataset"], start=start.isoformat(),
                                       end=end.isoformat(), filter_column="location",
                                       filter_value=cfg["price_location"], limit=5, verbose=False)
        except Exception as error:  # show the API's own message, then the closest dataset names
            print(f"GridStatus {cfg['price_dataset']}: FAILED ({error})")
            matches = client.list_datasets(filter_term=f"{region}_lmp", return_list=True) or []
            print("  datasets matching:", [d.get("id", d) for d in matches][:15])
            continue
        missing = [c for c in ("interval_start_utc", cfg["price_column"]) if c not in frame.columns]
        status = "OK" if not missing and len(frame) else f"PROBLEM: {len(frame)} rows, missing {missing}"
        print(f"GridStatus {cfg['price_dataset']} at {cfg['price_location']}: {status}")


# -------------------------------------------------------------------------- main

def require_keys(names: list[str]) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        sys.exit(f"Missing {', '.join(missing)}. Add to {KEY_FILE.name} in this folder:\n"
                 + "\n".join(f"    {name}=your-key" for name in missing)
                 + "\n(See the top of fetch_data.py for where to get free keys.)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", default="2021-01-01", help="first UTC day (inclusive)")
    parser.add_argument("--end", default="2026-01-01", help="last UTC day (exclusive)")
    parser.add_argument("--skip-prices", action="store_true", help="pull EIA data only")
    parser.add_argument("--check", action="store_true", help="tiny test requests, then stop")
    parser.add_argument("--refresh", action="store_true", help="ignore saved downloads and fetch again")
    args = parser.parse_args()

    load_dotenv(KEY_FILE)
    require_keys(["EIA_API_KEY"] + ([] if args.skip_prices else ["GRIDSTATUS_API_KEY"]))
    if args.check:
        check(args.skip_prices)
        return

    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC")
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    label = f"{start.year}_{(end - pd.Timedelta(hours=1)).year}"

    print("Fetching EIA demand, solar and wind")
    eia = fetch_eia(start, end, args.refresh)
    prices = {}
    if not args.skip_prices:
        print("Fetching hub prices")
        prices = fetch_prices(start, end, args.refresh)

    DATA_DIR.mkdir(exist_ok=True)
    all_logs = []
    for region in REGIONS:
        raw, filled, log = build_region(region, eia[region], prices.get(region), hours)
        report(region, raw, filled)
        raw.to_csv(DATA_DIR / f"{region}_raw_{label}.csv")
        filled.to_csv(DATA_DIR / f"{region}_filled_{label}.csv")
        all_logs.extend(log)

    pd.DataFrame(all_logs).to_csv(DATA_DIR / f"fill_log_{label}.csv", index=False)
    print(f"\nSaved data/<region>_raw_{label}.csv, data/<region>_filled_{label}.csv "
          f"and data/fill_log_{label}.csv ({len(all_logs)} gaps filled)")


if __name__ == "__main__":
    main()
