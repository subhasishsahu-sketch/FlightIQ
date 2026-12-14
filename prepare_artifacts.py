"""Build precomputed lookup artifacts from flights_cleaned.parquet for FastAPI inference."""

from pathlib import Path
import math
import pickle
from typing import Any
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PARQUET_PATH = BASE_DIR / "flights_cleaned.parquet"
OUTPUT_PATH = BASE_DIR / "app_artifacts.pkl"

AIRLINE_NAMES: dict[str, str] = {
    "AA": "American Airlines",
    "AS": "Alaska Airlines",
    "B6": "JetBlue Airways",
    "DL": "Delta Air Lines",
    "EV": "ExpressJet Airlines",
    "F9": "Frontier Airlines",
    "HA": "Hawaiian Airlines",
    "MQ": "Envoy Air",
    "NK": "Spirit Airlines",
    "OO": "SkyWest Airlines",
    "UA": "United Airlines",
    "US": "US Airways",
    "VX": "Virgin America",
    "WN": "Southwest Airlines",
}

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

CAUSE_LABELS = {
    "LATE_AIRCRAFT_DELAY": "Late Aircraft",
    "AIR_SYSTEM_DELAY": "Air System / NAS",
    "AIRLINE_DELAY": "Carrier Operations",
    "WEATHER_DELAY": "Weather",
    "SECURITY_DELAY": "Security",
}

CAUSE_COLUMNS = [
    "LATE_AIRCRAFT_DELAY",
    "AIR_SYSTEM_DELAY",
    "AIRLINE_DELAY",
    "WEATHER_DELAY",
    "SECURITY_DELAY",
]


def _to_native_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy scalars/containers to native Python types and replace NaN/Inf."""
    if isinstance(obj, dict):
        return {str(k) if isinstance(k, np.generic) else k: _to_native_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_native_json_safe(v) for v in obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, float):
        return 0.0 if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def main() -> None:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {PARQUET_PATH}")

    print(f"Loading {PARQUET_PATH} ...")
    cols = [
        "MONTH",
        "DAY",
        "DAY_OF_WEEK",
        "DEP_HOUR",
        "SCHEDULED_DEPARTURE",
        "SCHEDULED_TIME",
        "DISTANCE",
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "ROUTE",
        "AIRPORT_HOURLY_FLIGHTS",
        "IS_DELAYED",
        "IS_CANCELLED",
        "DELAY_MINUTES",
        *CAUSE_COLUMNS,
    ]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    print(f"Loaded {len(df):,} rows.")

    # 1. Exact categorical dtypes preserving category order from training data
    cat_dtypes = {
        col: df[col].dtype
        for col in ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "ROUTE"]
    }

    # 2. Sorted airlines and valid routes mapping
    airlines = sorted(df["AIRLINE"].cat.categories.astype(str).tolist())

    route_pairs = (
        df[["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]]
        .drop_duplicates()
        .astype(str)
    )
    valid_routes: dict[str, list[str]] = {}
    for origin, grp in route_pairs.groupby("ORIGIN_AIRPORT"):
        valid_routes[origin] = sorted(grp["DESTINATION_AIRPORT"].tolist())
    valid_routes = dict(sorted(valid_routes.items()))

    # 3. Route statistics: (origin, dest) -> (median_distance, median_scheduled_time, historical_flight_count)
    print("Computing route_stats ...")
    route_agg = (
        df.groupby(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"], observed=True)
        .agg(
            median_distance=("DISTANCE", "median"),
            median_scheduled_time=("SCHEDULED_TIME", "median"),
            historical_flight_count=("DISTANCE", "size"),
        )
        .reset_index()
    )
    route_stats: dict[tuple[str, str], tuple[float, float, int]] = {
        (str(r.ORIGIN_AIRPORT), str(r.DESTINATION_AIRPORT)): (
            float(r.median_distance),
            float(r.median_scheduled_time),
            int(r.historical_flight_count),
        )
        for r in route_agg.itertuples(index=False)
    }

    # 4. Derive ARR_HOUR, DEST_HOURLY_FLIGHTS, ORIGIN_DAILY_FLIGHTS matching training definitions
    print("Computing congestion lookups (orig_hr_map, dest_hr_map, orig_day_map) ...")
    dep_hhmm = df["SCHEDULED_DEPARTURE"].astype(np.int64)
    dep_mins = (dep_hhmm // 100) * 60 + (dep_hhmm % 100)
    sched_mins = df["SCHEDULED_TIME"].round().astype(np.int64)
    df["ARR_HOUR"] = ((dep_mins + sched_mins) // 60) % 24

    df["DEST_HOURLY_FLIGHTS"] = (
        df.groupby(["DESTINATION_AIRPORT", "MONTH", "DAY", "ARR_HOUR"], observed=True)[
            "DISTANCE"
        ].transform("size")
    )
    df["ORIGIN_DAILY_FLIGHTS"] = (
        df.groupby(["ORIGIN_AIRPORT", "MONTH", "DAY"], observed=True)[
            "DISTANCE"
        ].transform("size")
    )

    orig_hr_series = df.groupby(
        ["ORIGIN_AIRPORT", "MONTH", "DEP_HOUR"], observed=True
    )["AIRPORT_HOURLY_FLIGHTS"].median()
    orig_hr_map: dict[tuple[str, int, int], float] = {
        (str(k[0]), int(k[1]), int(k[2])): float(v)
        for k, v in orig_hr_series.items()
    }

    dest_hr_series = df.groupby(
        ["DESTINATION_AIRPORT", "MONTH", "ARR_HOUR"], observed=True
    )["DEST_HOURLY_FLIGHTS"].median()
    dest_hr_map: dict[tuple[str, int, int], float] = {
        (str(k[0]), int(k[1]), int(k[2])): float(v)
        for k, v in dest_hr_series.items()
    }

    orig_day_series = df.groupby(
        ["ORIGIN_AIRPORT", "MONTH", "DAY_OF_WEEK"], observed=True
    )["ORIGIN_DAILY_FLIGHTS"].median()
    orig_day_map: dict[tuple[str, int, int], float] = {
        (str(k[0]), int(k[1]), int(k[2])): float(v)
        for k, v in orig_day_series.items()
    }

    # Global fallback medians for rare/unseen (airport, month, hour/day) combos
    fallback_medians = {
        "orig_hr": float(df["AIRPORT_HOURLY_FLIGHTS"].median()),
        "dest_hr": float(df["DEST_HOURLY_FLIGHTS"].median()),
        "orig_day": float(df["ORIGIN_DAILY_FLIGHTS"].median()),
        "orig_airport_hr": {
            str(k): float(v)
            for k, v in df.groupby("ORIGIN_AIRPORT", observed=True)[
                "AIRPORT_HOURLY_FLIGHTS"
            ]
            .median()
            .items()
        },
        "dest_airport_hr": {
            str(k): float(v)
            for k, v in df.groupby("DESTINATION_AIRPORT", observed=True)[
                "DEST_HOURLY_FLIGHTS"
            ]
            .median()
            .items()
        },
        "orig_airport_day": {
            str(k): float(v)
            for k, v in df.groupby("ORIGIN_AIRPORT", observed=True)[
                "ORIGIN_DAILY_FLIGHTS"
            ]
            .median()
            .items()
        },
    }

    # 5. Historical DOT delay causes (from delayed flights IS_DELAYED == 1)
    #    with cascading keys: (origin, month, dep_hour) -> (origin, month) -> origin
    print("Computing cascading hub_causes (from IS_DELAYED == 1) ...")

    def _build_cause_dict(grouped: pd.DataFrame) -> dict[Any, dict[str, float]]:
        out: dict[Any, dict[str, float]] = {}
        for idx, row in grouped.iterrows():
            if isinstance(idx, tuple):
                key: Any = tuple(
                    str(v) if i == 0 else int(v) for i, v in enumerate(idx)
                )
            else:
                key = str(idx)
            sorted_causes = dict(
                sorted(
                    ((col, round(float(row[col]), 2)) for col in CAUSE_COLUMNS),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )
            out[key] = sorted_causes
        return out

    delayed_only_causes_df = df.loc[df["IS_DELAYED"] == 1]

    causes_hr_df = (
        delayed_only_causes_df.groupby(["ORIGIN_AIRPORT", "MONTH", "DEP_HOUR"], observed=True)[
            CAUSE_COLUMNS
        ]
        .mean()
        .fillna(0.0)
    )
    hub_causes = _build_cause_dict(causes_hr_df)

    causes_month_df = (
        delayed_only_causes_df.groupby(["ORIGIN_AIRPORT", "MONTH"], observed=True)[
            CAUSE_COLUMNS
        ]
        .mean()
        .fillna(0.0)
    )
    hub_causes_month = _build_cause_dict(causes_month_df)

    causes_origin_df = (
        delayed_only_causes_df.groupby("ORIGIN_AIRPORT", observed=True)[CAUSE_COLUMNS]
        .mean()
        .fillna(0.0)
    )
    hub_causes_origin = _build_cause_dict(causes_origin_df)
    airport_causes = hub_causes_origin

    # 6. Precompute dataset-wide analytics for Dashboard, Historical, and Route pages
    print("Computing dataset analytics ...")
    total_flights = int(len(df))
    delayed_flights = int(df["IS_DELAYED"].sum())
    cancelled_flights = int(df["IS_CANCELLED"].sum())
    on_time_flights = max(0, total_flights - delayed_flights - cancelled_flights)
    on_time_pct = round(100.0 * on_time_flights / max(total_flights, 1), 1)
    delayed_pct = round(100.0 * delayed_flights / max(total_flights, 1), 1)
    cancelled_pct = round(100.0 * cancelled_flights / max(total_flights, 1), 1)

    valid_delay_series = df["DELAY_MINUTES"].dropna()
    avg_delay_overall = round(float(valid_delay_series.mean()), 1) if len(valid_delay_series) else 0.0
    delayed_only_series = df.loc[df["IS_DELAYED"] == 1, "DELAY_MINUTES"].dropna()
    avg_delay_when_delayed = round(float(delayed_only_series.mean()), 1) if len(delayed_only_series) else 0.0

    # Monthly analytics
    monthly_agg = (
        df.groupby("MONTH", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .reset_index()
        .sort_values("MONTH")
    )
    monthly_data = []
    for r in monthly_agg.itertuples(index=False):
        m_idx = int(r.MONTH)
        f_cnt = int(r.flights)
        monthly_data.append(
            {
                "month": MONTH_NAMES[m_idx - 1] if 1 <= m_idx <= 12 else str(m_idx),
                "month_num": m_idx,
                "delay": round(float(r.avg_delay), 1),
                "flights": f_cnt,
                "delay_rate_pct": round(100.0 * float(r.delayed) / max(f_cnt, 1), 1),
                "cancel_rate_pct": round(100.0 * float(r.cancelled) / max(f_cnt, 1), 2),
            }
        )

    # Airline analytics
    airline_agg = (
        df.groupby("AIRLINE", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .reset_index()
    )
    airline_data = []
    for r in airline_agg.itertuples(index=False):
        code = str(r.AIRLINE)
        f_cnt = int(r.flights)
        d_cnt = int(r.delayed)
        c_cnt = int(r.cancelled)
        ot_cnt = max(0, f_cnt - d_cnt - c_cnt)
        airline_data.append(
            {
                "code": code,
                "airline": AIRLINE_NAMES.get(code, code),
                "delay": round(float(r.avg_delay), 1),
                "flights": f_cnt,
                "delay_rate_pct": round(100.0 * d_cnt / max(f_cnt, 1), 1),
                "cancel_rate_pct": round(100.0 * c_cnt / max(f_cnt, 1), 2),
                "on_time_pct": round(100.0 * ot_cnt / max(f_cnt, 1), 1),
            }
        )
    airline_data.sort(key=lambda x: x["flights"], reverse=True)

    # Weekday analytics
    weekday_agg = (
        df.groupby("DAY_OF_WEEK", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .reset_index()
        .sort_values("DAY_OF_WEEK")
    )
    weekday_data = []
    for r in weekday_agg.itertuples(index=False):
        d_idx = int(r.DAY_OF_WEEK)
        f_cnt = int(r.flights)
        weekday_data.append(
            {
                "day": WEEKDAY_NAMES[d_idx - 1] if 1 <= d_idx <= 7 else str(d_idx),
                "day_of_week": d_idx,
                "delay": round(float(r.avg_delay), 1),
                "flights": f_cnt,
                "delay_rate_pct": round(100.0 * float(r.delayed) / max(f_cnt, 1), 1),
            }
        )

    # Route analytics
    route_perf_agg = (
        df.groupby(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
            distance=("DISTANCE", "median"),
        )
        .reset_index()
    )
    route_perf_agg["on_time_pct"] = (
        100.0
        * (route_perf_agg["flights"] - route_perf_agg["delayed"] - route_perf_agg["cancelled"]).clip(lower=0)
        / route_perf_agg["flights"].clip(lower=1)
    )
    route_perf_agg["cancel_rate_pct"] = (
        100.0 * route_perf_agg["cancelled"] / route_perf_agg["flights"].clip(lower=1)
    )

    major_routes = route_perf_agg[route_perf_agg["flights"] >= 500]
    most_active_row = route_perf_agg.sort_values("flights", ascending=False).iloc[0]
    best_perf_row = (major_routes if len(major_routes) else route_perf_agg).sort_values(
        "on_time_pct", ascending=False
    ).iloc[0]

    def _serialize_route(r: Any) -> dict[str, Any]:
        orig = str(r.ORIGIN_AIRPORT)
        dest = str(r.DESTINATION_AIRPORT)
        return {
            "origin": orig,
            "destination": dest,
            "code": f"{orig} → {dest}",
            "route_key": f"{orig}_{dest}",
            "flights": int(r.flights),
            "avg_delay": round(float(r.avg_delay), 1),
            "on_time_pct": round(float(r.on_time_pct), 1),
            "cancel_rate_pct": round(float(r.cancel_rate_pct), 2),
            "distance": int(round(float(r.distance))),
        }

    top_volume_routes = [
        _serialize_route(r)
        for r in route_perf_agg.sort_values("flights", ascending=False).head(60).itertuples(index=False)
    ]
    top_delayed_routes = [
        _serialize_route(r)
        for r in (major_routes if len(major_routes) else route_perf_agg)
        .sort_values("avg_delay", ascending=False)
        .head(30)
        .itertuples(index=False)
    ]

    # Top carrier-route pairs for Dashboard Recent Operations table
    carrier_route_agg = (
        df.groupby(["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
            median_dep_hr=("DEP_HOUR", "median"),
        )
        .reset_index()
        .sort_values("flights", ascending=False)
        .head(12)
    )
    sample_operations = []
    for idx, r in enumerate(carrier_route_agg.itertuples(index=False), start=1):
        code = str(r.AIRLINE)
        orig = str(r.ORIGIN_AIRPORT)
        dest = str(r.DESTINATION_AIRPORT)
        f_cnt = int(r.flights)
        delay_rate = 100.0 * float(r.delayed) / max(f_cnt, 1)
        cancel_rate = 100.0 * float(r.cancelled) / max(f_cnt, 1)
        dep_hr = int(round(float(r.median_dep_hr))) % 24
        if cancel_rate >= 3.0:
            status = "Elevated Cancel"
        elif delay_rate >= 24.0:
            status = "Delayed"
        else:
            status = "On Time"
        sample_operations.append(
            {
                "id": f"{code}-{100 + idx}",
                "airline_code": code,
                "airline": AIRLINE_NAMES.get(code, code),
                "origin": orig,
                "destination": dest,
                "route": f"{orig} → {dest}",
                "time": f"{dep_hr:02d}:00",
                "flights": f_cnt,
                "delay_rate_pct": round(delay_rate, 1),
                "avg_delay": round(float(r.avg_delay), 1),
                "status": status,
            }
        )

    analytics = {
        "summary": {
            "total_flights": total_flights,
            "delayed_flights": delayed_flights,
            "cancelled_flights": cancelled_flights,
            "on_time_flights": on_time_flights,
            "on_time_pct": on_time_pct,
            "delayed_pct": delayed_pct,
            "cancelled_pct": cancelled_pct,
            "avg_delay_minutes": avg_delay_overall,
            "avg_delayed_minutes": avg_delay_when_delayed,
            "total_routes": len(route_stats),
            "total_airlines": len(airlines),
            "total_origins": len(valid_routes),
        },
        "status_distribution": [
            {"name": "On Time", "value": on_time_pct},
            {"name": "Delayed", "value": delayed_pct},
            {"name": "Cancelled", "value": cancelled_pct},
        ],
        "monthly_data": monthly_data,
        "airline_data": airline_data,
        "weekday_data": weekday_data,
        "routes_summary": {
            "total_routes": len(route_stats),
            "most_active_route": f"{most_active_row.ORIGIN_AIRPORT} - {most_active_row.DESTINATION_AIRPORT}",
            "most_active_flights": int(most_active_row.flights),
            "avg_route_delay": round(float(route_perf_agg["avg_delay"].mean()), 1),
            "best_route_performance": round(float(best_perf_row.on_time_pct), 1),
            "best_route_code": f"{best_perf_row.ORIGIN_AIRPORT} → {best_perf_row.DESTINATION_AIRPORT}",
        },
        "top_routes": top_volume_routes,
        "top_delayed_routes": top_delayed_routes,
        "recent_operations": sample_operations,
    }

    # 7. Precompute airline_deep_dive & national_baseline for Airline Intelligence Studio
    print("Computing airline_deep_dive analytics ...")

    def _safe_float(val: Any, decimals: int = 1) -> float:
        if val is None:
            return 0.0
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return 0.0
        return round(f, decimals)

    def _format_dot_causes(means_row: Any) -> list[dict[str, Any]]:
        vals = {col: max(0.0, _safe_float(means_row[col], 2)) for col in CAUSE_COLUMNS}
        total = sum(vals.values())
        items = []
        for col in CAUSE_COLUMNS:
            avg_m = vals[col]
            share = (100.0 * avg_m / total) if total > 0.0 else 0.0
            items.append(
                {
                    "key": col,
                    "label": CAUSE_LABELS[col],
                    "avg_mins": round(avg_m, 2),
                    "share_pct": round(share, 1),
                }
            )
        items.sort(key=lambda x: x["avg_mins"], reverse=True)
        return items

    # Pre-aggregate all required breakdowns across the full dataset
    nat_delayed_only_avg = _safe_float(delayed_only_series.mean(), 1)
    nat_cause_means = delayed_only_causes_df[CAUSE_COLUMNS].mean().fillna(0.0)

    airline_delayed_avg_map = (
        df.loc[df["IS_DELAYED"] == 1]
        .groupby("AIRLINE", observed=True)["DELAY_MINUTES"]
        .mean()
        .to_dict()
    )
    airline_cause_df = (
        delayed_only_causes_df.groupby("AIRLINE", observed=True)[CAUSE_COLUMNS]
        .mean()
        .fillna(0.0)
    )

    # Hourly aggregations
    nat_hr_agg = (
        df.groupby("DEP_HOUR", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .to_dict("index")
    )
    air_hr_agg = (
        df.groupby(["AIRLINE", "DEP_HOUR"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .to_dict("index")
    )

    # Weekday aggregations
    nat_wd_agg = (
        df.groupby("DAY_OF_WEEK", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
        )
        .to_dict("index")
    )
    air_wd_agg = (
        df.groupby(["AIRLINE", "DAY_OF_WEEK"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            cancelled=("IS_CANCELLED", "sum"),
        )
        .to_dict("index")
    )

    # Monthly aggregations
    nat_mo_agg = (
        df.groupby("MONTH", observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .to_dict("index")
    )
    air_mo_agg = (
        df.groupby(["AIRLINE", "MONTH"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .to_dict("index")
    )

    # Airline-route aggregations (min 50 flights)
    air_route_agg = (
        df.groupby(["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"], observed=True)
        .agg(
            flights=("DISTANCE", "size"),
            delayed=("IS_DELAYED", "sum"),
            avg_delay=("DELAY_MINUTES", "mean"),
        )
        .reset_index()
    )
    air_route_agg["delay_rate_pct"] = (
        100.0 * air_route_agg["delayed"] / air_route_agg["flights"].clip(lower=1)
    )

    def _build_hourly_profile(code: str | None) -> list[dict[str, Any]]:
        out = []
        for h in range(24):
            row = nat_hr_agg.get(h) if code is None else air_hr_agg.get((code, h))
            f_cnt = int(row["flights"]) if row else 0
            d_cnt = int(row["delayed"]) if row else 0
            out.append(
                {
                    "hour": h,
                    "label": f"{h:02d}:00",
                    "flight_count": f_cnt,
                    "delay_rate_pct": round(100.0 * d_cnt / f_cnt, 1) if f_cnt > 0 else 0.0,
                    "avg_delay_mins": _safe_float(row["avg_delay"], 1) if row and f_cnt > 0 else 0.0,
                }
            )
        return out

    def _build_weekday_profile(code: str | None) -> list[dict[str, Any]]:
        out = []
        for d in range(1, 8):
            row = nat_wd_agg.get(d) if code is None else air_wd_agg.get((code, d))
            f_cnt = int(row["flights"]) if row else 0
            d_cnt = int(row["delayed"]) if row else 0
            c_cnt = int(row["cancelled"]) if row else 0
            out.append(
                {
                    "day_of_week": d,
                    "label": WEEKDAY_NAMES[d - 1],
                    "delay_rate_pct": round(100.0 * d_cnt / f_cnt, 1) if f_cnt > 0 else 0.0,
                    "cancellation_rate_pct": round(100.0 * c_cnt / f_cnt, 2) if f_cnt > 0 else 0.0,
                    "flight_count": f_cnt,
                }
            )
        return out

    def _build_monthly_trend(code: str | None) -> list[dict[str, Any]]:
        out = []
        for m in range(1, 13):
            row = nat_mo_agg.get(m) if code is None else air_mo_agg.get((code, m))
            f_cnt = int(row["flights"]) if row else 0
            d_cnt = int(row["delayed"]) if row else 0
            out.append(
                {
                    "month": m,
                    "label": MONTH_NAMES[m - 1],
                    "delay_rate_pct": round(100.0 * d_cnt / f_cnt, 1) if f_cnt > 0 else 0.0,
                    "avg_delay_mins": _safe_float(row["avg_delay"], 1) if row and f_cnt > 0 else 0.0,
                    "flight_count": f_cnt,
                }
            )
        return out

    def _serialize_carrier_routes(sub_df: pd.DataFrame) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        qualified = sub_df[sub_df["flights"] >= 50]
        if len(qualified) == 0:
            qualified = sub_df
        worst_df = qualified.sort_values(
            ["delay_rate_pct", "avg_delay"], ascending=[False, False]
        ).head(6)
        best_df = qualified.sort_values(
            ["delay_rate_pct", "avg_delay"], ascending=[True, True]
        ).head(6)

        def _fmt(rows_df: pd.DataFrame) -> list[dict[str, Any]]:
            return [
                {
                    "origin": str(r.ORIGIN_AIRPORT),
                    "destination": str(r.DESTINATION_AIRPORT),
                    "flights": int(r.flights),
                    "delay_rate_pct": round(float(r.delay_rate_pct), 1),
                    "avg_delay_mins": _safe_float(r.avg_delay, 1),
                }
                for r in rows_df.itertuples(index=False)
            ]

        return _fmt(worst_df), _fmt(best_df)

    # National baseline ("ALL")
    nat_route_df = route_perf_agg.copy()
    nat_route_df["delay_rate_pct"] = (
        100.0 * nat_route_df["delayed"] / nat_route_df["flights"].clip(lower=1)
    )
    nat_worst_routes, nat_best_routes = _serialize_carrier_routes(nat_route_df)

    national_baseline = {
        "airline_code": "ALL",
        "airline_name": "All U.S. Carriers",
        "rank_by_ontime": None,
        "total_flights": total_flights,
        "on_time_rate_pct": on_time_pct,
        "delay_rate_pct": delayed_pct,
        "cancellation_rate_pct": cancelled_pct,
        "avg_arrival_delay_mins": avg_delay_overall,
        "avg_delay_when_delayed_mins": nat_delayed_only_avg,
        "vs_national": {
            "on_time_diff_pct": 0.0,
            "delay_mins_diff": 0.0,
            "arrival_delay_diff_mins": 0.0,
            "cancel_diff_pct": 0.0,
        },
        "dot_causes": _format_dot_causes(nat_cause_means),
        "hourly_profile": _build_hourly_profile(None),
        "weekday_profile": _build_weekday_profile(None),
        "monthly_trend": _build_monthly_trend(None),
        "worst_routes": nat_worst_routes,
        "best_routes": nat_best_routes,
    }

    # Rank airlines by on_time_pct descending (1..14)
    ranked_airlines = sorted(
        airline_data, key=lambda x: (-x["on_time_pct"], x["delay"])
    )
    airline_rank_map = {item["code"]: idx for idx, item in enumerate(ranked_airlines, start=1)}

    airline_deep_dive: dict[str, dict[str, Any]] = {"ALL": national_baseline}
    for item in airline_data:
        code = item["code"]
        delayed_avg = _safe_float(airline_delayed_avg_map.get(code), 1)
        cause_row = (
            airline_cause_df.loc[code]
            if code in airline_cause_df.index
            else nat_cause_means
        )
        sub_routes = air_route_agg[air_route_agg["AIRLINE"] == code]
        worst_r, best_r = _serialize_carrier_routes(sub_routes)

        airline_deep_dive[code] = {
            "airline_code": code,
            "airline_name": item["airline"],
            "rank_by_ontime": airline_rank_map[code],
            "total_flights": item["flights"],
            "on_time_rate_pct": item["on_time_pct"],
            "delay_rate_pct": item["delay_rate_pct"],
            "cancellation_rate_pct": item["cancel_rate_pct"],
            "avg_arrival_delay_mins": item["delay"],
            "avg_delay_when_delayed_mins": delayed_avg,
            "vs_national": {
                "on_time_diff_pct": round(item["on_time_pct"] - on_time_pct, 1),
                "delay_mins_diff": round(delayed_avg - nat_delayed_only_avg, 1),
                "arrival_delay_diff_mins": round(item["delay"] - avg_delay_overall, 1),
                "cancel_diff_pct": round(item["cancel_rate_pct"] - cancelled_pct, 2),
            },
            "dot_causes": _format_dot_causes(cause_row),
            "hourly_profile": _build_hourly_profile(code),
            "weekday_profile": _build_weekday_profile(code),
            "monthly_trend": _build_monthly_trend(code),
            "worst_routes": worst_r,
            "best_routes": best_r,
        }

    artifacts = {
        "cat_dtypes": cat_dtypes,
        "airlines": airlines,
        "valid_routes": valid_routes,
        "route_stats": _to_native_json_safe(route_stats),
        "orig_hr_map": _to_native_json_safe(orig_hr_map),
        "dest_hr_map": _to_native_json_safe(dest_hr_map),
        "orig_day_map": _to_native_json_safe(orig_day_map),
        "hub_causes": _to_native_json_safe(hub_causes),
        "hub_causes_month": _to_native_json_safe(hub_causes_month),
        "hub_causes_origin": _to_native_json_safe(hub_causes_origin),
        "airport_causes": _to_native_json_safe(airport_causes),
        "fallback_medians": _to_native_json_safe(fallback_medians),
        "analytics": _to_native_json_safe(analytics),
        "national_baseline": _to_native_json_safe(national_baseline),
        "airline_deep_dive": _to_native_json_safe(airline_deep_dive),
        "delay_threshold": 0.240,
        "cancel_threshold": 0.841,
    }

    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(artifacts, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"Saved {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB) | "
        f"airlines={len(airlines)}, origins={len(valid_routes)}, routes={len(route_stats)}"
    )


if __name__ == "__main__":
    main()
