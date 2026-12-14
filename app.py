"""FastAPI backend for Flight Delay & Cancellation Prediction using XGBoost."""

from contextlib import asynccontextmanager
from datetime import date
import math
from pathlib import Path
import pickle
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_PATH = BASE_DIR / "app_artifacts.pkl"

MODEL_SPECS = {
    "cancellation": ("xgb_cancellation_model", "classifier"),
    "delay_classifier": ("xgb_delay_classifier", "classifier"),
    "delay_regressor": ("xgb_delay_regressor", "regressor"),
}

CANONICAL_FEATURES_15 = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "ARR_HOUR",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "ROUTE",
    "DISTANCE",
    "SCHEDULED_TIME",
    "SCHED_SPEED",
    "AIRPORT_HOURLY_FLIGHTS",
    "DEST_HOURLY_FLIGHTS",
    "ORIGIN_DAILY_FLIGHTS",
]

CANONICAL_FEATURES_11 = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
    "ROUTE",
    "DISTANCE",
    "SCHEDULED_TIME",
    "AIRPORT_HOURLY_FLIGHTS",
]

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


def find_model_file(stem: str) -> Path | None:
    """Locate a model saved as .joblib or .json in root or Models/."""
    candidates = [
        BASE_DIR / f"{stem}.joblib",
        BASE_DIR / f"{stem}.json",
        BASE_DIR / "Models" / f"{stem}.joblib",
        BASE_DIR / "Models" / f"{stem}.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def extract_feature_metadata(model: Any) -> tuple[list[str], int]:
    """Safely inspect feature names and count across raw XGB or sklearn wrappers."""
    if hasattr(model, "feature_names_in_"):
        names = [str(c) for c in model.feature_names_in_]
        return names, len(names)

    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        inner = getattr(model.calibrated_classifiers_[0], "estimator", None)
        inner = getattr(inner, "estimator", inner)
        if inner is not None:
            if hasattr(inner, "feature_names_in_"):
                names = [str(c) for c in inner.feature_names_in_]
                return names, len(names)
            if hasattr(inner, "get_booster"):
                b_names = inner.get_booster().feature_names
                if b_names:
                    return [str(c) for c in b_names], len(b_names)

    if hasattr(model, "get_booster"):
        b_names = model.get_booster().feature_names
        if b_names:
            return [str(c) for c in b_names], len(b_names)

    n_features = getattr(model, "n_features_in_", None)
    if n_features == 11:
        return list(CANONICAL_FEATURES_11), 11
    return list(CANONICAL_FEATURES_15), 15


def load_xgb_model(path: Path, kind: str) -> dict[str, Any]:
    """Load an XGBoost model from .joblib or .json and capture metadata."""
    ext = path.suffix.lower()
    if ext == ".joblib":
        model = joblib.load(path)
    elif ext == ".json":
        model = xgb.XGBClassifier() if kind == "classifier" else xgb.XGBRegressor()
        model.load_model(str(path))
    else:
        raise ValueError(f"Unsupported model extension: {path.suffix}")

    features, n_features = extract_feature_metadata(model)
    return {
        "model": model,
        "filename": path.name,
        "path": str(path.relative_to(BASE_DIR)),
        "format": ext.lstrip("."),
        "type": type(model).__name__,
        "features": features,
        "n_features": n_features,
    }


state: dict[str, Any] = {
    "artifacts": None,
    "models": {},
    "missing_models": [],
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not ARTIFACTS_PATH.is_file():
        raise RuntimeError(
            f"Missing {ARTIFACTS_PATH.name}. Run prepare_artifacts.py first."
        )

    with open(ARTIFACTS_PATH, "rb") as f:
        state["artifacts"] = pickle.load(f)

    loaded_models: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for key, (stem, kind) in MODEL_SPECS.items():
        path = find_model_file(stem)
        if path is None:
            missing.append(f"{stem}.joblib / {stem}.json")
            continue
        loaded_models[key] = load_xgb_model(path, kind)

    state["models"] = loaded_models
    state["missing_models"] = missing
    yield
    state["models"].clear()


app = FastAPI(
    title="FlightIQ XGBoost Prediction API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    origin: str = Field(..., min_length=3, max_length=3, description="3-letter origin IATA")
    destination: str = Field(..., min_length=3, max_length=3, description="3-letter destination IATA")
    airline: str = Field(..., min_length=2, max_length=2, description="2-letter airline IATA")
    flight_date: str = Field(..., description="Flight date in YYYY-MM-DD format")
    dep_hour: int = Field(..., ge=0, le=23, description="Scheduled departure hour (0-23)")

    @field_validator("origin", "destination", "airline", mode="before")
    @classmethod
    def normalize_code(cls, value: str) -> str:
        return str(value).strip().upper()


def _compute_arr_hour(dep_hour: int, scheduled_time_mins: float) -> int:
    return int((dep_hour * 60 + int(round(scheduled_time_mins))) // 60 % 24)


def _lookup_congestion(
    artifacts: dict[str, Any],
    origin: str,
    dest: str,
    month: int,
    day_of_week: int,
    dep_hour: int,
    arr_hour: int,
) -> tuple[int, int, int]:
    fb = artifacts["fallback_medians"]
    orig_hr = artifacts["orig_hr_map"].get(
        (origin, month, dep_hour),
        fb["orig_airport_hr"].get(origin, fb["orig_hr"]),
    )
    dest_hr = artifacts["dest_hr_map"].get(
        (dest, month, arr_hour),
        fb["dest_airport_hr"].get(dest, fb["dest_hr"]),
    )
    orig_day = artifacts["orig_day_map"].get(
        (origin, month, day_of_week),
        fb["orig_airport_day"].get(origin, fb["orig_day"]),
    )
    return int(round(orig_hr)), int(round(dest_hr)), int(round(orig_day))


DEFAULT_CANCEL_POS_WEIGHT = 59.837113536832476


def _get_cancel_pos_weight(model: Any) -> float:
    weight = getattr(model, "scale_pos_weight", None)
    try:
        val = float(weight)
        return val if val > 0.0 else DEFAULT_CANCEL_POS_WEIGHT
    except (TypeError, ValueError):
        return DEFAULT_CANCEL_POS_WEIGHT


def _bayes_adjust_prob(p: float, scale_pos_weight: float) -> float:
    """Convert weighted-classifier probability back to prior-adjusted probability."""
    p = float(np.clip(p, 0.0, 1.0))
    if scale_pos_weight <= 0.0 or p <= 0.0 or p >= 1.0:
        return p
    return p / (p + (1.0 - p) * scale_pos_weight)


def _has_nonzero_causes(causes: dict[str, float] | None) -> bool:
    return bool(causes) and any(float(v) > 0.0 for v in causes.values())


def _resolve_dot_causes(
    artifacts: dict[str, Any],
    origin: str,
    month: int,
    dep_hour: int,
    month_abbr: str,
) -> tuple[dict[str, float], str]:
    hr_causes = artifacts.get("hub_causes", {}).get((origin, month, dep_hour))
    if _has_nonzero_causes(hr_causes):
        return hr_causes, f"{origin} Hub, {dep_hour:02d}:00"

    month_causes = artifacts.get("hub_causes_month", {}).get((origin, month))
    if _has_nonzero_causes(month_causes):
        return month_causes, f"{origin} Hub, {month_abbr} Avg"

    origin_causes = (
        artifacts.get("hub_causes_origin", {}).get(origin)
        or artifacts.get("airport_causes", {}).get(origin)
    )
    if _has_nonzero_causes(origin_causes):
        return origin_causes, f"{origin} Hub, Overall Avg"

    return {}, f"{origin} Hub, {dep_hour:02d}:00"


def _to_json_safe(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats and NumPy scalars with native JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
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


def _build_dataframe(
    rows: list[dict[str, Any]],
    feature_names: list[str],
    cat_dtypes: dict[str, Any],
) -> pd.DataFrame:
    df = pd.DataFrame(rows)[feature_names].copy()
    for col, dtype in cat_dtypes.items():
        if col in df.columns:
            df[col] = df[col].astype(dtype)
    return df


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "FlightIQ XGBoost Prediction API",
        "status": "ok" if not state["missing_models"] else "degraded",
        "endpoints": [
            "/health",
            "/options",
            "/analytics",
            "/analytics/airline",
            "/analytics/historical",
            "/predict",
            "/docs",
        ],
        "missing_models": state["missing_models"],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    artifacts = state["artifacts"]
    models = state["models"]
    missing = state["missing_models"]
    cancel_raw_threshold = float(artifacts["cancel_threshold"]) if artifacts else None
    cancel_adj_threshold = None
    if cancel_raw_threshold is not None:
        cancel_model = models.get("cancellation", {}).get("model")
        w = _get_cancel_pos_weight(cancel_model) if cancel_model is not None else DEFAULT_CANCEL_POS_WEIGHT
        cancel_adj_threshold = round(_bayes_adjust_prob(cancel_raw_threshold, w), 4)
    return {
        "status": "ok" if not missing else "degraded",
        "models": {
            k: {
                "filename": v["filename"],
                "path": v["path"],
                "format": v["format"],
                "type": v["type"],
                "n_features": v["n_features"],
            }
            for k, v in models.items()
        },
        "missing_models": missing,
        "total_routes_indexed": len(artifacts["route_stats"]) if artifacts else 0,
        "total_origins": len(artifacts["valid_routes"]) if artifacts else 0,
        "total_airlines": len(artifacts["airlines"]) if artifacts else 0,
        "delay_threshold": float(artifacts["delay_threshold"]) if artifacts else None,
        "cancel_threshold": cancel_adj_threshold,
        "cancel_threshold_raw": cancel_raw_threshold,
        "analytics_ready": bool(artifacts and "analytics" in artifacts),
    }


@app.get("/analytics")
def analytics() -> dict[str, Any]:
    artifacts = state["artifacts"]
    if not artifacts or "analytics" not in artifacts:
        raise HTTPException(
            status_code=503,
            detail="Dataset analytics not found in app_artifacts.pkl. Re-run prepare_artifacts.py.",
        )
    return _to_json_safe(artifacts["analytics"])


@app.get("/analytics/historical")
def analytics_historical() -> dict[str, Any]:
    return analytics()


@app.get("/analytics/airline")
def analytics_airline(q: str = "ALL") -> dict[str, Any]:
    artifacts = state["artifacts"]
    if not artifacts or "airline_deep_dive" not in artifacts:
        raise HTTPException(
            status_code=503,
            detail="Airline analytics not found in app_artifacts.pkl. Re-run prepare_artifacts.py.",
        )

    deep_dive: dict[str, dict[str, Any]] = artifacts["airline_deep_dive"]
    airlines_list = sorted(
        (
            {
                "code": entry["airline_code"],
                "name": entry["airline_name"],
                "on_time_rate_pct": entry["on_time_rate_pct"],
                "rank_by_ontime": entry["rank_by_ontime"],
            }
            for code, entry in deep_dive.items()
            if code != "ALL"
        ),
        key=lambda item: (item["rank_by_ontime"] or 999, item["code"]),
    )

    raw_query = (q or "").strip()
    norm = raw_query.lower()

    matched_code: str | None = None
    if norm in ("", "all", "national", "all u.s. carriers", "u.s. baseline"):
        matched_code = "ALL"
    elif raw_query.upper() in deep_dive:
        matched_code = raw_query.upper()
    else:
        for code, entry in deep_dive.items():
            if code == "ALL":
                continue
            if entry["airline_name"].lower() == norm:
                matched_code = code
                break

        if matched_code is None:
            prefix_matches = [
                code
                for code, entry in deep_dive.items()
                if code != "ALL" and entry["airline_name"].lower().startswith(norm)
            ]
            if prefix_matches:
                matched_code = sorted(prefix_matches)[0]

        if matched_code is None:
            substr_matches = [
                code
                for code, entry in deep_dive.items()
                if code != "ALL" and norm in entry["airline_name"].lower()
            ]
            if substr_matches:
                matched_code = sorted(substr_matches)[0]

    if matched_code is None:
        raise HTTPException(
            status_code=404,
            detail={
                "message": f"No U.S. airline matched '{raw_query}'.",
                "valid_airlines": airlines_list,
            },
        )

    return _to_json_safe(
        {
            **deep_dive[matched_code],
            "airlines_list": airlines_list,
        }
    )


@app.get("/options")
def options() -> dict[str, Any]:
    artifacts = state["artifacts"]
    airlines = [
        {"code": code, "name": AIRLINE_NAMES.get(code, code)}
        for code in artifacts["airlines"]
    ]
    route_distances = {
        f"{origin}_{dest}": int(round(stats[0]))
        for (origin, dest), stats in artifacts["route_stats"].items()
    }
    return _to_json_safe({
        "airlines": airlines,
        "valid_routes": artifacts["valid_routes"],
        "route_distances": route_distances,
    })


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if state["missing_models"]:
        raise HTTPException(
            status_code=503,
            detail=(
                "Backend is missing required XGBoost model file(s): "
                + ", ".join(state["missing_models"])
                + ". Place the missing file(s) in the project root or Models/ and restart the server."
            ),
        )

    artifacts = state["artifacts"]
    models = state["models"]

    try:
        parsed_date = date.fromisoformat(req.flight_date)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid flight_date: {exc}") from exc

    if req.airline not in artifacts["airlines"]:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported airline IATA '{req.airline}'. Valid codes: {artifacts['airlines']}",
        )

    route_key = (req.origin, req.destination)
    if route_key not in artifacts["route_stats"]:
        valid_dests = artifacts["valid_routes"].get(req.origin)
        if not valid_dests:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown origin airport IATA '{req.origin}'.",
            )
        raise HTTPException(
            status_code=422,
            detail=f"Route {req.origin} -> {req.destination} has no historical record.",
        )

    month = parsed_date.month
    day = parsed_date.day
    day_of_week = parsed_date.isoweekday()  # 1 (Mon) .. 7 (Sun)

    median_dist, median_sched_time, sample_count = artifacts["route_stats"][route_key]
    arr_hour = _compute_arr_hour(req.dep_hour, median_sched_time)
    orig_hr, dest_hr, orig_day = _lookup_congestion(
        artifacts, req.origin, req.destination, month, day_of_week, req.dep_hour, arr_hour
    )

    sched_speed = float(median_dist) / max(float(median_sched_time), 1.0)
    base_row: dict[str, Any] = {
        "MONTH": month,
        "DAY": day,
        "DAY_OF_WEEK": day_of_week,
        "DEP_HOUR": req.dep_hour,
        "ARR_HOUR": arr_hour,
        "AIRLINE": req.airline,
        "ORIGIN_AIRPORT": req.origin,
        "DESTINATION_AIRPORT": req.destination,
        "ROUTE": f"{req.origin}_{req.destination}",
        "DISTANCE": int(round(median_dist)),
        "SCHEDULED_TIME": float(median_sched_time),
        "SCHED_SPEED": float(sched_speed),
        "AIRPORT_HOURLY_FLIGHTS": orig_hr,
        "DEST_HOURLY_FLIGHTS": dest_hr,
        "ORIGIN_DAILY_FLIGHTS": orig_day,
    }

    # Build counterfactual "what-if" rows for single batched pass (row 0 = actual)
    cf_specs = [
        {
            "feature": "DEP_HOUR",
            "label": "Departure Time Window",
            "actual_display": f"{req.dep_hour:02d}:00",
            "baseline_display": "08:00",
            "overrides": {
                "DEP_HOUR": 8,
                "ARR_HOUR": _compute_arr_hour(8, median_sched_time),
            },
        },
        {
            "feature": "AIRPORT_HOURLY_FLIGHTS",
            "label": "Origin Hourly Congestion",
            "actual_display": f"{orig_hr} flights/hr",
            "baseline_display": "15 flights/hr",
            "overrides": {"AIRPORT_HOURLY_FLIGHTS": 15},
        },
        {
            "feature": "DEST_HOURLY_FLIGHTS",
            "label": "Destination Arrival Congestion",
            "actual_display": f"{dest_hr} flights/hr",
            "baseline_display": "15 flights/hr",
            "overrides": {"DEST_HOURLY_FLIGHTS": 15},
        },
        {
            "feature": "ORIGIN_DAILY_FLIGHTS",
            "label": "Origin Daily Traffic Volume",
            "actual_display": f"{orig_day} flights/day",
            "baseline_display": "220 flights/day",
            "overrides": {"ORIGIN_DAILY_FLIGHTS": 220},
        },
        {
            "feature": "MONTH",
            "label": "Seasonal Travel Month",
            "actual_display": parsed_date.strftime("%B"),
            "baseline_display": "April",
            "overrides": {"MONTH": 4},
        },
    ]

    batch_rows = [base_row]
    for spec in cf_specs:
        cf_row = dict(base_row)
        cf_row.update(spec["overrides"])
        batch_rows.append(cf_row)

    cat_dtypes = artifacts["cat_dtypes"]
    delay_clf_info = models["delay_classifier"]
    delay_reg_info = models["delay_regressor"]
    cancel_info = models["cancellation"]

    X_delay_clf = _build_dataframe(batch_rows, delay_clf_info["features"], cat_dtypes)
    X_delay_reg = _build_dataframe(batch_rows, delay_reg_info["features"], cat_dtypes)
    X_cancel = _build_dataframe([base_row], cancel_info["features"], cat_dtypes)

    delay_probs = delay_clf_info["model"].predict_proba(X_delay_clf)[:, 1]
    reg_preds = delay_reg_info["model"].predict(X_delay_reg)
    cancel_raw_score = float(cancel_info["model"].predict_proba(X_cancel)[0, 1])

    cancel_pos_weight = _get_cancel_pos_weight(cancel_info["model"])
    cancel_raw_threshold = float(artifacts["cancel_threshold"])
    cancel_prob_adj = _bayes_adjust_prob(cancel_raw_score, cancel_pos_weight)
    cancel_threshold_adj = _bayes_adjust_prob(cancel_raw_threshold, cancel_pos_weight)

    delay_prob = float(delay_probs[0])
    est_mins = max(float(reg_preds[0]), 15.0)

    delay_threshold = float(artifacts["delay_threshold"])

    is_delayed = delay_prob >= delay_threshold
    high_cancel_alert = cancel_prob_adj >= cancel_threshold_adj

    est_rounded = int(round(est_mins))
    low_win = max(15, est_rounded - 15)
    high_win = est_rounded + 15
    expected_delay_window = f"{low_win}–{high_win} mins"

    if est_mins < 30.0:
        severity_tier = "Minor"
    elif est_mins < 60.0:
        severity_tier = "Moderate"
    else:
        severity_tier = "Severe"

    s_cancel = min(cancel_prob_adj / max(cancel_threshold_adj, 1e-6), 1.0)
    risk_score_raw = 100.0 * (
        0.60 * delay_prob
        + 0.30 * s_cancel
        + 0.10 * min(est_mins / 90.0, 1.0)
    )
    risk_score = round(float(np.clip(risk_score_raw, 0.0, 100.0)), 1)

    if risk_score < 35.0:
        risk_tier = "Low"
    elif risk_score < 65.0:
        risk_tier = "Moderate"
    else:
        risk_tier = "High"

    confidence = 100.0 * (
        0.60 * (abs(delay_prob - delay_threshold) / (1.0 - delay_threshold))
        + 0.40 * min(sample_count / 200.0, 1.0)
    )
    confidence = float(np.clip(confidence, 0.0, 100.0))

    # Evaluate counterfactual drivers
    drivers = []
    for idx, spec in enumerate(cf_specs, start=1):
        cf_prob = float(delay_probs[idx])
        cf_mins = max(float(reg_preds[idx]), 15.0)
        risk_delta_pct = (delay_prob - cf_prob) * 100.0
        mins_delta = est_mins - cf_mins
        if risk_delta_pct >= 1.5 or mins_delta >= 2.0:
            drivers.append(
                {
                    "feature": spec["feature"],
                    "label": spec["label"],
                    "actual_value": spec["actual_display"],
                    "baseline_value": spec["baseline_display"],
                    "risk_impact_pct": round(risk_delta_pct, 1),
                    "delay_minutes_impact": round(mins_delta, 1),
                }
            )

    drivers.sort(
        key=lambda d: (d["risk_impact_pct"], d["delay_minutes_impact"]),
        reverse=True,
    )
    top_drivers = drivers[:3]

    dot_causes, cause_scope = _resolve_dot_causes(
        artifacts, req.origin, month, req.dep_hour, parsed_date.strftime("%b")
    )

    return _to_json_safe({
        "flight": {
            "origin": req.origin,
            "destination": req.destination,
            "route": f"{req.origin}_{req.destination}",
            "airline": req.airline,
            "airline_name": AIRLINE_NAMES.get(req.airline, req.airline),
            "flight_date": req.flight_date,
            "dep_hour": req.dep_hour,
            "arr_hour": arr_hour,
            "distance_miles": int(round(median_dist)),
            "scheduled_time_mins": round(float(median_sched_time), 1),
        },
        "delay_probability": round(delay_prob, 4),
        "delay_probability_pct": round(delay_prob * 100.0, 1),
        "is_delayed_prediction": bool(is_delayed),
        "delay_threshold": delay_threshold,
        "estimated_delay_minutes": round(est_mins, 1),
        "expected_delay_window": expected_delay_window,
        "delay_severity_tier": severity_tier,
        "cancellation_probability": round(cancel_prob_adj, 4),
        "cancellation_risk_pct": round(cancel_prob_adj * 100.0, 1),
        "raw_cancellation_score": round(cancel_raw_score, 4),
        "high_cancellation_alert": bool(high_cancel_alert),
        "cancel_threshold": round(cancel_threshold_adj, 4),
        "cancel_threshold_raw": cancel_raw_threshold,
        "flight_risk_score": risk_score,
        "risk_tier": risk_tier,
        "prediction_confidence_pct": round(confidence, 1),
        "historical_sample_size": int(sample_count),
        "counterfactual_drivers": top_drivers,
        "historical_dot_causes": dot_causes,
        "cause_scope": cause_scope,
        "hydrated_features": {
            "AIRPORT_HOURLY_FLIGHTS": orig_hr,
            "DEST_HOURLY_FLIGHTS": dest_hr,
            "ORIGIN_DAILY_FLIGHTS": orig_day,
            "SCHED_SPEED": round(sched_speed, 2),
        },
    })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
