"""Train XGBoost delay duration regressor (xgb_delay_regressor.joblib) from flights_cleaned.parquet."""

from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
PARQUET_PATH = BASE_DIR / "flights_cleaned.parquet"
OUTPUT_PATH = BASE_DIR / "Models" / "xgb_delay_regressor.joblib"

FEATURES_15 = [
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


def main() -> None:
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {PARQUET_PATH}")

    t0 = time.time()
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
        "DELAY_MINUTES",
    ]
    df = pd.read_parquet(PARQUET_PATH, columns=cols)
    print(f"Loaded {len(df):,} total rows in {time.time() - t0:.1f}s.")

    # Derive congestion and speed features identically to prepare_artifacts.py / app.py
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
    df["SCHED_SPEED"] = df["DISTANCE"].astype(np.float32) / np.maximum(
        df["SCHEDULED_TIME"].astype(np.float32), 1.0
    )

    # Filter to delayed flights with valid DELAY_MINUTES >= 15 (matching app.py floor of 15 mins)
    delayed_mask = (
        (df["IS_DELAYED"] == 1)
        & df["DELAY_MINUTES"].notna()
        & (df["DELAY_MINUTES"] >= 15.0)
    )
    delayed_df = df.loc[delayed_mask, [*FEATURES_15, "DELAY_MINUTES"]].copy()
    del df
    print(f"Filtered to {len(delayed_df):,} delayed flights with DELAY_MINUTES >= 15.")

    X = delayed_df[FEATURES_15]
    y = delayed_df["DELAY_MINUTES"].astype(np.float32)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    del delayed_df, X, y

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        n_estimators=1200,
        learning_rate=0.05,
        max_depth=7,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        tree_method="hist",
        enable_categorical=True,
        max_bin=256,
        max_cat_to_onehot=4,
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
    )

    print("Training XGBRegressor ...")
    t_train = time.time()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    print(f"Training completed in {time.time() - t_train:.1f}s (best_iteration={model.best_iteration}).")

    val_preds = np.maximum(model.predict(X_val), 15.0)
    mae = mean_absolute_error(y_val, val_preds)
    rmse = root_mean_squared_error(y_val, val_preds)
    print(f"Validation MAE: {mae:.2f} mins | RMSE: {rmse:.2f} mins")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_PATH, compress=3)
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {OUTPUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
