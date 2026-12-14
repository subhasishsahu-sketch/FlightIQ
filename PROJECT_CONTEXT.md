# FlightIQ — Complete Project Context for AI Assistants

> **Purpose:** This document is a single-file technical reference covering the entire **FlightIQ (Flight Delay & Cancellation Prediction System)** workspace (`C:\Users\subha\Downloads\MLw`). Provide this file to any AI assistant to give it complete, accurate context on the architecture, directory layout, datasets, ML models, FastAPI backend, React frontend, API contracts, startup workflow, and known quirks.

---

## 1. High-Level Overview

**FlightIQ** is a full-stack machine learning web application that predicts U.S. domestic commercial flight delays, delay duration windows, and cancellation risk, and provides historical U.S. DOT flight and route analytics.

- **Dataset:** 5,318,555 cleaned U.S. domestic flight records (`flights_cleaned.parquet`), covering 14 airlines, 322 origin airports, and 4,662 routes.
- **Active ML Stack (Production):** 3 XGBoost-based models stored in `Models/` and served via a FastAPI backend (`app.py`) on `http://127.0.0.1:8000`.
- **Precomputed Artifacts:** `prepare_artifacts.py` aggregates `flights_cleaned.parquet` into `app_artifacts.pkl` (~5.01 MB) for fast O(1) feature hydration, counterfactuals, DOT cause lookups, and dashboard analytics.
- **Frontend:** React 19 + Vite 8 SPA (`Flight Frontend/Flight Frontend/flight-prediction-system/`) served on `http://localhost:5173`, using `recharts` for visualizations and `lucide-react` for icons.
- **Legacy / Handoff Package:** `ML_Backend_Handoff/` contains an earlier standalone LightGBM inference module (`inference.py`) and evaluation CSVs. It is **not** wired into `app.py`.

---

## 2. Repository & Directory Structure

```text
C:\Users\subha\Downloads\MLw\
├── app.py                                  # Active FastAPI backend (XGBoost v2.0.0)
├── prepare_artifacts.py                    # Builds app_artifacts.pkl from flights_cleaned.parquet
├── train_delay_regressor.py                # Training script for Models/xgb_delay_regressor.joblib
├── requirements.txt                        # Root Python dependencies for FastAPI + XGBoost backend
├── start.bat                               # Windows one-click launcher (artifacts check + FastAPI + Vite)
├── flights_cleaned.parquet                 # 5,318,555-row U.S. DOT flight dataset (~62.6 MB)
├── app_artifacts.pkl                       # Precomputed lookup tables & analytics (~5.01 MB)
│
├── Models/
│   ├── xgb_cancellation_model.joblib       # ACTIVE: XGBClassifier (11 features, ~48.6 MB)
│   ├── xgb_delay_classifier.joblib         # ACTIVE: CalibratedClassifierCV wrapping XGB (15 features, ~710 MB)
│   ├── xgb_delay_regressor.joblib          # ACTIVE: XGBRegressor (15 features, ~23.5 MB)
│   ├── arrival_delay_model.joblib          # LEGACY/UNUSED by app.py (LightGBM regressor from handoff)
│   └── flight_risk_30min_model_v2.joblib   # LEGACY/UNUSED by app.py (LightGBM classifier from handoff)
│
├── ML_Backend_Handoff/                     # Earlier standalone LightGBM handoff package (NOT used by app.py)
│   ├── README.md
│   ├── inference.py                        # Standalone FlightPredictor & predict_flight()
│   ├── requirements.txt                    # LightGBM/pandas/sklearn pins for Python 3.13
│   ├── ML_Backend_Handoff.zip
│   ├── evaluation/
│   │   ├── arrival_delay_results.csv
│   │   ├── departure_delay_l1_route_results.csv
│   │   └── flight_risk_30min_results_v2.csv
│   └── saved_models/
│       ├── arrival_delay_model.joblib
│       ├── departure_delay_l1_route_model.joblib
│       ├── flight_risk_30min_model_v2.joblib
│       └── test.py
│
└── Flight Frontend/
    └── Flight Frontend/                    # Note the nested folder structure
        ├── package.json                    # Extra dependency manifest at parent level (unused by Vite app)
        └── flight-prediction-system/       # ACTIVE Vite + React frontend root
            ├── index.html
            ├── package.json
            ├── vite.config.js
            ├── .oxlintrc.json
            ├── public/
            └── src/
                ├── main.jsx
                ├── index.css
                ├── App.jsx                 # Shell, sidebar, topbar, Dashboard view, Settings modal
                ├── App.css
                ├── api/
                │   └── flightApi.js        # Fetch wrapper + date/time helpers
                ├── hooks/
                │   └── useFlightPredictionForm.js  # Shared form state, options hydration, validation, submit
                ├── data/
                │   └── flightOptionsFallback.json  # Offline airlines/routes/distances fallback
                ├── components/
                │   ├── PredictionResults.jsx       # Shared inference output + counterfactuals + DOT causes
                │   ├── PredictionResults.css
                │   ├── SearchableAirportSelect.jsx # Accessible ARIA combobox for 3-letter IATA codes
                │   └── SearchableAirportSelect.css
                └── pages/
                    ├── FlightDataInput.jsx         # Quick form -> PredictionResults (mode="delay")
                    ├── FlightDataInput.css
                    ├── DelayPrediction.jsx         # Dedicated delay prediction center (mode="delay")
                    ├── DelayPrediction.css
                    ├── CancellationPrediction.jsx  # Dedicated cancellation prediction center (mode="cancellation")
                    ├── CancellationPrediction.css
                    ├── HistoricalAnalytics.jsx     # Monthly, status, airline, weekday charts & insights
                    ├── HistoricalAnalytics.css
                    ├── RouteAnalytics.jsx          # Top volume / most delayed routes + "Analyze" handoff
                    └── RouteAnalytics.css
```

---

## 3. Dataset & Precomputed Artifacts

### 3.1 Source Dataset (`flights_cleaned.parquet`)
- **Rows:** `5,318,555`
- **Columns (24):**
  - Schedule & Route: `MONTH`, `DAY`, `DAY_OF_WEEK`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `SCHEDULED_DEPARTURE`, `SCHEDULED_TIME`, `DISTANCE`, `DEP_HOUR`, `ROUTE`, `AIRPORT_HOURLY_FLIGHTS`
  - Outcomes & Targets: `IS_DELAYED`, `IS_CANCELLED`, `FLIGHT_STATUS`, `DELAY_MINUTES`, `DEPARTURE_DELAY_MINUTES`, `CANCELLATION_REASON`, `PRIMARY_DELAY_REASON`
  - DOT Delay Cause Breakdown (minutes): `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`
- **Note:** `YEAR` is not a column in `flights_cleaned.parquet`. `DAY_OF_WEEK` uses ISO weekday (`1` = Mon .. `7` = Sun). `ROUTE` is formatted as `"{ORIGIN}_{DESTINATION}"` (e.g., `"LAX_JFK"`).

### 3.2 Supported Airlines (14 IATA Codes)
| Code | Airline | Code | Airline |
|---|---|---|---|
| `AA` | American Airlines | `MQ` | Envoy Air |
| `AS` | Alaska Airlines | `NK` | Spirit Airlines |
| `B6` | JetBlue Airways | `OO` | SkyWest Airlines |
| `DL` | Delta Air Lines | `UA` | United Airlines |
| `EV` | ExpressJet Airlines | `US` | US Airways |
| `F9` | Frontier Airlines | `VX` | Virgin America |
| `HA` | Hawaiian Airlines | `WN` | Southwest Airlines |

### 3.3 Artifact Builder (`prepare_artifacts.py`)
Reads `flights_cleaned.parquet` and writes `app_artifacts.pkl` containing:
- `cat_dtypes`: Exact pandas `CategoricalDtype` objects for `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `ROUTE` (preserving training category order for XGBoost `enable_categorical=True`).
- `airlines`: Sorted list of 14 carrier codes.
- `valid_routes`: `dict[origin_iata, sorted list[dest_iata]]` covering 322 origin airports and 4,662 routes.
- `route_stats`: `dict[(origin, dest), (median_distance, median_scheduled_time, historical_flight_count)]`.
- Derived congestion lookup maps:
  - `orig_hr_map`: `(origin, month, dep_hour) -> median AIRPORT_HOURLY_FLIGHTS`
  - `dest_hr_map`: `(dest, month, arr_hour) -> median DEST_HOURLY_FLIGHTS` (computed from `ARR_HOUR = ((dep_mins + sched_mins) // 60) % 24`)
  - `orig_day_map`: `(origin, month, day_of_week) -> median ORIGIN_DAILY_FLIGHTS`
  - `fallback_medians`: Per-airport medians (`orig_airport_hr`, `dest_airport_hr`, `orig_airport_day`) and global medians (`orig_hr`, `dest_hr`, `orig_day`).
- Cascading DOT delay causes (mean minutes across `IS_DELAYED == 1`, sorted descending):
  - `hub_causes`: `(origin, month, dep_hour) -> cause_dict`
  - `hub_causes_month`: `(origin, month) -> cause_dict`
  - `hub_causes_origin` / `airport_causes`: `origin -> cause_dict`
- `analytics`: Precomputed payload served directly by `GET /analytics`:
  - `summary`: `total_flights` (`5,318,555`), `delayed_flights` (`1,090,785`, `20.5%`), `cancelled_flights` (`87,425`, `1.6%`), `on_time_flights` (`4,140,345`, `77.8%`), `avg_delay_minutes` (`4.6`), `avg_delayed_minutes` (`57.7`), `total_routes` (`4,662`), `total_airlines` (`14`), `total_origins` (`322`).
  - `status_distribution`: List of `{ name, value }` for On Time, Delayed, Cancelled.
  - `monthly_data`: 12 months (`month`, `month_num`, `delay`, `flights`, `delay_rate_pct`, `cancel_rate_pct`).
  - `airline_data`: 14 airlines sorted by flight volume descending (`code`, `airline`, `delay`, `flights`, `delay_rate_pct`, `cancel_rate_pct`, `on_time_pct`).
  - `weekday_data`: 7 days Mon–Sun (`day`, `day_of_week`, `delay`, `flights`, `delay_rate_pct`).
  - `routes_summary`: `total_routes`, `most_active_route`, `most_active_flights`, `avg_route_delay`, `best_route_performance` (among routes with `>= 500` flights), `best_route_code`.
  - `top_routes`: Top 60 routes by volume.
  - `top_delayed_routes`: Top 30 routes by `avg_delay` (filtered to `>= 500` flights).
  - `recent_operations`: Top 12 `(AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT)` corridors by flight count, tagged `"Elevated Cancel"` (`cancel_rate >= 3.0%`), `"Delayed"` (`delay_rate >= 24.0%`), or `"On Time"`.
- Thresholds: `delay_threshold = 0.240`, `cancel_threshold = 0.841` (raw weighted score threshold).

---

## 4. Machine Learning Models (`Models/` & Training)

### 4.1 Active Models Loaded by `app.py`
`app.py` searches the project root and `Models/` for `<stem>.joblib` or `<stem>.json` matching `MODEL_SPECS`:

| Key in `app.py` | File | Loaded Class | Features | Notes |
|---|---|---|---|---|
| `cancellation` | `Models/xgb_cancellation_model.joblib` | `XGBClassifier` | **11** (`CANONICAL_FEATURES_11`) | Trained with `scale_pos_weight = 59.837113536832476`. Outputs are Bayes prior-adjusted in `app.py`. |
| `delay_classifier` | `Models/xgb_delay_classifier.joblib` | `CalibratedClassifierCV` | **15** (`CANONICAL_FEATURES_15`) | Isotonic-calibrated `XGBClassifier` (pickled under `scikit-learn 1.6.1`; emits `InconsistentVersionWarning` on `1.9.1`). |
| `delay_regressor` | `Models/xgb_delay_regressor.joblib` | `XGBRegressor` | **15** (`CANONICAL_FEATURES_15`) | Predicts delay duration in minutes; output floored at `15.0` mins. |

### 4.2 Feature Sets
- **`CANONICAL_FEATURES_11` (Cancellation model):**
  `MONTH`, `DAY`, `DAY_OF_WEEK`, `DEP_HOUR`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `ROUTE`, `DISTANCE`, `SCHEDULED_TIME`, `AIRPORT_HOURLY_FLIGHTS`
- **`CANONICAL_FEATURES_15` (Delay classifier & regressor):**
  All 11 above **plus** `ARR_HOUR`, `SCHED_SPEED` (`DISTANCE / max(SCHEDULED_TIME, 1.0)`), `DEST_HOURLY_FLIGHTS`, `ORIGIN_DAILY_FLIGHTS`

### 4.3 Regressor Training Script (`train_delay_regressor.py`)
- Filters `flights_cleaned.parquet` to `(IS_DELAYED == 1) & DELAY_MINUTES.notna() & (DELAY_MINUTES >= 15.0)`.
- Derives `ARR_HOUR`, `DEST_HOURLY_FLIGHTS`, `ORIGIN_DAILY_FLIGHTS`, and `SCHED_SPEED` identically to `prepare_artifacts.py` and `app.py`.
- 85/15 random train/val split (`random_state=42`).
- Trains `xgb.XGBRegressor` (`objective="reg:squarederror"`, `eval_metric="mae"`, `n_estimators=1200`, `learning_rate=0.05`, `max_depth=7`, `min_child_weight=20`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `tree_method="hist"`, `enable_categorical=True`, `max_bin=256`, `max_cat_to_onehot=4`, `early_stopping_rounds=40`).
- Saves compressed (`compress=3`) to `Models/xgb_delay_regressor.joblib`.

### 4.4 Inference Logic & Formulas in `app.py`
Given `{ origin, destination, airline, flight_date (YYYY-MM-DD), dep_hour (0..23) }`:
1. **Hydration:**
   - Parses `month`, `day`, `day_of_week` (`isoweekday()`).
   - Looks up `(median_dist, median_sched_time, sample_count)` from `route_stats[(origin, destination)]`.
   - Computes `arr_hour`, `sched_speed`, and congestion `(orig_hr, dest_hr, orig_day)` via `_lookup_congestion()`.
2. **Batched Counterfactual Inference:**
   - Builds `batch_rows = [base_row] + 5 counterfactual rows` where a single factor is reset to a benign baseline:
     1. `DEP_HOUR` -> `8` (and updated `ARR_HOUR`) — *"Departure Time Window"*
     2. `AIRPORT_HOURLY_FLIGHTS` -> `15` — *"Origin Hourly Congestion"*
     3. `DEST_HOURLY_FLIGHTS` -> `15` — *"Destination Arrival Congestion"*
     4. `ORIGIN_DAILY_FLIGHTS` -> `220` — *"Origin Daily Traffic Volume"*
     5. `MONTH` -> `4` (April) — *"Seasonal Travel Month"*
   - Runs `delay_classifier.predict_proba(X)` and `delay_regressor.predict(X)` once over all 6 rows.
   - Keeps counterfactual drivers where `risk_delta_pct >= 1.5` OR `mins_delta >= 2.0`, sorted descending, returning the top 3 (`counterfactual_drivers`).
3. **Bayes Prior Adjustment (Cancellation):**
   - Weighted classifier raw score $p$ is converted back to prior-adjusted probability using `scale_pos_weight` ($w \approx 59.8371$):
     $$p_{\text{adj}} = \frac{p}{p + (1 - p) \cdot w}$$
   - Raw `cancel_threshold` (`0.841`) becomes `cancel_threshold_adj` (`~0.0813`, i.e., `8.1%`).
4. **Derived Outputs:**
   - `estimated_delay_minutes`: `max(reg_pred, 15.0)`
   - `expected_delay_window`: `[max(15, round(est) - 15)]–[round(est) + 15] mins`
   - `delay_severity_tier`: `< 30` `"Minor"`, `< 60` `"Moderate"`, `>= 60` `"Severe"`
   - `flight_risk_score` (0–100):
     `100 * (0.60 * delay_prob + 0.30 * min(cancel_prob_adj / cancel_threshold_adj, 1.0) + 0.10 * min(est_mins / 90.0, 1.0))`
   - `risk_tier`: `< 35` `"Low"`, `< 65` `"Moderate"`, `>= 65` `"High"`
   - `prediction_confidence_pct` (0–100):
     `100 * (0.60 * (|delay_prob - delay_threshold| / (1 - delay_threshold)) + 0.40 * min(sample_count / 200.0, 1.0))`
   - `historical_dot_causes` + `cause_scope`: Cascading lookup `(origin, month, dep_hour)` -> `(origin, month)` -> `origin`.

---

## 5. FastAPI Backend API (`app.py`)

Runs on `http://127.0.0.1:8000` (CORS enabled for `localhost` and `127.0.0.1` on ports `5173`, `4173`, `3000`).

| Endpoint | Method | Purpose / Response Summary |
|---|---|---|
| `/` | `GET` | Service name, `status` (`"ok"` or `"degraded"`), endpoint list, `missing_models`. |
| `/health` | `GET` | Loaded model metadata (`filename`, `path`, `format`, `type`, `n_features`), `missing_models`, `total_routes_indexed`, `total_origins`, `total_airlines`, `delay_threshold`, `cancel_threshold` (prior-adjusted), `cancel_threshold_raw`, `analytics_ready`. |
| `/options` | `GET` | `{ airlines: [{code, name}], valid_routes: {ORIG: [DEST...]}, route_distances: {"ORIG_DEST": int_miles} }`. |
| `/analytics` | `GET` | Precomputed `artifacts["analytics"]` object (503 if missing). |
| `/predict` | `POST` | Request: `{ origin, destination, airline, flight_date, dep_hour }`. Returns full prediction JSON (`flight`, delay/cancellation probs & thresholds, window, severity, `flight_risk_score`, `risk_tier`, `prediction_confidence_pct`, `historical_sample_size`, `counterfactual_drivers`, `historical_dot_causes`, `cause_scope`, `hydrated_features`). |
| `/docs` | `GET` | FastAPI Swagger UI. |

---

## 6. Frontend Architecture (`Flight Frontend/Flight Frontend/flight-prediction-system/`)

### 6.1 Tech Stack & Scripts
- **Framework:** React `^19.3.1`, Vite `^8.4.0` (`@vitejs/plugin-react`), `lucide-react`, `recharts` (`react-router-dom` is installed in `package.json`, though navigation is handled via React state in `App.jsx`).
- **Linter:** `oxlint` (`npm run lint`) configured in `.oxlintrc.json` with `react/rules-of-hooks` and `react/only-export-components`.
- **API Client (`src/api/flightApi.js`):** Uses `import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'`. Exposes `fetchHealth()`, `fetchOptions()`, `fetchAnalytics()`, `predictFlight(payload)`, `parseDepHour()`, and `getDayOfWeekLabel()`.

### 6.2 Navigation & Pages (`src/App.jsx`)
`App.jsx` manages `activePage` state across 6 sidebar sections plus a Diagnostics modal (`Settings`):
1. **`Dashboard`** (rendered inline in `App.jsx`):
   - 4 KPI cards (`Total Flights`, `Delayed Flights`, `Cancelled Flights`, `On-Time Performance`).
   - Monthly `AreaChart` (`Historical Delay Analysis`) + CSS `conic-gradient` donut (`Flight Performance`).
   - `Top Carrier Routes Overview` table (searchable via topbar `searchQuery`, with `"Analyze"` button that sets `prefillRoute` and navigates to `Delay Prediction`).
   - System status badge in sidebar + notification popover + Settings/Diagnostics modal (`/health` inspection + manual refresh).
2. **`Flight Data Input`** (`src/pages/FlightDataInput.jsx`):
   - Full prediction form using `useFlightPredictionForm(prefillRoute)` + `PredictionResults` (`mode="delay"`).
3. **`Historical Analytics`** (`src/pages/HistoricalAnalytics.jsx`):
   - Receives `analytics`, `loading`, `error` props from `App.jsx`. Renders 4 KPI cards, monthly area chart, status donut (`PieChart`), airline bar chart (14 carriers), weekday bar chart, and auto-computed textual insights (`peakMonth`, `peakWeekday`, `bestAirline`, `worstAirline`).
4. **`Delay Prediction`** (`src/pages/DelayPrediction.jsx`):
   - Uses `key={prefillRoute?._ts || 'delay'}` so clicking `"Analyze"` on a route re-initializes the form cleanly. Renders `PredictionResults` (`mode="delay"`).
5. **`Cancellation Prediction`** (`src/pages/CancellationPrediction.jsx`):
   - Red-accented prediction view focusing on prior-adjusted cancellation risk vs. ~8.1% alert threshold. Renders `PredictionResults` (`mode="cancellation"`).
6. **`Route Analytics`** (`src/pages/RouteAnalytics.jsx`):
   - Toggles between `Top Volume` (`top_routes`, 60 routes) and `Highest Delay` (`top_delayed_routes`, 30 routes >= 500 flights), with airport filter search, bar chart of top 8 filtered routes, 25-row table, and `"Analyze"` action calling `onAnalyzeRoute`.

### 6.3 Shared Hook & Components
- **`useFlightPredictionForm(prefillRoute)` (`src/hooks/useFlightPredictionForm.js`):**
  - Seeds `airlines`, `validRoutes`, `routeDistances` immediately from `src/data/flightOptionsFallback.json`, then refreshes from `GET /options`.
  - Auto-populates `distance` when both `origin` and `destination` are selected, and `dayOfWeek` when `flightDate` changes.
  - Validates inputs client-side before calling `POST /predict`.
- **`SearchableAirportSelect` (`src/components/SearchableAirportSelect.jsx`):**
  - Keyboard-accessible ARIA combobox (`ArrowUp`, `ArrowDown`, `Enter`, `Escape`) filtering 3-letter uppercase IATA codes (prefix matches first, then substring matches).
- **`PredictionResults` (`src/components/PredictionResults.jsx`):**
  - Displays route summary strip, risk tier badge, 4 KPI cards (swapping primary emphasis based on `mode="delay"` vs `mode="cancellation"`), secondary cross-metric bar, counterfactual risk driver chips (`+X% risk`, `+Ym delay`), and horizontal progress bars for Historical DOT Delay Causes (`LATE_AIRCRAFT_DELAY`, `AIR_SYSTEM_DELAY`, `AIRLINE_DELAY`, `WEATHER_DELAY`, `SECURITY_DELAY`).

---

## 7. Legacy Package (`ML_Backend_Handoff/`)

Contained in `ML_Backend_Handoff/` (with duplicate copies of 2 `.joblib` files in `Models/`). **Not used by `app.py` or the React frontend.**
- **Models:** LightGBM regressors (`departure_delay_l1_route_model.joblib`, `arrival_delay_model.joblib`) and LightGBM classifier (`flight_risk_30min_model_v2.joblib`, threshold `0.1564410869` for 30-min disruption/cancel/divert).
- **Evaluation CSVs:**
  - `departure_delay_l1_route_results.csv`: MAE `14.61`, RMSE `36.39`, R2 `-0.073`
  - `arrival_delay_results.csv`: MAE `19.52`, RMSE `38.46`, R2 `-0.031`
  - `flight_risk_30min_results_v2.csv`: Accuracy `58.63%`, Precision `19.51%`, Recall `59.63%`, F1 `29.40%`, ROC-AUC `62.14%`, Avg Precision `20.11%`
- **Dependencies:** Requires `lightgbm==4.7.0` (not installed in the active backend environment).

---

## 8. Running & Building the Project

### Option A: One-Click Windows Launcher
Double-click or run `start.bat` from `C:\Users\subha\Downloads\MLw\`:
1. Resolves Python (`C:\Users\subha\AppData\Local\Python\bin\python3.12.exe`, or `python` on `PATH`).
2. Generates `app_artifacts.pkl` via `prepare_artifacts.py` if missing.
3. Launches FastAPI in a separate window: `uvicorn app:app --host 127.0.0.1 --port 8000`.
4. Installs `node_modules` if missing and runs `npm run dev -- --open` inside `Flight Frontend\Flight Frontend\flight-prediction-system`.

### Option B: Manual Commands
```powershell
# 1. Backend (from C:\Users\subha\Downloads\MLw)
pip install -r requirements.txt
python prepare_artifacts.py          # Only needed if app_artifacts.pkl is missing or parquet changed
python -m uvicorn app:app --host 127.0.0.1 --port 8000

# 2. Frontend (from C:\Users\subha\Downloads\MLw\Flight Frontend\Flight Frontend\flight-prediction-system)
npm install
npm run dev                        # Dev server at http://localhost:5173
npm run lint                       # Oxlint check
npm run build                      # Production bundle into dist/
```

---

## 9. Important Notes & Gotchas for AI Contributors

1. **Nested Frontend Directory:** Always edit and run npm commands in `Flight Frontend/Flight Frontend/flight-prediction-system/`, **not** `Flight Frontend/Flight Frontend/`.
2. **Large Model Startup Cost:** `Models/xgb_delay_classifier.joblib` is ~710 MB (`CalibratedClassifierCV`); loading all 3 XGBoost models at FastAPI startup takes ~10–15 seconds.
3. **Sklearn Pickle Version:** `xgb_delay_classifier.joblib` was pickled with `scikit-learn 1.6.1`. Newer `scikit-learn` (e.g., `1.9.1`) emits `InconsistentVersionWarning` on startup; avoid breaking compatibility if modifying calibration wrappers.
4. **Feature Parity Across Scripts:** `train_delay_regressor.py`, `prepare_artifacts.py`, and `app.py` must compute `ARR_HOUR`, `DEST_HOURLY_FLIGHTS`, `ORIGIN_DAILY_FLIGHTS`, `SCHED_SPEED`, and categorical `dtypes` identically. Any new feature added to `app.py` must match the exact `feature_names` saved inside the `.joblib` models.
5. **Prefill Key Behavior:** In `App.jsx`, `DelayPrediction` receives `key={prefillRoute?._ts || 'delay'}`, whereas `FlightDataInput` and `CancellationPrediction` do not receive a dynamic `key` prop—so switching routes after mounting `CancellationPrediction` or `FlightDataInput` won't reset `useState` unless a `key` or `useEffect` sync is added.
6. **No Automated Tests Yet:** There are currently no `pytest` unit tests for `app.py` or Vitest/React Testing Library tests for the frontend; verify changes via `npm run lint`, `npm run build`, and live `/health`, `/options`, `/analytics`, `/predict` calls.
