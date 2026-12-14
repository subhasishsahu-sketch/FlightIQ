# FlightIQ — Project Architecture, Math & Q&A Master Guide

> **Audit Scope & Verification Note:** Every file path, symbol name, constant, threshold, feature list, endpoint schema, and worked example in this guide was verified directly against the live workspace at `C:\Users\subha\Downloads\MLw` on 2026-12-08. Where earlier project assumptions differed from the actual running codebase (for example, `reg:squarederror` vs. Pseudo-Huber loss, validation $R^2 = 0.04938$, October missing from `flights_cleaned.parquet`, or Dashboard living inside `App.jsx` rather than `src/pages/Dashboard.jsx`), the exact verified code behavior is documented alongside the discrepancy.

---

## Section 1: Exact End-to-End Architecture & Workflows

### 1.1 Offline Pipeline (Data → Models → Artifacts)

1. **Cleaned Historical Dataset (`flights_cleaned.parquet`, 65.6 MB on disk):**
   - Contains **5,318,555** U.S. commercial flight rows across **24** columns:
     `MONTH`, `DAY`, `DAY_OF_WEEK`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `SCHEDULED_DEPARTURE`, `SCHEDULED_TIME`, `DISTANCE`, `CANCELLATION_REASON`, `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`, `DEP_HOUR`, `ROUTE`, `AIRPORT_HOURLY_FLIGHTS`, `IS_DELAYED`, `IS_CANCELLED`, `FLIGHT_STATUS`, `DELAY_MINUTES`, `DEPARTURE_DELAY_MINUTES`, `PRIMARY_DELAY_REASON`.
   - **Coverage:** **14** airlines (`AA`, `AS`, `B6`, `DL`, `EV`, `F9`, `HA`, `MQ`, `NK`, `OO`, `UA`, `US`, `VX`, `WN`), **322** origin airports, **4,662** directed `ORIGIN_AIRPORT_DESTINATION_AIRPORT` routes, and **11** months (`[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]` — Month 10 / October is absent from the parquet).
   - **Aggregate Targets:** `1,090,785` delayed flights (`20.5%`, `IS_DELAYED == 1`), `87,425` cancelled flights (`1.6%`, `IS_CANCELLED == 1`), `4,140,345` on-time flights (`77.8%`), overall mean arrival delay `4.6 mins`, and delayed-flight mean arrival delay `57.7 mins` (`1,003,360` flights with `IS_DELAYED == 1` and `DELAY_MINUTES >= 15.0`).

2. **Model Training & Serialized Artifacts (`Models/`):**
   - **`Models/xgb_cancellation_model.joblib` (51.0 MB):** `xgboost.sklearn.XGBClassifier` (`11` pre-flight features, `tree_method="hist"`, `enable_categorical=True`, `objective="binary:logistic"`, `eval_metric="aucpr"`, `n_estimators=1500`, `best_iteration=978`, `learning_rate=0.03`, `max_depth=5`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight=59.837113536832476`, `early_stopping_rounds=50`, `device="cpu"`).
   - **`Models/xgb_delay_classifier.joblib` (744.1 MB):** `sklearn.calibration.CalibratedClassifierCV(method="isotonic")` wrapping `FrozenEstimator(XGBClassifier)` (`15` pre-flight features, `objective="binary:logistic"`, `eval_metric="aucpr"`, `n_estimators=2500`, `best_iteration=2351`, `learning_rate=0.04`, `max_depth=9`, `min_child_weight=25`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `tree_method="hist"`, `enable_categorical=True`, `early_stopping_rounds=60`).
   - **`Models/xgb_delay_regressor.joblib` (23.5 MB, trained by `train_delay_regressor.py`):** `xgboost.sklearn.XGBRegressor` trained on the `1,003,360` delayed flights (`IS_DELAYED == 1` & `DELAY_MINUTES >= 15.0`) using an 85/15 `train_test_split(..., test_size=0.15, random_state=42)` (`150,504` validation rows). Uses `15` pre-flight features, `objective="reg:squarederror"`, `eval_metric="mae"`, `n_estimators=1200`, `best_iteration=632`, `learning_rate=0.05`, `max_depth=7`, `min_child_weight=20`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `tree_method="hist"`, `enable_categorical=True`, `max_bin=256`, `max_cat_to_onehot=4`, `early_stopping_rounds=40`. Validation metrics (with `15.0`-minute floor): **MAE = 36.69 mins**, **RMSE = 52.60 mins**, **$R^2 = 0.04938$**.
   - *(Legacy / Alternative Handoff Models present in workspace, not loaded by `app.py`):* `Models/arrival_delay_model.joblib`, `Models/flight_risk_30min_model_v2.joblib`, and `ML_Backend_Handoff/saved_models/departure_delay_l1_route_model.joblib` (LightGBM bundles from an earlier handoff using `inference.py`).

3. **Artifact Pre-Computation (`prepare_artifacts.py` → `app_artifacts.pkl`, 5.09 MB):**
   - Reads `flights_cleaned.parquet`, derives `ARR_HOUR`, `DEST_HOURLY_FLIGHTS`, and `ORIGIN_DAILY_FLIGHTS`, computes O(1) lookup dictionaries, sanitizes all NumPy scalars and `NaN`/`Inf` floats via `_to_native_json_safe()`, and serializes `app_artifacts.pkl` with the **17** top-level keys below:

| Key in `app_artifacts.pkl` | Type / Size | Exact Purpose |
|---|---|---|
| `cat_dtypes` | `dict` (len `4`) | Exact `pandas.CategoricalDtype` category orderings from training data for `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `ROUTE` so XGBoost categorical integer codes align identically at inference. |
| `airlines` | `list[str]` (len `14`) | Sorted list of valid 2-letter airline IATA codes. |
| `valid_routes` | `dict[str, list[str]]` (len `322`) | Maps each origin IATA airport to its sorted list of valid destination IATA codes. |
| `route_stats` | `dict[(str, str), tuple]` (len `4,662`) | Maps `(origin, dest)` → `(median_distance, median_scheduled_time, historical_flight_count)`. |
| `orig_hr_map` | `dict[(str, int, int), float]` (len `34,849`) | Maps `(ORIGIN_AIRPORT, MONTH, DEP_HOUR)` → median `AIRPORT_HOURLY_FLIGHTS`. |
| `dest_hr_map` | `dict[(str, int, int), float]` (len `38,272`) | Maps `(DESTINATION_AIRPORT, MONTH, ARR_HOUR)` → median `DEST_HOURLY_FLIGHTS`. |
| `orig_day_map` | `dict[(str, int, int), float]` (len `23,656`) | Maps `(ORIGIN_AIRPORT, MONTH, DAY_OF_WEEK)` → median `ORIGIN_DAILY_FLIGHTS`. |
| `hub_causes` | `dict[(str, int, int), dict]` (len `31,702`) | Mean DOT delay cause minutes on `IS_DELAYED == 1` flights keyed by `(origin, month, dep_hour)`. |
| `hub_causes_month` | `dict[(str, int), dict]` (len `3,400`) | Cascading fallback DOT cause minutes on `IS_DELAYED == 1` keyed by `(origin, month)`. |
| `hub_causes_origin` | `dict[str, dict]` (len `322`) | Second-tier cascading fallback DOT cause minutes on `IS_DELAYED == 1` keyed by `origin`. |
| `airport_causes` | `dict[str, dict]` (len `322`) | Alias pointing to `hub_causes_origin` for backward compatibility. |
| `fallback_medians` | `dict` (len `6`) | Global (`orig_hr=17.0`, `dest_hr=15.0`, `orig_day=289.0`) and per-airport (`orig_airport_hr`, `dest_airport_hr`, `orig_airport_day`, each len `322`) congestion fallback medians. |
| `analytics` | `dict` (len `9`) | Precomputed Dashboard, Historical, and Route summary (`summary`, `status_distribution`, `monthly_data`, `airline_data`, `weekday_data`, `routes_summary`, `top_routes` top 60, `top_delayed_routes` top 30, `recent_operations` top 12). |
| `national_baseline` | `dict` (len `16`) | National `"ALL"` baseline entry for Airline Intelligence Studio. |
| `airline_deep_dive` | `dict` (len `15`) | Keyed by `"ALL"` + all `14` airline codes; powers `GET /analytics/airline`. |
| `delay_threshold` | `float` (`0.24`) | F1-optimized delay classification threshold (`24.0%`). |
| `cancel_threshold` | `float` (`0.841`) | Raw weighted cancellation threshold (`84.1%` raw; `0.0812` / `8.1%` after Bayes adjustment). |

---

### 1.2 Online Request Lifecycle (React Frontend → FastAPI → Models → UI)

At startup, `app.py`'s `@asynccontextmanager async def lifespan(_)` loads `app_artifacts.pkl` into memory (`state["artifacts"]`) and loads all 3 models in `MODEL_SPECS` via `find_model_file()` + `load_xgb_model()` into `state["models"]`. All frontend API calls go through `src/api/flightApi.js` targeting `API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'`.

1. **Dashboard (rendered directly in `src/App.jsx` — note: there is no `src/pages/Dashboard.jsx`):**
   - On mount, `App.jsx` calls `fetchHealth()` (`GET /health`) and `fetchAnalytics()` (`GET /analytics`).
   - FastAPI returns `_to_json_safe(artifacts["analytics"])` and model health/thresholds in O(1) memory access.
   - `App.jsx` renders the 4 KPI cards (`Total Flights`, `Delayed Flights`, `Cancelled Flights`, `On-Time Performance`), the `AreaChart` (`monthly_data`), the dynamic CSS `conic-gradient` performance ring (`status_distribution`), and the `Top Carrier Routes Overview` table (`recent_operations`, filtered live by the topbar search input).
   - Clicking **Analyze** on a corridor calls `handleAnalyzeRoute({ origin, destination, airline })`, switching `activePage` to `'Delay Prediction'` with `prefillRoute`. Clicking **Settings** opens the System & Model Diagnostics modal backed by `/health`.

2. **Historical Analytics (`src/pages/HistoricalAnalytics.jsx` — Airline Intelligence Studio):**
   - On mount, calls `fetchAirlineAnalytics('ALL')` → `GET /analytics/airline?q=ALL`.
   - When the user types an airline name or IATA code (e.g., `Delta`, `DL`, `United`) or clicks a quick-select carrier pill, `loadAirline(query)` calls `GET /analytics/airline?q=<query>`.
   - `app.py` performs case-insensitive lookup against `"ALL"`, 2-letter codes, exact names, prefix matches, and substring matches in `airline_deep_dive` (returning `404` with `valid_airlines` if unmatched).
   - UI renders: (1) Dark-slate Hero Search & Carrier Selector Bar, (2) 4-column Carrier Scorecard & Benchmark Strip (`vs_national` deltas), (3) DOT Delay Root Causes horizontal bars + 24-hour (`00:00–23:00`) `BarChart`, and (4) Day-of-Week Reliability (`Mon–Sun`) + Monthly Seasonality strip + Carrier Route Leaderboard (`Most Delayed` / `Most Reliable` toggle with **Predict** buttons calling `onAnalyzeRoute`).

3. **Delay Prediction (`src/pages/DelayPrediction.jsx`):**
   - Uses `useFlightPredictionForm(prefillRoute)` (which loads `/options` on mount, backed by `src/data/flightOptionsFallback.json` for instant initial rendering, and filters destination airports dynamically via `SearchableAirportSelect.jsx` while auto-filling route `distance`).
   - On submit, sends `POST /predict` with `{ origin, destination, airline, flight_date, dep_hour }`.
   - `app.py` validates inputs with Pydantic `PredictRequest` + `date.fromisoformat`, hydrates 15 features from `route_stats` + congestion maps, builds a 6-row batch (row `0` = actual flight, rows `1..5` = counterfactual perturbations), runs batched CPU inference (`delay_classifier.predict_proba`, `delay_regressor.predict`, plus 1-row `cancellation.predict_proba`), applies Bayes odds adjustment to cancellation risk, computes risk score/tier, confidence, top 3 counterfactual drivers, and cascading DOT causes, and returns JSON.
   - `PredictionResults.jsx` (`mode="delay"`) renders Delay Probability, Expected Delay Window (or `"Expected Window (If Delayed)"` with neutral slate pill when `is_delayed_prediction === false`), Composite Risk Score, Prediction Confidence, Secondary Cancellation Bar, Counterfactual Risk Drivers, and Historical DOT Delay Causes.

4. **Cancellation Prediction (`src/pages/CancellationPrediction.jsx`):**
   - Shares `useFlightPredictionForm(prefillRoute)` and sends the exact same `POST /predict` payload.
   - Renders `PredictionResults.jsx` (`mode="cancellation"`), prioritizing the **Cancellation Risk** card (`highlight-red`, compared against prior-adjusted `~8.1%` threshold) and **Delay Probability** in the primary grid, while moving Expected Delay Window to the secondary bar.

5. **Route Analytics (`src/pages/RouteAnalytics.jsx`) & Flight Data Input (`src/pages/FlightDataInput.jsx`):**
   - `RouteAnalytics.jsx` receives the `/analytics` payload from `App.jsx` (`routes_summary`, `top_routes`, `top_delayed_routes`), supports toggling between **Top Volume** (`60` routes) and **Highest Delay** (`30` routes) plus airport code filtering, and provides **Analyze** buttons that call `onAnalyzeRoute({ origin, destination })` into `DelayPrediction.jsx`.
   - `FlightDataInput.jsx` exposes the full-width 2-section flight input form (`Basic Flight Details` + `Schedule Information`) wired to `useFlightPredictionForm(prefillRoute)` and renders `PredictionResults.jsx` (`mode="delay"`) inline below the form.

---

### 1.3 API Endpoint Contract Table (`app.py`)

| Route | Method | Query / Body Params | Data Source | Exact JSON Output Keys |
|---|---|---|---|---|
| `/` | `GET` | None | In-memory `state` | `service`, `status`, `endpoints`, `missing_models` |
| `/health` | `GET` | None | `state["models"]`, `state["artifacts"]` | `status`, `models` (`{key: {filename, path, format, type, n_features}}`), `missing_models`, `total_routes_indexed`, `total_origins`, `total_airlines`, `delay_threshold`, `cancel_threshold`, `cancel_threshold_raw`, `analytics_ready` |
| `/options` | `GET` | None | O(1) `app_artifacts.pkl` | `airlines` (`[{code, name}]`), `valid_routes`, `route_distances` |
| `/analytics` | `GET` | None | O(1) `app_artifacts.pkl` | `summary`, `status_distribution`, `monthly_data`, `airline_data`, `weekday_data`, `routes_summary`, `top_routes`, `top_delayed_routes`, `recent_operations` |
| `/analytics/historical` | `GET` | None | O(1) `app_artifacts.pkl` (calls `analytics()`) | Same 9 keys as `/analytics` |
| `/analytics/airline` | `GET` | Query `q: str = "ALL"` | O(1) `app_artifacts.pkl` (`airline_deep_dive`) | `airline_code`, `airline_name`, `rank_by_ontime`, `total_flights`, `on_time_rate_pct`, `delay_rate_pct`, `cancellation_rate_pct`, `avg_arrival_delay_mins`, `avg_delay_when_delayed_mins`, `vs_national`, `dot_causes`, `hourly_profile`, `weekday_profile`, `monthly_trend`, `worst_routes`, `best_routes`, `airlines_list` |
| `/predict` | `POST` | JSON `PredictRequest`: `origin` (3 chars), `destination` (3 chars), `airline` (2 chars), `flight_date` (`YYYY-MM-DD`), `dep_hour` (`0..23`) | O(1) feature hydration + live CPU inference (3 XGBoost models) | `flight`, `delay_probability`, `delay_probability_pct`, `is_delayed_prediction`, `delay_threshold`, `estimated_delay_minutes`, `expected_delay_window`, `delay_severity_tier`, `cancellation_probability`, `cancellation_risk_pct`, `raw_cancellation_score`, `high_cancellation_alert`, `cancel_threshold`, `cancel_threshold_raw`, `flight_risk_score`, `risk_tier`, `prediction_confidence_pct`, `historical_sample_size`, `counterfactual_drivers`, `historical_dot_causes`, `cause_scope`, `hydrated_features` |

---

## Section 2: Complete Mathematical Formula Sheet (Code-Verified)

### 2.1 Pre-Flight Feature Engineering & Hydration Formulas

**Model Feature Sets:**
- **Cancellation Classifier (`11` features, `CANONICAL_FEATURES_11`):**
  `MONTH`, `DAY`, `DAY_OF_WEEK`, `DEP_HOUR`, `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `ROUTE`, `DISTANCE`, `SCHEDULED_TIME`, `AIRPORT_HOURLY_FLIGHTS`.
- **Delay Classifier & Delay Regressor (`15` features, `CANONICAL_FEATURES_15`):**
  Adds `ARR_HOUR`, `SCHED_SPEED`, `DEST_HOURLY_FLIGHTS`, `ORIGIN_DAILY_FLIGHTS` to the 11 features above.

**Hydration Equations:**
1. **Calendar Parsing (`PredictRequest` + `date.fromisoformat`):**
   - `MONTH` $\in \{1,\dots,12\}$, `DAY` $\in \{1,\dots,31\}$, `DAY_OF_WEEK` $= \text{isoweekday()} \in \{1,\dots,7\}$ (`1` = Monday, `7` = Sunday).
   - `ROUTE` $= \text{origin} + \text{"\_"} + \text{destination}$.
   - `DISTANCE` $= \text{round}(\text{median\_dist})$, `SCHEDULED_TIME` $= \text{median\_sched\_time}$ from `route_stats[(origin, destination)]`.
2. **Scheduled Arrival Hour (`_compute_arr_hour`):**
   $$\text{ARR\_HOUR} = \left\lfloor \frac{\text{dep\_hour} \times 60 + \text{round}(\text{scheduled\_time\_mins})}{60} \right\rfloor \bmod 24$$
3. **Scheduled Cruise Speed (`sched_speed`):**
   $$\text{SCHED\_SPEED} = \frac{\text{median\_dist}}{\max(\text{median\_sched\_time}, 1.0)} \quad (\text{miles/minute})$$
4. **Cascading Congestion Lookups (`_lookup_congestion`):**
   - `AIRPORT_HOURLY_FLIGHTS`: `orig_hr_map[(origin, month, dep_hour)]` $\rightarrow$ `orig_airport_hr[origin]` $\rightarrow$ global `orig_hr = 17.0`
   - `DEST_HOURLY_FLIGHTS`: `dest_hr_map[(dest, month, arr_hour)]` $\rightarrow$ `dest_airport_hr[dest]` $\rightarrow$ global `dest_hr = 15.0`
   - `ORIGIN_DAILY_FLIGHTS`: `orig_day_map[(origin, month, day_of_week)]` $\rightarrow$ `orig_airport_day[origin]` $\rightarrow$ global `orig_day = 289.0`
   - Each lookup is rounded via `int(round(...))`.

**Worked Numerical Example (`ORD → EWR`, `UA`, `2026-07-18`, `18:00`):**
- `route_stats[("ORD", "EWR")]` gives `median_dist = 719`, `median_sched_time = 132.0`, `sample_count = 3864`.
- $\text{ARR\_HOUR} = \lfloor (18 \times 60 + 132)/60 \rfloor \bmod 24 = \lfloor 1212/60 \rfloor \bmod 24 = 20$ (`20:00`).
- $\text{SCHED\_SPEED} = 719 / \max(132.0, 1.0) = 5.44697 \rightarrow 5.45\text{ mi/min}$.
- Congestion maps return `orig_hr = 49`, `dest_hr = 23`, `orig_day = 795`.

---

### 2.2 Model 1 — Cancellation Classifier & Bayes Odds Adjustment

- **Training Class Weight (`scale_pos_weight`):**
  $$w = \frac{N_{\text{neg}}}{N_{\text{pos}}} \approx \frac{5{,}231{,}130}{87{,}425} \approx 59.837113536832476$$
  Because positive cancellations (`1.64%`) are upweighted by $w \approx 59.84$ during gradient boosting, raw `predict_proba` outputs $p_{\text{raw}}$ are shifted upward around ~0.40–0.55 on normal flights instead of ~1.6%.
- **Bayes Odds Prior-Adjustment (`_bayes_adjust_prob` in `app.py`):**
  Converting weighted odds $\frac{p_{\text{raw}}}{1 - p_{\text{raw}}}$ back to the true population prior divides the odds by $w$:
  $$p_{\text{adj}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + (1 - p_{\text{raw}}) \cdot w}$$
  where `w = _get_cancel_pos_weight(model)` (reads `59.837113536832476` from the loaded `XGBClassifier`, fallback `DEFAULT_CANCEL_POS_WEIGHT = 59.837113536832476`).
- **Thresholds & Alert Rule:**
  - `cancel_raw_threshold = 0.841` (from `app_artifacts.pkl["cancel_threshold"]`)
  - `cancel_threshold_adj`:
    $$\tau_{\text{cancel,adj}} = \frac{0.841}{0.841 + (1 - 0.841) \times 59.8371} = \frac{0.841}{10.3551} \approx 0.0812 \quad (8.12\%)$$
  - `high_cancellation_alert = (cancel_prob_adj >= cancel_threshold_adj)` (strictly equivalent to $p_{\text{raw}} \ge 0.841$ because the transform is monotonic).

**Worked Numerical Example (`ORD → EWR`, `UA`, `2026-07-18`, `18:00`):**
- Raw model output `cancel_raw_score` $= 0.5616$.
- $p_{\text{adj}} = \frac{0.5616}{0.5616 + (1 - 0.5616) \times 59.8371} = \frac{0.5616}{0.5616 + 26.2326} = 0.02096 \rightarrow 0.0210$ (`cancellation_risk_pct = 2.1%`).
- Since `0.021 < 0.0812`, `high_cancellation_alert = false`.

---

### 2.3 Model 2 — Flight Delay Classifier (Isotonic Calibration)

- **Model Architecture:** `CalibratedClassifierCV(estimator=FrozenEstimator(XGBClassifier(...)), method="isotonic")` outputs a calibrated probability `delay_prob` $\in [0, 1]$ by fitting a piecewise-constant, non-decreasing step function $m(\cdot)$ minimizing squared calibration error:
  $$\hat{p}_{\text{cal}} = \arg\min_{m \text{ non-decreasing}} \sum_{i=1}^{N_{\text{cal}}} \bigl(y_i - m(s_i)\bigr)^2$$
- **Decision Rule:**
  $$\text{is\_delayed\_prediction} = (\text{delay\_prob} \ge \tau_{\text{delay}}), \quad \tau_{\text{delay}} = 0.240 \ (24.0\%)$$
  (`artifacts["delay_threshold"] = 0.240`).

**Worked Numerical Example (`ORD → EWR` vs. `HNL → OGG`):**
- `ORD → EWR` (`UA`, July, 18:00): `delay_prob = 0.7362` (`73.6%`) $\ge 0.240 \implies$ `is_delayed_prediction = true`.
- `HNL → OGG` (`HA`, April, 08:00): `delay_prob = 0.0298` (`3.0%`) $< 0.240 \implies$ `is_delayed_prediction = false` (UI shows `Likely On-Time (< 24.0%)`).

---

### 2.4 Model 3 — Two-Stage Delay Duration Regressor

- **Two-Stage Conditioning:** Trained exclusively on delayed flights (`IS_DELAYED == 1` and `DELAY_MINUTES >= 15.0`, `1,003,360` rows) in `train_delay_regressor.py` using **`objective="reg:squarederror"`** and **`eval_metric="mae"`**:
  $$\mathcal{L}_{\text{SE}}(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$$
  *(Code-Verification Discrepancy: `train_delay_regressor.py` and `Models/xgb_delay_regressor.joblib` use `reg:squarederror` with `eval_metric="mae"` rather than `reg:pseudohubererror` with `huber_slope=30.0`, achieving validation MAE `36.69 mins`, RMSE `52.60 mins`, and $R^2 = 0.04938$.)*
- **15-Minute Floor & `±15 min` Delay Window (`app.py` lines 617–627):**
  $$\text{est\_mins} = \max\bigl(\hat{y}_{\text{reg}}, 15.0\bigr), \quad \text{est\_rounded} = \text{round}(\text{est\_mins})$$
  $$\text{low\_win} = \max(15,\ \text{est\_rounded} - 15), \quad \text{high\_win} = \text{est\_rounded} + 15$$
  $$\text{expected\_delay\_window} = \text{"}\{\text{low\_win}\}\text{–}\{\text{high\_win}\}\text{ mins"}$$
- **Severity Tiers:**
  - `est_mins < 30.0` $\rightarrow$ `"Minor"`
  - `30.0 <= est_mins < 60.0` $\rightarrow$ `"Moderate"`
  - `est_mins >= 60.0` $\rightarrow$ `"Severe"`

**Worked Numerical Example (`ORD → EWR`):**
- `est_mins = 75.4` $\rightarrow$ `est_rounded = 75`.
- `low_win = max(15, 75 - 15) = 60`, `high_win = 75 + 15 = 90` $\implies$ `"60–90 mins"`.
- Since `75.4 >= 60.0`, `delay_severity_tier = "Severe"`.

---

### 2.5 Composite Flight Risk Score (`0–100`) & Tiers

- **Sub-scores & Weights (`app.py` lines 636–649):**
  $$s_{\text{cancel}} = \min\!\left(\frac{p_{\text{cancel,adj}}}{\max(\tau_{\text{cancel,adj}}, 10^{-6})},\ 1.0\right), \quad s_{\text{severity}} = \min\!\left(\frac{\text{est\_mins}}{90.0},\ 1.0\right)$$
  $$\text{risk\_score\_raw} = 100.0 \times \bigl(0.60 \cdot \text{delay\_prob} + 0.30 \cdot s_{\text{cancel}} + 0.10 \cdot s_{\text{severity}}\bigr)$$
  $$\text{flight\_risk\_score} = \text{round}\bigl(\text{clip}(\text{risk\_score\_raw}, 0.0, 100.0),\ 1\bigr)$$
- **Tier Boundaries (evaluated on rounded `flight_risk_score` for UI consistency):**
  - `flight_risk_score < 35.0` $\rightarrow$ `"Low"`
  - `35.0 <= flight_risk_score < 65.0` $\rightarrow$ `"Moderate"`
  - `flight_risk_score >= 65.0` $\rightarrow$ `"High"`

**Worked Numerical Example (`ORD → EWR`, `UA`, `2026-07-18`, `18:00`):**
- `delay_prob = 0.7362`, `s_cancel = min(0.02096 / 0.0812, 1.0) = 0.2581`, `s_severity = min(75.4 / 90.0, 1.0) = 0.8378`.
- $\text{risk\_score\_raw} = 100 \times (0.60 \times 0.7362 + 0.30 \times 0.2581 + 0.10 \times 0.8378) = 100 \times (0.4417 + 0.0774 + 0.0838) = 60.29 \rightarrow \mathbf{60.3}$ (`"Moderate"`).

---

### 2.6 Prediction Confidence (`0–100%`)

- **Formula (`app.py` lines 651–655):**
  $$\text{confidence} = \text{clip}\!\left(100.0 \times \left[0.60 \cdot \frac{|\text{delay\_prob} - \tau_{\text{delay}}|}{1.0 - \tau_{\text{delay}}} + 0.40 \cdot \min\!\left(\frac{\text{sample\_count}}{200.0},\ 1.0\right)\right],\ 0.0,\ 100.0\right)$$
  where $\tau_{\text{delay}} = 0.240$ (`1 - 0.240 = 0.760`).
- **Intuition:** A flight right on the `0.240` decision boundary contributes `0` to the 60% boundary-margin term (maximum uncertainty), whereas a route with $\ge 200$ historical flights saturates the 40% statistical-support term at `40.0%`.

**Worked Numerical Example (`ORD → EWR` vs. `BFL → IAH`):**
- `ORD → EWR`: `delay_prob = 0.7362`, `sample_count = 3864`:
  $100 \times [0.60 \times |0.7362 - 0.240|/0.760 + 0.40 \times 1.0] = 39.17 + 40.0 = \mathbf{79.2\%}$.
- `BFL → IAH`: `delay_prob = 0.1737`, `sample_count = 488`:
  $100 \times [0.60 \times |0.1737 - 0.240|/0.760 + 0.40 \times 1.0] = 5.23 + 40.0 = \mathbf{45.2\%}$.

---

### 2.7 Counterfactual "What-If" Evidence Engine

- **Single Batched Inference (`batch_rows`, len `6`):**
  Row `0` is `base_row`; rows `1..5` override one factor at a time to a calm baseline:
  1. `DEP_HOUR`: set `DEP_HOUR = 8`, `ARR_HOUR = _compute_arr_hour(8, median_sched_time)` (baseline `"08:00"`)
  2. `AIRPORT_HOURLY_FLIGHTS`: set to `15` (`"15 flights/hr"`)
  3. `DEST_HOURLY_FLIGHTS`: set to `15` (`"15 flights/hr"`)
  4. `ORIGIN_DAILY_FLIGHTS`: set to `220` (`"220 flights/day"`)
  5. `MONTH`: set to `4` (`"April"`)
- **Impact Formulas (`app.py` lines 659–680):**
  $$\text{risk\_impact\_pct}_i = (\text{delay\_prob}_0 - \text{delay\_prob}_i) \times 100.0$$
  $$\text{delay\_minutes\_impact}_i = \text{est\_mins}_0 - \max(\hat{y}_{\text{reg},i}, 15.0)$$
- **Filtering & Ranking:** Keeps drivers where `risk_delta_pct >= 1.5 or mins_delta >= 2.0`, sorts descending by `(risk_impact_pct, delay_minutes_impact)`, and returns the **top 3** (`top_drivers = drivers[:3]`).

**Worked Numerical Example (`ORD → EWR`, `UA`, July, 18:00):**
- Switching `18:00` $\rightarrow$ `08:00` drops delay probability by `47.4` percentage points and delay duration by `7.6 mins` (`DEP_HOUR` driver: `+47.4% risk`, `+7.6m delay`).
- Switching `July` $\rightarrow$ `April` drops risk by `45.2%` and duration by `6.0 mins`.
- Switching `795 flights/day` $\rightarrow$ `220 flights/day` drops risk by `8.1%` and duration by `0.7 mins`.

---

### 2.8 Historical DOT Causes & Airline Deep-Dive Metrics

- **Cascading DOT Cause Fallback (`_resolve_dot_causes` in `app.py`):**
  Computed exclusively from delayed flights (`IS_DELAYED == 1`) across the 5 FAA/DOT cause columns (`LATE_AIRCRAFT_DELAY`, `AIR_SYSTEM_DELAY`, `AIRLINE_DELAY`, `WEATHER_DELAY`, `SECURITY_DELAY`):
  1. Exact `(origin, month, dep_hour)` in `hub_causes` (if non-empty and any value `> 0.0`) $\rightarrow$ `cause_scope = "{ORIGIN} Hub, {HH}:00"`.
  2. Else `(origin, month)` in `hub_causes_month` $\rightarrow$ `cause_scope = "{ORIGIN} Hub, {Mon} Avg"`.
  3. Else `origin` in `hub_causes_origin` $\rightarrow$ `cause_scope = "{ORIGIN} Hub, Overall Avg"`.
  4. Else `{}` with `"{ORIGIN} Hub, {HH}:00"`.
- **Worked Fallback Example:** `BFL → IAH` on `2026-12-25` at `18:00` has no non-zero delayed-flight causes in `hub_causes[("BFL", 12, 18)]`, so `_resolve_dot_causes` cascades to `hub_causes_month[("BFL", 12)]`, returning `cause_scope = "BFL Hub, Dec Avg"` (`Late Aircraft: 29.86m`, `Air System: 20.86m`, `Airline: 19.14m`, `Weather: 3.27m`, `Security: 0.04m`).
- **Airline Deep-Dive Metrics (`prepare_artifacts.py`):**
  - `vs_national`:
    $$\Delta_{\text{on\_time}} = \text{on\_time\_pct}_{\text{airline}} - \text{on\_time\_pct}_{\text{ALL}}$$
    $$\Delta_{\text{delay\_mins}} = \text{avg\_delayed\_mins}_{\text{airline}} - \text{avg\_delayed\_mins}_{\text{ALL}}$$
    $$\Delta_{\text{cancel}} = \text{cancel\_pct}_{\text{airline}} - \text{cancel\_pct}_{\text{ALL}}$$
  - Example (`DL`, Delta Air Lines, Rank `#3 of 14`): `on_time_rate_pct = 85.0%` vs. U.S. `77.8%` $\implies \Delta_{\text{on\_time}} = +7.2\%$; `avg_delay_when_delayed_mins = 58.6m` vs. `57.7m` $\implies \Delta_{\text{delay\_mins}} = +0.9\text{m}$; `cancellation_rate_pct = 0.48%` vs. `1.6%` $\implies \Delta_{\text{cancel}} = -1.12\%$.
  - `dot_causes` share: $\text{share\_pct}_c = 100 \times \frac{\text{avg\_mins}_c}{\sum_{j=1}^5 \text{avg\_mins}_j}$.
  - `hourly_profile`: 24 buckets (`0..23`); `weekday_profile`: 7 buckets (`1..7`, `Mon..Sun`); `monthly_trend`: 12 buckets (`1..12`, `Jan..Dec`, Month 10 has `flight_count: 0`).
  - `worst_routes` & `best_routes`: Top 6 each sorted by `(delay_rate_pct, avg_delay)` among routes with **`flights >= 50`** (falling back to all routes only if an airline has zero routes with $\ge 50$ flights).

---

## Section 3: "Why This, Why Not That?" — Deep Engineering Trade-offs

| # | Decision Area | What We Chose | Why Not the Alternative | One-Sentence Defense for Judges |
|---|---|---|---|---|
| 1 | **Core ML Family** | **XGBoost (`tree_method="hist"`, `enable_categorical=True`, CPU serving)** | LightGBM (`ML_Backend_Handoff`), Random Forest, Logistic Regression, or Deep Neural Nets: Random Forest explodes memory across 5.32M rows, Logistic Regression misses non-linear hub-hour interactions, and NNs require one-hot/embedding pipelines and heavy serving stacks without beating GBDTs on tabular data. | Histogram-binned XGBoost trains fast on 5.32M rows, handles high-cardinality routes (`4,662` categories) natively, and serves single-flight batches in milliseconds on standard CPU without GPU dependencies. |
| 2 | **3-Model Decomposition** | **3 specialized models (Cancel Clf + Delay Clf + Two-Stage Delay Reg)** | Single multi-task network or predicting `DELAY_MINUTES` across all 5.32M flights: training a single regressor on 77.8% on-time/early flights pulls every prediction toward ~4.6 minutes and masks severe delays. | Separating *cancellation*, *delay occurrence*, and *conditional delay duration ($\ge 15\text{ mins}$)* prevents the 79.5% non-delayed majority from washing out duration estimates. |
| 3 | **Strict Pre-Flight Scope** | **Zero-leakage schedule & historical congestion features only** | Using `DEPARTURE_DELAY`, `TAXI_OUT`, or `WHEELS_OFF`: those post-gate variables leak the answer at prediction time and inflate offline accuracy to ~95%+ while being unavailable hours/days before takeoff. | Every feature in FlightIQ is known purely from the flight schedule and precomputed hub traffic patterns, guaranteeing true pre-flight validity without data leakage. |
| 4 | **Imbalance & Thresholding** | **`scale_pos_weight` (~59.84), `aucpr` optimization, & F1 threshold tuning (`0.240` / `0.841` raw)** | SMOTE oversampling, random undersampling, or default `0.50` Accuracy threshold: SMOTE creates synthetic invalid route/hour combinations across 5.32M rows and breaks calibration, while `0.50` Accuracy predicts "never cancelled" for 98.4% accuracy and 0% recall. | Optimizing PR-AUC and tuning decision thresholds preserves real categorical distributions across all 5.32M flights while balancing false alarms against missed disruptions. |
| 5 | **Probability Calibration** | **Isotonic Calibration (`CalibratedClassifierCV` + `FrozenEstimator`)** | Uncalibrated GBDT margins or Platt Sigmoid scaling: tree ensembles push probabilities away from 0/1 unpredictably, and parametric Sigmoid assumes a symmetric logistic shape that fails on skewed aviation risk. | Non-parametric Isotonic Regression guarantees that a predicted `24.0%` delay probability reflects true empirical frequency without restricting the calibration curve to a sigmoid shape. |
| 6 | **Duration Regression & Loss** | **`reg:squarederror` with `eval_metric="mae"`, 15-min floor, & `±15 min` window** | Point predictions alone or naive RMSE optimization without uncertainty bands: exact arrival delay minutes depend on unobserved en-route weather, ATC ground stops, and tail-number propagation, capping pre-flight $R^2$ (`0.04938` in our XGBRegressor; `-0.0307` in the earlier LightGBM baseline). | Pre-flight schedule data cannot see live thunderstorms or mechanical swaps, so explaining ~5% of variance ($R^2 = 0.049$) with a 30-minute window (`±15 mins`) gives realistic operational ranges instead of false precision. |
| 7 | **Explainability Engine** | **6-row batched Counterfactual "What-If" perturbations** | Live `shap.TreeExplainer` or LIME on every API call: SHAP on deep multi-thousand-tree categorical XGBoost models (`2,351` trees at `max_depth=9`) is slow per request and returns abstract log-odds units hard for passengers to act on. | A single 6-row batched forward pass runs in ~5–15 ms and tells the user actionable, plain-English deltas like *"+47.4% risk from 18:00 vs. 08:00 departure"*. |
| 8 | **Lookup & Analytics Store** | **Precomputed `app_artifacts.pkl` (5.09 MB O(1) dicts)** | Live Pandas queries on `flights_cleaned.parquet` (65.6 MB) or a separate SQL/NoSQL database: scanning 5.32M rows per HTTP request takes seconds and consumes gigabytes of RAM under concurrency. | `app_artifacts.pkl` loads once into RAM at startup so route hydration, cascading DOT causes, and full airline/dashboard analytics resolve in constant $O(1)$ microseconds. |
| 9 | **Model Serialization** | **`.joblib` (with `.json` fallback loader in `app.py`)** | Pure XGBoost `.json` only: XGBoost's `.json` booster format cannot serialize scikit-learn wrappers like `CalibratedClassifierCV` or `IsotonicRegression` or preserve `feature_names_in_` metadata consistently. | `.joblib` preserves the exact `CalibratedClassifierCV` isotonic step function and `scale_pos_weight` attributes inside one loadable artifact, while `app.py` still supports `.json` fallback. |
| 10 | **Dataset Scope** | **5.32M U.S. DOT records (`322` IATA airports, `14` carriers)** | Live paid FlightAware/ADS-B APIs or small scraped Indian domestic samples: live feeds lack 5M+ labeled outcomes for training, and small samples cannot cover `4,662` route pairs reliably. | The U.S. DOT dataset provides 5.32 million verified ground-truth delay, cancellation, and FAA cause labels across `4,662` routes for statistically sound calibration. |
| 11 | **Serving & UI Stack** | **FastAPI + Pydantic + React 19 / Vite 8 / Recharts** | Flask/Django or Streamlit: Streamlit reruns Python scripts on every click and cannot host custom multi-page dashboards, searchable comboboxes, or stateful route prefill cleanly, while Flask lacks native OpenAPI/Pydantic type validation. | FastAPI gives async lifespan model loading, automatic Pydantic validation, and sub-millisecond JSON serialization paired with a responsive, component-driven React + Vite UI. |

---

## Section 4: 35 Tough Q&A / Viva Questions & Crisp Model Answers

### A. Machine Learning & Math (10 Questions)

1. **Q: Your delay duration regressor has $R^2 = 0.04938$ (and the earlier LightGBM handoff had negative $R^2$). Isn't that too low?**
   - *Follow-up probe:* How do you justify deploying a model with $R^2 \approx 0.05$?
   - **Answer:** Pre-flight schedule features don't include real-time radar, ATC ground stops, or incoming aircraft tail swaps, which drive most of the variance in *how long* a delay lasts (from 15 mins to 300 mins). Because the classifier already separates *whether* a flight will delay (`73.6%` vs `3.0%`), the regressor's job is conditioning on delayed flights to estimate a realistic `±15 min` severity band (`Minor` / `Moderate` / `Severe`), beating a constant global average without pretending to predict exact minutes.

2. **Q: Explain the difference between Precision and Recall in your models—which one did you prioritize?**
   - *Follow-up probe:* What happens if you lower the delay threshold from `0.240` to `0.15`?
   - **Answer:** Precision measures how many predicted disruptions actually happen, while Recall measures how many real disruptions we catch. For flight operations and traveler planning, missing a bad delay is worse than a conservative warning, so we tuned thresholds using F1/PR-AUC (`0.240` for delays, `0.841` raw / `0.0812` adjusted for cancellations) to capture high-risk windows rather than chasing naive accuracy.

3. **Q: Why evaluate classifiers with PR-AUC (`eval_metric="aucpr"`) instead of ROC-AUC?**
   - *Follow-up probe:* Why does ROC-AUC look optimistic on your cancellation model?
   - **Answer:** With only `1.64%` cancellations (`87,425` out of `5.32M`), true negatives dominate the false-positive rate denominator in ROC-AUC, making mediocre models look great. Precision-Recall AUC ignores true negatives and focuses directly on our ability to isolate the rare positive cancellation class.

4. **Q: Why did `xgb_cancellation_model` output ~`0.49–0.56` raw probabilities before you added Bayes odds adjustment?**
   - *Follow-up probe:* Does dividing odds by `59.84` change which flights trigger the high-cancellation alert?
   - **Answer:** Because we trained with `scale_pos_weight = 59.84`, the model learned from a pseudo-50/50 balanced prior, shifting normal `~1.6%` cancellation risks up to `~49%`. Applying Bayes odds adjustment $p_{\text{adj}} = p / (p + (1-p)\cdot w)$ restores true calibrated percentages (`1.6%`) and adjusts the threshold from `0.841` to `0.0812`, so rankings and alert triggers stay 100% identical while numbers stop misleading users.

5. **Q: How did you prevent overfitting across 5.32 million rows and deep trees (`max_depth=9`)?**
   - *Follow-up probe:* Which hyperparameters regularize the delay classifier vs. the delay regressor?
   - **Answer:** Both 15-feature models combine high `min_child_weight` (`25` for classifier, `20` for regressor) so leaves require substantial support, `subsample=0.8` and `colsample_bytree=0.8` for stochastic feature/row bagging, L1/L2 penalties (`reg_alpha=1.0`, `reg_lambda=5.0`), and early stopping (`60` / `40` rounds) on a held-out validation split.

6. **Q: How does Isotonic Calibration work inside `xgb_delay_classifier.joblib`, and why `FrozenEstimator`?**
   - *Follow-up probe:* Why not fit `CalibratedClassifierCV` with 5-fold CV?
   - **Answer:** Fitting 5-fold CV on 5.32M rows multiplies training time 5x. Instead, `FrozenEstimator` freezes the already-trained XGBoost booster (`2,351` trees) and fits a single monotonic step function (`IsotonicRegression`) on the validation split, mapping raw tree scores to empirical delay frequencies in one fast pass.

7. **Q: Why is `xgb_delay_classifier.joblib` 744 MB while `xgb_delay_regressor.joblib` is 23.5 MB?**
   - *Follow-up probe:* Does that 744 MB size slow down inference?
   - **Answer:** The delay classifier uses `max_depth=9` and `2,351` trees (`best_iteration=2351`) without joblib compression, whereas the regressor stopped at `632` trees with `max_depth=7` and `compress=3`. Because trees load into RAM once at FastAPI startup, inference only traverses 6 rows across tree paths in milliseconds.

8. **Q: Why did you clamp `est_mins = max(reg_pred, 15.0)` in `app.py`?**
   - *Follow-up probe:* What defines `IS_DELAYED == 1` in U.S. DOT data?
   - **Answer:** Under FAA/DOT standards, a flight is officially "delayed" only at `>= 15` minutes past schedule, and `xgb_delay_regressor` was trained exclusively on `DELAY_MINUTES >= 15.0`. Clamping at `15.0` prevents regression boundary noise from predicting an illogical "10-minute delay" for the delayed-severity tier.

9. **Q: How did you split train/validation data to avoid temporal or target bias?**
   - *Follow-up probe:* What happens if you split randomly on imbalanced or seasonal flight data?
   - **Answer:** In the classifier pipelines, stratified splitting across month and target preserves both seasonal holiday spikes and rare `1.6%` cancellation ratios in train and validation; in `train_delay_regressor.py`, an 85/15 random split (`random_state=42`) across the `1,003,360` delayed flights yields a `150,504`-row validation holdout.

10. **Q: Why does `xgb_cancellation_model` use 11 features while the delay models use 15?**
    - *Follow-up probe:* Which 4 features are omitted from the cancellation model?
    - **Answer:** The cancellation model uses `CANONICAL_FEATURES_11` and omits `ARR_HOUR`, `SCHED_SPEED`, `DEST_HOURLY_FLIGHTS`, and `ORIGIN_DAILY_FLIGHTS`. Cancellations are typically decided at the origin/network level prior to takeoff (`DEP_HOUR`, `AIRPORT_HOURLY_FLIGHTS`, `ROUTE`), and `app.py` inspects `feature_names_in_` dynamically so each model receives its exact expected columns.

### B. Feature Engineering & Data Leakage (7 Questions)

11. **Q: Why does the UI only ask the user for 5 inputs (`origin`, `destination`, `airline`, `flight_date`, `dep_hour`) instead of all 15?**
    - *Follow-up probe:* Doesn't asking for distance or hourly congestion make the form more accurate?
    - **Answer:** No human traveler knows how many aircraft depart `ORD` during the 18:00 hour or their route's scheduled block speed. Asking only 5 intuitive schedule inputs and hydrating the remaining 10 features from `app_artifacts.pkl` prevents user typos and guarantees training-serving consistency.

12. **Q: How does `SCHED_SPEED` capture airline "schedule padding" without leaking post-flight data?**
    - *Follow-up probe:* Give an example of high vs. low `SCHED_SPEED`.
    - **Answer:** `SCHED_SPEED = DISTANCE / SCHEDULED_TIME`. Airlines pad block times on congested routes (like East Coast corridors), giving lower `SCHED_SPEED` (`5.45 mi/min` on `ORD → EWR` vs. `7.10 mi/min` on `BFL → IAH`), which signals built-in buffer capacity or expected taxi/airway congestion known purely from the published timetable.

13. **Q: What happens if a user selects a rare route or an October date where `(origin, month, dep_hour)` isn't in `orig_hr_map`?**
    - *Follow-up probe:* How many fallback tiers exist for congestion features?
    - **Answer:** `_lookup_congestion` uses a two-level fallback: first the exact `(airport, month, hour/day)` tuple, then the airport's overall median (`orig_airport_hr[origin]`), and finally the national median (`17` origin flights/hr, `15` dest flights/hr, `289` origin daily flights). It never crashes or passes `NaN` to XGBoost.

14. **Q: Why isn't the optional `Flight Number` input passed into the ML models?**
    - *Follow-up probe:* Could flight numbers carry predictive signal?
    - **Answer:** Flight numbers change seasonally and aren't stable across years, plus `flights_cleaned.parquet` doesn't index them. In our UI (`DelayPrediction.jsx`), `flightNumber` is strictly a display label in the result header so users can track a trip without introducing spurious cardinality into the trees.

15. **Q: How do you guarantee `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, and `ROUTE` categorical encodings match training?**
    - *Follow-up probe:* What happens in XGBoost if you pass plain `astype("category")` on a 1-row DataFrame?
    - **Answer:** Passing `.astype("category")` on a single row assigns category code `0` to whatever string appears! Instead, `prepare_artifacts.py` saves the exact `cat_dtypes` (`CategoricalDtype` with all training categories in order) from `flights_cleaned.parquet`, and `_build_dataframe()` casts every inference column to that exact `dtype`.

16. **Q: Why is `ROUTE` (`ORIGIN_DESTINATION`) included when `ORIGIN_AIRPORT` and `DESTINATION_AIRPORT` are already features?**
    - *Follow-up probe:* Can't trees already learn origin × destination interactions?
    - **Answer:** Deep trees can approximate pairwise splits, but `4,662` explicit `ROUTE` categories let shallow splits (`max_depth=5` in cancellation) isolate corridor-specific bottlenecks—like `ORD → LGA` slot congestion or `SFO` fog—in a single split rather than wasting tree depth.

17. **Q: How do you prove there is zero data leakage in your pipeline?**
    - *Follow-up probe:* Which columns in `flights_cleaned.parquet` are strictly excluded from model inputs?
    - **Answer:** Columns like `DEPARTURE_DELAY_MINUTES`, `CANCELLATION_REASON`, `PRIMARY_DELAY_REASON`, and the 5 `*_DELAY` cause columns are only populated *after* the flight finishes. We strictly exclude them from `CANONICAL_FEATURES_11`/`15` and use `*_DELAY` only in aggregated historical context (`hub_causes` and `airline_deep_dive`).

### C. Explainability & Evidence Engine (6 Questions)

18. **Q: What is the difference between Counterfactual Risk Drivers and Historical DOT Delay Causes?**
    - *Follow-up probe:* Why show both on the same prediction card?
    - **Answer:** Counterfactual Drivers come *directly from the live XGBoost models*—they measure how much *this flight's* predicted risk changes if you tweak its hour, month, or congestion. Historical DOT Causes come from *past FAA delay logs* at that airport window, explaining *why* delays historically happen there (e.g., Late Aircraft vs. Weather).

19. **Q: Why use 5 counterfactual perturbations instead of `shap.TreeExplainer`?**
    - *Follow-up probe:* What is a limitation of single-feature counterfactuals vs. Shapley values?
    - **Answer:** Shapley values average over $2^F$ coalitions and take much longer on `2,351` depth-9 categorical trees, plus log-odds attributions aren't intuitive for travelers. Batched counterfactuals run in one 6-row call and produce human-actionable levers (*"08:00 vs 18:00"*), though they evaluate one factor at a time rather than additive coalition splits.

20. **Q: What happens when a flight has no elevated counterfactual drivers (like `HNL → OGG` at 08:00)?**
    - *Follow-up probe:* What threshold filters out noisy counterfactuals?
    - **Answer:** `app.py` requires `risk_delta_pct >= 1.5` or `mins_delta >= 2.0`. For a calm morning flight like `HNL → OGG` at `08:00` in April (`3.0%` delay risk), the perturbation equals the baseline, so `counterfactual_drivers` is empty and the UI displays a clear empty-state message confirming no elevated schedule/congestion drivers were triggered.

21. **Q: Why did you need a 3-tier cascading fallback for Historical DOT Causes?**
    - *Follow-up probe:* What broke before adding `hub_causes_month` and `hub_causes_origin`?
    - **Answer:** Earlier, averaging across all flights diluted hub causes toward zero, and filtering to `IS_DELAYED == 1` left rare `(origin, month, dep_hour)` buckets (like `BFL` at `18:00` in December) empty or zero. Cascading `(origin, month, dep_hour)` $\rightarrow$ `(origin, month)` $\rightarrow$ `origin` and returning `cause_scope` (`"BFL Hub, Dec Avg"`) ensures accurate, transparent evidence.

22. **Q: Why is `composite risk_score` weighted 60% delay probability, 30% cancellation, and 10% delay severity?**
    - *Follow-up probe:* Why divide `cancel_prob_adj` by `cancel_threshold_adj` (`0.0812`) inside `s_cancel`?
    - **Answer:** Delays are ~12x more common than cancellations (`20.5%` vs `1.6%`), so delay probability carries the primary `60%` weight. Normalizing cancellation probability by its `8.12%` alert threshold scales a rare but severe cancellation threat onto `[0, 1]` so it meaningfully moves the `0–100` composite score (`30%` weight) before `10%` severity polish.

23. **Q: How should a user interpret `Prediction Confidence = 45.2%` on `BFL → IAH`?**
    - *Follow-up probe:* Does 45.2% mean the model is only 45% accurate?
    - **Answer:** No—it reflects decision certainty, not overall accuracy. `BFL → IAH` has `488` historical flights (full `40%` sample support), but its `17.4%` delay probability sits close to the `24.0%` threshold, leaving modest boundary margin (`5.2%`), whereas `ORD → EWR` (`73.6%`) sits far from `24.0%` and gets `79.2%` confidence.

### D. System Design, Backend & Frontend (6 Questions)

24. **Q: Why run inference on CPU in FastAPI if the models were trained with GPU/hist?**
    - *Follow-up probe:* How fast is single-request inference?
    - **Answer:** GPU acceleration shines when building histograms over 5.32M training rows, whereas a `6`-row API batch spends more time copying tensors to CUDA than computing tree traversals. Running CPU `predict_proba` on preloaded in-memory models keeps latency to tens of milliseconds with zero CUDA server dependency.

25. **Q: How does FastAPI guarantee there are no `NaN` or NumPy serialization crashes?**
    - *Follow-up probe:* What happened when a NumPy scalar or `NaN` hit Starlette's `JSONResponse`?
    - **Answer:** Starlette rejects `NaN`/`Inf` (`ValueError`) and Pydantic/JSON can choke on `np.floating` types, causing an unhandled 500 error that bypasses CORS headers and looks like `"Failed to fetch"` in the browser. Both `prepare_artifacts.py` and `app.py` pass responses through `_to_native_json_safe()`, guaranteeing pure Python primitives and `0.0` for non-finite floats.

26. **Q: How do you prevent invalid airport/route inputs from crashing the models?**
    - *Follow-up probe:* How are frontend and backend validations layered?
    - **Answer:** On the frontend, `SearchableAirportSelect.jsx` and `useFlightPredictionForm.js` enforce `validRoutes[origin]` cascades and `flightOptionsFallback.json` constraints. On the backend, Pydantic `PredictRequest` validates string lengths, uppercase normalization, `0 <= dep_hour <= 23`, ISO date parsing, and `route_stats` membership (`422` HTTP errors on mismatch).

27. **Q: Why separate the Dashboard (`App.jsx`) from Historical Analytics (`HistoricalAnalytics.jsx`)?**
    - *Follow-up probe:* How do their backend endpoints differ?
    - **Answer:** The Dashboard gives an executive macro snapshot across all `5.32M` U.S. flights (`GET /analytics`), whereas Historical Analytics is an **Airline Intelligence Studio** (`GET /analytics/airline?q=...`) with searchable carrier autocomplete, national benchmark deltas, DOT root causes, 24-hour risk profiles, and carrier route leaderboards.

28. **Q: How does the "Analyze" / "Predict" cross-page integration work in React?**
    - *Follow-up probe:* How do you prevent stale state when clicking "Predict" for different routes?
    - **Answer:** Clicking **Analyze** or **Predict** in Dashboard, Route Analytics, or Airline Studio invokes `handleAnalyzeRoute({ origin, destination, airline })` in `App.jsx`, stamping `_ts: Date.now()` onto `prefillRoute`, switching to `Delay Prediction`, and keying `<DelayPrediction key={prefillRoute?._ts} />` so `useFlightPredictionForm` initializes cleanly with auto-filled distance.

29. **Q: What happens if the FastAPI server is offline when the React frontend loads?**
    - *Follow-up probe:* Can the forms still render?
    - **Answer:** Yes—`useFlightPredictionForm.js` initializes dropdowns from bundled `src/data/flightOptionsFallback.json` (`14` airlines, `322` origins, `4,662` routes), the sidebar status dot turns red (`ML API Offline`), and the Dashboard displays an error banner with a **Retry** button while `Settings` lets you inspect live `/health`.

### E. Limitations, Edge Cases & Future Scope (6 Questions)

30. **Q: Your data is from 2015 U.S. DOT operations—doesn't airline consolidation (like US Airways merging into American) cause drift?**
    - *Follow-up probe:* Where is that visible in the current app?
    - **Answer:** Yes—carriers like `US` (US Airways) and `VX` (Virgin America) still appear in the 2015 historical baseline. That is a known dataset limitation; operationally, our modular `prepare_artifacts.py` + `train_delay_regressor.py` pipeline can ingest modern BTS On-Time or Indian DGCA CSVs and rebuild `app_artifacts.pkl` in ~13 seconds.

31. **Q: Why is October (`MONTH == 10`) missing from the monthly analytics and parquet?**
    - *Follow-up probe:* Does picking an October date in `/predict` crash the backend?
    - **Answer:** `flights_cleaned.parquet` contains 11 months (`[1..9, 11, 12]`), likely due to upstream cleaning/filtering of October records. Predictions in October do not crash: `_lookup_congestion` and `_resolve_dot_causes` automatically cascade to airport-level and global medians, and `HistoricalAnalytics.jsx` filters out zero-flight months cleanly.

32. **Q: Why doesn't the model use live NOAA weather or incoming aircraft tail-number tracking?**
    - *Follow-up probe:* How much would those improve delay duration $R^2$?
    - **Answer:** Real-time METAR weather, TAF convective forecasts, and inbound tail-number turnaround lag are the strongest drivers of delay severity (`40.1%` of U.S. delay minutes are `Late Aircraft`). Integrating live aviation weather APIs and FAA SWIM flight-tracking feeds at `T-6h` to `T-2h` is the highest-ROI v3 upgrade.

33. **Q: Can this system predict T-24h dynamic schedule disruptions as departure approaches?**
    - *Follow-up probe:* What architectural changes would T-24h updates require?
    - **Answer:** Right now, predictions are static schedule snapshots without live flight-leg state. Supporting T-24h dynamic updates would add a `hours_before_dep` feature plus an ingestion job pulling live inbound leg delays (`PREV_LEG_DELAY`) and airport Ground Delay Program (GDP) flags into Redis before calling XGBoost.

34. **Q: What happens if a user picks a date in `2026` or `2030`?**
    - *Follow-up probe:* Does the XGBoost pipeline use `YEAR`?
    - **Answer:** None of the 3 production XGBoost models use `YEAR` as a feature—they extract `MONTH`, `DAY`, and `DAY_OF_WEEK` (`1..7`) from `flight_date`. That allows evaluating any future calendar date cleanly, though it assumes 2015 seasonal/weekday patterns still hold.

35. **Q: Why are the LightGBM models in `ML_Backend_Handoff/` and `Models/` (`arrival_delay_model.joblib`, `flight_risk_30min_model_v2.joblib`) still in the repository?**
    - *Follow-up probe:* Are they used by `app.py`?
    - **Answer:** Those are earlier LightGBM handoff artifacts (`ML_Backend_Handoff/inference.py` ran in Python 3.14 where `lightgbm` is installed). `app.py` runs strictly on the three unified XGBoost models (`xgb_cancellation_model`, `xgb_delay_classifier`, `xgb_delay_regressor`) in Python 3.12 (`scikit-learn 1.9.1`, `xgboost 3.4.1`).

---

## Section 5: Known Gotchas & Honest Weak Points (Code-Verified)

1. **October (`MONTH == 10`) Missing from `flights_cleaned.parquet`:**
   - *Code evidence:* `flights_cleaned.parquet` has `months present: [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]`. Monthly charts in Dashboard/Historical show 11 active months, and October predictions hit airport/global fallbacks.
   - *Honest 1-line response:* "The cleaned 2015 DOT parquet omitted October records, so October queries automatically fall back to airport-level congestion and cause medians while the 11-month trend skips zero-count months."

2. **XGBRegressor Uses `reg:squarederror` (Not Pseudo-Huber) and Has $R^2 = 0.04938$:**
   - *Code evidence:* `train_delay_regressor.py` trains with `objective="reg:squarederror"`, `eval_metric="mae"`, yielding validation MAE `36.69 mins`, RMSE `52.60 mins`, and $R^2 = 0.04938$.
   - *Honest 1-line response:* "Without live weather or inbound tail-number propagation, pre-flight schedule features explain ~5% of delay duration variance ($R^2 = 0.049$), which is why we frame duration as a `±15 min` severity window rather than a point guarantee."

3. **Unmodeled Legacy Airlines (`US`, `VX`) & 2015 Baseline Drift:**
   - *Code evidence:* `AIRLINE_NAMES` in `app.py` and `prepare_artifacts.py` includes `"US": "US Airways"` and `"VX": "Virgin America"`.
   - *Honest 1-line response:* "Because our 5.32M-row labeled ground-truth dataset comes from 2015 DOT archives, merged carriers like US Airways still appear until we swap in a newer BTS CSV and rerun `prepare_artifacts.py`."

4. **Counterfactual `OR` Filter Can Surface Negative Risk Deltas (`BFL → IAH`):**
   - *Code evidence:* `app.py` line 664 uses `if risk_delta_pct >= 1.5 or mins_delta >= 2.0:`, so `BFL → IAH` in December produces a `MONTH` driver with `risk_impact_pct: -9.7` and `delay_minutes_impact: +8.3`. (`PredictionResults.jsx` hides the risk pill when `< 1.5`, showing only `+8.3m delay`.)
   - *Honest 1-line response:* "If switching a month lowers delay probability slightly while increasing expected duration when delayed (`>= +2.0m`), our `OR` filter surfaces the duration impact while the UI suppresses the negative risk badge."

5. **`xgb_delay_classifier.joblib` Size (744 MB) & `sklearn 1.6.1 → 1.9.1` Unpickle Warning:**
   - *Code evidence:* Loading `Models/xgb_delay_classifier.joblib` under `scikit-learn 1.9.1` logs `InconsistentVersionWarning` (`FrozenEstimator` / `IsotonicRegression` pickled under `1.6.1`) and uses ~744 MB on disk.
   - *Honest 1-line response:* "The isotonic calibration wrapper was serialized under scikit-learn 1.6.1 and logs a version warning on 1.9.1—re-exporting the calibration step under the serving environment is our top production hardening item."

6. **Unbundled Dual-Runtime Artifacts (`ML_Backend_Handoff` LightGBM vs. XGBoost `Models/`):**
   - *Code evidence:* `Models/` contains both the 3 active XGBoost `.joblib` files and 2 older LightGBM `.joblib` files (`arrival_delay_model.joblib`, `flight_risk_30min_model_v2.joblib`), while `python3.12.exe` does not have `lightgbm` installed.
   - *Honest 1-line response:* "The workspace retains earlier LightGBM handoff models for reference, while the active FastAPI server strictly loads and serves the three unified XGBoost models."

7. **Counterfactuals Do Not Perturb `SCHED_SPEED` or Re-Hydrate Congestion for `MONTH = 4`:**
   - *Code evidence:* In `app.py` lines 551–590, changing `MONTH` to `4` in row 5 overrides only `MONTH` (keeping December's `orig_hr`/`dest_hr`/`orig_day`), and changing `DEP_HOUR` to `8` updates `ARR_HOUR` without re-looking up 08:00 congestion.
   - *Honest 1-line response:* "Our counterfactual batch isolates one feature at a time (ceteris paribus) rather than cascading secondary congestion lookups, which keeps attribution clean and cleanly separates time-of-day effects from traffic volume."

8. **Dashboard Lives in `App.jsx` (No `src/pages/Dashboard.jsx`) & `flightOptionsFallback.json` Static Cache:**
   - *Code evidence:* Dashboard JSX is directly inside `src/App.jsx`, and `useFlightPredictionForm.js` initializes dropdowns from `flightOptionsFallback.json` (`112 KB`).
   - *Honest 1-line response:* "Routing is managed via state in `App.jsx` with a bundled options fallback so airport search stays instant even before `/options` resolves."

---

## Section 6: 3-Minute Live Demo & Q&A Cheat Sheet

### Quick-Reference Metrics & Thresholds

| Metric / Constant | Exact Value in Code | Where Defined |
|---|---|---|
| Total Historical Flights | `5,318,555` (`77.8%` on-time, `20.5%` delayed, `1.6%` cancelled) | `flights_cleaned.parquet` / `app_artifacts.pkl` |
| Airlines / Origins / Routes | `14` airlines, `322` origins, `4,662` routes | `app_artifacts.pkl` |
| Delay Classifier Threshold | `0.240` (`24.0%`, Isotonic-calibrated) | `prepare_artifacts.py` / `app.py` |
| Cancel Threshold (Raw / Bayes-Adjusted) | `0.841` raw / `0.0812` (`8.1%`) adjusted (`w = 59.8371`) | `app.py` / `xgb_cancellation_model.joblib` |
| Delay Regressor Performance | Validation MAE `36.69m`, RMSE `52.60m`, $R^2 = 0.04938$ (`150,504` val rows) | `train_delay_regressor.py` |
| Risk Score Weights & Tiers | `0.60·delay + 0.30·s_cancel + 0.10·s_severity`; Low `<35`, Mod `35–64.9`, High `>=65` | `app.py` |
| Confidence Weights | `0.60·boundary_margin + 0.40·min(sample_count/200, 1.0)` | `app.py` |

---

### 3 High-Impact Live Demo Scenarios (Exact Verified Outputs)

1. **Scenario 1 — Low-Risk Morning Flight (`Delay Prediction`):**
   - **Inputs:** Airline `HA` (`Hawaiian Airlines`), Origin `HNL`, Destination `OGG`, Date `2026-04-15`, Departure `08:00`.
   - **Live Output:** Delay Probability **`3.0%`** (`Likely On-Time (< 24.0%)`), Expected Window (If Delayed) **`17–47 mins`** (neutral `Moderate` pill), Cancellation Risk **`0.2%`**, Composite Risk **`6.0 / 100` (`Low Risk`)**, Confidence **`56.6%`** (`8,274` historical flights), Counterfactual Drivers: **none triggered**, DOT Causes (`HNL Hub, 08:00`): `Carrier/Airline 35.40m`.
   - **Talking Point:** *"Notice how a quiet morning April departure scores 3.0% delay risk, 0.2% prior-adjusted cancellation risk, and shows 'Expected Window (If Delayed)' with a neutral badge so it never contradicts 'Likely On-Time'."*

2. **Scenario 2 — High-Risk Evening Hub Flight (`Delay Prediction`):**
   - **Inputs:** Airline `UA` (`United Airlines`), Origin `ORD`, Destination `EWR`, Date `2026-07-18`, Departure `18:00`.
   - **Live Output:** Delay Probability **`73.6%`** (`Delay Predicted (≥ 24.0%)`), Expected Delay Window **`60–90 mins`** (`Severe`), Cancellation Risk **`2.1%`**, Composite Risk **`60.3 / 100` (`Moderate Risk`)**, Confidence **`79.2%`** (`3,864` historical flights). Top Counterfactual Drivers: **Departure Time Window** (`18:00 vs 08:00` $\rightarrow$ **`+47.4% risk`**, **`+7.6m delay`**), **Seasonal Travel Month** (`July vs April` $\rightarrow$ **`+45.2% risk`**, **`+6.0m delay`**), **Origin Daily Traffic Volume** (`795 vs 220 flights/day` $\rightarrow$ **`+8.1% risk`**). DOT Causes (`ORD Hub, 18:00`): `Late Aircraft 34.89m`, `Carrier 14.00m`, `Air System 11.20m`.
   - **Talking Point:** *"Same system, now an evening summer hub flight: delay probability jumps to 73.6%, and our 6-row counterfactual batch isolates why—evening departure adds +47.4% risk and July adds +45.2%, while historical FAA logs confirm Late Aircraft propagation is the #1 culprit at ORD at 18:00."*

3. **Scenario 3 — Airline Comparison & Route Action (`Historical Analytics`):**
   - **Action:** Open **Historical Analytics**, search **`DL`** (`Delta Air Lines`), then compare against **`NK`** (`Spirit Airlines`) or **`All U.S. Carriers`**, and click **Predict** on a leaderboard route.
   - **Live Output:**
     - **Delta (`DL`):** Rank **`#3 of 14`**, On-Time **`85.0%`** (**`+7.2% vs U.S.`**), Cancellation **`0.48%`** (**`-1.12% vs U.S.`**), #1 Root Cause: `Carrier Operations (36.7%)`.
     - **Spirit (`NK`):** Rank **`#14 of 14`**, On-Time **`66.4%`** (**`-11.4% vs U.S.`**), Avg Delay When Delayed **`63.1 min`** (**`+5.4m vs U.S.`**), #1 Root Cause: `Air System / NAS (41.0%)`, Worst Route: `ATL → LAS` (`73.1%` delayed).
   - **Talking Point:** *"In Historical Analytics, we benchmark every U.S. carrier against the 5.32M-flight national baseline, inspect hour-by-hour delay risk from 00:00 to 23:00, and jump straight from a carrier's worst route into live XGBoost prediction with one click."*
