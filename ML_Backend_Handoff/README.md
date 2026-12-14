# Flight Delay and Cancellation Prediction
## Machine Learning Backend Handoff

### 1. Overview

This package contains three trained Machine Learning models for flight prediction:

1. Departure Delay Estimation
2. Arrival Delay Estimation
3. Flight Disruption Risk Prediction

All three models are connected through `inference.py`, which provides a common prediction function for backend integration.

### 2. Package Structure

```text
ML_Backend_Handoff/
│
├── inference.py
├── requirements.txt
├── README.md
│
├── saved_models/
│   ├── departure_delay_l1_route_model.joblib
│   ├── arrival_delay_model.joblib
│   └── flight_risk_30min_model_v2.joblib
│
└── evaluation/
    ├── departure_delay_l1_route_results.csv
    ├── arrival_delay_results.csv
    └── flight_risk_30min_results_v2.csv
```

### 3. Models

**Departure Delay Estimation**
- Algorithm: LightGBM Regressor
- Model: `departure_delay_l1_route_model.joblib`
- Target: Departure delay in minutes
- Test MAE: 14.61 minutes
- Test RMSE: 36.39 minutes

**Arrival Delay Estimation**
- Algorithm: LightGBM Regressor
- Model: `arrival_delay_model.joblib`
- Target: Arrival delay in minutes
- Test MAE: 19.52 minutes
- Test RMSE: 38.46 minutes

**Flight Disruption Risk Prediction**
- Algorithm: LightGBM Classifier
- Model: `flight_risk_30min_model_v2.joblib`
- Target: Binary flight disruption risk
- Delay threshold: 30 minutes
- Classification threshold: 0.1564410869

A flight is labelled high risk if:
- Departure delay is at least 30 minutes, OR
- Arrival delay is at least 30 minutes, OR
- The flight is cancelled, OR
- The flight is diverted.

Test performance:

| Metric | Result |
|---|---:|
| Accuracy | 58.63% |
| Precision | 19.51% |
| Recall | 59.63% |
| F1-score | 29.40% |
| ROC-AUC | 62.14% |
| Average Precision | 20.11% |

### 4. Installation

Python 3.13 was used in the development environment.

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 5. Run the Inference System

Execute:

```bash
python inference.py
```

This loads all three models and performs a sample prediction.

### 6. Backend Integration

Import the prediction function:

```python
from inference import predict_flight
```

Example:

```python
flight = {
    "YEAR": 2015,
    "MONTH": 6,
    "DAY": 15,
    "DAY_OF_WEEK": 1,
    "AIRLINE": "AA",
    "ORIGIN_AIRPORT": "LAX",
    "DESTINATION_AIRPORT": "JFK",
    "SCHEDULED_DEPARTURE": 830,
    "SCHEDULED_TIME": 360,
    "DISTANCE": 2475
}

result = predict_flight(flight)

print(result)
```

The function returns:

- `departure_delay_minutes`
- `arrival_delay_minutes`
- `flight_risk.probability`
- `flight_risk.probability_percent`
- `flight_risk.threshold`
- `flight_risk.classification`

The returned Python dictionary can be converted into a JSON response by the backend.

### 7. Required Input Fields

| Field | Description |
|---|---|
| YEAR | Flight year |
| MONTH | Flight month |
| DAY | Day of month |
| DAY_OF_WEEK | Day of week |
| AIRLINE | Airline code |
| ORIGIN_AIRPORT | Origin airport |
| DESTINATION_AIRPORT | Destination airport |
| SCHEDULED_DEPARTURE | Scheduled departure in HHMM format |
| SCHEDULED_TIME | Scheduled flight duration |
| DISTANCE | Flight distance |

The inference module automatically generates:
- `DEP_HOUR`
- `ROUTE`

### 8. Important Limitations

1. The models were trained using historical 2015 flight data. Their performance on present-day airline operations has not been established.
2. The dataset does not contain verified historical schedule snapshots from exactly 24 hours before departure. Therefore, a true T-24 prediction capability has not yet been demonstrated.
3. The current models have modest predictive performance and require further improvement before operational use.
4. Predicted delays and risk scores are estimates, not guaranteed flight outcomes.
5. The risk probability is the model's `predict_proba` output; separate probability calibration has not been validated.

### 9. Development Environment

| Package | Version |
|---|---|
| Python | 3.13 |
| NumPy | 2.4.1 |
| Pandas | 2.3.3 |
| LightGBM | 4.7.0 |
| Scikit-learn | 1.9.0 |
| Joblib | 1.5.3 |

### 10. Main Integration File

`inference.py` is the primary integration component.

It loads all three saved models, prepares incoming flight information, generates derived features and returns the three prediction outputs through:

```python
predict_flight(flight)
```