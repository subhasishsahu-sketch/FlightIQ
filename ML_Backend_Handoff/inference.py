import math
import joblib
import pandas as pd

from pathlib import Path
from datetime import date


# =====================================================
# PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

MODEL_DIR = ROOT / "saved_models"

DEPARTURE_MODEL_PATH = (
    MODEL_DIR / "departure_delay_l1_route_model.joblib"
)

ARRIVAL_MODEL_PATH = (
    MODEL_DIR / "arrival_delay_model.joblib"
)

FLIGHT_RISK_MODEL_PATH = (
    MODEL_DIR / "flight_risk_30min_model_v2.joblib"
)


# =====================================================
# MODEL LOADING
# =====================================================

def load_model_bundle(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    bundle = joblib.load(path)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(
            f"Invalid model bundle: {path.name}"
        )

    return bundle


# =====================================================
# FLIGHT PREDICTION CLASS
# =====================================================

class FlightPredictor:

    def __init__(self):

        print("Loading flight prediction models...")

        self.departure_bundle = load_model_bundle(
            DEPARTURE_MODEL_PATH
        )

        self.arrival_bundle = load_model_bundle(
            ARRIVAL_MODEL_PATH
        )

        self.risk_bundle = load_model_bundle(
            FLIGHT_RISK_MODEL_PATH
        )

        self.departure_model = self.departure_bundle["model"]

        self.arrival_model = self.arrival_bundle["model"]

        self.risk_model = self.risk_bundle["model"]

        self.risk_threshold = float(
            self.risk_bundle["prediction_threshold"]
        )

        print("All three models loaded successfully!")

    # -------------------------------------------------
    # INPUT VALIDATION AND FEATURE GENERATION
    # -------------------------------------------------

    def prepare_input(self, flight):

        required_fields = [
            "YEAR",
            "MONTH",
            "DAY",
            "DAY_OF_WEEK",
            "AIRLINE",
            "ORIGIN_AIRPORT",
            "DESTINATION_AIRPORT",
            "SCHEDULED_DEPARTURE",
            "SCHEDULED_TIME",
            "DISTANCE"
        ]

        missing = [
            field for field in required_fields
            if field not in flight or flight[field] is None
        ]

        if missing:
            raise ValueError(
                f"Missing required fields: {missing}"
            )

        year = int(flight["YEAR"])
        month = int(flight["MONTH"])
        day = int(flight["DAY"])
        day_of_week = int(flight["DAY_OF_WEEK"])

        # Validate calendar date
        date(year, month, day)

        if not 1 <= day_of_week <= 7:
            raise ValueError(
                "DAY_OF_WEEK must be between 1 and 7."
            )

        airline = str(flight["AIRLINE"]).strip().upper()

        origin = str(
            flight["ORIGIN_AIRPORT"]
        ).strip().upper()

        destination = str(
            flight["DESTINATION_AIRPORT"]
        ).strip().upper()

        if not airline or not origin or not destination:
            raise ValueError(
                "Airline and airport codes cannot be empty."
            )

        scheduled_departure = float(
            flight["SCHEDULED_DEPARTURE"]
        )

        if not math.isfinite(scheduled_departure):
            raise ValueError(
                "Invalid scheduled departure."
            )

        if not scheduled_departure.is_integer():
            raise ValueError(
                "Scheduled departure must use HHMM format."
            )

        scheduled_departure = int(scheduled_departure)

        hours = scheduled_departure // 100
        minutes = scheduled_departure % 100

        if not (
            (0 <= hours <= 23 and 0 <= minutes <= 59)
            or scheduled_departure == 2400
        ):
            raise ValueError(
                "Invalid departure time. Use HHMM format."
            )

        scheduled_time = float(flight["SCHEDULED_TIME"])
        distance = float(flight["DISTANCE"])

        if not math.isfinite(scheduled_time) or scheduled_time <= 0:
            raise ValueError("SCHEDULED_TIME must be positive.")

        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("DISTANCE must be positive.")

        # Create DEP_HOUR exactly as during preprocessing
        dep_hour = math.floor(
            scheduled_departure / 100
        ) % 24

        # Create ROUTE exactly as during preprocessing
        route = origin + "_" + destination

        features = {

            "YEAR": year,
            "MONTH": month,
            "DAY": day,
            "DAY_OF_WEEK": day_of_week,

            "AIRLINE": airline,

            "ORIGIN_AIRPORT": origin,
            "DESTINATION_AIRPORT": destination,

            "SCHEDULED_DEPARTURE": scheduled_departure,
            "SCHEDULED_TIME": scheduled_time,

            "DISTANCE": distance,

            "DEP_HOUR": dep_hour,
            "ROUTE": route

        }

        return features

    # -------------------------------------------------
    # CREATE MODEL INPUT DATAFRAME
    # -------------------------------------------------

    @staticmethod
    def create_dataframe(features, bundle):

        required_features = bundle["features"]

        categorical_features = bundle[
            "categorical_features"
        ]

        missing = [
            col for col in required_features
            if col not in features
        ]

        if missing:
            raise ValueError(
                f"Missing model features: {missing}"
            )

        df = pd.DataFrame(
            [
                {
                    col: features[col]
                    for col in required_features
                }
            ]
        )

        # LightGBM categorical feature handling
        for col in categorical_features:

            df[col] = df[col].astype("category")

        return df

    # -------------------------------------------------
    # PREDICT ALL THREE OUTPUTS
    # -------------------------------------------------

    def predict(self, flight):

        features = self.prepare_input(flight)

        # Departure delay prediction
        X_departure = self.create_dataframe(
            features,
            self.departure_bundle
        )

        departure_prediction = float(
            self.departure_model.predict(
                X_departure
            )[0]
        )

        # Arrival delay prediction
        X_arrival = self.create_dataframe(
            features,
            self.arrival_bundle
        )

        arrival_prediction = float(
            self.arrival_model.predict(
                X_arrival
            )[0]
        )

        # Flight risk prediction
        X_risk = self.create_dataframe(
            features,
            self.risk_bundle
        )

        risk_probability = float(
            self.risk_model.predict_proba(
                X_risk
            )[0][1]
        )

        risk_class = (
            "HIGH_RISK"
            if risk_probability >= self.risk_threshold
            else "NORMAL_RISK"
        )

        return {

            "departure_delay_minutes": round(
                departure_prediction, 2
            ),

            "arrival_delay_minutes": round(
                arrival_prediction, 2
            ),

            "flight_risk": {

                "probability": round(
                    risk_probability, 6
                ),

                "probability_percent": round(
                    risk_probability * 100, 2
                ),

                "threshold": round(
                    self.risk_threshold, 10
                ),

                "classification": risk_class

            }

        }


# =====================================================
# BACKEND-FRIENDLY PREDICTION FUNCTION
# =====================================================

_predictor = None


def predict_flight(flight):

    global _predictor

    if _predictor is None:
        _predictor = FlightPredictor()

    return _predictor.predict(flight)


# =====================================================
# STANDALONE EXECUTION
# =====================================================

if __name__ == "__main__":

    predictor = FlightPredictor()

    sample_flight = {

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

    result = predictor.predict(sample_flight)

    print("\nFLIGHT PREDICTION RESULT")
    print("========================")

    for key, value in result.items():

        print(f"{key}: {value}")