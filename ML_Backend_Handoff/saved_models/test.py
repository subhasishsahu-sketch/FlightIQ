import joblib
import pandas as pd

    
# 1. Load the saved models
arrival_model = joblib.load("arrival_delay_model.joblib")
departure_model = joblib.load("departure_delay_l1_route_model.joblib")
risk_model = joblib.load("flight_risk_30min_model_v2.joblib")

# 2. Check what features (columns) the model expects
if hasattr(arrival_model, "feature_names_in_"):
    print("Expected columns:", arrival_model.feature_names_in_)

# 3. Prepare your input data matching the exact columns used during training
# Replace the dictionary keys and values with your actual flight data
sample_data = pd.DataFrame([{
    "feature_1": 10,
    "feature_2": 25
}])

# 4. Run predictions
prediction = arrival_model.predict(sample_data)
print("Predicted Arrival Delay:", prediction)
