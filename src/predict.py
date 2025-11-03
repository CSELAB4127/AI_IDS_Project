import joblib
import pandas as pd

def predict_intrusion(sample):
    model = joblib.load("models/trained_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    
    sample_scaled = scaler.transform([sample])
    prediction = model.predict(sample_scaled)
    
    result = "Attack Detected" if prediction[0] == 1 else "Normal Traffic"
    return result

# Example usage
if __name__ == "__main__":
    # Dummy sample with same feature order as training set
    sample = [0.1, 0.3, 0.0, 12.4, 3.2, 0.0, 1.0, 0.5, 0.0, 1.0]  # Example
    print(predict_intrusion(sample))
