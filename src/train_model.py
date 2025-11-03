import os
import logging
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_and_preprocess_data

def main():
    # --- Logging setup ---
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # --- Paths ---
    base_dir = "D:\\AI_IDS_Project"
    dataset_path = os.path.join(base_dir, "data", "nsl_kdd.csv")
    models_dir = os.path.join(base_dir, "models")

    # Ensure models directory exists
    os.makedirs(models_dir, exist_ok=True)

    # --- Load and preprocess ---
    logging.info("Loading and preprocessing dataset...")
    X, y, scaler, encoders = load_and_preprocess_data(dataset_path)

    # --- Train/test split ---
    logging.info("Splitting into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Train model ---
    logging.info("Training RandomForest model...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    # --- Evaluate ---
    score = clf.score(X_test, y_test)
    logging.info(f"✅ Model test accuracy: {score:.4f}")

    # --- Save model, scaler, and encoders separately ---
    joblib.dump(clf, os.path.join(models_dir, "rf_model.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(models_dir, "encoders.pkl"))

    logging.info(f"✅ Saved model to: {os.path.join(models_dir, 'rf_model.pkl')}")
    logging.info(f"✅ Saved scaler to: {os.path.join(models_dir, 'scaler.pkl')}")
    logging.info(f"✅ Saved encoders to: {os.path.join(models_dir, 'encoders.pkl')}")

if __name__ == "__main__":
    main()
