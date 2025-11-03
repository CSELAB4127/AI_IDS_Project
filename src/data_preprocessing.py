import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict, Any

def load_and_preprocess_data(dataset_path: str) -> Tuple[pd.DataFrame, pd.Series, StandardScaler, Dict[str, LabelEncoder]]:
    """
    Load and preprocess a network intrusion dataset.

    Steps:
    1. Verify dataset path.
    2. Load data with predefined column names.
    3. Encode categorical features.
    4. Standardize numeric features.

    Returns:
        X_scaled (pd.DataFrame): Scaled feature matrix
        y (pd.Series): Target labels
        scaler (StandardScaler): Fitted scaler object
        encoders (dict): Dictionary of fitted LabelEncoders for categorical columns
    """

    # --- Step 1: Validate dataset path ---
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")

    # --- Step 2: Define dataset column names ---
    column_names = [
        'duration','protocol_type','service','flag','src_bytes','dst_bytes','land',
        'wrong_fragment','urgent','hot','num_failed_logins','logged_in','num_compromised',
        'root_shell','su_attempted','num_root','num_file_creations','num_shells',
        'num_access_files','num_outbound_cmds','is_host_login','is_guest_login',
        'count','srv_count','serror_rate','srv_serror_rate','rerror_rate',
        'srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate',
        'dst_host_count','dst_host_srv_count','dst_host_same_srv_rate',
        'dst_host_diff_srv_rate','dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate',
        'dst_host_rerror_rate','dst_host_srv_rerror_rate',
        'attack','difficulty'
    ]

    # --- Step 3: Load dataset ---
    try:
        df = pd.read_csv(dataset_path, header=None, names=column_names)
    except Exception as e:
        raise ValueError(f"Failed to load dataset: {e}")

    # --- Step 4: Validate target column ---
    target_col = 'attack'
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found. Found columns: {df.columns.tolist()}")

    # --- Step 5: Split features and target ---
    X = df.drop(columns=[target_col, 'difficulty'], errors='ignore')
    y = df[target_col]

    # --- Step 6: Encode categorical columns ---
    categorical_cols = ['protocol_type', 'service', 'flag']
    encoders: Dict[str, LabelEncoder] = {}

    for col in categorical_cols:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
        else:
            print(f"[WARNING] Column '{col}' not found — skipping encoding.")

    # --- Step 7: Convert to numeric and scale ---
    try:
        X = X.apply(pd.to_numeric, errors='raise')
    except Exception as e:
        raise ValueError(f"Non-numeric value found during conversion: {e}")

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )

    print(f"[INFO] Data loaded successfully — shape: {X_scaled.shape}")

    return X_scaled, y, scaler, encoders
