import argparse
import pickle
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score


MODEL_PATH = Path("models/model.pkl")
PREPROCESSOR_PATH = Path("models/preprocessor.pkl")


def train_model(data_path: str, target_column: str = None):
    # 1. Load dataset
    try:    
        if data_path.endswith(".csv"):
            df = pd.read_csv(data_path)
        elif data_path.endswith((".xlsx", ".xls")):
            df = pd.read_excel(data_path)
        elif data_path.endswith(".parquet"):
            df = pd.read_parquet(data_path)
        else:
            raise TypeError("File format is not supported.")
    except (FileNotFoundError, ValueError) as e:
        raise TypeError(f"Failed to read file: {e}")
    
    
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least 2 columns (features + target).")

    # 2. Select target column
    if target_column is None:
        target_column = df.columns[-1]  # fallback
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # 3. Encode categorical features
    X = pd.get_dummies(X)

    # Encode target if classification
    is_classification = y.dtype == "object" or y.nunique() < 20
    if is_classification:
        le = LabelEncoder()
        y = le.fit_transform(y)

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42) if is_classification else RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 6. Evaluate
    predictions = model.predict(X_test)
    metrics = (
        {"accuracy": accuracy_score(y_test, predictions)}
        if is_classification
        else {
            "mae": mean_absolute_error(y_test, predictions),
            "mse": mean_squared_error(y_test, predictions),
            "r2": r2_score(y_test, predictions),
        }
    )

    # 7. Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"✅ Model trained and saved to {MODEL_PATH}")
    print(f"📊 Metrics: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML model on dataset")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset (CSV or Parquet)")
    parser.add_argument("--target", type=str, default=None, help="Target column name (default: last column)")
    args = parser.parse_args()

    train_model(args.data, target_column=args.target)
