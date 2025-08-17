import io
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

def main(file_content: bytes, filename: str, target_column: str = None):
    # 1. Load dataset
    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(file_content))
    elif filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_content))
    else:
        raise ValueError("Unsupported file format")

    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least 2 columns (features + target)")

    # 2. Select target column
    if target_column is None:
        target_column = df.columns[-1]  # fallback
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")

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
    predictions = model.predict(X_test)

    # 6. Evaluate
    metrics = {
        "accuracy": accuracy_score(y_test, predictions)
    } if is_classification else {
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mean_squared_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }

    return {
        "predictions": predictions.tolist(),
        "target_column": target_column,
        "task": "classification" if is_classification else "regression",
        "metrics": metrics,
    }
