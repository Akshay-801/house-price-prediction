import numpy as np
import pandas as pd
from pathlib import Path
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "Housing.csv"
MODEL_FILE = Path(__file__).parent / "house_price_model.joblib"

NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
CATEGORICAL_FEATURES = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
    "furnishingstatus",
]


def load_data(csv_path: Path = DATA_FILE) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(random_state=42, n_estimators=100, n_jobs=-1)),
        ]
    )

    return pipeline


def train_model(csv_path: Path = DATA_FILE, model_path: Path = MODEL_FILE) -> Pipeline:
    df = load_data(csv_path)
    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print_evaluation(y_test, y_pred)

    dump(pipeline, model_path)
    print(f"Saved trained model to {model_path}")
    return pipeline


def print_evaluation(y_true: pd.Series, y_pred: pd.Series) -> None:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("Evaluation metrics")
    print("------------------")
    print(f"Mean Absolute Error: {mae:,.2f}")
    print(f"Root Mean Squared Error: {rmse:,.2f}")
    print(f"R^2 Score: {r2:.4f}")


def load_model(model_path: Path = MODEL_FILE) -> Pipeline:
    return load(model_path)


def predict_price(model: Pipeline, sample: dict) -> float:
    df = pd.DataFrame([sample])
    return float(model.predict(df)[0])


if __name__ == "__main__":
    train_model()
