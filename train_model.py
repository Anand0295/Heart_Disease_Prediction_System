"""Train and compare Logistic Regression, Random Forest, and XGBoost on Kaggle UCI Heart Disease data."""

from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATASET_PATH = Path(__file__).resolve().parent / "heart.csv"
BUNDLE_PATH = Path(__file__).resolve().parent / "heart_models_bundle.joblib"
PICKLE_BUNDLE_PATH = Path(__file__).resolve().parent / "heart_models_bundle.pkl"
COMPARISON_PATH = Path(__file__).resolve().parent / "model_comparison.csv"

FEATURE_COLUMNS = [
    "age",
    "sex",
    "dataset",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

NUMERIC_FEATURE_COLUMNS = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CATEGORICAL_FEATURE_COLUMNS = [
    "sex",
    "dataset",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal",
]

LABELS = {
    0: "Low Risk (No Heart Disease)",
    1: "High Risk (Heart Disease)",
}


def prepare_dataset(csv_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load heart.csv, drop duplicates, normalize dtypes cleanly, and create binary target."""
    df = pd.read_csv(csv_path)
    print(f"[Data] Loaded {csv_path.name} with shape: {df.shape}")
    print("\n[Data] Column dtypes before cleaning:")
    print(df.dtypes)
    print("\n[Data] Missing values per column:")
    print(df.isnull().sum())

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\n[Data] Removed {before_dedup - len(df)} duplicate rows -> shape: {df.shape}")

    # Enforce consistent numeric dtypes without silent object coercion
    for col in NUMERIC_FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Normalize object/bool categorical columns cleanly to string while preserving NaNs
    for col in CATEGORICAL_FEATURE_COLUMNS:
        series = df[col].astype("object")
        clean_vals = [
            np.nan if pd.isna(val) else str(val).strip()
            for val in series
        ]
        df[col] = pd.Series(clean_vals, index=df.index, dtype="object")

    # Binarize target: num == 0 -> 0 (No Heart Disease), num > 0 -> 1 (Heart Disease)
    df["target"] = (pd.to_numeric(df["num"], errors="coerce").fillna(0) > 0).astype(int)
    return df


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation+scaling and categorical imputation+OHE."""
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ]
    )


def train_and_save_models(
    csv_path: Path = DATASET_PATH,
    bundle_path: Path = BUNDLE_PATH,
    pickle_path: Path = PICKLE_BUNDLE_PATH,
    comparison_path: Path = COMPARISON_PATH,
) -> dict:
    """Split data, train baseline LogReg + RandomForest + XGBoost, compare metrics, and save bundle."""
    df = prepare_dataset(csv_path)

    X = df[FEATURE_COLUMNS]
    y = df["target"]

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    num_cols = Xtrain.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = Xtrain.select_dtypes(exclude=["number"]).columns.tolist()

    # Model progression: Baseline Logistic Regression -> Random Forest -> XGBoost
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            eval_metric="logloss",
        ),
    }

    trained_pipelines = {}
    comparison_rows = []
    confusion_matrices = {}

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(num_cols, cat_cols)),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(Xtrain, ytrain)
        ypred = pipeline.predict(Xtest)

        train_acc = float(pipeline.score(Xtrain, ytrain))
        test_acc = float(accuracy_score(ytest, ypred))
        prec = float(precision_score(ytest, ypred))
        rec = float(recall_score(ytest, ypred))
        f1 = float(f1_score(ytest, ypred))
        cm = confusion_matrix(ytest, ypred)

        trained_pipelines[model_name] = pipeline
        confusion_matrices[model_name] = cm
        comparison_rows.append(
            {
                "Model": model_name,
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1 Score": round(f1, 4),
            }
        )

        print(f"\n=== {model_name} ===")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
        print(f"Precision: {prec:.4f} | Recall: {rec:.4f} | F1 Score: {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(classification_report(ytest, ypred, target_names=[LABELS[0], LABELS[1]]))

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(by=["Recall", "F1 Score", "Test Accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    comparison_df.to_csv(comparison_path, index=False)

    print("\n=== Model Evaluation Comparison ===")
    print(comparison_df.to_string(index=False))

    best_model_name = str(comparison_df.iloc[0]["Model"])

    bundle = {
        "pipelines": trained_pipelines,
        "best_model_name": best_model_name,
        "metrics": comparison_df.to_dict(orient="records"),
        "confusion_matrices": confusion_matrices,
        "features": FEATURE_COLUMNS,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "labels": LABELS,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, bundle_path)
    with open(pickle_path, "wb") as file:
        pickle.dump(bundle, file)
    print(f"\n[Saved] Joblib bundle -> {bundle_path}")
    print(f"[Saved] Pickle bundle -> {pickle_path}")
    return bundle


if __name__ == "__main__":
    train_and_save_models()
