"""
Train and compare 3 models on the travel dataset, then save them.

Steps:
  1. Load data
  2. Split into train / test (stratified)
  3. Preprocess with a ColumnTransformer (impute + scale numbers, impute + one-hot categories)
  4. Train 3 models inside Pipelines:
        - Logistic Regression
        - Random Forest
        - Gradient Boosting
  5. Evaluate (5-fold CV on train + accuracy / F1 on test)
  6. Save every model + metrics.json, and mark the best model

Run:  python -m src.train
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "trips.csv"
MODELS_DIR = ROOT / "models"
SEED = 42

TARGET = "destination_type"
NUM_FEATURES = ["age", "budget_usd", "duration_days", "num_activities"]
CAT_FEATURES = ["season", "traveler_type", "interest", "climate_pref"]


def load_data():
    if not DATA_PATH.exists():
        from data.generate_data import main as generate
        generate()
    return pd.read_csv(DATA_PATH)


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUM_FEATURES),
        ("cat", categorical, CAT_FEATURES),
    ])


def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=SEED, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=SEED
        ),
    }


def main():
    df = load_data()
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")

    MODELS_DIR.mkdir(exist_ok=True)
    results = {}

    for name, estimator in get_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        results[name] = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        }
        joblib.dump(pipe, MODELS_DIR / f"{name}.joblib")

        print(f"=== {name} ===")
        print(json.dumps(results[name], indent=2))
        print(classification_report(y_test, y_pred))

    best = max(results, key=lambda m: results[m]["test_f1_macro"])
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": {"numeric": NUM_FEATURES, "categorical": CAT_FEATURES},
        "classes": sorted(y.unique().tolist()),
        "best_model": best,
        "models": results,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print("Summary (test F1 macro):")
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["test_f1_macro"]):
        print(f"  {name:<22} {r['test_f1_macro']:.4f}")
    print(f"\nBest model: {best}  -> saved all models in {MODELS_DIR}")


if __name__ == "__main__":
    main()
