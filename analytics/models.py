"""Death prediction for the landslide project.

Will an event kill anyone? Trained on data up to 2015, tested on 2016-2017,
using only what is known when the event is reported. Compared against a
"never deadly" guess and a simple rule.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    f1_score,
)
from typing import Dict, Any


def train_and_evaluate_severity_prediction_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Trains a predictive model for 'any fatality' P(fatalities > 0)
    using strictly pre-incident features with a time-based train/test split.
    Train: <= 2015, Test: 2016-2017.
    """
    df_clean = df.copy()
    df_clean["event_date"] = pd.to_datetime(df_clean["event_date"], errors="coerce")
    df_clean = df_clean.dropna(subset=["event_date", "latitude", "longitude"])

    # Target: 1 if fatality_count > 0 else 0. Events with no reported death
    # count are dropped: "not reported" is not the same as "nobody died".
    n_missing_target = int(df_clean["fatality_count"].isna().sum())
    df_clean = df_clean.dropna(subset=["fatality_count"])
    df_clean["target_fatal"] = (df_clean["fatality_count"] > 0).astype(int)

    # Feature space (Known at report time only)
    feature_cols = [
        "landslide_trigger",
        "landslide_category",
        "landslide_size",
        "landslide_setting",
        "location_accuracy",
        "is_southern_hemisphere",
        "event_month",
    ]

    for col in [
        "landslide_trigger",
        "landslide_category",
        "landslide_size",
        "landslide_setting",
        "location_accuracy",
    ]:
        df_clean[col] = (
            df_clean[col].fillna("unknown").astype(str).str.lower().str.strip()
        )

    df_clean["event_month"] = df_clean["event_date"].dt.month.fillna(6).astype(int)
    df_clean["is_southern_hemisphere"] = (df_clean["latitude"] < 0).astype(int)

    # One-hot encode categoricals
    X_raw = df_clean[feature_cols]
    X_encoded = pd.get_dummies(
        X_raw,
        columns=[
            "landslide_trigger",
            "landslide_category",
            "landslide_size",
            "landslide_setting",
            "location_accuracy",
        ],
        drop_first=True,
    )
    y = df_clean["target_fatal"].values

    # Time-based split
    train_mask = df_clean["event_date"].dt.year <= 2015
    test_mask = df_clean["event_date"].dt.year >= 2016

    X_train = X_encoded[train_mask]
    y_train = y[train_mask]
    X_test = X_encoded[test_mask]
    y_test = y[test_mask]

    # Baseline 1: Majority Class
    majority_pred = np.zeros(len(y_test))
    base_acc = np.mean(majority_pred == y_test)
    base_brier = brier_score_loss(y_test, majority_pred)

    # Baseline 2: Rule Baseline (Fatal if trigger == downpour or rain and size in [large, very_large])
    rule_pred = np.zeros(len(X_test))
    for i, (_, row) in enumerate(df_clean[test_mask].iterrows()):
        trig = row["landslide_trigger"]
        sz = row["landslide_size"]
        if trig in ["downpour", "tropical_cyclone", "monsoon"] or sz in [
            "large",
            "very_large",
            "catastrophic",
        ]:
            rule_pred[i] = 1.0

    rule_acc = np.mean((rule_pred > 0.5) == y_test)
    rule_auc = roc_auc_score(y_test, rule_pred) if len(np.unique(y_test)) > 1 else 0.5
    rule_f1 = f1_score(y_test, rule_pred > 0.5)

    # Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]
    lr_auc = roc_auc_score(y_test, lr_prob)
    lr_f1 = f1_score(y_test, lr_prob > 0.3)
    lr_brier = brier_score_loss(y_test, lr_prob)

    # Model 2: Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_auc = roc_auc_score(y_test, rf_prob)
    rf_f1 = f1_score(y_test, rf_prob > 0.3)
    rf_brier = brier_score_loss(y_test, rf_prob)

    # Feature Importance from Random Forest
    importances = rf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    top_features = {}
    for i in sorted_idx[:6]:
        top_features[X_encoded.columns[i]] = round(float(importances[i]), 4)

    return {
        "split_type": "Temporal (Train: <= 2015, Test: 2016-2017)",
        "rows_dropped_missing_fatality_count": n_missing_target,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_base_rate_fatal": round(float(np.mean(y_test)), 4),
        "majority_class_baseline": {
            "accuracy": round(float(base_acc), 4),
            "brier_score": round(float(base_brier), 4),
        },
        "heuristic_rule_baseline": {
            "roc_auc": round(float(rule_auc), 4),
            "f1_score": round(float(rule_f1), 4),
            "accuracy": round(float(rule_acc), 4),
        },
        "logistic_regression": {
            "roc_auc": round(float(lr_auc), 4),
            "f1_score": round(float(lr_f1), 4),
            "brier_score": round(float(lr_brier), 4),
        },
        "random_forest_ensemble": {
            "roc_auc": round(float(rf_auc), 4),
            "f1_score": round(float(rf_f1), 4),
            "brier_score": round(float(rf_brier), 4),
            "top_predictive_features": top_features,
        },
    }
