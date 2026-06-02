import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


def split_data(
    telco_churn_features: pd.DataFrame, parameters: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features into train and test sets."""
    test_size = parameters["test_size"]
    random_state = parameters["random_state"]

    X = telco_churn_features.drop(columns=["Churn"])
    y = telco_churn_features["Churn"]

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_model(
    X_train: pd.DataFrame, y_train: pd.Series, parameters: dict
) -> LogisticRegression:
    """Train a logistic regression churn classifier."""
    model = LogisticRegression(
        max_iter=parameters["max_iter"],
        C=parameters["C"],
        class_weight="balanced",  # helps with imbalanced churn (~27%)
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    churn_model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Evaluate model and return metrics for the retention team."""
    y_pred = churn_model.predict(X_test)
    y_proba = churn_model.predict_proba(X_test)[:, 1]

    return {
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

def score_customers(
    telco_churn_cleaned: pd.DataFrame,
    telco_churn_features: pd.DataFrame,
    churn_model: LogisticRegression,
    parameters: dict,
) -> pd.DataFrame:
    """Score all customers and rank by churn risk."""
    X = telco_churn_features.drop(columns=["Churn"])
    probabilities = churn_model.predict_proba(X)[:, 1]

    scores = pd.DataFrame(
        {
            "customerID": telco_churn_cleaned["customerID"],
            "churn_probability": probabilities,
        }
    )
    threshold = parameters["risk_threshold"]
    scores["at_risk"] = scores["churn_probability"] >= threshold

    return scores.sort_values("churn_probability", ascending=False)
