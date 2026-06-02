import pandas as pd
def clean_telco_data(telco_churn_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean raw telco churn data."""
    df = telco_churn_raw.copy()
    # TotalCharges is blank for some new customers (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df

def engineer_features(telco_churn_cleaned: pd.DataFrame) -> pd.DataFrame:
    """Prepare model-ready features from cleaned telco data."""
    df = telco_churn_cleaned.copy()
    # ID isn't predictive — drop it
    df = df.drop(columns=["customerID"])
    # Binary target: Yes=1, No=0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    # One-hot encode remaining categoricals (drop_first avoids multicollinearity)
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df
