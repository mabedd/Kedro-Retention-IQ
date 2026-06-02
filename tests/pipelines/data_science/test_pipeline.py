import pandas as pd
from sklearn.linear_model import LogisticRegression

from retention_iq.pipelines.data_science.nodes import score_customers, split_data


class TestSplitData:
    def test_split_respects_test_size(self):
        features = pd.DataFrame(
            {
                "Churn": [0] * 80 + [1] * 20,
                "tenure": range(100),
                "MonthlyCharges": range(100),
            }
        )
        parameters = {"test_size": 0.2, "random_state": 42}

        X_train, X_test, y_train, y_test = split_data(features, parameters)

        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20


class TestScoreCustomers:
    def test_scores_sorted_and_at_risk_flagged(self):
        cleaned = pd.DataFrame({"customerID": ["A", "B", "C"]})
        features = pd.DataFrame(
            {
                "Churn": [0, 1, 0],
                "feature_a": [0.0, 1.0, 0.5],
            }
        )
        model = LogisticRegression()
        model.fit(features.drop(columns=["Churn"]), features["Churn"])
        parameters = {"risk_threshold": 0.0}

        scores = score_customers(cleaned, features, model, parameters)

        assert set(scores["customerID"]) == set(cleaned["customerID"])
        assert scores["churn_probability"].is_monotonic_decreasing
        assert scores["at_risk"].dtype == bool
        assert scores["at_risk"].all()
