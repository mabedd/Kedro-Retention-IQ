import pandas as pd

from retention_iq.pipelines.data_processing.nodes import clean_telco_data


class TestCleanTelcoData:
    def test_blank_total_charges_become_zero(self):
        raw = pd.DataFrame(
            {
                "customerID": ["001"],
                "TotalCharges": [""],
                "Churn": ["No"],
            }
        )

        result = clean_telco_data(raw)

        assert result["TotalCharges"].iloc[0] == 0.0
        assert result["TotalCharges"].isna().sum() == 0

    def test_valid_total_charges_unchanged(self):
        raw = pd.DataFrame(
            {
                "customerID": ["002"],
                "TotalCharges": ["108.15"],
                "Churn": ["Yes"],
            }
        )

        result = clean_telco_data(raw)

        assert result["TotalCharges"].iloc[0] == 108.15
