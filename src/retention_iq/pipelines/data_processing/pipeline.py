from kedro.pipeline import Pipeline, node
from .nodes import clean_telco_data, engineer_features

def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=clean_telco_data,
                inputs="telco_churn_raw",
                outputs="telco_churn_cleaned",
                name="clean_telco_data_node",
            ),
            node(
                func=engineer_features,
                inputs="telco_churn_cleaned",
                outputs="telco_churn_features",
                name="engineer_features_node",
            ),
        ]
    )
