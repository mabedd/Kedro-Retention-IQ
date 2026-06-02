from kedro.pipeline import Pipeline, node

from .nodes import evaluate_model, split_data, train_model, score_customers


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=split_data,
                inputs=["telco_churn_features", "params:model_options"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_data_node",
            ),
            node(
                func=train_model,
                inputs=["X_train", "y_train", "params:model_options"],
                outputs="churn_model",
                name="train_model_node",
            ),
            node(
                func=evaluate_model,
                inputs=["churn_model", "X_test", "y_test"],
                outputs="churn_metrics",
                name="evaluate_model_node",
            ),
            node(
    func=score_customers,
    inputs=[
        "telco_churn_cleaned",
        "telco_churn_features",
        "churn_model",
        "params:model_options",
    ],
    outputs="churn_scores",
    name="score_customers_node",
),
        ]
    )
