<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/kedro-org/kedro-brand-identity/main/horizontal/color/kedro-horizontal-color-on-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kedro-org/kedro-brand-identity/main/horizontal/color/kedro-horizontal-color-on-dark.svg">
    <img src="https://raw.githubusercontent.com/kedro-org/kedro-brand-identity/main/horizontal/color/kedro-horizontal-color-on-light.svg" alt="Kedro logo" width="320">
  </picture>
</p>

<h1 align="center">RetentionIQ</h1>

<p align="center">
  <strong>Customer churn prediction for subscription businesses</strong><br>
  Identify at-risk customers before they cancel — powered by a reproducible Kedro pipeline
</p>

<p align="center">
  <a href="https://kedro.org"><img src="https://img.shields.io/badge/powered_by-kedro-ffc900?logo=kedro&logoColor=black" alt="Powered by Kedro"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/sklearn-1.5-orange" alt="scikit-learn">
</p>

**RetentionIQ** is a customer churn prediction system for a telecom/subscription business. It identifies customers at risk of cancelling so a retention team can intervene early.

Built with [Kedro](https://kedro.org) 0.19 — a framework for reproducible, modular data science pipelines.

---

## Business problem

Subscription businesses lose revenue when customers churn. RetentionIQ:

1. Ingests customer account and usage data
2. Cleans and engineers ML-ready features
3. Trains a classifier on historical churn
4. Evaluates model quality (precision, recall, ROC AUC)
5. Produces a **ranked list of at-risk customers** for outreach

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Recall** | 0.79 | Catches ~79% of customers who will churn |
| **Precision** | 0.50 | ~50% of flagged customers actually churn |
| **ROC AUC** | 0.84 | Strong separation between churners and stayers |
| **At-risk customers** | 2,892 / 7,043 | Flagged at default threshold (0.5) |

The model prioritises **recall over precision** (`class_weight="balanced"`) — missing a churner is costlier than a false alarm for a retention campaign.

---

## Pipeline overview (Kedro Viz)

The diagram below mirrors what you see in **Kedro Viz** (`kedro viz`). Rectangles are datasets; rounded boxes are nodes (functions).

### Full pipeline (`__default__`)

```mermaid
flowchart LR
    subgraph raw["01_raw"]
        A[(telco_churn_raw<br/>7043 × 21)]
    end

    subgraph processing["data_processing"]
        B[clean_telco_data_node]
        C[engineer_features_node]
    end

    subgraph intermediate["02_intermediate / 04_feature"]
        D[(telco_churn_cleaned<br/>7043 × 21)]
        E[(telco_churn_features<br/>7043 × 31)]
    end

    subgraph science["data_science"]
        F[split_data_node]
        G[train_model_node]
        H[evaluate_model_node]
        I[score_customers_node]
    end

    subgraph model_io["05_model_input / 06_models"]
        X1[(X_train)]
        X2[(X_test)]
        Y1[(y_train)]
        Y2[(y_test)]
        M[(churn_model.pkl)]
    end

    subgraph outputs["07_model_output / 08_reporting"]
        R[(churn_metrics.json)]
        S[(churn_scores.csv<br/>2892 at-risk)]
    end

    P[[params:model_options]]

    A --> B --> D --> C --> E
    E --> F
    P --> F
    F --> X1 & X2 & Y1 & Y2
    X1 & Y1 --> G
    P --> G
    G --> M
    M & X2 & Y2 --> H --> R
    D & E & M --> I
    P --> I
    I --> S
```

### Pipeline split

| Pipeline | Nodes | Purpose |
|----------|-------|---------|
| `data_processing` | `clean_telco_data_node` → `engineer_features_node` | ETL + feature engineering |
| `data_science` | `split_data_node` → `train_model_node` → `evaluate_model_node` → `score_customers_node` | Train, evaluate, score |
| `__default__` | All of the above | Full end-to-end run |

### Interactive Kedro Viz

Launch the visual pipeline explorer in your browser:

```bash
source ../.venv/bin/activate   # from project root: kedro-tutorial/
cd retention-iq
kedro viz run
```

Open [http://127.0.0.1:4141](http://127.0.0.1:4141). You can click each node and dataset to inspect metadata, row counts, and column counts.

To build a static version (e.g. for deployment):

```bash
kedro viz build
# Output: build/ directory (gitignored — regenerate locally)
python -m http.server 4141 --directory build
```

---

## Project structure

```
retention-iq/
├── conf/
│   └── base/
│       ├── catalog.yml          # Dataset registry (paths, types)
│       └── parameters.yml       # Model & scoring config
├── data/
│   ├── 01_raw/                  # Source CSV (not committed)
│   ├── 02_intermediate/         # Cleaned data
│   ├── 04_feature/              # Model-ready features
│   ├── 05_model_input/          # Train/test splits
│   ├── 06_models/               # Saved model (.pkl)
│   ├── 07_model_output/         # Customer churn scores
│   └── 08_reporting/            # Metrics JSON
├── src/retention_iq/
│   ├── pipelines/
│   │   ├── data_processing/     # nodes.py + pipeline.py
│   │   └── data_science/        # nodes.py + pipeline.py
│   ├── pipeline_registry.py
│   └── settings.py
└── tests/
    └── pipelines/               # Unit tests per pipeline
```

---

## Data

**Source:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (7,043 customers, 21 columns).

Download into the raw layer:

```bash
curl -L -o data/01_raw/telco_customer_churn.csv \
  "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
```

Key columns: `customerID`, `tenure`, `Contract`, `MonthlyCharges`, `TotalCharges`, `Churn` (Yes/No).

---

## Setup

Requires **Python 3.9+**. Tested with Python 3.13.

```bash
# From kedro-tutorial/ (parent of retention-iq)
python3 -m venv .venv
source .venv/bin/activate

cd retention-iq
pip install -e ".[dev]"
```

> **Important:** Always activate the venv before running `kedro` or `pytest`. The project `pyproject.toml` configures pytest with coverage flags that require `pytest-cov` from dev dependencies.

### Spark (optional)

PySpark hooks are **disabled** in `settings.py` by default (`HOOKS = ()`). Re-enable when you install PySpark and need Spark datasets:

```python
from retention_iq.hooks import SparkHooks
HOOKS = (SparkHooks(),)
```

---

## Configuration

### Data catalog (`conf/base/catalog.yml`)

| Dataset | Layer | Type | Description |
|---------|-------|------|-------------|
| `telco_churn_raw` | 01_raw | CSV | Raw IBM telco data |
| `telco_churn_cleaned` | 02_intermediate | CSV | Fixed `TotalCharges` blanks |
| `telco_churn_features` | 04_feature | CSV | One-hot encoded, binary target |
| `X_train`, `X_test`, `y_train`, `y_test` | 05_model_input | CSV | Stratified 80/20 split |
| `churn_model` | 06_models | Pickle | Logistic regression classifier |
| `churn_metrics` | 08_reporting | JSON | Precision, recall, F1, ROC AUC |
| `churn_scores` | 07_model_output | CSV | All customers ranked by risk |

### Parameters (`conf/base/parameters.yml`)

```yaml
model_options:
  test_size: 0.2
  random_state: 42
  max_iter: 1000
  C: 1.0
  risk_threshold: 0.5   # customers above this → at_risk=True
```

Change `risk_threshold` to tune how aggressively customers are flagged, then re-run scoring:

```bash
kedro run --from-nodes score_customers_node
```

---

## Running the pipeline

```bash
source ../.venv/bin/activate
cd retention-iq

# Full pipeline (processing + science)
kedro run

# Individual pipelines
kedro run --pipeline data_processing
kedro run --pipeline data_science

# Re-run from a specific node (uses cached upstream outputs)
kedro run --from-nodes engineer_features_node
kedro run --from-nodes score_customers_node
```

### Inspect outputs

```bash
kedro ipython
```

```python
catalog.load("telco_churn_features").shape          # (7043, 31)
catalog.load("churn_metrics")                       # model metrics dict
scores = catalog.load("churn_scores")
scores.head(10)                                     # highest-risk customers
scores["at_risk"].value_counts()                    # True: 2892, False: 4151
```

---

## Pipeline details

### `data_processing`

| Node | Input | Output | Logic |
|------|-------|--------|-------|
| `clean_telco_data_node` | `telco_churn_raw` | `telco_churn_cleaned` | Parse `TotalCharges`; fill blanks with 0 |
| `engineer_features_node` | `telco_churn_cleaned` | `telco_churn_features` | Drop `customerID`; encode `Churn` 0/1; one-hot categoricals |

### `data_science`

| Node | Input | Output | Logic |
|------|-------|--------|-------|
| `split_data_node` | `telco_churn_features`, `params:model_options` | `X_train`, `X_test`, `y_train`, `y_test` | Stratified train/test split |
| `train_model_node` | `X_train`, `y_train`, `params:model_options` | `churn_model` | Logistic regression (balanced classes) |
| `evaluate_model_node` | `churn_model`, `X_test`, `y_test` | `churn_metrics` | Precision, recall, F1, ROC AUC |
| `score_customers_node` | `telco_churn_cleaned`, `telco_churn_features`, `churn_model`, `params:model_options` | `churn_scores` | Rank all customers by churn probability |

---

## Testing

Unit tests target **nodes as plain functions** (no Kedro session required):

```bash
source ../.venv/bin/activate
pytest tests/pipelines/ -v        # unit tests only
pytest tests/ -v                  # includes full kedro run integration test
```

| Test file | Covers |
|-----------|--------|
| `tests/pipelines/data_processing/test_pipeline.py` | `clean_telco_data` |
| `tests/pipelines/data_science/test_pipeline.py` | `split_data`, `score_customers` |
| `tests/test_run.py` | End-to-end `session.run()` |

---

## Kedro + FastAPI (serving)

Kedro handles **offline/batch** work (train, batch-score CSV). [FastAPI](https://fastapi.tiangolo.com) handles **online/real-time** predictions:

```
kedro run  →  churn_model.pkl  →  FastAPI loads at startup  →  POST /predict
```

Typical pattern:

```python
from kedro.framework.session import KedroSession

with KedroSession.create() as session:
    model = session.load_context().catalog.load("churn_model")
```

The API must apply the **same feature engineering** as `engineer_features` — extract shared logic into a module both Kedro nodes and FastAPI import, or save a sklearn `Pipeline` (preprocessor + model) as a single artifact.

| Mode | Tool | Output |
|------|------|--------|
| Batch | Kedro | `churn_scores.csv` for daily call lists |
| Real-time | FastAPI | JSON `{ "churn_probability": 0.73 }` per request |

---

## Commands cheat sheet

| Command | Description |
|---------|-------------|
| `kedro info` | Project & Kedro version |
| `kedro run` | Execute default pipeline |
| `kedro run --pipeline data_science` | Run one pipeline |
| `kedro run --from-nodes <node_name>` | Partial re-run |
| `kedro viz run` | Interactive pipeline graph |
| `kedro viz build` | Static viz in `build/` |
| `kedro ipython` | Explore catalog interactively |
| `kedro pipeline create <name>` | Scaffold new pipeline |
| `pytest tests/pipelines/ -v` | Run unit tests |

---

## License

This project uses the IBM Telco Customer Churn dataset for educational purposes. See [Kedro documentation](https://docs.kedro.org) for framework licensing.
