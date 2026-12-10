# ML Pipeline — Retail Sales Prediction

End-to-end machine learning pipeline for retail sales forecasting. Compares multiple scaling/transform methods across several model families, with automated EDA, quality gates, and CI/CD.

---

## Project Structure
```
project/
├── data/
│ ├── 1_raw/ # Raw input data (never committed)
│ │ └── .xlsx
│ ├── 2_interim/ # Cleaned/intermediate data (never committed)
│ │ └── interim_cleaned.csv
│ └── 3_processed/ # Scaled feature matrices (never committed)
│ └── 4_sample_data/ # sample_data.csv (committed)
│ ├── X_train_standard.npy
│ ├── X_train_robust.npy
│ ├── X_train_minmax.npy
│ └── X_train_pca.npy
├── results/
│ └── best_pipeline/ # Serialize Best Pipeline
│ │  ├── meta.json
│ │  ├── pipeline.joblib
│ └── images/ # All notebook outputs
│ │  ├── missingness_heatmap.png
│ │  ├── target_distribution.png
│ │  ├── feature_distributions.png
│ │  ├── feature_boxplots.png
│ │  ├── correlation_matrix.png
│ │  ├── scatter_matrix.png
│ │  ├── raw_vs_scaled_.png
│ │  ├── correlation_*.png
│ │  ├── cross_method_comparison.png
│ │  ├── model_comparison_bars.png
│ │  ├── model_comparison_radar.png
│ │  ├── learning_curves.png
│ ├── comparison_summary.csv # Model × method performance table
│ ├── final_report.json # Full run metadata + metrics
│ ├── output_data_dictionary.csv
│ ├── dtype_summary.csv
│ ├── quality_report.md
│ ├── statistical_tests.csv
│ └── results_discussion.md
├── notebooks/
│ ├── 1_data_exploration.ipynb
│ ├── 2_distribution_analysis.ipynb
│ └── 3_results_discussion.ipynb
├── src/ # Pipeline modules
├── config/ # YAML/JSON config files
├── tests/ # Unit tests
├── main.py # Entry point
├── predict.py
├── requirements.txt
├── .pre-commit-config.yaml
├── .gitattributes
├── .gitignore
├── .dockerignore
├── docker-compose.yml
├── Dockerfile
└── .github/workflows/ci-cd.yml
```

---

## Quick Start

### Prerequisites

- Python ≥ 3.13
- Git
- [Jupyter](https://jupyter.org/) (for notebooks)


### Setup

```bash
# 1. Clone
git clone https://github.com/bky201/Data-Analysis-study.git
cd Data-Analysis-study

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install pre-commit hooks
pre-commit install

# 5. Create data directories
mkdir -p data/1_raw data/2_interim data/3_processed
mkdir -p results/images

# 6. Place raw .xlsx files in data/1_raw/
```

### Run the Pipeline

```bash
# Full pipeline (train + evaluate all methods)
python main.py

# Smoke test (quick validation, sample data only)
python main.py --smoke

# Use an alternate config
python main.py --config config/config.yaml
```

### Run Notebooks (in order)

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/1_data_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/2_distribution_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/3_results_discussion.ipynb
```

### Pipeline Stages

| Stage | Input | Output | Description |
| :--- | :--- | :--- | :--- |
| 1. EDA | data/ 1_raw/ *.csv | results/ images/* | Structure, missingness, leakage scan, quality report |
| 2. Preprocessing | data/ 2_interim/ interim_cleaned.csv | data/ 3_processed/ X_train_{method}.npy | Apply scaling methods: standard, robust, minmax, PCA |
| 3. Distribution Analysis | data/ 3_processed/ *.npy | results/ images/ raw_vs_scaled_*.png | Raw vs. scaled comparison, correlation, KS tests |
| 4. Model Training | data/ 3_processed/ *.npy | results/ final_report.json | Train models per method, compute metrics |
| 5. Results & Discussion | results/ comparison_summary.csv | results/ images/ results_discussion.md | Model comparison, statistical tests, recommendations |





### Visualization Gallery
- Key figures from the EDA and results notebooks. Full-resolution images in results/images/.

#### Data Quality

#### 1. `Missing-Value Heatmap`

![Missing-Value Heatmap](./results/images/missingness_heatmap.png)

 fig-1. Column-wise null proportions



#### 2. `Target Distribution`

![Target Distribution](./results/images/target_distribution.png)

fig-2. Target: Sales units (regression, n_unique ≈ 5658)



#### 3. `Feature Distributions`

![Feature Distributions](./results/images/Histograms_feature_distributions.png)

fig-3. Histograms with mean/median lines



#### 4. `Feature Boxplots (Outliers)`

![Feature Boxplots](./results/images/feature_boxplots.png)

fig-4. IQR-based outlier detection per feature


#### Relationships & Leakage

 #### 1. `Correlation Matrix`

![Correlation Matrix](./results/images/correlation_matrix.png)

fig-5. Pairwise feature correlations



#### 2. `Scatter Matrix (Top-5 vs Target)`

![Scatter Matrix](./results/images/scatter_matrix.png)

fig-6. Top-5 features by |r| with target



#### Scaling Comparison

#### 1. `Raw vs. Scaled (Standard)`

![Raw vs. Scaled](./results/images/raw_vs_scaled_standard.png)

fig-7. Distribution shift after z-score


#### 2. `Cross-Method Comparison`

![Cross-Method](./results/images/cross_method_comparison.png)

fig-8. Mean value per feature by method


#### Model Performance

#### 1. `Model Comparison (Bar)`

![Model Comparison bar](./results/images/model_comparison_bars.png)

fig-9. Per-metric comparison across methods


#### 2. `Model Comparison (Radar)`

![Model Comparison Radar](./results/images/model_comparison_radar.png)

fig-10. Multi-metric radar overlay


#### 3. `Learning Curves (Per-Fold)`

![Learning Curves](./results/images/learning_curves.png)

fig-11. Per-fold stability by method`


### Scaling Methods Compared

| Method | Description |
| :--- | :--- |
| standard | Z-score normalization (zero mean, unit variance) |
| robust | Median/IQR scaling (resistant to outliers) |
| minmax | Min-Max scaling to [0, 1] |

### Dimensionality Reduction Methods Compared

| Method | Description |
| :--- | :--- |
| Gaussian | Gaussian Random Projection |
| Sparse | Sparse Random Projection |
| Autoencoder (Neural Network) | Non-linear dimensionality reduction via a PyTorch neural network |
| pca | Principal Component Analysis |
| svd | Truncated Singular Value Decomposition |


### Models Compared
| Model | Family |
| :--- | :--- |
| XGBoost | Gradient Boosting |
| Random Forest | Ensemble (Bagging) |
| MLP | feedforward artificial neural network |


### Configuration
Pipeline behavior is controlled via YAML config files in `config/`:

```bash
# config/config.yaml
data:
  raw_path: "data/1_raw/salesworkload.xlsx"
  interim_path: "data/2_interim/"
  processed_path: "data/3_processed/"
  sample_path: "data/4_sample/"
  target_column: "SalesUnits"

cleaning:
  drop_columns: ['Customer']
  min_unique_threshold: 2
  max_missing_ratio: 0.5

imputation:
  n_imputations: 2
  max_iter: 2
  tol: 0.001

scaling:
  methods: [minmax, standard, robust]

dim_reduction:
  methods: [pca, svd, Gaussian, Sparse, autoencoder]
  n_components: 8
  autoencoder:
    hidden_dims: [64, 32]
    epochs: 30
    lr: 0.001
    batch_size: 256
    patience: 10
    min_delta: 1.0e-4
    val_fraction: 0.1
    max_train_rows: 2000

models:
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
    random_state: 42
  random_forest:
    n_estimators: 100
    max_depth: 15
    random_state: 42
  mlp:
    hidden_layer_sizes: [128, 64]
    activation: relu
    max_iter: 500
    learning_rate_init: 0.001
    random_state: 42

evaluation:
  test_size: 0.2
  random_state: 42
```

#### Pre-commit (local, per-commit)
| Hook | Purpose |
| :--- | :--- |
| trailing-whitespace | Strip trailing spaces |
| end-of-file-fixer | Ensure EOF newline |
| check-yaml | Validate YAML syntax |
| check-added-large-files | Block files > 500 KB |
| detect-secrets | Scan for hardcoded secrets |
| gitleaks | Git-history secret scan |
| nbstripout | Strip notebook outputs (keep errors only) |
| flake8 | Syntax errors (E9, F63, F7, F82) |
| local-pytest-coverage | Run tests; block if coverage < 80% |


### CI (GitHub Actions)
| Job | Gate | Timeout |
| :--- | :--- | :--- |
| code-quality | flake8 syntax check | 5 min |
| test | Unit tests + smoke + secret scan | 10 min |
| docker-validation |Dockerfile builds successfully | 15 min |
| train-and-evaluate | Full pipeline + R² ≥ 0.70 quality gate | 60 min |

- Triggers: push to main/master/develop, pull requests, weekly cron (Mon 02:00 UTC), manual dispatch.

### Data Quality
The EDA notebook (1_data_exploration.ipynb) produces:

- Data dictionary (output_data_dictionary.csv) — dtype, nulls, unique count, min/max/mean per column
- Quality report (quality_report.md) — missingness patterns, duplicates, outliers, leakage scan, preprocessing plan
- Visualizations — missingness heatmap, target distribution, feature histograms, boxplots, correlation matrix, scatter matrix


### Outputs
#### Model Comparison
See `results/comparison_summary.csv`:

| method | model | r2 | rmse | mae |
| :--- | :--- | :--- | :--- | :--- |
| standard | xgb | ... | ... | ... |
| standard | lgb | ... | ... | ... |
| robust | xgb | ... | ... | ... |
| ... | ... | ... | ... | ... |


### Quality Gates
- Threshold: R² ≥ 0.70
- Status: (populated from `results/final_report.json`)

### Statistical Tests
See `results/statistical_tests.csv` for pairwise Wilcoxon signed-rank tests.

### Data Quality Summary
See `results/quality_report.md` for:

- Missingness patterns & preprocessing plan
- Duplicate analysis (composite key: StoreID + Dept_ID + MonthYear)
- Outlier detection (IQR method)
- Leakage scan results

### Data Dictionary
See `results/output_data_dictionary.csv`. Key columns:

| column | dtype | n_unique | n_null | null_pct | sample | min | max | mean | std |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| MonthYear | str | 10 | 0 | 0.0 | 10.2016 | N/A | N/A | N/A | N/A |
| Time index | float64 | 9 | 8 | 0.1 | 1.0 | 1.0 | 9.0 | 5.0 | 2.5822
| Country | str | 11 | 8 | 0.1 | United Kingdom | N/A | N/A | N/A | N/A |
| StoreID | float64 | 50 | 8 | 0.1 | 88253.0 | 12227.0 | 98422.0 | 61995.22 | 29924.5816 |
| City | str | 50 | 8 | 0.1 | London (I) | N/A | N/A | N/A | N/A |
| Dept_ID | float64 | 17 | 8 | 0.1 | 1.0 | 1.0 | 18.0 | 9.4706 | 5.3374 |
| Dept. Name | str | 17 | 8 | 0.1 | Dry | N/A | N/A | N/A | N/A |
| HoursOwn | object | 3505 | 8 | 0.1 | 3184.764 | N/A | N/A | N/A | N/A |
| HoursLease | float64 | 223 | 8 | 0.1 | 0.0 | 0.0 | 3984.0 | 22.0361 | 133.2995 |
| Sales units | float64 | 5658 | 8 | 0.1 | 398560.0 | 0.0 | 11242955.0 | 1076470.7144 | 1728113.2248 |
| Turnover | float64 | 5904 | 8 | 0.1 | 1226244.0 | 0.0 | 42717390.0 | 3721392.9431 | 6003380.2925 |
| Customer | float64 | 0 | 7658 | 100.0 | N/A |  |  |  |  |
| Area (m2) | object | 2826 | 8 | 0.1 | 953.04 | N/A | N/A | N/A | N/A |
| Opening hours | str | 3 | 8 | 0.1 | Type A | N/A | N/A | N/A | N/A |



### results/final_report.json

```sh
{
  "best_pipeline": {
    "scaling": "robust",
    "reduction": "pca",
    "model": "xgboost",
    "r2_test": 0.9971565326969678,
    "rmse_test": 91880.55897413386,
    "r2_ci": [
      0.948423235846666,
      0.9830923719267437
    ],
    "diagnosis": "GOOD_FIT"
  },
  "runner_up": {
    "scaling": "minmax",
    "reduction": "pca",
    "model": "xgboost",
    "r2_test": 0.9970519491961078,
    "rmse_test": 93554.99740208568,
    "diagnosis": "GOOD_FIT"
  },
  "statistical_test": {
    "t_stat": 1.657791935904656,
    "p_value": 0.11958864833719816,
    "significant": "False",
    "ci_95": [
      -0.0005566448708519774,
      0.004346424429035729
    ]
  }
}
```

### results/results_discussion.md
Auto-generated discussion with:

- Best/worst method identification
- Statistical significance tests (Wilcoxon / bootstrap CI)
- Actionable recommendations

### Testing

```bash
# Run all tests
pytest tests/ -m "not slow" --cov=src --cov-report=term-missing

# Run only fast tests
pytest tests/ -m "not slow"

# Run a single test
pytest tests/test_main.py::test_main_smoke_mode_produces_artifacts -v
```

### Docker

```bash
# Build
docker build -t data-pipeline-service:test .

# Run
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/results:/app/results \
  -e DB_HOST=... \
  -e DB_PASSWORD=... \
  data-pipeline-service:test
```

### Docker Compose

```bash
# First time (train + predict):
docker compose --profile training up

# Subsequent runs (predict only, artifacts already in ./results/):
docker compose up pipeline-predictor

# Run only the trainer
docker compose --profile training up pipeline-trainer

# Rebuild image + run
docker compose --profile training build && docker compose --profile training up
```

### Environment Variables (Secrets)

| Variable | Purpose | Set via |
| :--- | :--- | :--- |
| DB_HOST | Database host | GitHub Secrets / .env |
| DB_PASSWORD | Database password | GitHub Secrets / .env |
| S3_BUCKET | (reserved) | GitHub Secrets |

- `⚠️ Never hardcode secrets in code or commit .env files.`

### Contributing
1. Fork and clone the repository
2. Create a feature branch: git checkout -b feat/descriptive-name
3. Make changes — pre-commit hooks run automatically on git commit
4. Push and open a PR — CI runs all four jobs
5. All checks must pass before merge

### Branching Model
| Branch | Purpose |
| :--- | :--- |
| `main` | Production / release |
| `develop` | Integration |
| `feat/*` | New features |
| `fix/*` | Bug fixes |


### Troubleshooting
| Issue | Fix |
| :--- | :--- |
| check-added-large-files fails | Add file to .gitignore or use git lfs track |
| nbstripout — "No valid notebook detected" | Remove empty/invalid .ipynb files |
| CalledProcessError on commit | Run git add . before committing (absorbs auto-fixes) |
| ModuleNotFoundError in CI | Add missing package to requirements.txt |
| Pylance ExtensionArray warnings | Wrap with np.asarray(...) or .to_numpy() |
| KeyError on column name | Verify exact column name: print(df.columns.tolist()) |


### Roadmap
```
[ ] Temporal validation (time-based train/test split instead of random)
[ ] Hyperparameter tuning (Optuna / Optuna-integrated CI)
[ ] Model registry integration (MLflow)
[ ] Automated retraining on data drift detection
[ ] API endpoint for predictions (FastAPI)
[ ] Feature store integration (Feast)
[ ] Multi-seed ensemble for final predictions
```

### Acknowledgments
- scikit-learn — preprocessing & model APIs
- XGBoost / LightGBM — gradient boosting
- seaborn — visualization
- nbdime — notebook diffing
- pre-commit — git hook framework
