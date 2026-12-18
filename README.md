# Boosting Emotions with XGBoost

**Classifying Student Depression Status**

DS 171 Supervised Machine Learning Capstone · de Castro, Goyena, and Gulleban

This project investigates how effectively XGBoost can classify recorded student depression labels using demographic, academic, lifestyle, financial, and health-related predictors. We compare XGBoost with Logistic Regression and a majority-class baseline, test the effect of removing selected predictors, and examine which features the fitted models rely on.

On the 8,371-record holdout set, XGBoost achieved **84.84% accuracy, 0.8729 Class 1 F1, and 0.9233 ROC-AUC**. Logistic Regression performed similarly. The paired bootstrap interval includes zero for the F1 difference, so the evidence for a performance advantage from XGBoost is limited.

Read the [completed notebook](ds171_depression.ipynb) for the full analysis or the [project report](report.md) for a shorter discussion of the findings.

## Table of contents

- [Quick start and reproducibility](#quick-start-and-reproducibility)
- [Repository guide](#repository-guide)
- [Dataset and study design](#dataset-and-study-design)
- [Methods](#methods)
- [Results](#results)
- [Limitations](#limitations)
- [Recreate model development](#recreate-model-development)

## Quick start and reproducibility

The notebook can reproduce the published evaluation using the eight fitted pipelines and archived cross-validation results included in the repository. To repeat model training or hyperparameter selection, follow [Recreate model development](#recreate-model-development) after setting up the same environment.

### 1. Clone the repository

```sh
git clone https://github.com/NotB3NZ/XGBOOST-Classifying-Student-Depression-Status.git
cd XGBOOST-Classifying-Student-Depression-Status
```

Run the following commands from the repository root, where `ds171_depression.ipynb` is located.

### 2. Obtain the dataset

The project references the [Student Depression Dataset on Kaggle](https://www.kaggle.com/datasets/hopesb/student-depression-dataset). Obtain the checksummed copy used by the project team and place it in the repository root with the exact filename `Student Depression Dataset.csv`. The CSV is excluded by `.gitignore` and is required for executing the notebook.

The project's local input was verified to contain 27,901 records and 18 columns. A byte-for-byte match between that file and the Kaggle listing, the original collection protocol, and the label assignment process remain unverified. Use the checksum below to confirm you have the same input, including its row order.

### 3. Set up the Python environment

Use **Python 3.12.14**, the version used for the verified notebook run, and create an isolated environment. On macOS or Linux, use the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python --version
```

On Windows PowerShell, create and activate the environment with `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`, then check `python --version`.

Install the project dependencies together with the package versions used to reproduce the analysis. The versions in the model manifest must match exactly to load the archived pipelines. The following command also pins the main scientific and Jupyter tools used to verify the notebook.

```sh
python -m pip install -r requirements.txt numpy==2.5.5 pandas==2.3.3 scipy==1.18.1 scikit-learn==1.10.0 xgboost==3.4.1 joblib==1.6.0 threadpoolctl==3.8.0 packaging==26.4 matplotlib==3.11.2 seaborn==0.13.2 ipykernel==7.4.0 jupyterlab==4.7.0 nbconvert==7.18.0
python -m pip check
python -m ipykernel install --sys-prefix --name ds171-depression --display-name "Python (DS 171)"
```

If XGBoost reports a missing `libomp` library on macOS, install the OpenMP runtime (for example, `brew install libomp`). See the [XGBoost macOS build notes](https://xgboost.readthedocs.io/en/stable/build.html#running-cmake-and-build).

### 4. Verify the input

```sh
python -c "from pathlib import Path; from hashlib import sha256; print(sha256(Path('Student Depression Dataset.csv').read_bytes()).hexdigest())"
```

The expected SHA-256 is `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404`. If the hash differs, obtain the exact project CSV before continuing.

### 5. Run the notebook

**Option A — JupyterLab (interactive)**

```sh
jupyter lab
```

Open `ds171_depression.ipynb`, select the `Python (DS 171)` kernel, and choose **Run > Run All Cells**. Keep the archived files and directory structure inside `outputs/` intact. Load joblib artifacts only from a trusted copy of this repository.

**Option B — Command line**

```sh
python -m nbconvert --to notebook --execute --output ds171_depression.executed.ipynb --ExecutePreprocessor.kernel_name=ds171-depression --ExecutePreprocessor.timeout=600 ds171_depression.ipynb
```

This command saves an executed copy as `ds171_depression.executed.ipynb`. Both execution options regenerate the analysis figures and evaluation tables in `outputs/`. Use a fresh checkout or a working copy when you want to preserve the archived exports for comparison.

### 6. Verify the results

A successful run reaches Section 9.3 (Reproducibility), with the following fingerprints and all eight saved-pipeline hash checks passing.

| Verification item | Expected SHA-256 |
| --- | --- |
| Input CSV | `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404` |
| Ordered train/test assignment | `5c4d631d626049d36e64e04449d13a4c173dcee3778320c841e1bbaca0139d16` |
| Training CV validation positions | `44a69bba1c5f83592ed624d3ac2c64c8e607d146d66bc0907718a97689c4e85e` |

The notebook validates the CSV schema and model prediction probabilities. It checks package versions, feature order, pipeline hashes, and the 0.5 classification threshold against the [model manifest](outputs/models/model_selection_manifest.json). Compare the regenerated [final model comparison](outputs/tables/final_model_comparison.csv) with the values in [Results](#results). From a Git checkout, `git diff -- outputs/tables` shows changes to the committed CSV files. In the verified local environment, an executed copy of the notebook reproduced all 13 archived tables and 17 figures byte-for-byte. Plot rendering, training times, and floating-point precision can vary across platforms.

## Repository guide

```text
XGBOOST-Classifying-Student-Depression-Status/
├── README.md                          # Project guide and reproduction instructions
├── ds171_depression.ipynb              # Complete analysis and model development
├── report.md                          # Concise study results and discussion
├── requirements.txt                   # Dependency ranges
├── Student Depression Dataset.csv      # Required local input (excluded from Git)
└── outputs/
    ├── figures/                       # 17 exported plots
    ├── tables/                        # 13 aggregate CSV result tables
    └── models/
        ├── model_selection_manifest.json
        ├── logistic_regression_experiment_{a,b,c,d}.joblib
        └── xgboost_experiment_{a,b,c,d}.joblib
```

### Navigate the notebook

The [notebook](ds171_depression.ipynb) contains its own detailed table of contents. Run the sections in order since later cells depend on earlier data, variables, and pipeline definitions.

| Section | What you will find |
| --- | --- |
| 1. Introduction | Background, research question, and objectives |
| 2. Dataset Description | Library imports, source verification, schema, data dictionary, and quality checks |
| 3. Data Cleaning and Preparation | Cleaning rules, predictor and target definitions, and the reproducible train/test split |
| 4. Exploratory Data Analysis (EDA) | Training-only distributions, class balance, academic, financial, lifestyle, demographic and mental health factors, and correlations |
| 5. Feature Selection and Data Preprocessing | Experiments A–D, feature groups, model-specific pipelines, and leakage prevention |
| 6. Model Development | Majority baseline, Logistic Regression, XGBoost, grid search implementation, cross-validation comparisons, sensitivity analysis, and saved models |
| 7. Final Model Evaluation | Holdout metrics, confusion matrices, ROC and precision-recall curves, paired bootstrap intervals, and CV versus test scores |
| 8. Feature Importance | XGBoost encoded feature gain and original-predictor permutation importance |
| 9. Discussion, Conclusion, and Reproducibility | Interpretation, study limits, verification checks, and objectives checklist |

### Find the generated artifacts

| Location | Contents |
| --- | --- |
| [outputs/figures/](outputs/figures) | EDA charts (`01_` through `07_`), CV model and feature comparisons, evaluation plots, bootstrap intervals, and feature importance figures (300 DPI) |
| [outputs/tables/cv_results_logistic_regression.csv](outputs/tables/cv_results_logistic_regression.csv), [cv_results_xgboost.csv](outputs/tables/cv_results_xgboost.csv) | All grid-search candidates, per-fold scores, and fitting times |
| [best_hyperparameters.csv](outputs/tables/best_hyperparameters.csv), [cv_model_comparison.csv](outputs/tables/cv_model_comparison.csv), [sensitivity_analysis.csv](outputs/tables/sensitivity_analysis.csv) | Selected settings, five-fold validation results, and paired feature-removal comparisons |
| [final_model_comparison.csv](outputs/tables/final_model_comparison.csv), [classification_reports.csv](outputs/tables/classification_reports.csv), [confusion_matrix_summary.csv](outputs/tables/confusion_matrix_summary.csv) | Holdout summary metrics, class-specific metrics, and error counts |
| [model_performance_differences.csv](outputs/tables/model_performance_differences.csv), [bootstrap_confidence_intervals.csv](outputs/tables/bootstrap_confidence_intervals.csv), [cv_vs_test_performance.csv](outputs/tables/cv_vs_test_performance.csv) | Model differences, paired sampling uncertainty, and validation/holdout comparison |
| [xgboost_gain_importance.csv](outputs/tables/xgboost_gain_importance.csv), [xgboost_permutation_importance.csv](outputs/tables/xgboost_permutation_importance.csv) | Encoded feature gains and whole-predictor permutation scores |
| [outputs/models/](outputs/models) | Four fitted Logistic Regression and four fitted XGBoost pipelines, each including preprocessing. The [manifest](outputs/models/model_selection_manifest.json) contains their settings, feature order, versions, and checksums. |

The committed outputs contain aggregate results and fitted models. The raw survey data and respondent-level predictions are kept outside Git. The project's `.gitignore` also excludes the local Python environment, Jupyter checkpoints, and the local `XGBoost Regression Trees.pdf` reference.

## Dataset and study design

The dataset consists of 27,901 records, with a binary `Depression` target (recorded codes 0 and 1), a unique `id`, and 16 candidate predictors. Class 1 is the positive and majority class throughout the project.

| Partition | Observations | Class 0 | Class 1 |
| --- | ---: | ---: | ---: |
| Full dataset | 27,901 | 11,565 (41.45%) | 16,336 (58.55%) |
| Training (70%) | 19,530 | 8,095 | 11,435 |
| Testing (30%) | 8,371 | 3,470 | 4,901 |

| Predictor type | Variables |
| --- | --- |
| Numerical (8) | Age, Academic Pressure, Work Pressure, CGPA, Study Satisfaction, Job Satisfaction, Work/Study Hours, Financial Stress |
| Categorical (8) | Gender, City, Profession, Sleep Duration, Dietary Habits, Degree, Have you ever had suicidal thoughts ?, Family History of Mental Illness |

Data quality checks identified three missing Financial Stress values, no exact duplicate records, and 31 records with a recorded profession other than Student. Ages range from 18 to 59. All 27,901 records were retained. Cleaning standardizes categorical whitespace and validates numeric values, the two class codes, and unique identifiers. The identifier is excluded from modeling.

### Exploratory analysis

EDA was performed on the training partition. Several findings informed the feature configurations and modeling strategy.

- Class 1 accounted for 58.55% of training records, so a majority-class strategy serves as a reference for classification performance. [Class balance figure](outputs/figures/01_target_class_balance.png)
- The Class 1 share rose from 18.9% to 86.3% between recorded Academic Pressure levels 1 and 5, and from 31.9% to 81.1% between the lowest and highest Financial Stress levels. [Academic factors](outputs/figures/02_academic_factors.png) · [Financial stress](outputs/figures/03_financial_stress.png)
- Class 1 shares were 79.0% for Yes responses to the suicidal-thoughts item and 23.4% for No responses. This motivated the sensitivity experiments without that item. [Mental health factors](outputs/figures/06_mental_health_factors.png)
- The dominant recorded category or value of Profession, Work Pressure, and Job Satisfaction covered at least 99% of training observations for each predictor. This motivated the reduced feature configurations.

Additional EDA covers [lifestyle factors](outputs/figures/04_lifestyle_factors.png), [demographic factors](outputs/figures/05_demographic_factors.png), and [Spearman correlations](outputs/figures/07_spearman_correlation.png). These are descriptive associations within the training data.

## Methods

1. Validate and clean the input, then create a stratified 70/30 train-test split with random seed 42.
2. Explore the training records and define four feature configurations.
3. Build model-specific scikit-learn preprocessing pipelines and tune both classifiers using shared, shuffled, stratified five-fold CV on the training set.
4. Select each model's hyperparameters using mean validation Class 1 F1 and refit the winning pipeline on all 19,530 training observations.
5. Evaluate the majority baseline and both frozen Experiment A pipelines on the same holdout, using a Class 1 probability threshold of 0.5.
6. Quantify model differences using 2,000 paired bootstrap resamples and examine XGBoost feature importance using gain and ten permutation repeats per original predictor.

### Feature experiments

| Experiment | Predictors | Feature configuration | Evaluation |
| --- | ---: | --- | --- |
| **A** | 16 | All candidate predictors | Primary holdout comparison |
| B | 13 | Exclude Profession, Work Pressure, and Job Satisfaction | Training CV sensitivity |
| C | 15 | Exclude the suicidal-thoughts item | Training CV sensitivity |
| D | 12 | Apply both sets of exclusions | Training CV sensitivity |

Experiments B, C, and D assess how model performance changes when potentially uninformative or sensitive predictors are removed. Every configuration uses the same training folds, with hyperparameters selected separately for each model and experiment.

### Model pipelines and tuning

| | Majority baseline | Logistic Regression | XGBoost |
| --- | --- | --- | --- |
| Estimator | `DummyClassifier` (`most_frequent`) | L2-regularized logistic classifier (LBFGS) | Boosted decision trees (`binary:logistic`, `hist`) |
| Numerical predictors | None | Median imputation and standardization | Native missing values and unscaled inputs |
| Categorical predictors | None | Missing category and sparse one-hot encoding | Missing category and dense one-hot encoding |
| Hyperparameter grid | None | C ∈ {0.01, 0.1, 1, 10, 100}, class weight ∈ {None, balanced} | Trees ∈ {100, 250, 500}, max depth ∈ {3, 5}, learning rate ∈ {0.05, 0.1} |
| Selected Experiment A settings | Predict the majority class | C = 1.0, class weight = None | 250 trees, depth 3, learning rate 0.05 |

Both learned pipelines fit preprocessing within each CV fitting partition so that imputation, scaling, and categorical encoding are learned from the fitting records. The encoders handle unseen categories, and numeric zeros are preserved. The hyperparameter search involved 440 CV fits (200 Logistic Regression and 240 XGBoost) and eight full-training refits across Experiments A–D. All selected configurations and fixed estimator parameters are recorded in the [model manifest](outputs/models/model_selection_manifest.json) and [hyperparameter table](outputs/tables/best_hyperparameters.csv).

## Results

### Holdout model comparison (Experiment A)

The test partition contains 8,371 records reserved during model development. Precision, recall, and F1 refer to Class 1. Macro F1 averages the class-specific F1 scores with equal weight. Values are rounded to four decimal places.

| Model | Accuracy | Precision | Recall | Specificity | F1 | Macro F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5855 | 0.5855 | **1.0000** | 0.0000 | 0.7385 | 0.3693 | 0.5000 |
| Logistic Regression | 0.8472 | **0.8576** | 0.8861 | **0.7922** | 0.8717 | 0.8415 | 0.9223 |
| XGBoost | **0.8484** | 0.8573 | 0.8890 | 0.7911 | **0.8729** | **0.8426** | **0.9233** |

[Full holdout comparison](outputs/tables/final_model_comparison.csv) · [ROC curves](outputs/figures/roc_curves.png) · [Precision-recall curves](outputs/figures/precision_recall_curves.png)

The majority baseline predicts every observation as Class 1, yielding perfect Class 1 recall alongside zero specificity. Both learned models improved F1 and ROC-AUC substantially over this baseline.

| Model | True negatives | False positives | False negatives | True positives |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0 | 3,470 | 0 | 4,901 |
| Logistic Regression | 2,749 | 721 | 558 | 4,343 |
| XGBoost | 2,745 | 725 | 544 | 4,357 |

XGBoost correctly identified 14 additional Class 1 records and made four additional false positive errors relative to Logistic Regression. [Confusion matrices](outputs/figures/confusion_matrices.png) · [Class-specific reports](outputs/tables/classification_reports.csv)

![Holdout comparison of the majority baseline, Logistic Regression, and XGBoost](outputs/figures/final_model_comparison.png)

### Uncertainty in model performance

The table shows XGBoost minus Logistic Regression on the same holdout, with 95% percentile intervals from 2,000 paired bootstrap resamples. Differences are expressed in percentage points (pp).

| Metric | Observed difference (pp) | 95% confidence interval (pp) |
| --- | ---: | ---: |
| Accuracy | +0.119 | −0.251 to +0.478 |
| Class 1 F1 | +0.123 | −0.183 to +0.428 |
| ROC-AUC | +0.100 | −0.020 to +0.223 |

All three intervals span zero. The observed performance advantage is therefore uncertain, and the intervals cannot establish equivalence. The results provide limited support for the additional complexity of XGBoost based on predictive performance alone. [Bootstrap table](outputs/tables/bootstrap_confidence_intervals.csv) · [Bootstrap figure](outputs/figures/bootstrap_confidence_intervals.png)

### Cross-validation and feature sensitivity

The following F1 scores are means over the same five training folds, for the selected candidate in each experiment. The majority-class baseline achieved a mean validation F1 of 0.7386.

| Experiment | Logistic Regression mean F1 | XGBoost mean F1 |
| --- | ---: | ---: |
| A (all predictors) | 0.8726 | 0.8720 |
| B (remove near-constant predictors) | 0.8725 | 0.8722 |
| C (remove suicidal-thoughts item) | 0.8326 | 0.8336 |
| D (both exclusions) | 0.8328 | 0.8336 |

- Removing the three near-constant predictors changed mean validation F1 by at most 0.03 pp across corresponding configurations.
- Removing the suicidal-thoughts item decreased mean validation F1 by 3.84–4.00 pp across both classifiers and corresponding configurations.
- The Experiment A test F1 was within 0.10 pp of mean validation F1 for each classifier. Validation scores guided parameter selection, and the test set was held back for the final evaluation.

[CV comparison](outputs/tables/cv_model_comparison.csv) · [CV metric chart](outputs/figures/cv_model_comparison.png) · [Sensitivity table](outputs/tables/sensitivity_analysis.csv) · [CV versus test performance](outputs/tables/cv_vs_test_performance.csv) · [Training-validation gap analysis](outputs/figures/cv_overfitting_analysis.png)

![Cross-validation F1 across the four feature experiments](outputs/figures/cv_feature_experiments.png)

### Which predictors mattered most?

We examined feature importance for the fitted Experiment A XGBoost pipeline using two complementary methods.

- **Gain** measures the average improvement in the training objective for splits using an encoded feature. The Yes and No indicators for the suicidal-thoughts item had the two largest gains, followed by Academic Pressure and Financial Stress. [Gain table](outputs/tables/xgboost_gain_importance.csv) · [Gain figure](outputs/figures/xgboost_gain_importance.png)
- **Permutation importance** measures how much holdout F1 decreases when an original predictor is shuffled, while the rest of the fitted pipeline remains fixed. Ten shuffles per predictor were used.

| Top original predictors by permutation importance | Mean decrease in holdout F1 (pp) |
| --- | ---: |
| Suicidal-thoughts item | 9.23 |
| Academic Pressure | 6.96 |
| Financial Stress | 2.78 |
| Age | 1.46 |
| Dietary Habits | 0.77 |

![Mean decrease in holdout F1 after shuffling each original predictor](outputs/figures/xgboost_permutation_importance.png)

The sensitivity experiments and permutation results indicate substantial predictive reliance on the suicidal-thoughts item. Its potential overlap with the depression label warrants scrutiny, since the label assignment process remains unverified. [Full permutation results](outputs/tables/xgboost_permutation_importance.csv)

## Limitations

- The source's sampling frame, collection protocol, enrollment criteria, and depression label assignment process remain unverified. The dataset includes a range of ages and recorded professions.
- The classification results apply to the recorded labels in this dataset. Clinical validity and transfer to a new student population require independent validation.
- The holdout came from the same source as the training records. The paired bootstrap intervals capture uncertainty conditional on these fitted models and this test sample. Training and model-selection variability are outside their scope.
- Feature importance and exploratory associations describe predictive relationships. Causal interpretation requires a separate study design. The suicidal-thoughts item also requires a review of its role in label construction and availability at prediction time.

## Recreate model development

The default notebook execution replays the archived CV scores and loads the fitted pipelines. Use the training-only recipes below to either recreate the pipeline fits from their recorded settings or repeat the original grid searches. Both workflows reuse the notebook's feature and pipeline definitions. The grid-search recipe also uses its original CV scoring and search function.

### Prepare a working notebook

1. Complete the [Quick start](#quick-start-and-reproducibility) setup and input verification steps.
2. In JupyterLab, duplicate `ds171_depression.ipynb` in the repository root (for example, as `ds171_depression_rebuild.ipynb`). Keeping this copy in the project root ensures that the relative data and output paths still resolve.
3. Select the `Python (DS 171)` kernel. Run all cells from the beginning through the first code cell in Section 6.5 (Hyperparameter Optimization), which defines `run_cv_searches`. Stop before the cell that reads `cv_results_logistic_regression.csv`.
4. Insert a new code cell here and run the shared verification below. It confirms the original input, split, training folds, environment, and classification settings.

```python
from importlib.metadata import version
from joblib import dump, load

manifest = json.loads(Path("outputs/models/model_selection_manifest.json").read_text(encoding="utf-8"))
assert input_sha256 == manifest["input_sha256"]
assert split_fingerprint == manifest["train_test_split_sha256"]
assert fold_fingerprint == manifest["cv_validation_positions_sha256"]
assert len(X_train) == manifest["training_observations"]
assert RANDOM_SEED == manifest["random_seed"]
assert N_SPLITS == manifest["cv_folds"]
assert POSITIVE_CLASS == manifest["positive_class"]
assert CLASSIFICATION_THRESHOLD == manifest["classification_threshold"]
assert all(version(package) == expected for package, expected in manifest["package_versions"].items())
```

### Refit using the recorded winning hyperparameters

In a new cell after the shared verification, run the following recipe. It fits all eight pipelines on the original training partition, checks their feature order and probabilities against the archived fits, and saves them in `outputs/rebuilt_models/`.

```python
templates = {"Logistic Regression": logistic_templates, "XGBoost": xgboost_templates}
rebuild_dir = Path("outputs/rebuilt_models")
rebuild_dir.mkdir(parents=True, exist_ok=True)

with threadpool_limits(limits=1):
    for entry in manifest["pipelines"]:
        model, experiment = entry["model"], entry["experiment"]
        features = entry["feature_order"]
        assert features == experiment_features[experiment]
        settings = entry["estimator_settings"].copy()
        if settings.get("missing") == "NaN":
            settings["missing"] = np.nan
        rebuilt = clone(templates[model][experiment]).set_params(
            **{f"model__{name}": value for name, value in settings.items()}
        )
        training_data = X_train.loc[:, features]
        rebuilt.fit(training_data, y_train)
        assert list(rebuilt.feature_names_in_) == features
        assert list(rebuilt.classes_) == list(CLASS_LABELS)

        archived_path = Path(entry["pipeline_path"])
        assert sha256(archived_path.read_bytes()).hexdigest() == entry["pipeline_sha256"]
        archived = load(archived_path)
        np.testing.assert_allclose(
            rebuilt.predict_proba(training_data),
            archived.predict_proba(training_data),
            rtol=1e-6, atol=1e-8,
        )
        dump(rebuilt, rebuild_dir / archived_path.name, compress=3)
        print(f"{model} / {experiment}: refit and probability comparison passed")
```

An isolated rebuild using this recipe matched the archived probabilities for all eight pipelines on all 19,530 training records. The comparison uses a small numerical tolerance for platform-dependent floating-point computations. The new fitted artifacts are stored in `outputs/rebuilt_models/`. The verified notebook continues to load the original artifacts via the manifest.

### Repeat the complete hyperparameter search

To reproduce the model-selection procedure, run the following cell after the shared verification. It invokes the notebook's `run_cv_searches` function for both model families and all four feature sets, scoring the original grids on the same five folds. The original run used serial Logistic Regression searches and up to three concurrent XGBoost candidates. Expect 440 CV fits and eight refits, with runtime depending on available hardware.

```python
search_dir = Path("outputs/rebuilt_search")
search_dir.mkdir(parents=True, exist_ok=True)

selected_rows = []
for model, stem, templates, grid, jobs in [
    ("Logistic Regression", "logistic_regression", logistic_templates, logistic_grid, 1),
    ("XGBoost", "xgboost", xgboost_templates, xgboost_grid, 3),
]:
    searches, candidates, selected, warnings_seen = run_cv_searches(
        model, templates, grid, jobs
    )
    candidates.to_csv(search_dir / f"cv_results_{stem}.csv", index=False)
    selected_rows.append(selected)
    for experiment, search in searches.items():
        dump(
            search.best_estimator_,
            search_dir / f"{stem}_experiment_{experiment.lower()}.joblib",
            compress=3,
        )
    print(f"{model}: {len(warnings_seen)} captured warnings")

new_selection = pd.concat(selected_rows, ignore_index=True)
new_selection.to_csv(search_dir / "best_hyperparameters.csv", index=False)
```

Compare the winning parameters and mean validation F1 for each model and experiment with the archived selection table.

```python
keys = ["Model", "Experiment"]
archived_selection = pd.read_csv(TABLE_DIR / "best_hyperparameters.csv").set_index(keys).sort_index()
repeated_selection = new_selection.set_index(keys).sort_index()

assert repeated_selection.index.equals(archived_selection.index)
for key, row in repeated_selection.iterrows():
    assert json.loads(row["Best hyperparameters"]) == json.loads(
        archived_selection.loc[key, "Best hyperparameters"]
    )
np.testing.assert_allclose(
    repeated_selection["F1-score"], archived_selection["F1-score"], rtol=0, atol=1e-12
)
print("All eight selected parameter sets and mean validation F1 scores match the archive.")
```

The complete search was independently repeated in the verified environment, matching the archived winning parameters and mean validation F1 scores for all eight model/experiment combinations. Inspect the regenerated candidate tables and `best_hyperparameters.csv` in `outputs/rebuilt_search/` alongside the [archived candidate and selection tables](outputs/tables). These new files capture the repeated training run. The original manifest and frozen models continue to support the holdout evaluation.
