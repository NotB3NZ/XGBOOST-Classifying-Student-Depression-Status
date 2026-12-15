# Boosting Emotions with XGBoost

DS 171 supervised machine learning capstone by de Castro, Goyena, and Gulleban. The [finished notebook](ds171_depression.ipynb) compares XGBoost and Logistic Regression with a majority-class baseline on recorded depression labels. Experiment A is the primary holdout comparison. Experiments B, C, and D are training-only sensitivity comparisons. The [report](report.md) summarizes the results and their limitations.

## Table of contents

- [Input and provenance](#input-and-provenance)
- [Run with the saved pipelines](#run-with-the-saved-pipelines)
- [Rebuild from the original training partition](#rebuild-from-the-original-training-partition)
- [Artifacts](#artifacts)

<details>
<summary>Notebook sections and subsections</summary>

- [1. Introduction](ds171_depression.ipynb#1.-Introduction)
  - [1.1 Background of the Study](ds171_depression.ipynb#1.1-Background-of-the-Study)
  - [1.2 Statement of the Problem](ds171_depression.ipynb#1.2-Statement-of-the-Problem)
  - [1.3 Objectives](ds171_depression.ipynb#1.3-Objectives)
- [2. Dataset Description](ds171_depression.ipynb#2.-Dataset-Description)
  - [2.1 Library Imports and Configuration](ds171_depression.ipynb#2.1-Library-Imports-and-Configuration)
  - [2.2 Dataset Loading](ds171_depression.ipynb#2.2-Dataset-Loading)
  - [2.3 Dataset Overview](ds171_depression.ipynb#2.3-Dataset-Overview)
  - [2.4 Data Dictionary](ds171_depression.ipynb#2.4-Data-Dictionary)
  - [2.5 Initial Data Quality Assessment](ds171_depression.ipynb#2.5-Initial-Data-Quality-Assessment)
- [3. Data Cleaning and Preparation](ds171_depression.ipynb#3.-Data-Cleaning-and-Preparation)
  - [3.1 Data Cleaning](ds171_depression.ipynb#3.1-Data-Cleaning)
  - [3.2 Definition of Predictors and Target Variable](ds171_depression.ipynb#3.2-Definition-of-Predictors-and-Target-Variable)
  - [3.3 Train-Test Split](ds171_depression.ipynb#3.3-Train-Test-Split)
- [4. Exploratory Data Analysis](ds171_depression.ipynb#4.-Exploratory-Data-Analysis)
  - [4.1 Distribution of the Target Variable](ds171_depression.ipynb#4.1-Distribution-of-the-Target-Variable)
  - [4.2 Feature Variability Analysis](ds171_depression.ipynb#4.2-Feature-Variability-Analysis)
  - [4.3 Academic Factors and Depression Status](ds171_depression.ipynb#4.3-Academic-Factors-and-Depression-Status)
  - [4.4 Financial Stress and Depression Status](ds171_depression.ipynb#4.4-Financial-Stress-and-Depression-Status)
  - [4.5 Lifestyle Factors and Depression Status](ds171_depression.ipynb#4.5-Lifestyle-Factors-and-Depression-Status)
  - [4.6 Demographic Factors and Depression Status](ds171_depression.ipynb#4.6-Demographic-Factors-and-Depression-Status)
  - [4.7 Mental Health-Related Factors](ds171_depression.ipynb#4.7-Mental-Health-Related-Factors)
  - [4.8 Correlation Analysis](ds171_depression.ipynb#4.8-Correlation-Analysis)
  - [4.9 Summary of Exploratory Findings](ds171_depression.ipynb#4.9-Summary-of-Exploratory-Findings)
- [5. Feature Selection and Data Preprocessing](ds171_depression.ipynb#5.-Feature-Selection-and-Data-Preprocessing)
  - [5.1 Feature Configuration](ds171_depression.ipynb#5.1-Feature-Configuration)
  - [5.2 Numerical and Categorical Feature Identification](ds171_depression.ipynb#5.2-Numerical-and-Categorical-Feature-Identification)
  - [5.3 Preprocessing for Logistic Regression](ds171_depression.ipynb#5.3-Preprocessing-for-Logistic-Regression)
  - [5.4 Preprocessing for XGBoost](ds171_depression.ipynb#5.4-Preprocessing-for-XGBoost)
  - [5.5 Prevention of Data Leakage](ds171_depression.ipynb#5.5-Prevention-of-Data-Leakage)
- [6. Model Development](ds171_depression.ipynb#6.-Model-Development)
  - [6.1 Experimental Design](ds171_depression.ipynb#6.1-Experimental-Design)
  - [6.2 Majority-Class Baseline](ds171_depression.ipynb#6.2-Majority-Class-Baseline)
  - [6.3 Logistic Regression](ds171_depression.ipynb#6.3-Logistic-Regression)
  - [6.4 Extreme Gradient Boosting](ds171_depression.ipynb#6.4-Extreme-Gradient-Boosting)
  - [6.5 Hyperparameter Optimization](ds171_depression.ipynb#6.5-Hyperparameter-Optimization)
  - [6.6 Cross-Validation Performance Comparison](ds171_depression.ipynb#6.6-Cross-Validation-Performance-Comparison)
  - [6.7 Sensitivity Analysis](ds171_depression.ipynb#6.7-Sensitivity-Analysis)
  - [6.8 Final Model Preparation](ds171_depression.ipynb#6.8-Final-Model-Preparation)
- [7. Final Model Evaluation](ds171_depression.ipynb#7.-Final-Model-Evaluation)
  - [7.1 Evaluation Framework](ds171_depression.ipynb#7.1-Evaluation-Framework)
  - [7.2 Model Predictions](ds171_depression.ipynb#7.2-Model-Predictions)
  - [7.3 Evaluation Metrics](ds171_depression.ipynb#7.3-Evaluation-Metrics)
  - [7.4 Confusion Matrix Analysis](ds171_depression.ipynb#7.4-Confusion-Matrix-Analysis)
  - [7.5 Receiver Operating Characteristic Analysis](ds171_depression.ipynb#7.5-Receiver-Operating-Characteristic-Analysis)
  - [7.6 Precision-Recall Analysis](ds171_depression.ipynb#7.6-Precision-Recall-Analysis)
  - [7.7 Model Performance Comparison](ds171_depression.ipynb#7.7-Model-Performance-Comparison)
  - [7.8 Paired Bootstrap Confidence Intervals](ds171_depression.ipynb#7.8-Paired-Bootstrap-Confidence-Intervals)
  - [7.9 Cross-Validation versus Test Performance](ds171_depression.ipynb#7.9-Cross-Validation-versus-Test-Performance)
  - [7.10 Summary of Evaluation Findings](ds171_depression.ipynb#7.10-Summary-of-Evaluation-Findings)
- [8. Feature Importance](ds171_depression.ipynb#8.-Feature-Importance)
  - [8.1 XGBoost Gain](ds171_depression.ipynb#8.1-XGBoost-Gain)
  - [8.2 Permutation Importance](ds171_depression.ipynb#8.2-Permutation-Importance)
  - [8.3 Interpretation](ds171_depression.ipynb#8.3-Interpretation)
- [9. Discussion, Conclusion, and Reproducibility](ds171_depression.ipynb#9.-Discussion,-Conclusion,-and-Reproducibility)
  - [9.1 Discussion](ds171_depression.ipynb#9.1-Discussion)
  - [9.2 Conclusion and Limitations](ds171_depression.ipynb#9.2-Conclusion-and-Limitations)
  - [9.3 Reproducibility](ds171_depression.ipynb#9.3-Reproducibility)
  - [9.4 Objectives Checklist and Presentation Takeaways](ds171_depression.ipynb#9.4-Objectives-Checklist-and-Presentation-Takeaways)

</details>

## Input and provenance

Place `Student Depression Dataset.csv` in the project root. The analysis uses this exact local input with 27,901 records and 18 columns.

| Verification item | SHA-256 |
| --- | --- |
| Input CSV | `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404` |
| Ordered train/test assignment | `5c4d631d626049d36e64e04449d13a4c173dcee3778320c841e1bbaca0139d16` |
| Training CV validation positions | `44a69bba1c5f83592ed624d3ac2c64c8e607d146d66bc0907718a97689c4e85e` |

The local file's bytes, schema, and aggregate counts were verified. The project references the [Student Depression Dataset listing on Kaggle](https://www.kaggle.com/datasets/hopesb/student-depression-dataset). A byte-for-byte match to that listing, the original collection protocol, and the process used to assign labels remain unverified. Use the checksummed copy for reproduction. The raw CSV stays local.

## Run with the saved pipelines

From the project root, use Python 3.12.14 and install the versions used to verify the notebook. Keep the archived CV tables, model manifest, and eight joblib files in their project-relative locations. Load joblib files only from a trusted copy of this project.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt \
  numpy==2.5.5 pandas==2.3.3 scikit-learn==1.10.0 xgboost==3.4.1 joblib==1.6.0 \
  matplotlib==3.11.2 seaborn==0.13.2 ipykernel==7.4.0 jupyterlab==4.7.0 nbconvert==7.18.0
jupyter lab
```

Open `ds171_depression.ipynb`, select the Python kernel for `.venv`, and run all cells. For a command-line run with that environment active, use the following command.

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 ds171_depression.ipynb
```

The notebook validates the input, ordered partitions, model hashes, feature order, package versions, and the Class 1 threshold of 0.5. It reads the recorded cross-validation results and loads the saved classifiers for evaluation and interpretation. If XGBoost reports a missing `libomp` library on macOS, follow the [XGBoost macOS notes](https://xgboost.readthedocs.io/en/stable/build.html#running-cmake-and-build).

## Rebuild from the original training partition

Use a scratch copy of the notebook in the project folder and run through the code cell at the end of Section 6.4. Add a temporary cell there and run the recipe below. It uses the recorded feature order and final estimator settings, fits on the original training partition, and writes a separate set of pipelines to `outputs/rebuilt_models/`. Keep the archived artifacts in `outputs/models/` for exact evaluation replay.

```python
from importlib.metadata import version

from joblib import dump
from threadpoolctl import threadpool_limits

manifest = json.loads(Path("outputs/models/model_selection_manifest.json").read_text(encoding="utf-8"))
assert input_sha256 == manifest["input_sha256"]
assert split_fingerprint == manifest["train_test_split_sha256"]
assert fold_fingerprint == manifest["cv_validation_positions_sha256"]
assert len(X_train) == manifest["training_observations"]
assert all(version(package) == expected for package, expected in manifest["package_versions"].items())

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
        rebuilt.fit(X_train.loc[:, features], y_train)
        assert list(rebuilt.feature_names_in_) == features
        assert list(rebuilt.classes_) == list(CLASS_LABELS)
        dump(rebuilt, rebuild_dir / Path(entry["pipeline_path"]).name, compress=3)
```

## Artifacts

| Location | Contents |
| --- | --- |
| [Notebook](ds171_depression.ipynb) and [report](report.md) | Methods, verified evaluation, importance, and discussion |
| [Model manifest](outputs/models/model_selection_manifest.json) | Frozen settings, hashes, package versions, and paths to all eight pipelines |
| [Aggregate tables](outputs/tables) | Archived CV results, final evaluation, [encoded gain](outputs/tables/xgboost_gain_importance.csv), and [whole-predictor permutation importance](outputs/tables/xgboost_permutation_importance.csv) |
| [Figures](outputs/figures) | EDA, evaluation, [top-10 gain](outputs/figures/xgboost_gain_importance.png), and [permutation importance](outputs/figures/xgboost_permutation_importance.png), exported at 300 DPI |

Published tables contain aggregates. Respondent-level predictions and survey records stay out of the outputs.
