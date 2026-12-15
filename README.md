# Boosting Emotions with XGBoost

DS 171 supervised machine learning capstone by de Castro, Goyena, and Gulleban. The [finished notebook](ds171_depression.ipynb) compares XGBoost and Logistic Regression with a majority-class baseline on recorded depression labels. Experiment A is the primary holdout comparison. Experiments B, C, and D are training-only sensitivity comparisons. The [report](report.md) summarizes the results and their limitations.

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
