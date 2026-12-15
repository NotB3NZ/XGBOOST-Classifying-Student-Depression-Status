# Boosting Emotions with XGBoost

## Study design

This study asks how effectively XGBoost classifies recorded student depression labels compared with Logistic Regression. The supplied `Student Depression Dataset.csv` contains 27,901 records and 18 columns. After separating the identifier and target, 16 predictors remained. The stratified split assigned 19,530 records to training and 8,371 to testing. Model selection used shared five-fold cross-validation on the training partition. Experiment A included every candidate predictor and used the internal holdout and the frozen Class 1 threshold of 0.5.

## Holdout performance

| Model | Accuracy | Class 1 F1 | ROC-AUC | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.5855 | 0.7385 | 0.5000 | 3,470 | 0 |
| Logistic Regression | 0.8472 | 0.8717 | 0.9223 | 721 | 558 |
| XGBoost | 0.8484 | 0.8729 | 0.9233 | 725 | 544 |

Both classifiers improved F1 and ROC-AUC over the majority strategy, which assigned all records to Class 1. XGBoost identified 14 more of the 4,901 recorded Class 1 observations and made four additional false positive errors compared with Logistic Regression. Its measured F1 lead was 0.123 percentage points. The 95% paired bootstrap interval was **−0.183 to +0.428 percentage points** from 2,000 shared resamples. The interval includes zero, leaving the direction of the difference uncertain. It does not establish equivalence. The observed results provide limited support for the added complexity of XGBoost on predictive performance alone. [Final comparison](outputs/tables/final_model_comparison.csv) · [Bootstrap results](outputs/tables/bootstrap_confidence_intervals.csv)

## Feature importance and sensitivity

The strongest average XGBoost gains were the Yes and No indicators for the suicidal-thoughts item. Academic Pressure and Financial Stress had the next two largest encoded gain scores. The original predictors with the largest mean holdout F1 decreases when shuffled were the suicidal-thoughts item (**9.23 percentage points**), Academic Pressure (**6.96**), and Financial Stress (**2.78**). The less-than-five-hours sleep indicator was among the ten strongest encoded gains, while shuffling Sleep Duration as a whole changed holdout F1 by approximately zero. Gain measures average improvement at training splits. Permutation measures the frozen classifier's response to shuffled holdout inputs at the specified threshold. Related predictors can partly substitute for one another, and shuffling can disrupt combinations that occur in the original data. [Gain table](outputs/tables/xgboost_gain_importance.csv) · [Permutation table](outputs/tables/xgboost_permutation_importance.csv)

Experiments B, C, and D were supplementary cross-validation comparisons. Excluding the three near-constant predictors changed mean F1 by at most 0.03 percentage points. Excluding the suicidal-thoughts item lowered mean F1 by 3.84–4.00 percentage points across the two model families and corresponding contrasts. In XGBoost, the decreases were 3.84 points for A → C and 3.86 for B → D. Retraining without the item lets the model adapt to the remaining predictors. Shuffling the input of a frozen model does not allow this adaptation. These results show predictive reliance on the recorded item. The way the target was assigned and whether the item contributed to its construction remain unverified. [Cross-validation sensitivity table](outputs/tables/sensitivity_analysis.csv)

## Limits and reproducibility

Observed ages range from 18 to 59, and 31 records have a `Profession` value other than `Student`. Both age and profession were retained as recorded. The sampling frame, enrollment criteria, and label assignment process remain unverified. These findings describe recorded labels from this file. The holdout came from the same source as the training data, so performance in a separately collected student population requires external validation. The bootstrap reflects sampling uncertainty for the fitted models on this holdout and leaves training and model-selection variation outside its scope.

The [README](README.md) documents the exact input checksum, package versions, archived pipelines, and a separate training-only rebuild recipe. A fresh [notebook](ds171_depression.ipynb) run reproduced the evaluation exports with the frozen artifacts. In an isolated rebuild, all eight pipelines reproduced the archived probabilities on all 19,530 training records. The published results are aggregate tables and figures.
