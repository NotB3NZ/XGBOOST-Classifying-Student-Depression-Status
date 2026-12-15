# Student Depression Classification

DS 171 final project by de Castro, Gulleban, and Goyena. The notebook trains an XGBoost tree ensemble on the Student Depression Dataset and reports log loss, ROC AUC, accuracy, and per-class metrics.

## Run the notebook

1. Put `Student Depression Dataset.csv` in the project root alongside the notebook. Download the CSV from the [Student Depression Dataset on Kaggle](https://www.kaggle.com/datasets/hopesb/student-depression-dataset) if you need a copy.
2. From the project root, create a Python 3.12 environment and launch JupyterLab.

   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   jupyter lab
   ```

3. Open [The thing mismo.ipynb](The%20thing%20mismo.ipynb) and run all cells from the top. In VS Code, open the notebook with the Jupyter extension and select the `.venv` Python kernel.

If XGBoost reports a missing `libomp` library on macOS, install it with `brew install libomp`. See [XGBoost’s macOS build notes](https://xgboost.readthedocs.io/en/stable/build.html#running-cmake-and-build).

The CSV and the optional `XGBoost Regression Trees.pdf` reference are kept as local files and ignored by Git.
