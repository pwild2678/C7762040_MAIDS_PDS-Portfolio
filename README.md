# Programming for Data Science (PDS) – Programming Skills Portfolio

**Course:** MAIDS – Masters in Artificial Intelligence & Data Science  
**Student ID:** `c7762040`  
**Final Project Title:** Dynamic Pricing Analysis & Fare Prediction for Rideshare Services (Uber & Lyft)

A progressive repository covering Python best practices, numerical computing, exploratory data analysis, data wrangling, machine learning, model serialisation, and web GUI deployment.

## Repository Structure

```text
├── data/                                    # Lab datasets, TaxiRideShare .csv, and pickled models (.sav)
├── week_01/                                 # Code quality & initial Iris data exploration
│   ├── wk1_code_quality.py
│   └── wk1_pt2_builtin_data.py
├── week_02/                                 # NumPy arrays, slicing & matrix operations
│   ├── wk2_numpy.py
│   └── wk2_numpy_pt2.py
├── week_03/                                 # Pandas DataFrame slicing, querying & grouping
│   ├── wk3_pandas.py
│   └── wk3_pandas_pt2.py
├── week_04/                                 # Central tendency, skewness & distributions
│   ├── wk4_MCT.py
│   └── wk4_MCT_pt2.py
├── week_06/                                 # File I/O & CSV/Excel/JSON serialisation
│   ├── wk6_ReadWrite.py
│   └── wk6_ReadWrite_pt2.py                  # Find and concatenate matching CSV files
├── week_07/                                 # Data cleaning, preprocessing & visualisation
│   ├── wk7_data_preprocessing.py
│   └── wk7_data_preprocessing_pt2.py         # Matplotlib & Seaborn worksheet examples
├── week_08/                                 # Linear Regression modelling & evaluation
│   ├── wk8_linear_regression_pt1.py
│   └── wk8_linear_regression_pt2.py
├── week_09/                                 # Model serialisation using Pickle
│   ├── wk9_model_pickling_ex1.py
│   └── wk9_model_pickling_ex2.py
├── week_10/                                 # Neural network scaling & Gradio deployment
│   └── wk10_gradio_gui.py
├── project/                                 # Final Assessment Project Program
│   ├── train_and_evaluate.py                # Preprocessing, EDA/MCT, model comparison & pickling
│   ├── gradio_app.py                        # Gradio web interface (single & batch CSV prediction)
│   └── outputs/                            # Generated EDA & model evaluation visualisations
└── README.md                                # Portfolio & project documentation
```

## Final Project Overview

* **Project Title:** Dynamic Pricing Analysis & Fare Prediction for Rideshare Services (Uber & Lyft)
* **Objective:** Analyse key pricing drivers, including provider, service tier, distance, surge multiplier, time of day, and weather conditions, using the rideshare dataset (`TaxiRideShare .csv`) and develop a predictive web application for single and batch fare estimation.
* **Methodology:**
  1. **Data Preprocessing ([`train_and_evaluate.py`](./project/train_and_evaluate.py)):** Parsed mixed datetime formats, extracted the hour of day, converted numeric columns, removed records with missing prices, and filled missing hour, temperature, wind speed, and service-tier values using median/mode. Removed duplicates and retained records with positive distances and fares greater than $0 and less than $60.
  2. **Exploratory Data Analysis & MCT:** Calculated mean, median, mode, and skewness, and compared average fares by provider and service tier. Created provider boxplots, service-tier bar charts, and a numerical correlation heatmap saved in [`project/outputs/`](./project/outputs/).
  3. **Model Comparison & Serialisation:** Compared Multiple Linear Regression against a Random Forest Regressor (`n_estimators=100`, `max_depth=15`) using an 80/20 train/test split with `random_state=42`. Evaluated both models using MSE and R², and serialised the Random Forest model and feature-column names (`rideshare_rf_model.sav`) with `pickle`.
  4. **GUI Deployment ([`gradio_app.py`](./project/gradio_app.py)):** Built an interactive Gradio web interface supporting single-ride fare estimation and batch CSV uploads. The batch interface displays the first ten predictions and saves the full results to `project/outputs/batch_predictions.csv`.
* **Key Outcome:** Developed an end-to-end workflow for cleaning rideshare data, exploring pricing patterns, comparing predictive models, and using a saved Random Forest model through a Gradio interface. The training script reports model evaluation scores and produces feature-importance and actual-versus-predicted plots.

## Weekly Practical Lab Breakdown

* **[Week 1 – Code Quality & Built-in Data](./week_01/):** Refactored Python functions for PEP 8 compliance and explored the `iris` dataset using Pandas and Seaborn.
* **[Week 2 – NumPy](./week_02/):** Built multi-dimensional arrays, practised indexing/slicing, and performed axis-based aggregations (`axis=0` and `axis=1`).
* **[Week 3 – Pandas](./week_03/):** Conducted exploratory data analysis on DataFrames using `.loc`, `.iloc`, `.query()`, and `.groupby()`.
* **[Week 4 – Measures of Central Tendency](./week_04/):** Analysed mean, median, mode, and skewness under outliers, and visualised normal distributions and correlation heatmaps.
* **[Week 6 – Reading & Writing Data](./week_06/):** Practised Python file handling (`r`, `w`, `a`) and exported DataFrames to `.csv`, `.xlsx`, and `.json`. Found matching CSV files and combined them using `pd.concat()`.
* **[Week 7 – Data Preprocessing & Visualisation](./week_07/):** Practised cleaning `dirtydata.csv` by resolving missing values, standardising dates, filtering duration outliers, and removing duplicates. Completed Matplotlib and Seaborn examples covering line plots, scatter plots, subplots, bar charts, histograms, pie charts, boxplots, pairplots, and heatmaps.
* **[Week 8 – Linear Regression](./week_08/):** Trained and evaluated Simple Linear Regression models on study hours and height/weight data using MSE and R².
* **[Week 9 – Model Serialisation](./week_09/):** Saved and reloaded trained `LogisticRegression` and `RandomForestRegressor` models to `.sav` files using `pickle`.
* **[Week 10 – Gradio GUI](./week_10/):** Scaled features with `StandardScaler`, trained an `MLPClassifier` on `diabetes.csv`, and created an interactive Gradio web app.

## Setup & Execution

1. **Clone the repository:**

   ```bash
   git clone https://github.com/pwild2678/C7762040_MAIDS_PDS-Portfolio.git
   cd C7762040_MAIDS_PDS-Portfolio
   ```

2. **Install dependencies:**

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn gradio openpyxl "huggingface_hub<0.26.0" "pydantic==2.9.2"
   ```

3. **Run the final project pipeline:**

   ```bash
   cd project
   mkdir -p outputs
   python train_and_evaluate.py
   python gradio_app.py
   ```

   Close each chart window to allow the training script to continue. Once training finishes, the Gradio application loads the saved model and opens the prediction interface.

## Assessment 1: AI Declaration

AI was used to structure the project .py files using only coding examples that have been used in each of the weekly lab tutorials. README structure was also researched using generative AI helping drafting and revisions.
gitignore, even though I was aware of its use, W3Schools and OpenAI was used for creating this and the format.

Final Commit - 15/12/2026