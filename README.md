# Programming for Data Science (PDS) – Programming Skills Portfolio

**Course:** MAIDS – Masters in Artificial Intelligence & Data Science  
**Student ID:** `c7762040`  
**Final Project Title:** Dynamic Pricing Analysis & Fare Prediction for Rideshare Services (Uber & Lyft)

A progressive 10-week repository covering Python best practices, numerical computing, exploratory data analysis, data wrangling, machine learning, model serialisation, and web GUI deployment.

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
│   └── wk4_MCT.py
│   └── wk4_MCT_pt2.py
├── week_06/                                 # File I/O & CSV/Excel/JSON serialisation
│   └── wk6_ReadWrite.py
├── week_07/                                 # Data cleaning & preprocessing
│   └── wk7_data_preprocessing.py
├── week_08/                     Thats             # Linear Regression modelling & evaluation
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
│   └── outputs/                             # Generated EDA & model evaluation visualisations
└── README.md                                # Portfolio & project documentation
```

## Final Project Overview

* **Project Title:** Dynamic Pricing Analysis & Fare Prediction for Rideshare Services (Uber & Lyft)
* **Objective:** Analyse key pricing drivers (provider, service tier, distance, surge multiplier, time of day, and weather conditions) across 36,000 rideshare records (`TaxiRideShare .csv`) and deploy a predictive web application for single and batch fare estimation.
* **Methodology:**
  1. **Data Preprocessing ([`train_and_evaluate.py`](./project/train_and_evaluate.py)):** Standardised mixed datetime formats, coerced corrupted string entries in numeric columns, imputed missing weather attributes using median/mode, removed duplicates, and filtered extreme fare outliers via the $1.5 \times \text{IQR}$ rule (retaining **32,699 clean records**).
  2. **Exploratory Data Analysis & MCT:** Evaluated mean ($16.20), median ($13.50), mode ($7.00), standard deviation ($8.75), and skewness ($0.764) alongside provider boxplots, service-tier bar charts, and correlation heatmaps saved in [`project/outputs/`](./project/outputs/).
  3. **Model Comparison & Serialisation:** Benchmarked Multiple Linear Regression against a Random Forest Regressor (`n_estimators=100`, `max_depth=15`) and serialised the winning model bundle (`rideshare_rf_model.sav`) with `pickle`.
  4. **GUI Deployment ([`gradio_app.py`](./project/gradio_app.py)):** Built an interactive Gradio web interface supporting both single-ride fare estimation and batch CSV uploads with visual fare distribution plots.
* **Key Outcome:** The **Random Forest Regressor** significantly outperformed the Linear Regression baseline, achieving **$R^2 = 0.9574$** (explaining 95.74% of fare variance), **$\text{RMSE} = \$1.79$**, and **$\text{MAE} = \$1.21$** (compared to Linear Regression's $R^2 = 0.4980$ and $\text{RMSE} = \$6.15$).

## Weekly Practical Lab Breakdown

* **[Week 1 – Code Quality & Built-in Data](./week_01/):** Refactored Python functions for PEP 8 compliance and explored the `iris` dataset using Pandas and Seaborn.
* **[Week 2 – NumPy](./week_02/):** Built multi-dimensional arrays, practised indexing/slicing, and performed axis-based aggregations (`axis=0` and `axis=1`).
* **[Week 3 – Pandas](./week_03/):** Conducted exploratory data analysis on DataFrames using `.loc`, `.iloc`, `.query()`, and `.groupby()`.
* **[Week 4 – Measures of Central Tendency](./week_04/):** Analysed mean, median, mode, and skewness under outliers, and visualised normal distributions and correlation heatmaps.
* **[Week 6 – Reading & Writing Data](./week_06/):** Practised Python file handling (`r`, `w`, `a`) and exported DataFrames to `.csv`, `.xlsx`, and `.json`.
* **[Week 7 – Data Preprocessing](./week_07/):** Cleaned `dirtydata.csv` by resolving missing values, standardising mixed date formats, filtering duration outliers, and removing duplicates.
* **[Week 8 – Linear Regression](./week_08/):** Trained and evaluated Simple Linear Regression models on study hours and height/weight data using MSE and $R^2$.
* **[Week 9 – Model Serialisation](./week_09/):** Saved and reloaded trained `LogisticRegression` and `RandomForestRegressor` models to `.sav` files using `pickle`.
* **[Week 10 – Gradio GUI](./week_10/):** Scaled features with `StandardScaler`, trained an `MLPClassifier` on `diabetes.csv`, and deployed an interactive Gradio web app.

## Setup & Execution

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd <repository-folder>
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn gradio openpyxl "huggingface_hub<0.26.0" "pydantic==2.9.2"
   ```
3. **Run the final project pipeline:**
   ```bash
   cd project
   python train_and_evaluate.py
   python gradio_app.py
   ```