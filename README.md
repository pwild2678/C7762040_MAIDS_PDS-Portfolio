# Programming for Data Science (PDS) – Project Portfolio

**Course:** MAIDS – Masters in Artificial Intelligence & Data Science  
**Student ID:** `c7762040`

A 10-week progressive repository covering Python fundamentals for data manipulation, statistical analysis, data cleaning, machine learning, model serialisation, and web app deployment.

## Repository Structure

```text
├── data/                                    # Datasets used across practical labs
├── week_01/                                 # Code quality & initial Iris data exploration
│   ├── wk1_code_quality.py
│   └── wk1_pt2_builtin_data.py
├── week_02/                                 # NumPy arrays & matrix operations
│   └── wk2_numpy.py
├── week_03/                                 # Pandas DataFrame slicing, querying & grouping
│   └── wk3_pandas.py
├── week_04/                                 # Central tendency, skewness & distributions
│   └── wk4_MCT.py
├── week_06/                                 # File I/O & CSV/Excel/JSON serialisation
│   └── wk6_ReadWrite.py
├── week_07/                                 # Data cleaning & preprocessing
│   └── wk7_data_preprocessing.py
├── week_08/                                 # Linear Regression modelling & evaluation
│   ├── wk8_linear_regression_pt1.py
│   └── wk8_linear_regression_pt2.py
├── week_09/                                 # Model serialisation using Pickle
│   ├── wk9_model_pickling_ex1.py
│   └── wk9_model_pickling_ex2.py
├── week_10/                                 # Neural network scaling & Gradio deployment
│   └── wk10_gradio_gui.py
├── project/                                 # Final Assessment Project Program (In Progress)
└── README.md                                # Portfolio & project documentation
```

## Final Project Overview *(In Progress)*

* **Project Title:** *To be confirmed*
* **Objective:** *To be updated upon completion of the final project program.*
* **Key Outcome:** *To be updated prior to Final Commit.*
* **Source Code:** Located in the [`project/`](./project/) directory.

## Weekly Practical Lab Breakdown

* **[Week 1 – Code Quality & Built-in Data](./week_01/):** Refactored Python functions for PEP 8 compliance and explored the `iris` dataset using Pandas and Seaborn.
* **[Week 2 – NumPy](./week_02/):** Built multi-dimensional arrays and performed axis-based aggregations (`axis=0` and `axis=1`).
* **[Week 3 – Pandas](./week_03/):** Conducted exploratory data analysis on the `tips` dataset using `.loc`, `.iloc`, `.query()`, and `.groupby()`.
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
   pip install numpy pandas matplotlib seaborn scikit-learn gradio openpyxl
   ```
3. **Run any weekly lab script (example):**
   ```bash
   python week_10/wk10_gradio_gui.py
   ```
