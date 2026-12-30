
<div align="center">

# 🚲 Bike Rental Demand Analysis & Prediction

### End-to-End Data Science and Machine Learning Project

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-32CD32?style=for-the-badge)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

*Predicting bike rental demand using historical,
environmental, seasonal and calendar data.*

</div>

---

## 📌 Project Overview

Bike Rental Demand Analysis and Prediction
(PRCP-1018) is an end-to-end machine learning
regression project designed to analyze bike-sharing
usage patterns and predict daily rental demand.

The project covers data quality assessment,
exploratory data analysis, feature engineering,
chronological validation, model comparison,
hyperparameter optimization and prediction analysis.

## 💼 Business Problem

Bike-sharing companies need reliable demand
estimates to improve bicycle availability,
resource allocation and operational planning.

Rental demand varies according to weather,
seasonal conditions, holidays, working days
and historical usage patterns.

This project explores how machine learning can
support demand estimation using these factors.

---

## 📊 Project Highlights

| Component | Details |
|---|---|
| Project ID | PRCP-1018 |
| Problem Type | Regression |
| Daily Records | 731 |
| Hourly Records | 17,379 |
| Dataset Period | 2011–2012 |
| Training Records | 584 |
| Testing Records | 147 |
| Best Recorded Model | XGBoost |
| Best Held-out R² | 0.7490 |
| Best Recorded MAE | 677.363 bikes |
| Best Recorded RMSE | 939.276 bikes |
| Validation | Chronological split and TimeSeriesSplit |

---

## 🎯 Project Objectives

- Analyze daily and hourly bike-sharing demand.
- Identify seasonal, weather and calendar patterns.
- Perform data cleaning and quality assessment.
- Engineer meaningful predictive features.
- Prevent target leakage during model training.
- Compare baseline and advanced regression models.
- Evaluate predictions using MAE, RMSE and R².
- Document limitations and business implications.

---

## 📁 Dataset Information

The project uses the Capital Bikeshare dataset
covering Washington, D.C., during 2011 and 2012.

| Dataset | Records | Description |
|---|---:|---|
| day.csv | 731 | Daily rental observations |
| hour.csv | 17,379 | Hourly rental observations |

The daily dataset is used for predictive modelling,
while both datasets are used for exploratory analysis.

### Important Features

| Feature | Description |
|---|---|
| dteday | Observation date |
| season | Season category |
| yr | Year indicator |
| mnth | Month |
| hr | Hour, available in hourly data |
| holiday | Holiday indicator |
| weekday | Day of the week |
| workingday | Working day indicator |
| weathersit | Weather condition category |
| temp | Normalized temperature |
| atemp | Normalized perceived temperature |
| hum | Normalized humidity |
| windspeed | Normalized wind speed |
| casual | Casual user rental count |
| registered | Registered user rental count |
| cnt | Total rental count — target variable |

---

## 🧹 Data Cleaning & Quality Assessment

The notebook checks:

- Missing values.
- Duplicate observations.
- Date conversion.
- Negative rental counts.
- Feature distributions.
- Data consistency.

### Recorded Data Quality Results

| Quality Check | Daily | Hourly |
|---|---:|---:|
| Missing values after cleaning | 0 | 0 |
| Duplicate rows after cleaning | 0 | 0 |
| Negative rental counts | 0 | 0 |

Original datasets are preserved and separate
working copies are prepared for analysis.

---

## 📈 Exploratory Data Analysis

The notebook includes detailed visualizations of:

- Daily rental distributions
- Historical demand trends
- Yearly rental comparisons
- Monthly demand patterns
- Seasonal demand variation
- Working days versus non-working days
- Weather conditions
- Temperature, humidity and wind speed
- Hourly rental patterns
- Feature correlations

### Key Findings

#### Annual Rental Demand

| Year | Total Rentals | Average Daily Rentals |
|---|---:|---:|
| 2011 | 1,243,103 | 3,405.76 |
| 2012 | 2,049,576 | 5,599.93 |

#### Weather Conditions

| Weather | Average Daily Rentals |
|---|---:|
| Clear / Partly Cloudy | 4,876.79 |
| Mist / Cloudy | 4,035.86 |
| Light Rain or Snow | 1,803.29 |

#### Monthly Demand

| Month | Average Daily Rentals |
|---|---:|
| June | 5,772.37 |
| September | 5,766.52 |
| August | 5,664.42 |
| January | 2,176.34 |

#### Hourly Demand

Rental demand exhibits morning and evening peaks,
particularly around 8 AM and 5 PM.

These observations may support bicycle allocation,
maintenance scheduling and operational planning.

All figures are recorded notebook results.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Ensemble Learning | Random Forest, Extra Trees |
| Boosting | Gradient Boosting, Hist Gradient Boosting |
| Advanced Models | XGBoost, LightGBM, CatBoost |
| Preprocessing | ColumnTransformer, StandardScaler, OneHotEncoder |
| Validation | TimeSeriesSplit |
| Optimization | RandomizedSearchCV |
| Development | Jupyter Notebook |

---

## 🏗️ Machine Learning Workflow

```mermaid
flowchart TD
    A[Daily and Hourly Datasets] --> B[Data Quality Assessment]
    B --> C[Cleaning and Preparation]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Engineering]
    E --> F[Target Leakage Prevention]
    F --> G[Chronological Train-Test Split]
    G --> H[Preprocessing Pipeline]
    H --> I[Model Training]
    I --> J[Time-Series Cross-Validation]
    J --> K[Hyperparameter Optimization]
    K --> L[Model Comparison]
    L --> M[Advanced Model Experiments]
    M --> N[Prediction and Error Analysis]
```

---

## ⚙️ Feature Engineering

The notebook creates date-derived features,
including:

- Year
- Month
- Day
- Day of the week
- Day of the year
- Weekend indicator
- Calendar-cycle features in advanced experiments

### Target Leakage Prevention

The prediction target is:

```
cnt = casual + registered
```

The following columns are excluded from model inputs:

- `cnt` — Prediction target
- `casual` — Direct component of the target
- `registered` — Direct component of the target
- `instant` — Record identifier
- `dteday` — Raw date converted into derived features

Removing the direct target components prevents
artificially inflated prediction performance.

---

## 🔬 Preprocessing Pipeline

### Numerical Features

- Median imputation
- Standard scaling

### Categorical Features

- Most-frequent imputation
- One-hot encoding
- Handling of unknown categories

Preprocessing is integrated into machine
learning pipelines so that transformations
are fitted using training data.

---

## 📅 Chronological Validation

Instead of randomly splitting observations,
the notebook uses an approximately 80:20
chronological train-test split.

| Set | Records | Date Range |
|---|---:|---|
| Training | 584 | Jan 2011 – Aug 6, 2012 |
| Testing | 147 | Aug 7, 2012 – Dec 31, 2012 |

Time-series cross-validation is also used
to evaluate models across historical
training and validation periods.

This better approximates prediction on
future observations than random splitting.

---

## 🧠 Machine Learning Models

### Baseline

- Mean Dummy Regressor

### Ensemble Regression Models

- Random Forest
- Extra Trees
- Gradient Boosting
- Histogram Gradient Boosting

### Advanced Model Experiments

- XGBoost
- LightGBM
- CatBoost

### Hyperparameter Optimization

RandomizedSearchCV is used with
TimeSeriesSplit to optimize the selected
Histogram Gradient Boosting candidate.

---

## 📊 Model Performance Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **XGBoost** | **677.363** | **939.276** | **0.749** |
| Tuned Hist Gradient Boosting | 765.004 | 972.536 | 0.731 |
| CatBoost | 727.742 | 974.556 | 0.730 |
| Hist Gradient Boosting | 773.310 | 1004.440 | 0.713 |
| Extra Trees | 792.215 | 1023.092 | 0.702 |
| Gradient Boosting | 878.406 | 1046.060 | 0.689 |
| LightGBM | 748.729 | 1063.054 | 0.678 |
| Random Forest | 917.625 | 1128.270 | 0.638 |
| Mean Baseline | 2290.413 | 2560.556 | -0.866 |

The results combine the main model comparison
and the subsequent advanced model experiments.

### Best Recorded Model — XGBoost

| Metric | Result |
|---|---:|
| Mean Absolute Error | 677.363 bikes |
| Root Mean Squared Error | 939.276 bikes |
| R² Score | 0.7490 |

XGBoost achieved the lowest recorded test
RMSE among the evaluated configurations.

R² is a regression goodness-of-fit metric,
not classification accuracy.

The results are recorded notebook outputs
and have not been independently reproduced.

Because the same test period was used to compare
model candidates, a separate untouched evaluation
dataset is recommended for independent validation.

---

## 📉 Evaluation Metrics

- **MAE:** Average absolute difference between
  actual and predicted rental counts.

- **RMSE:** Prediction error metric that gives
  greater weight to larger errors.

- **R²:** Measures regression performance
  relative to a mean-based prediction baseline.

The notebook also includes actual-versus-predicted
plots, residual analysis and model diagnostics.

---

## 📁 Repository Structure

```text
Bike-Rental-Prediction-project/
├── README.md
└── Bike Rental Prediction/
    ├── PRCP_1018_Bike_Rental_Prediction (2).ipynb
    ├── day.csv
    ├── hour.csv
    ├── Readme.txt
    └── bike sharing.docx
```

### Main Notebook

[Open the complete project notebook](Bike%20Rental%20Prediction/PRCP_1018_Bike_Rental_Prediction%20%282%29.ipynb)

The notebook also contains compressed copies
of the datasets, allowing it to load embedded
data when the CSV files are unavailable.

---

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Saiyaswin/Bike-Rental-Prediction-project.git
cd Bike-Rental-Prediction-project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn
pip install scikit-learn xgboost lightgbm catboost
pip install notebook
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Navigate to the Bike Rental Prediction folder
and open the project notebook.

Run all cells sequentially.

---

## ⚠️ Challenges & Limitations

- The dataset covers only two historical years.
- Demand patterns may have changed over time.
- Weather forecasts introduce real-world uncertainty.
- Public events and operational disruptions may
  influence rental demand.
- Model selection reused the held-out test period.
- External validation is required.
- The project is a notebook-based prototype,
  not a deployed forecasting service.

The reported R² score should not be interpreted
as classification accuracy or guaranteed
future prediction performance.

---

## 🔮 Future Enhancements

- Incorporate additional years of rental data.
- Evaluate on an independent test period.
- Integrate public events and weather forecasts.
- Investigate additional forecasting techniques.
- Add prediction intervals.
- Develop a Streamlit analytics dashboard.
- Create a FastAPI prediction service.
- Add automated tests and model monitoring.

---

## 📚 Skills Demonstrated

- Exploratory Data Analysis
- Data Cleaning
- Feature Engineering
- Regression Analysis
- Time-Series Validation
- Target Leakage Prevention
- Ensemble Learning
- Gradient Boosting
- Hyperparameter Optimization
- Model Evaluation
- Data Visualization
- Business Analytics

---

## 📖 Dataset Attribution

Bike Sharing Dataset — Hadi Fanaee-T.

Based on Capital Bikeshare historical records.

Reference:

Fanaee-T, H. and Gama, J. (2013).
Event labeling combining ensemble detectors
and background knowledge.
Progress in Artificial Intelligence.

DOI: https://doi.org/10.1007/s13748-013-0040-3

Refer to the included Readme.txt for the
original dataset documentation.

---

## 👨‍💻 Author

<div align="center">

### Vechham Sai Yaswin

**Data Science Consultant Intern | AI & ML Graduate**

[![GitHub](https://img.shields.io/badge/GitHub-Saiyaswin-181717?style=for-the-badge&logo=github)](https://github.com/Saiyaswin)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/vechhamsaiyaswin/)

*Turning data into actionable insights.*

© 2026 Vechham Sai Yaswin

</div>
